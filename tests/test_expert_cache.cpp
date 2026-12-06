#include "storage/mapped_file.h"
#include "kernels/cpu/matmul/matmul.h"
#include "kernels/cpu/matmul/gguf_k.h"
#include "storage/moe_expert_cache/cache.h"
#include "runtime/expert_prediction.h"

#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <optional>
#include <thread>
#include <string>
#include <vector>
#include <unistd.h>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(MOLLM_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

template <typename Predicate>
bool wait_until(Predicate predicate,
                std::chrono::milliseconds timeout =
                    std::chrono::milliseconds(1000)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

MoeExpertTensorSpec spec(const char* name, uint64_t offset) {
    MoeExpertTensorSpec out;
    out.weight_ref = name;
    out.layer = 0;
    out.num_experts = 3;
    out.rows = 1;
    out.cols = 2;
    out.precision = Precision::FP16;
    out.data_offset = offset;
    out.data_bytes = 2 * sizeof(uint16_t);
    return out;
}

// Pause actual storage workers without relying on read durations.
class PausedReads : public mollm::RangeTransport {
public:
    uint64_t size() const override { return 24; }
    const char* kind() const override { return "test"; }
    ReadResult do_read(uint64_t offset, void* dst, size_t bytes) override {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return !paused_; });
        if (fail_) return {false, 0};
        std::memset(dst, static_cast<int>(offset), bytes);
        return {true, bytes};
    }
    void fail_reads(bool fail = true) {
        std::lock_guard<std::mutex> lock(mutex_);
        fail_ = fail;
    }
    void pause(bool value) {
        std::lock_guard<std::mutex> lock(mutex_);
        paused_ = value;
        cv_.notify_all();
    }
private:
    bool paused_ = false;
    bool fail_ = false;
    std::mutex mutex_;
    std::condition_variable cv_;
};

// Advertise the queued transport policy while letting FP16 reads use the
// existing blocking fallback. PausedReads controls publication and failure.
class ActiveQueueReads final : public PausedReads {
    class Queue final : public mollm::RangeReadQueue {
        bool prefers_active_decode() const noexcept override { return true; }
        bool submit(size_t, uint64_t, void*, size_t) override { return false; }
        Completion wait() override { std::abort(); }
    };
public:
    std::unique_ptr<mollm::RangeReadQueue> open_read_queue(size_t) override {
        return std::make_unique<Queue>();
    }
};

void test_layer_hints() {
    auto transport = std::make_shared<PausedReads>();
    MoeExpertCache cache;
    check(cache.open(transport, 64, 1, true, false), "open single-worker hint cache");
    auto next_gate = spec("g1", 0), next_down = spec("d1", 12);
    next_gate.layer = next_down.layer = 1;
    check(cache.add_source(spec("g0", 0)) && cache.add_source(spec("d0", 12)) &&
          cache.add_source(next_gate) && cache.add_source(next_down) &&
          cache.set_global_capacity_pool(true), "register two hintable layers");
    auto* g = cache.find_source("g1");
    auto* d = cache.find_source("d1");
    auto* g0 = cache.find_source("g0");
    auto* d0 = cache.find_source("d0");
    ExpertProvider& provider = cache;
    cache.begin_forward_pass();
    const auto epoch = provider.prefetch_epoch(g, d, 2);
    check(epoch != 0, "prediction ticket available for next layer");

    // Keep the only worker in a real read. Neither hint may reserve a slot.
    transport->pause(true);
    check(provider.request_many(g0, d0, {2}), "start source layer demand");
    check(wait_until([&] { return transport->stats().inflight != 0; }), "demand is in flight");
    provider.hint_experts(g, d, epoch, {0, 1}, {1, 1}, true);
    check(!cache.contains(g, d, 0) && !cache.contains(g, d, 1), "unissued hints own no slots");
    check(provider.request_many(g, d, {2}), "target layer requests a different expert");
    // A delayed predictor returning within the same token is already stale.
    provider.hint_experts(g, d, epoch, {0}, {1}, true);
    transport->pause(false);
    ExpertLease lease;
    check(provider.borrow(g, d, 2, lease), "real target completes ahead of unissued hints");
    check(cache.stats().prefetch_load_bytes == 0 &&
          !cache.contains(g, d, 0) && !cache.contains(g, d, 1), "wrong candidates expire");
    lease.reset();

    cache.begin_forward_pass();
    check(provider.request_many(g0, d0, {2}), "revisit source layer");
    const auto next_epoch = provider.prefetch_epoch(g, d, 1);
    check(next_epoch != 0 && next_epoch != epoch, "each forward pass has a distinct ticket");
    provider.hint_experts(g, d, epoch, {0}, {1}, true);
    transport->pause(true);
    provider.hint_experts(g, d, next_epoch, {1}, {1}, true);
    check(wait_until([&] { return transport->stats().inflight != 0; }), "correct prediction in flight");
    check(cache.contains(g, d, 1) && !cache.contains(g, d, 0), "ignore prediction from previous token");
    check(provider.request_many(g, d, {1}), "real route joins the in-flight hint");
    transport->pause(false);
    check(provider.borrow(g, d, 1, lease), "joined demand receives the prefetched expert");
    const auto stats = cache.stats();
    check(stats.cross_layer_experts == 1 && stats.misses == 2 && stats.bytes_read == 24 &&
          stats.prefetch_load_bytes == 8, "one logical read per expert across hints and demand");
}

void test_hint_does_not_refresh_cache() {
    auto transport = std::make_shared<PausedReads>();
    MoeExpertCache cache;
    check(cache.open(transport, 16, 1, true, false) && cache.add_source(spec("g", 0)) &&
          cache.add_source(spec("d", 12)) && cache.set_global_capacity_pool(true),
          "open two-entry hint recency cache");
    auto* g = cache.find_source("g");
    auto* d = cache.find_source("d");
    ExpertLease lease;
    check(cache.borrow(g, d, 0, lease) && cache.borrow(g, d, 1, lease), "establish access order");
    lease.reset();
    cache.begin_forward_pass();
    ExpertProvider& provider = cache;
    const auto epoch = provider.prefetch_epoch(g, d, 2);
    provider.hint_experts(g, d, epoch, {0, 2}, {1, 1}, true);
    check(wait_until([&] { return cache.is_ready(g, d, 2); }), "cold candidate obtains a slot");
    check(!cache.contains(g, d, 0) && cache.contains(g, d, 1),
          "guessing a hot expert does not refresh its last demand use");
}

void test_consumed_active_victim() {
    MoeExpertCache cache;
    auto g1 = spec("g1", 0), d1 = spec("d1", 12);
    g1.layer = d1.layer = 1;
    check(cache.open(std::make_shared<PausedReads>(), 8, 1, true, false) &&
          cache.add_source(spec("g0", 0)) && cache.add_source(spec("d0", 12)) &&
          cache.add_source(g1) && cache.add_source(d1) && cache.set_global_capacity_pool(true),
          "open one-slot, two-layer cache");
    auto* gate = cache.find_source("g0");
    auto* down = cache.find_source("d0");
    auto* next_gate = cache.find_source("g1");
    auto* next_down = cache.find_source("d1");
    cache.begin_forward_pass();
    const auto request = [&] { check(cache.request_many(gate, down, {0}), "request active expert"); };
    const auto borrow = [&](ExpertLease& lease) {
        check(cache.borrow(gate, down, 0, lease), "borrow active weight");
    };
    const auto offer = [&] {
        check(cache.prefetch_many(next_gate, next_down, {1}, {1}), "offer next-layer hint");
    };
    const auto rejected = [&](const char* why) {
        const auto before = cache.stats().cross_layer_rejected;
        offer();
        check(wait_until([&] { return cache.stats().cross_layer_rejected > before; }) &&
              cache.contains(gate, down, 0), why);
    };

    ExpertLease first, second;
    request();
    borrow(first);
    first.reset();
    rejected("ordinary release leaves the active expert protected");
    borrow(first);
    request();
    first.finish_use();
    rejected("old confirmation cannot supersede a re-request");
    borrow(first);
    cache.begin_forward_pass();
    request();
    first.finish_use();
    rejected("a lease from an earlier pass cannot retire the current route");
    borrow(first);
    borrow(second);
    second.finish_use();
    first.finish_use();
    rejected("neither an overlapping use nor an old final release retires a newer demand");
    borrow(first);
    first.finish_use();
    borrow(second);
    second.reset();
    rejected("re-borrow invalidates a previous confirmation");
    borrow(first);
    first.finish_use();
    request();
    rejected("new request invalidates a previously completed use");
    cache.retain_for_next_forward(gate, down, {0}, true);
    borrow(first);
    first.finish_use();
    rejected("retained active expert stays protected after consumption");

    cache.retain_for_next_forward(gate, down, {}, false);
    borrow(first);
    ExpertLease moved = std::move(first);
    moved.finish_use();
    offer();
    check(wait_until([&] { return cache.is_ready(next_gate, next_down, 1); }) &&
          !cache.contains(gate, down, 0), "confirmed current use frees a slot for the next layer");

    cache.begin_forward_pass();
    request();
    borrow(first);
    Tensor raw_gate, raw_down;
    check(cache.acquire(gate, down, 0, raw_gate, raw_down), "obtain unleased weight view");
    first.finish_use();
    borrow(second);
    second.finish_use();
    rejected("an outstanding raw view prevents active reuse, even after a later lease");

    // Put a protected, older expert before a consumed one in global order.
    MoeExpertCache pair;
    check(pair.open(std::make_shared<PausedReads>(), 16, 1, true, false) &&
          pair.add_source(spec("g0", 0)) && pair.add_source(spec("d0", 12)) &&
          pair.add_source(g1) && pair.add_source(d1) && pair.set_global_capacity_pool(true),
          "open two-slot global order fixture");
    gate = pair.find_source("g0");
    down = pair.find_source("d0");
    pair.begin_forward_pass();
    check(pair.request_many(gate, down, {0, 1}) &&
          pair.borrow(gate, down, 0, first) && pair.borrow(gate, down, 1, second),
          "fill slots in global eviction order");
    first.reset();
    second.finish_use();
    check(pair.prefetch_many(pair.find_source("g1"), pair.find_source("d1"), {1}, {1}) &&
          wait_until([&] { return pair.stats().cross_layer_rejected == 1; }) &&
          pair.resident_count(gate, down, {0, 1}) == 2,
          "a protected first choice cannot be bypassed by searching for a consumed alternative");
}

void test_active_decode_wait() {
    auto transport = std::make_shared<ActiveQueueReads>();
    MoeExpertCache cache;
    check(cache.open(transport, 24, 2, false, false, true), "open active decode cache");
    check(cache.add_source(spec("g", 0)) && cache.add_source(spec("d", 12)),
          "register active decode sources");
    auto* gate = cache.find_source("g");
    auto* down = cache.find_source("d");

    // Retire an inner scope, then an outer scope with a read still in flight.
    // The blocked consumer must eventually receive the completion in both modes.
    for (int id : {0, 1}) {
        std::optional<ExpertDecodeScope> generation(std::in_place, &cache);
        { ExpertDecodeScope step(&cache); }
        check(!cache.open(transport, 24, 2, false, false, true),
              "ending a nested decode leaves the generation scope active");
        transport->pause(true);
        transport->fail_reads(id == 1);
        check(cache.request_many(gate, down, {id}), "submit during active decode");
        auto queue = cache.ready_queue(gate, down, {id});
        check(wait_until([&] { return transport->stats().inflight != 0; }),
              "worker took first active decode request");
        auto pending = std::async(std::launch::async, [&] { return queue->take(true); });
        check(pending.wait_for(std::chrono::milliseconds(5)) == std::future_status::timeout,
              "active decode waits for actual completion");
        if (id == 0) generation.reset();
        transport->pause(false);
        auto batch = pending.get();
        if (id == 0) {
            check(batch.experts == std::vector<int>{0}, "parking preserves an in-flight read");
        } else {
            check(batch.status == ExpertBatchStatus::Failed, "failed completion releases polling consumer");
            generation.reset();
        }
    }
}

void test_ready_queue() {
    auto transport = std::make_shared<PausedReads>();
    MoeExpertCache cache;
    check(cache.open(transport, 24, 2, false, false), "open ready queue cache");
    check(cache.add_source(spec("g", 0)) && cache.add_source(spec("d", 12)),
          "register ready queue weights");
    auto* g = cache.find_source("g");
    auto* d = cache.find_source("d");
    ExpertLease warm;
    check(cache.borrow(g, d, 1, warm), "prime later expert");
    warm.reset();
    transport->pause(true);
    check(cache.request_many(g, d, {0, 1}), "submit both experts");
    auto queue = cache.ready_queue(g, d, {0, 1});
    {
        auto batch = queue->take(false);
        check(batch.experts == std::vector<int>{1} && batch.leases.size() == 1 &&
              !cache.evict(g, d, 1), "deliver and pin ready expert first");
    }
    check(cache.evict(g, d, 1), "released batch unpins expert");
    check(queue->take(false).status == ExpertBatchStatus::Pending, "unfinished read cannot be delivered");
    check(wait_until([&] { return transport->stats().inflight > 0; }), "storage worker entered transport");
    cache.reset_stats();
    const auto blocked = cache.stats().transport;
    check(blocked.inflight > 0 && blocked.inflight_bytes > 0 && blocked.completed == 0,
          "window reset preserves live reads and outstanding byte gauges");
    transport->pause(false);
    check(queue->take(true).experts == std::vector<int>{0}, "deliver late I/O completion");
    check(queue->take(true).status == ExpertBatchStatus::Done, "drained queue terminates");

    const auto drained = cache.stats().transport;
    check(drained.inflight == 0 && drained.inflight_bytes == 0 && drained.completed > 0 &&
          drained.transferred_bytes == 8, "read crossing a boundary counts in its completion window");

    check(cache.borrow(g, d, 1, warm), "prime both experts");
    warm.reset();
    queue = cache.ready_queue(g, d, {0, 1});
    check(cache.evict(g, d, 1), "evict second expert after its ready notification");
    check(queue->take(false).experts == std::vector<int>{0}, "retain other ready delivery");
    check(queue->take(false).status == ExpertBatchStatus::Pending, "evicted ID still pending");
    check(queue->take(true).experts == std::vector<int>{1}, "recover evicted ID exactly once");
    check(queue->take(false).status == ExpertBatchStatus::Done, "all recovered leases delivered");

    transport->pause(true);
    transport->fail_reads();
    check(cache.request_many(g, d, {2}), "submit read which will fail");
    queue = cache.ready_queue(g, d, {2});
    check(queue->take(false).status == ExpertBatchStatus::Pending, "read pending before failure");
    transport->pause(false);
    check(queue->take(true).status == ExpertBatchStatus::Failed, "report worker failure");
    check(queue->take(false).status == ExpertBatchStatus::Failed, "failure stays terminal");
}

#if defined(__linux__)
class RegisteredReads final : public PausedReads {
public:
    bool fail_registration = false;
    int registrations = 0;
    int releases = 0;
    bool register_destination(void* base, size_t bytes,
                              std::unique_ptr<mollm::DestinationRegistration>& token) override {
        if (fail_registration) return false;
        struct Token final : mollm::DestinationRegistration {
            Token(RegisteredReads& owner, void* base) : owner(owner), base(base) {}
            ~Token() override {
                unsigned char resident = 0;
                check(mincore(base, 1, &resident) == 0, "release registration before unmapping pool");
                ++owner.releases;
            }
            RegisteredReads& owner;
            void* base;
        };
        check(bytes == 128, "register the whole test pool");
        token = std::make_unique<Token>(*this, base);
        ++registrations;
        return true;
    }
};

void test_demand_slots() {
    auto transport = std::make_shared<RegisteredReads>();
    MoeExpertCache cache;
    check(cache.open(transport, 128, 1, false, false), "open one-slot cache");
    check(cache.add_source(spec("g", 0)) && cache.add_source(spec("d", 12)),
          "register slot sources");
    auto* g = cache.find_source("g");
    auto* d = cache.find_source("d");
    transport->fail_registration = true;
    check(!cache.prepare_demand_slots({{g, d}}) && cache.stats().slot_pool_bytes == 0,
          "failed registration leaves no published pool");
    transport->fail_registration = false;
    check(cache.prepare_demand_slots({{g, d}}), "prepare host slot");
    auto stats = cache.stats();
    check(stats.slot_pool_bytes == 128 && stats.occupied_slots == 0 && stats.resident_bytes == 0,
          "pool starts prepared and empty");
    void* address = nullptr;
    ExpertLease lease;
    for (int i = 0; i < 12; ++i) {
        const int id = i % 3;
        if (!cache.borrow(g, d, id, lease)) { check(false, "acquire slot"); return; }
        if (!address) address = lease.gate_up.data;
        check(lease.gate_up.data == address && lease.gate_up.ptr<uint8_t>()[0] == id * 4 &&
              lease.down.ptr<uint8_t>()[0] == 12 + id * 4, "same slot delivers correct new data");
        check(cache.request_many(g, d, {(id + 1) % 3}) && !cache.contains(g, d, (id + 1) % 3) &&
              !cache.evict(g, d, id) && !cache.clear_resident(), "active lease protects whole slot");
        lease.reset();
        check(cache.is_ready(g, d, id), "released lease stays resident");
        stats = cache.stats();
        check(stats.occupied_slots == 1 && stats.resident_bytes == 128, "one occupied slot");
        if (i % 2 == 0) check(cache.evict(g, d, id), "explicit eviction returns slot");
    }
    transport->fail_reads();
    check(!cache.borrow(g, d, 0, lease), "failed load never hands out a lease");
    transport->fail_reads(false);
    check(cache.borrow(g, d, 0, lease) && lease.gate_up.data == address,
          "retry reclaims failed slot");
    lease.reset();
    check(transport->registrations == 1 && transport->releases == 0,
          "eviction, failure and retry reuse the pool registration");
    check(cache.clear_resident() && transport->releases == 1 && cache.stats().slot_pool_bytes == 0,
          "release entire arena and registration");
    check(cache.prepare_demand_slots({{g, d}}), "register replacement pool");
    check(cache.open(std::make_shared<PausedReads>(), 128, 1, false, false) &&
          transport->releases == 2, "reopen releases registration on previous source");
}
#endif

// Reuse, completed prefetch and readiness describe different events.
void test_readiness_counters() {
    const std::string path = "/tmp/mollm_test_expert_cache_readiness.bin";
    { std::ofstream out(path, std::ios::binary);
      const uint16_t data[12] = {}; out.write(reinterpret_cast<const char*>(data), sizeof(data)); }
    MoeExpertCache cache;
    check(cache.open(path, 24, 1, false, false), "open readiness counter cache");
    check(cache.add_source(spec("g", 0)) && cache.add_source(spec("d", 12)),
          "add readiness counter sources");
    auto* g = cache.find_source("g");
    auto* d = cache.find_source("d");
    check(cache.prefetch_many(g, d, {0}) && wait_until([&] { return cache.is_ready(g, d, 0); }),
          "prefetch completes before first acquire");
    cache.reset_stats();
    ExpertLease lease;
    check(cache.borrow(g, d, 0, lease, false), "borrow completed prefetch without waiting");
    auto st = cache.stats();
    check(st.hits == 0 && st.misses == 0 && st.layers.size() == 1 &&
          st.layers[0].demand_acquires == 1 && st.layers[0].demand_misses == 1 &&
          st.layers[0].acquires_ready_at_lookup == 1 && st.layers[0].acquires_waited == 0,
          "first completed prefetch is ready but is neither global hit nor demand load");
    lease.reset();
    check(cache.borrow(g, d, 0, lease, false), "borrow reusable ready expert");
    lease.reset();
    check(!cache.borrow(g, d, 1, lease, false), "nonblocking missing probe fails");
    st = cache.stats();
    check(st.hits == 1 && st.layers[0].demand_acquires == 2 &&
          st.layers[0].demand_hits == 1 && st.layers[0].acquires_ready_at_lookup == 2 &&
          st.layers[0].acquires_waited == 0, "failed probe does not count as successful acquire");
    check(cache.borrow(g, d, 1, lease), "cold demand acquire succeeds");
    lease.reset();
    st = cache.stats();
    check(st.misses == 1 && st.layers[0].demand_acquires == 3 &&
          st.layers[0].acquires_ready_at_lookup == 2 && st.layers[0].acquires_waited <= 1,
          "cold acquire is not initially ready regardless of I/O completion race");
    cache.reset_stats();
    check(cache.stats().layers.empty(), "reset clears readiness counters");
    check(cache.borrow(g, d, 0, lease, false), "reset preserves resident expert");
    st = cache.stats();
    check(st.hits == 1 && st.layers[0].demand_acquires == 1 &&
          st.layers[0].acquires_ready_at_lookup == 1 && st.layers[0].acquires_waited == 0,
          "post-reset ready reuse has fresh counters");
    lease.reset();
    std::remove(path.c_str());
}

#if defined(__APPLE__)
void test_aligned_reads() {
    const size_t page = static_cast<size_t>(getpagesize());
    const std::string path = "/tmp/mollm_test_expert_cache_aligned.bin";
    std::vector<uint8_t> bytes(16 * page + 74);
    for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<uint8_t>(i * 23 + i / page + i / 4096);
    { std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()); }
    const std::vector<size_t> offsets = {0, 128, 4094, 4096, page - 2, bytes.size() - 6 * page};
    const std::vector<size_t> sizes = {page, 2 * page, 6 * page, 2 * page, page, 6 * page};
    auto part = [&](size_t i, const char* name) {
        auto x = spec(name, offsets[i]);
        x.layer = static_cast<int>(i); x.num_experts = 1;
        x.cols = static_cast<int>(sizes[i] / sizeof(uint16_t));
        x.data_bytes = sizes[i];
        return x;
    };
    for (bool locked : {false, true}) for (bool reuse : {false, true}) {
        MoeExpertCache cache;
        const size_t capacity = (reuse ? 48 : 16) * page;
        check(cache.open(path, capacity, 4, false, locked) &&
              cache.set_global_capacity_pool(true), "open aligned read cache");
        for (size_t i = 0; i < sizes.size(); ++i) {
            check(cache.add_source(part(i, ("ag" + std::to_string(i)).c_str())) &&
                  cache.add_source(part(i, ("ad" + std::to_string(i)).c_str())),
                  "register aligned read sources");
        }
        check(!cache.set_read_alignment(3) && !cache.set_read_alignment(2 * page),
              "reject unsupported alignment");
        check(cache.set_read_alignment(4096) && cache.set_read_alignment(0) &&
              cache.set_read_alignment(4096), "configure and reset alignment before I/O");
        check(!cache.set_global_capacity_pool(false) &&
              !cache.add_source(part(0, "late")), "freeze aligned capacity layout");
        if (reuse) {
            check(cache.set_buffer_reuse_capacity(16 * page), "enable aligned buffer reuse");
            check(cache.stats().buffer_reserve_bytes == 30 * page &&
                  !cache.set_read_alignment(0), "replacement margin includes padded pair");
        }
        uint64_t logical = 0;
        for (int round = 0; round < 3; ++round) for (size_t i = 0; i < sizes.size(); ++i) {
            auto* g = cache.find_source("ag" + std::to_string(i));
            auto* d = cache.find_source("ad" + std::to_string(i));
            if (!cache.is_ready(g, d, 0)) logical += 2 * sizes[i];
            ExpertLease lease;
            const bool ok = cache.borrow(g, d, 0, lease);
            check(ok, "borrow aligned payload");
            if (!ok) continue;
            check(std::memcmp(lease.gate_up.data, bytes.data() + offsets[i], sizes[i]) == 0 &&
                  std::memcmp(lease.down.data, bytes.data() + offsets[i], sizes[i]) == 0,
                  "aligned window preserves payload through resize, reuse and EOF");
            size_t resident = 0;
            for (size_t j = 0; j < sizes.size(); ++j)
                if (cache.is_ready(cache.find_source("ag" + std::to_string(j)),
                                   cache.find_source("ad" + std::to_string(j)), 0))
                    resident += 2 * (sizes[j] + page);
            const auto stats = cache.stats();
            check(stats.resident_bytes == resident && stats.bytes_read == logical &&
                  resident + stats.buffer_reserve_bytes <= capacity &&
                  resident + stats.reusable_buffer_bytes <= capacity,
                  "padded residency and logical reads use separate exact charges");
            check(!cache.evict(g, d, 0) && !cache.clear_resident() &&
                  !cache.set_read_alignment(0) && !cache.open(path, capacity),
                  "aligned payload remains pinned across configuration attempts");
        }
        check(cache.clear_resident() && cache.stats().resident_bytes == 0 &&
              cache.stats().reusable_buffer_bytes == 0, "clear aligned pages and idle pool");
        check(cache.open(path, 2 * page, 1) && cache.set_global_capacity_pool(true) &&
              cache.add_source(part(0, "g")) && cache.add_source(part(0, "d")),
              "reopen clears alignment policy");
        Tensor g, d;
        check(cache.acquire(cache.find_source("g"), cache.find_source("d"), 0, g, d) &&
              cache.stats().resident_bytes == 2 * page, "reopened cache has unpadded charges");
        check(cache.clear_resident() && cache.set_read_alignment(4096), "reconfigure empty cache");
        check(!cache.can_prefetch_pairs(cache.find_source("g"), cache.find_source("d"), 1) &&
              !cache.acquire(cache.find_source("g"), cache.find_source("d"), 0, g, d),
              "capacity checks include read padding before allocation");
    }
    {
        MoeExpertCache cache;
        check(cache.open(path, 8 * page) && cache.set_global_capacity_pool(true) &&
              cache.add_source(spec("small", 0)) && !cache.set_read_alignment(4096),
              "reject component lengths with unsupported page rounding");
    }
    std::remove(path.c_str());
}
#endif


#if defined(__APPLE__)
void test_native_pair_storage() {
    struct Bytes final : mollm::RangeTransport {
        std::vector<uint8_t> bytes;
        uint64_t size() const override{return bytes.size();}
        const char* kind() const override{return "native-pair-test";}
        ReadResult do_read(uint64_t at,void* dst,size_t n) override {
            if(at>bytes.size() || n>bytes.size()-at)return {false,0};
            std::memcpy(dst,bytes.data()+at,n);return {true,n};
        }
    };
    for(bool limited:{false,true}) {
        auto transport=std::make_shared<Bytes>();transport->bytes.resize(1248);
        for(size_t n=0;n<transport->bytes.size();++n)transport->bytes[n]=uint8_t(n*13+7);
        MoeExpertTensorSpec g;g.weight_ref="native-g";g.layer=0;g.num_experts=2;
        g.rows=32;g.cols=16;g.precision=Precision::NVFP4;g.group_size=16;g.groups_per_row=1;
        g.data_bytes=256;g.scales_bytes=160;g.scales_offset=512;
        auto d=g;d.weight_ref="native-d";d.rows=16;d.data_offset=832;d.data_bytes=128;d.scales_offset=1088;d.scales_bytes=80;
        std::vector<size_t> requests;std::vector<std::weak_ptr<void>> owners;
        MoeExpertCache cache;
        check(cache.open(transport,624,2) && cache.add_source(g) && cache.add_source(d),"open exact-capacity native pair cache");
        check(cache.set_weight_storage_allocator([&](size_t bytes) -> HostVisibleWeightStorage {
            requests.push_back(bytes);if(limited && bytes>256)return {};
            if(!limited && !owners.empty())check(owners.back().expired(),"recycled native victim is freed before replacement allocation");
            auto owner=std::make_shared<std::vector<uint8_t>>(bytes+64);
            owners.push_back(owner);HostVisibleWeightStorage result;
            result.owner=owner;result.data=owner->data()+64;result.device_buffer=owner.get();result.device_offset=64;result.bytes=bytes;return result;
        }),"native slice allocator exposes a nonzero backing offset");
        auto* gs=cache.find_source(g.weight_ref);auto* ds=cache.find_source(d.weight_ref);
        size_t previous=0;
        for(int expert=0;expert<2;++expert) {
            cache.begin_forward_pass();ExpertLease lease;
            const bool borrowed=cache.borrow_native(gs,ds,expert,lease,true);
            check(borrowed,"native expert loads through exact-capacity eviction");if(!borrowed)break;
            check(std::memcmp(lease.gate_up.data,transport->bytes.data()+g.data_file_offset(expert),256)==0 &&
                  std::memcmp(lease.gate_up.nvfp4_scales,transport->bytes.data()+g.scales_file_offset(expert),160)==0 &&
                  std::memcmp(lease.down.data,transport->bytes.data()+d.data_file_offset(expert),128)==0 &&
                  std::memcmp(lease.down.nvfp4_scales,transport->bytes.data()+d.scales_file_offset(expert),80)==0,
                  "native pair slices preserve every payload byte across scatter reads");
            if(!limited)check(lease.gate_up.device.buffer==lease.gate_up.device.scales_buffer &&
                lease.gate_up.device.buffer==lease.down.device.buffer && lease.down.device.buffer==lease.down.device.scales_buffer &&
                lease.gate_up.device.offset==64 && lease.gate_up.device.scales_offset==320 &&
                lease.down.device.offset==480 && lease.down.device.scales_offset==608,
                "one allocation gives four disjoint native views including the parent offset");
            else check(lease.gate_up.device.buffer!=lease.gate_up.device.scales_buffer &&
                       lease.gate_up.device.buffer!=lease.down.device.buffer,"small per-buffer limits fall back to independent component allocations");
            check(cache.stats().resident_bytes==624,"joined storage adds no hidden capacity padding");
            for(size_t n=0;n<previous;++n)check(owners[n].expired(),"eviction frees the entire prior native pair");
            previous=owners.size();lease.finish_use();
        }
        check(requests.size()==size_t(limited?10:2),"native pair uses one allocation or the bounded-size fallback");
        check(cache.clear_resident(),"native pair cache clears without allocation owners escaping");
        for(const auto& owner:owners)check(owner.expired(),"clear releases all joined and fallback owners");
    }
}
#endif

void test_ready_transactions() {
    const auto setup = [](MoeExpertCache& cache, size_t bytes) {
        auto g1 = spec("g1", 0), d1 = spec("d1", 12);
        g1.layer = d1.layer = 1;
        check(cache.open(std::make_shared<PausedReads>(), bytes, 1, true, false) &&
              cache.add_source(spec("g0", 0)) && cache.add_source(spec("d0", 12)) &&
              cache.add_source(g1) && cache.add_source(d1) && cache.set_global_capacity_pool(true),
              "set up snapshot cache");
    };
    const auto warm = [](MoeExpertCache& cache, int layers, int experts) {
        for (int layer = 0; layer < layers; ++layer) {
            const auto* g = cache.find_source(layer ? "g1" : "g0");
            const auto* d = cache.find_source(layer ? "d1" : "d0");
            for (int id = 0; id < experts; ++id) {
                ExpertLease lease;
                check(cache.borrow_native(g, d, id, lease, true), "warm snapshot expert");
                lease.finish_use();
            }
        }
        cache.begin_forward_pass();
        cache.reset_stats();
    };
    {
        MoeExpertCache cache;setup(cache,24);
        auto* g=cache.find_source("g0");auto* d=cache.find_source("d0");
        for(int id:{2,0}){ExpertLease lease;check(cache.borrow_native(g,d,id,lease,true),"load sparse experts out of ID order");lease.finish_use();}
        auto tx=cache.begin_ready_transaction();auto view=tx->snapshot(g,d);
        check(view && view->expert_ids()==std::vector<int>({0,2}) &&
              static_cast<const uint8_t*>(view->gate_up(0).data)[0]==0 &&
              static_cast<const uint8_t*>(view->gate_up(1).data)[0]==8 &&
              static_cast<const uint8_t*>(view->down(1).data)[0]==20,
              "ready snapshot sorts sparse entries without separating IDs from native views");
        check(tx->commit({{view,{2},{2}}}),"sparse sorted snapshot commits the matching actual entry");
    }
    {
        MoeExpertCache cache;
        setup(cache, 32);
        warm(cache, 2, 2);
        const auto* g0 = cache.find_source("g0");
        const auto* d0 = cache.find_source("d0");
        const auto* g1 = cache.find_source("g1");
        const auto* d1 = cache.find_source("d1");
        const uint64_t epoch = cache.prefetch_epoch(g0, d0, 1, true);
        auto tx = cache.begin_ready_transaction();
        check(bool(tx) && !cache.begin_ready_transaction(), "only one ready transaction per provider");
        auto first = tx->snapshot(g0, d0), second = tx->snapshot(g1, d1);
        check(first && second && first->expert_ids() == std::vector<int>({0, 1}) &&
              first->gate_up(0).data && first->down(0).data,
              "snapshot only ready native weight views in ID order");
        check(!tx->snapshot(g0, d0), "reject duplicate layer snapshot");
        check(!cache.evict(g0, d0, 0) && !cache.clear_resident(), "snapshot keeps weights pinned");
        check(cache.prefetch_epoch(g0, d0, 1, true) == 0 &&
              !cache.prefetch_many(g0, d0, {2}), "snapshot suppresses new prediction reads");
        cache.hint_experts(g0, d0, epoch, {2}, {1}, true);
        check(!cache.contains(g0, d0, 2), "already captured hint cannot admit during transaction");
        std::vector<ExpertSnapshotRoute> routes{{first, {0}, {0}}, {second, {2}, {2}}};
        check(!tx->commit(routes) && cache.stats().hits == 0 &&
              cache.stats().expert_bytes_acquired == 0, "late miss commits no earlier-layer use");
        routes = {{second, {0}, {0}}, {first, {0}, {0}}};
        check(!tx->commit(routes), "reject route records out of execution order");
        routes = {{first, {0, 0}, {0, 0}}, {second, {0}, {0}}};
        check(!tx->commit(routes), "reject duplicate execution IDs");
        routes = {{first, {0}, {1}}, {second, {0}, {0}}};
        check(!tx->commit(routes), "reject a rank list that changes the selected set");
        tx->abort();
        check(cache.prefetch_epoch(g0, d0, 1, true) == epoch && cache.stats().hits == 0 &&
              cache.stats().transport.transferred_bytes == 0, "abort preserves epoch and demand/I/O counters");
        check(!cache.evict(g0, d0, 0), "external device view stays pinned after abort");
        routes.clear(); first.reset(); second.reset();
        check(cache.evict(g0, d0, 0), "last view release returns ordinary eviction eligibility");
    }
    {
        MoeExpertCache cache;setup(cache,24);warm(cache,1,1);
        auto* g=cache.find_source("g0");auto* d=cache.find_source("d0");
        auto first_tx=cache.begin_ready_transaction();auto first=first_tx->snapshot(g,d);first_tx->abort();
        auto next_tx=cache.begin_ready_transaction();auto next=next_tx->snapshot(g,d);next_tx->abort();
        check(first && next && &first->gate_up(0)==&next->gate_up(0) &&
              &first->expert_ids()==&next->expert_ids(),"unchanged layout reuses immutable views across independently pinned snapshots");
        ExpertLease lease;check(cache.borrow_native(g,d,1,lease,true),"publish ready entry while an old snapshot remains pinned");lease.finish_use();
        auto added_tx=cache.begin_ready_transaction();auto added=added_tx->snapshot(g,d);added_tx->abort();
        check(first->expert_ids()==std::vector<int>{0} && added->expert_ids()==std::vector<int>({0,1}) &&
              &first->gate_up(0)!=&added->gate_up(0),"publication replaces metadata without mutating a live older snapshot");
        first.reset();next.reset();
        check(!cache.evict(g,d,0),"new snapshot owns an independent weight pin after older snapshots release");
        added.reset();check(cache.evict(g,d,0) && cache.clear_resident(),"cached view metadata retains neither pins nor weight storage");
    }
    {
        MoeExpertCache cache;setup(cache,24);warm(cache,1,1);
        auto* g=cache.find_source("g0");auto* d=cache.find_source("d0");
        auto token=[&] {
            auto tx=cache.begin_ready_transaction();auto view=tx->snapshot(g,d);
            check(bool(view),"ready token probe has at least one ready member");
            auto result=view?view->layout_token():std::shared_ptr<const void>{};tx->abort();return result;
        };
        auto original=token();
        check(bool(original) && token()==original,"unchanged ready bindings share an opaque layout token");
        cache.begin_forward_pass();
        check(cache.request_many(g,d,{0}) && token()==original,"route accounting and epochs preserve descriptor identity");
        ExpertLease lease;
        check(cache.borrow_native(g,d,1,lease,true),"publish another ready descriptor member");lease.finish_use();
        auto added=token();check(added!=original,"ready publication invalidates descriptor identity");
        check(cache.evict(g,d,1),"evict an unpinned ready member");
        auto removed=token();check(removed!=added,"eviction invalidates descriptor identity");
        check(cache.borrow_native(g,d,1,lease,true),"reload an evicted descriptor member");lease.finish_use();
        auto reloaded=token();check(reloaded!=removed,"reload cannot reuse stale encoded addresses");
        check(cache.clear_resident(),"retained layout tokens do not pin cache storage");
        check(cache.borrow_native(g,d,0,lease,true),"reload after clearing descriptor storage");lease.finish_use();
        check(token()!=reloaded,"clear and reload invalidate descriptors even with old tokens alive");
    }
    {
        MoeExpertCache ordinary, transactional;
        setup(ordinary, 32); setup(transactional, 32);
        warm(ordinary, 2, 2); warm(transactional, 2, 2);
        auto tx = transactional.begin_ready_transaction();
        std::vector<ExpertSnapshotRoute> routes;
        for (int layer = 0; layer < 2; ++layer) {
            const auto* g = ordinary.find_source(layer ? "g1" : "g0");
            const auto* d = ordinary.find_source(layer ? "d1" : "d0");
            const std::vector<int> selected = layer ? std::vector<int>{0} : std::vector<int>{1, 0};
            const std::vector<int> ranked = layer ? std::vector<int>{0} : std::vector<int>{0, 1};
            check(ordinary.retain_for_next_forward(g, d, ranked) && ordinary.request_many(g, d, selected),
                  "record ordinary reference route");
            for (int id : selected) {
                ExpertLease lease;
                check(ordinary.borrow_native(g, d, id, lease, false), "reference borrows ready route");
                lease.finish_use();
            }
            auto view = tx->snapshot(transactional.find_source(layer ? "g1" : "g0"),
                                     transactional.find_source(layer ? "d1" : "d0"));
            routes.push_back({view, selected, ranked});
        }
        check(tx->commit(routes) && !tx->commit(routes), "commit exactly once");
        const auto a = ordinary.stats(), b = transactional.stats();
        check(a.hits == b.hits && a.misses == b.misses && a.expert_bytes_acquired == b.expert_bytes_acquired &&
              a.resident_bytes == b.resident_bytes && a.layers.size() == b.layers.size(),
              "transaction matches ordinary usage/capacity accounting");
        for (size_t i = 0; i < a.layers.size() && i < b.layers.size(); ++i)
            check(a.layers[i].demand_acquires == b.layers[i].demand_acquires &&
                  a.layers[i].demand_hits == b.layers[i].demand_hits &&
                  a.layers[i].demand_misses == b.layers[i].demand_misses &&
                  a.layers[i].acquires_ready_at_lookup == b.layers[i].acquires_ready_at_lookup,
                  "transaction counts only actual selected experts");
        routes.clear();
        for (auto* cache : {&ordinary, &transactional}) {
            ExpertLease lease;
            check(cache->request_many(cache->find_source("g1"), cache->find_source("d1"), {2}) &&
                  cache->borrow_native(cache->find_source("g1"), cache->find_source("d1"), 2, lease, true),
                  "refill after accepted snapshot");
            lease.finish_use();
        }
        for (int layer = 0; layer < 2; ++layer)
            for (int id = 0; id < 3; ++id)
                check(ordinary.contains(ordinary.find_source(layer ? "g1" : "g0"), ordinary.find_source(layer ? "d1" : "d0"), id) ==
                      transactional.contains(transactional.find_source(layer ? "g1" : "g0"), transactional.find_source(layer ? "d1" : "d0"), id),
                      "ordered commit preserves reference eviction victims");
    }
    {
        MoeExpertCache cache;
        setup(cache, 8); warm(cache, 1, 1);
        auto* g = cache.find_source("g0"); auto* d = cache.find_source("d0");
        auto tx = cache.begin_ready_transaction(); auto view = tx->snapshot(g, d);
        std::vector<ExpertSnapshotRoute> routes{{view, {0}, {0}}};
        check(tx->commit(routes) && cache.retain_for_next_forward(g, d, {0}, false),
              "commit consumption on snapshot pin and drop retention");
        auto* ng = cache.find_source("g1"); auto* nd = cache.find_source("d1");
        const auto rejected = cache.stats().cross_layer_rejected;
        check(cache.prefetch_many(ng, nd, {1}), "offer while completed view is still held");
        check(wait_until([&] { return cache.stats().cross_layer_rejected > rejected; }) && cache.contains(g, d, 0),
              "view lifetime prevents premature overwrite after commit");
        routes.clear(); view.reset();
        check(cache.prefetch_many(ng, nd, {1}) && wait_until([&] { return cache.is_ready(ng, nd, 1); }),
              "final snapshot pin records consumed_at so active unretained slot can yield");
    }
    {
        MoeExpertCache cache;
        setup(cache, 24); warm(cache, 1, 1);
        auto* g = cache.find_source("g0"); auto* d = cache.find_source("d0");
        auto tx = cache.begin_ready_transaction(); auto view = tx->snapshot(g, d);
        cache.begin_forward_pass();
        check(!tx->commit({{view, {0}, {0}}}) && cache.stats().expert_bytes_acquired == 0,
              "epoch change rejects stale snapshot without accounting");
        tx.reset(); view.reset();
        check(bool(cache.begin_ready_transaction()), "RAII abort reopens transaction capability");
    }
    {
        MoeExpertCache cache;setup(cache,24);warm(cache,1,1);
        auto* g=cache.find_source("g0");auto* d=cache.find_source("d0");
        std::vector<std::pair<const ExpertSource*,const ExpertSource*>> pairs{{g,d}};
        check(!cache.ready_transaction_allowed(pairs),"cold route history declines speculative admission");
        for(int pass=0;pass<2;++pass) {
            if(pass)cache.begin_forward_pass();
            ExpertLease lease;
            check(cache.request_many(g,d,{0}) && cache.borrow_native(g,d,0,lease,false),"establish consecutive hot passes");
            lease.finish_use();
        }
        check(cache.ready_transaction_allowed(pairs),"stable hot route admits ready transaction");
        auto tx=cache.begin_ready_transaction();
        check(!cache.ready_transaction_allowed(pairs),"active transaction declines nested admission");tx->abort();
        check(cache.ready_transaction_allowed(pairs),"abort preserves the accepted hot epoch");
        cache.begin_forward_pass();
        check(!cache.ready_transaction_allowed(pairs),"unrouted epoch cannot reuse stale hot admission");
        ExpertLease lease;
        check(cache.request_many(g,d,{1}) && cache.borrow_native(g,d,1,lease,true),"load a changed route");lease.finish_use();
        check(!cache.ready_transaction_allowed(pairs),"a real miss restores ordinary demand execution");
    }
    {
        auto transport = std::make_shared<PausedReads>();
        MoeExpertCache cache;
        check(cache.open(transport, 24, 1) && cache.add_source(spec("g", 0)) && cache.add_source(spec("d", 12)),
              "set up mixed ready/loading snapshot");
        auto* g = cache.find_source("g"); auto* d = cache.find_source("d");
        ExpertLease lease;
        check(cache.borrow_native(g, d, 0, lease, true), "prime ready member"); lease.finish_use();
        auto before=cache.begin_ready_transaction();auto original=before->snapshot(g,d)->layout_token();before->abort();
        transport->pause(true);
        check(cache.request_many(g, d, {1}), "admit paused loading member");
        auto tx = cache.begin_ready_transaction(); auto view = tx->snapshot(g, d);
        check(view && view->expert_ids() == std::vector<int>{0} && !tx->commit({{view, {1}, {1}}}),
              "snapshot does not wait for or expose loading members");
        check(view && view->layout_token()==original,"loading admission preserves existing ready descriptor bindings");
        tx->abort(); view.reset(); transport->pause(false);
        check(cache.borrow_native(g,d,1,lease,true),"finish paused descriptor publication");lease.finish_use();
        auto after=cache.begin_ready_transaction();auto published=after->snapshot(g,d);
        check(published && published->layout_token()!=original,"completed I/O invalidates ready descriptors before publication");
    }
}

} // namespace

int main() {
    test_ready_transactions();
    test_layer_hints();
    test_hint_does_not_refresh_cache();
    test_consumed_active_victim();
    test_ready_queue();
    test_active_decode_wait();
#if defined(__linux__)
    test_demand_slots();
#endif
    test_readiness_counters();
#if defined(__APPLE__)
    test_native_pair_storage();
    test_aligned_reads();
#endif
    const std::string path = "/tmp/mollm_test_expert_cache.bin";
    // Three gate expert slices, then three down slices. The values are raw
    // fp16 bit patterns; the cache must preserve their byte ordering exactly.
    const uint16_t contents[] = {
        0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600,
        0x4700, 0x4800, 0x4900, 0x4a00, 0x4b00, 0x4c00,
    };
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(contents), sizeof(contents));
    }

    // Resident loading uses the same expert layouts but sizes itself for the
    // complete model. Every later route must be a hit, without disk reads.
    {
        MoeExpertCache cache;
        check(cache.open(path, 1), "open resident expert provider");
        check(cache.add_source(spec("resident_gate", 0)) &&
                  cache.add_source(spec("resident_down", 12)),
              "register resident expert sources");
        const auto* gate = cache.find_source("resident_gate");
        const auto* down = cache.find_source("resident_down");
        std::vector<ExpertLease> layer_leases;
        check(!cache.borrow_resident_layer(gate, down, layer_leases),
              "demand providers do not opt into permanent layer pins");
        check(!cache.load_resident({}), "reject empty resident source set");
        check(!cache.load_resident({{gate, down}, {gate, down}}),
              "reject duplicate resident pairs");
        check(cache.load_resident({{gate, down}}), "preload and lock every expert");
        check(cache.stats().resident_bytes == sizeof(contents),
              "resident provider owns exactly one copy of every expert");
        for (int pass = 0; pass < 2; ++pass) {
            for (int expert = 0; expert < 3; ++expert) {
                Tensor gu, dw;
                ExpertLease host_lease;
                const bool acquired = gate->resident_device_views
                    ? cache.borrow(gate, down, expert, host_lease)
                    : cache.acquire(gate, down, expert, gu, dw);
                if (host_lease) { gu = host_lease.gate_up; dw = host_lease.down; }
                check(acquired, "resident expert remains available");
                if (!acquired) continue;
                const char* arena_option = std::getenv("MOLLM_RESIDENT_EXPERT_ARENA");
                if (arena_option && std::strcmp(arena_option, "1") == 0)
                    check(reinterpret_cast<uintptr_t>(gu.ptr<uint16_t>()) % 64 == 0 &&
                              reinterpret_cast<uintptr_t>(dw.ptr<uint16_t>()) % 64 == 0,
                          "resident arena components are 64-byte aligned");
                check(gu.ptr<uint16_t>()[0] == contents[2 * expert] &&
                          dw.ptr<uint16_t>()[0] == contents[6 + 2 * expert],
                      "resident expert data is preserved");
            }
        }
        check(cache.stats().bytes_read == 0 && cache.stats().evictions == 0 &&
                  cache.stats().misses == 0,
              "resident routes do no I/O or eviction after startup");
        check(cache.borrow_resident_layer(gate, down, layer_leases) && layer_leases.size() == 3,
              "resident provider lends all expert IDs without I/O");
        for (size_t i = 0; i < layer_leases.size(); ++i) {
            uint16_t first = 0;
#if defined(MOLLM_CUDA)
            if (gate->resident_device_views)
                check(cudaMemcpy(&first, layer_leases[i].gate_up.data, sizeof(first),
                    cudaMemcpyDeviceToHost) == cudaSuccess, "read device layer lease");
            else
#endif
                first = layer_leases[i].gate_up.ptr<uint16_t>()[0];
            check(first == contents[2 * i],
                  "resident layer leases preserve expert-ID order");
        }
        check(!cache.clear_resident() && !cache.release(gate, down, 1),
              "long-lived layer leases protect asynchronous GPU reads");
        layer_leases.clear();
        check(cache.clear_resident(), "resident layer teardown returns all pins");
        check(!cache.borrow_resident_layer(gate, down, layer_leases),
              "clearing the provider revokes its resident capability");
    }

#if defined(MOLLM_CUDA)
    int cuda_devices = 0;
    if (cudaGetDeviceCount(&cuda_devices) == cudaSuccess && cuda_devices > 0) {
        const char* old_option = std::getenv("MOLLM_RESIDENT_EXPERT_ARENA");
        const bool had_option = old_option != nullptr;
        const std::string saved_option = old_option ? old_option : "";
        setenv("MOLLM_RESIDENT_EXPERT_ARENA", "cuda-device", 1);
        {
            const std::string native_path = "/tmp/mollm_test_moe_native_layout.bin";
            std::vector<uint8_t> bytes(1280);
            for (int projection = 0; projection < 2; ++projection) {
                for (int i = 0; i < 512; ++i) bytes[projection * 640 + i] = (i * 37 + projection * 19) & 255;
                for (int i = 0; i < 64; ++i) bytes[projection * 640 + 512 + i] = 48 + i % 16;
                for (int i = 0; i < 16; ++i) {
                    const float global = (i + 1) / 64.f;
                    std::memcpy(bytes.data() + projection * 640 + 576 + i * 4, &global, 4);
                }
            }
            {
                std::ofstream file(native_path, std::ios::binary);
                file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            }
            const char* previous = std::getenv("MOLLM_RESIDENT_NVFP4_MMA_LAYOUT");
            const bool had_previous = previous != nullptr;
            const std::string saved_native = previous ? previous : "";
            setenv("MOLLM_RESIDENT_NVFP4_MMA_LAYOUT", "1", 1);
            {
                MoeExpertCache cache;
                auto native_spec = spec("native_gate", 0);
                native_spec.num_experts = 1; native_spec.rows = 16; native_spec.cols = 64;
                native_spec.precision = Precision::NVFP4; native_spec.group_size = 16;
                native_spec.groups_per_row = 4; native_spec.data_bytes = 512;
                native_spec.scales_offset = 512; native_spec.scales_bytes = 128;
                native_spec.expert_stride = 640;
                native_spec.flags = MappedFile::FLAG_EXPERT_INTERLEAVED | MappedFile::FLAG_NVFP4_Q8_PAIR;
                native_spec.input_scales={1.f,1.f}; native_spec.input_scales_per_expert=2;
                auto down_spec = native_spec;
                down_spec.input_scales={1.f}; down_spec.input_scales_per_expert=1;
                down_spec.weight_ref = "native_down"; down_spec.data_offset = 640;
                down_spec.scales_offset = 1152;
                check(cache.open(native_path, 1) && cache.add_source(native_spec) && cache.add_source(down_spec),
                    "create native-layout resident fixture");
                const auto* gate = cache.find_source("native_gate");
                const auto* down = cache.find_source("native_down");
                const bool loaded = cache.load_resident({{gate, down}});
                check(loaded, "prepare single-copy native resident layout");
                if (loaded) {
                    std::vector<ExpertLease> layer;
                    check(cache.borrow_resident_layer(gate, down, layer) && layer.size() == 1 &&
                        layer[0].gate_up.nvfp4_mma_layout && layer[0].down.nvfp4_mma_layout,
                        "whole-layer views explicitly identify native layout");
                    layer.clear();
                    ExpertLease host;
                    check(cache.borrow(gate, down, 0, host), "restore CPU views from native layout");
                    if (host) {
                        check(!host.gate_up.nvfp4_mma_layout && !host.down.nvfp4_mma_layout &&
                            !std::memcmp(host.gate_up.data, bytes.data(), 512) &&
                            !std::memcmp(host.gate_up.nvfp4_scales, bytes.data() + 512, 128) &&
                            !std::memcmp(host.down.data, bytes.data() + 640, 512) &&
                            !std::memcmp(host.down.nvfp4_scales, bytes.data() + 1152, 128),
                            "CPU fallback restores every weight/scale byte");
                    }
                    host.reset();
                    check(cache.stats().resident_bytes == bytes.size(), "native layout retains one payload");
                    check(cache.clear_resident() && !gate->resident_nvfp4_mma_layout,
                        "clear resets native layout capability");
                }
            }
            if (had_previous) setenv("MOLLM_RESIDENT_NVFP4_MMA_LAYOUT", saved_native.c_str(), 1);
            else unsetenv("MOLLM_RESIDENT_NVFP4_MMA_LAYOUT");
            std::remove(native_path.c_str());
        }
        {
            const char* names[]={"MOLLM_RESIDENT_NVFP4_MMA_LAYOUT"};
            std::vector<std::string> saved;
            std::vector<bool> present;
            for(const char* name:names){const char* value=std::getenv(name);present.push_back(value!=nullptr);saved.emplace_back(value?value:"");}
            setenv(names[0],"0",1);
            const std::string code_path="/tmp/mollm_test_moe_gate_codes.bin";
            for(bool pair:{false,true}) {
                constexpr bool scale_view=true;
                auto gate_spec=spec("code_gate",0);
                gate_spec.num_experts=1;gate_spec.rows=1280;gate_spec.cols=2560;
                gate_spec.precision=Precision::NVFP4;gate_spec.group_size=16;
                gate_spec.groups_per_row=160;gate_spec.data_bytes=1280*2560/2;
                gate_spec.scales_offset=gate_spec.data_bytes;
                gate_spec.scales_bytes=1280*160+1280*sizeof(float);
                gate_spec.expert_stride=gate_spec.data_bytes+gate_spec.scales_bytes;
                gate_spec.flags=MappedFile::FLAG_EXPERT_INTERLEAVED|(pair?MappedFile::FLAG_NVFP4_Q8_PAIR:0);
                gate_spec.input_scales={1.f,1.f};gate_spec.input_scales_per_expert=2;
                auto down_spec=gate_spec;
                down_spec.weight_ref="code_down";down_spec.rows=2560;down_spec.cols=640;
                down_spec.groups_per_row=40;down_spec.data_bytes=2560*640/2;
                down_spec.data_offset=gate_spec.expert_stride;
                down_spec.scales_offset=down_spec.data_offset+down_spec.data_bytes;
                down_spec.scales_bytes=2560*40+2560*sizeof(float);
                down_spec.expert_stride=down_spec.data_bytes+down_spec.scales_bytes;
                down_spec.input_scales={1.f};down_spec.input_scales_per_expert=1;
                std::vector<uint8_t> bytes(gate_spec.expert_stride+down_spec.expert_stride);
                for(size_t i=0;i<bytes.size();++i){uint32_t v=uint32_t(i)*0x9e3779b9u;bytes[i]=(v^(v>>16))&255;}
                for(const auto* projection:{&gate_spec,&down_spec}) {
                    const size_t block_bytes=size_t(projection->rows)*projection->groups_per_row;
                    for(int row=0;row<projection->rows;++row) {
                        const float scale=(row%7+1)/2560.f;
                        std::memcpy(bytes.data()+projection->scales_offset+block_bytes+row*sizeof(float),&scale,sizeof(float));
                    }
                }
                {std::ofstream file(code_path,std::ios::binary);file.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());}
                MoeExpertCache cache;
                check(cache.open(code_path,1)&&cache.add_source(gate_spec)&&cache.add_source(down_spec),"create bounded gate-code cache fixture");
                const auto* gate=cache.find_source("code_gate");const auto* down=cache.find_source("code_down");
                setenv(names[0],"1",1);
                check(cache.load_resident({{gate,down}})&&!gate->resident_nvfp4_gate_codes_kmajor,
                    "native MMA layout takes precedence over K64-major gate codes");
                check(cache.clear_resident(),"clear native layout before gate-code reload");
                setenv(names[0],"0",1);
                const bool loaded=cache.load_resident({{gate,down}});
                check(loaded,"load gate-code view into existing arena");
                if(loaded) {
                    check(gate->resident_nvfp4_gate_codes_kmajor&&!down->resident_nvfp4_gate_codes_kmajor,"mark only gate source layout");
                    std::vector<ExpertLease> layer;
                    check(cache.borrow_resident_layer(gate,down,layer)&&layer.size()==1,"borrow gate-code device view");
                    if(!layer.empty()) {
                        check(layer[0].gate_up.nvfp4_gate_codes_kmajor&&!layer[0].down.nvfp4_gate_codes_kmajor,"propagate tensor layout flags");
                        std::vector<uint8_t> actual(gate_spec.data_bytes),expected(actual.size());
                        const size_t blocks=pair?320:1280,tile_bytes=pair?128:32;
                        for(size_t q=0;q<40;++q)for(size_t row=0;row<blocks;++row)
                            std::memcpy(expected.data()+(q*blocks+row)*tile_bytes,bytes.data()+(row*40+q)*tile_bytes,tile_bytes);
                        check(cudaMemcpy(actual.data(),layer[0].gate_up.data,actual.size(),cudaMemcpyDeviceToHost)==cudaSuccess&&actual==expected,"resident gate matches independent byte transpose");
                        check(layer[0].gate_up.nvfp4_gate_scales_kmajor==scale_view&&
                            !layer[0].down.nvfp4_gate_scales_kmajor,"propagate gate-only scale layout flag");
                        actual.resize(gate_spec.scales_bytes);expected.resize(gate_spec.scales_bytes);
                        std::memcpy(expected.data(),bytes.data()+gate_spec.scales_offset,expected.size());
                        if(scale_view)for(int row=0;row<1280;++row)for(int group=0;group<160;++group)
                            expected[(size_t(group/4)*1280+row)*4+group%4]=
                                bytes[gate_spec.scales_offset+size_t(row)*160+group];
                        check(cudaMemcpy(actual.data(),layer[0].gate_up.nvfp4_scales,actual.size(),cudaMemcpyDeviceToHost)==cudaSuccess&&actual==expected,
                            "resident gate scale bytes match transpose and preserve row-global tail");
                    }
                    layer.clear();
                    ExpertLease host;
                    check(cache.borrow(gate,down,0,host),"borrow canonical CPU fallback from code view");
                    if(host) {
                        check(!host.gate_up.nvfp4_gate_codes_kmajor&&!host.down.nvfp4_gate_codes_kmajor&&
                            !host.gate_up.nvfp4_gate_scales_kmajor&&!host.down.nvfp4_gate_scales_kmajor&&
                            !std::memcmp(host.gate_up.data,bytes.data(),gate_spec.data_bytes)&&
                            !std::memcmp(host.gate_up.nvfp4_scales,bytes.data()+gate_spec.scales_offset,gate_spec.scales_bytes)&&
                            !std::memcmp(host.down.data,bytes.data()+down_spec.data_offset,down_spec.data_bytes)&&
                            !std::memcmp(host.down.nvfp4_scales,bytes.data()+down_spec.scales_offset,down_spec.scales_bytes),"canonical CPU fallback restores all gate/down bytes and flags");
                    }
                    host.reset();
                    check(cache.stats().resident_bytes==bytes.size(),"gate code view retains one resident payload");
                    check(cache.clear_resident()&&!gate->resident_nvfp4_gate_codes_kmajor&&!down->resident_nvfp4_gate_codes_kmajor&&
                        !gate->resident_nvfp4_gate_scales_kmajor&&!down->resident_nvfp4_gate_scales_kmajor,"clear gate code/scale capability after pins released");
                }
            }
            for(size_t i=0;i<saved.size();++i){if(present[i])setenv(names[i],saved[i].c_str(),1);else unsetenv(names[i]);}
            std::remove(code_path.c_str());
        }
        {
            MoeExpertCache cache;
            check(cache.open(path, 1) && cache.add_source(spec("device_gate", 0)) &&
                cache.add_source(spec("device_down", 12)), "create device-resident cache");
            const auto* gate = cache.find_source("device_gate");
            const auto* down = cache.find_source("device_down");
            const bool loaded = cache.load_resident({{gate, down}});
            check(loaded, "upload all experts to single device allocation");
            if (loaded) {
                check(gate->resident_device_views && down->resident_device_views,
                    "resident sources identify device-only views");
                Tensor gu, dw;
                check(!cache.acquire(gate, down, 0, gu, dw),
                    "legacy host acquire never exposes device-only addresses");
                std::vector<ExpertLease> resident;
                check(cache.borrow_resident_layer(gate, down, resident) && resident.size() == 3,
                    "borrow immutable device layer without host copies");
                for (int expert = 0; expert < static_cast<int>(resident.size()); ++expert) {
                    uint16_t bytes[2]{};
                    check(cudaMemcpy(bytes, resident[expert].gate_up.data, sizeof(bytes),
                            cudaMemcpyDeviceToHost) == cudaSuccess &&
                        bytes[0] == contents[expert * 2] && bytes[1] == contents[expert * 2 + 1],
                        "device-resident gate payload preserves bytes and expert-ID order");
                }
                resident.clear();
                ExpertLease host;
                check(cache.borrow(gate, down, 1, host), "CPU fallback obtains owned host views");
                if (host) {
                    check(host.owned_payload && host.gate_up.ptr<uint16_t>()[0] == contents[2] &&
                        host.down.ptr<uint16_t>()[0] == contents[8], "CPU fallback copy is exact");
                    ExpertLease moved(std::move(host));
                    check(!host && moved.owned_payload && moved.gate_up.ptr<uint16_t>()[1] == contents[3],
                        "moving fallback lease preserves owned payload and pin");
                    check(!cache.clear_resident(), "fallback lease pins the device source");
                    moved.reset();
                    check(!moved.owned_payload, "fallback reset releases temporary host storage");
                }
                check(cache.stats().bytes_read == 0 && cache.stats().resident_bytes == sizeof(contents),
                    "device routes and CPU fallback do no post-startup file reads");
                check(cache.clear_resident() && !gate->resident_device_views,
                    "clearing device cache resets source capability");
            }
        }
        if (had_option) setenv("MOLLM_RESIDENT_EXPERT_ARENA", saved_option.c_str(), 1);
        else unsetenv("MOLLM_RESIDENT_EXPERT_ARENA");
    }
#endif

    // Leases protect resident payloads independently of cache-retention policy.
    {
        MoeExpertCache cache;
        check(cache.open(path, 16), "open two-pair lease cache");
        check(cache.add_source(spec("lease_gate", 0)) &&
                  cache.add_source(spec("lease_down", 12)), "register lease sources");
        const auto* gate = cache.find_source("lease_gate");
        const auto* down = cache.find_source("lease_down");
        ExpertProvider& provider = cache;
        ExpertLease first, second, missing;
        check(provider.borrow(gate, down, 0, first) &&
                  provider.borrow(gate, down, 1, second), "borrow two expert pairs");
        check(!provider.evict(gate, down, 0) && !cache.clear_resident(),
              "eviction and cache clearing reject active leases");
        check(!cache.open(path, 16), "reopening cannot invalidate active leases");
        check(provider.request_many(gate, down, {2}), "request while both slots are pinned");
        check(provider.contains(gate, down, 0) && provider.contains(gate, down, 1),
              "new demand cannot recycle pinned expert data");
        check(!provider.borrow(gate, down, 2, missing, false) && !missing,
              "nonblocking borrow does not wait or allocate on a miss");
        ExpertLease moved = std::move(first);
        check(!first && moved && !provider.evict(gate, down, 0),
              "moving a lease transfers its pin");
        check(moved.gate_up.data &&
                  moved.gate_up.ptr<uint16_t>()[0] == contents[0],
              "pinned bytes survive competing demand");
        moved.reset();
        check(provider.request_many(gate, down, {2}) &&
                  wait_until([&] { return provider.is_ready(gate, down, 2); }),
              "freed pin lets the request window advance");
        check(provider.borrow(gate, down, 2, missing, false), "borrow newly-ready pair");
        missing = std::move(second);
        check(!second && provider.evict(gate, down, 2) &&
                  !provider.evict(gate, down, 1),
              "move assignment releases the old pin and retains the new one");
        ExpertSource foreign;
        foreign.provider = &provider;
        check(!provider.borrow(&foreign, down, 0, missing) && !missing,
              "failed replacement clears the old lease and rejects foreign metadata");
        check(cache.clear_resident(), "all lease pins are returned on reset and failure");
    }

    // Recycling differently sized experts must release unused tail pages,
    // retain exact payload bytes, and leave cache capacity available.
    {
        const size_t page = static_cast<size_t>(getpagesize());
        const std::string resized_path = "/tmp/mollm_test_expert_cache_resized.bin";
        std::vector<uint8_t> bytes(24 * page);
        for (size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = static_cast<uint8_t>(i * 17 + i / page);
        {
            std::ofstream out(resized_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        }
        for (bool locked : {false, true}) {
            MoeExpertCache cache;
            check(cache.open(resized_path, 16 * page, 2, false, locked),
                  "open mixed-size expert cache");
            check(cache.set_global_capacity_pool(true), "share mixed-size cache");
            auto part = [&](const char* name, int layer, size_t offset, size_t length) {
                auto item = spec(name, offset);
                item.layer = layer;
                item.num_experts = 1;
                item.cols = static_cast<int>(length / sizeof(uint16_t));
                item.data_bytes = length;
                return item;
            };
            check(cache.add_source(part("large_gate", 0, 0, 8 * page)) &&
                  cache.add_source(part("large_down", 0, 8 * page, 4 * page)) &&
                  cache.add_source(part("small_gate", 1, 12 * page, 5 * page)) &&
                  cache.add_source(part("small_down", 1, 17 * page, 5 * page)),
                  "register differently sized expert pairs");
            const auto* lg = cache.find_source("large_gate");
            const auto* ld = cache.find_source("large_down");
            const auto* sg = cache.find_source("small_gate");
            const auto* sd = cache.find_source("small_down");
            Tensor gate, down;
            check(cache.acquire(lg, ld, 0, gate, down), "load large expert");
#if defined(__APPLE__)
            void* original_gate = gate.data;
            void* original_down = down.data;
#endif
            for (int round = 0; round < 3; ++round) {
                check(cache.acquire(sg, sd, 0, gate, down), "recycle large expert for small");
                check(std::memcmp(gate.data, bytes.data() + 12 * page, 5 * page) == 0 &&
                      std::memcmp(down.data, bytes.data() + 17 * page, 5 * page) == 0,
                      "shrinking and growing buffers preserve incoming expert bytes");
                check(cache.stats().resident_bytes == 10 * page,
                      "small expert frees capacity for the full size difference");
#if defined(__APPLE__)
                check(gate.data == original_gate && down.data == original_down,
                      "recycled buffers keep their reserved address ranges");
                char residency[3] = {};
                check(mincore(static_cast<uint8_t*>(gate.data) + 5 * page,
                              3 * page, residency) == 0 &&
                      !(residency[0] & 1) && !(residency[1] & 1) && !(residency[2] & 1),
                      "shrunk buffer tail no longer holds resident pages");
#endif
                check(cache.acquire(lg, ld, 0, gate, down), "grow recycled expert again");
                check(std::memcmp(gate.data, bytes.data(), 8 * page) == 0 &&
                      std::memcmp(down.data, bytes.data() + 8 * page, 4 * page) == 0,
                      "repeated growth loads the complete expert payload");
                check(cache.stats().resident_bytes == 12 * page,
                      "growth stays within the expert cache budget");
            }
            check(cache.stats().bytes_read == 78 * page &&
                  cache.stats().expert_bytes_acquired == 78 * page,
                  "resize leaves logical I/O and consumption counts exact");
            check(cache.clear_resident() && cache.stats().resident_bytes == 0,
                  "mixed-size cache releases all resident buffers");

            check(cache.open(resized_path, 12 * page, 2, false, locked) &&
                  cache.set_global_capacity_pool(true),
                  "reopen cache for growth beyond the reserved address range");
            check(cache.add_source(part("tiny_gate", 0, 0, page)) &&
                  cache.add_source(part("tiny_down", 0, page, page)) &&
                  cache.add_source(part("grown_gate", 1, 0, 9 * page)) &&
                  cache.add_source(part("grown_down", 1, 9 * page, 3 * page)),
                  "register experts spanning a reservation growth");
            check(cache.acquire(cache.find_source("tiny_gate"),
                                cache.find_source("tiny_down"), 0, gate, down) &&
                  cache.acquire(cache.find_source("grown_gate"),
                                cache.find_source("grown_down"), 0, gate, down),
                  "replace a small reservation with larger buffers");
            check(std::memcmp(gate.data, bytes.data(), 9 * page) == 0 &&
                  std::memcmp(down.data, bytes.data() + 9 * page, 3 * page) == 0 &&
                  cache.stats().resident_bytes == 12 * page &&
                  cache.stats().bytes_read == 14 * page,
                  "reservation replacement preserves payload and byte accounting");
        }
        std::remove(resized_path.c_str());
    }

#if defined(__APPLE__)
    // Reuse is instance-local and its idle mappings consume an explicit slice
    // of the total budget. Exercise payloads, lease pins, clear and reopen.
    {
        const size_t page = static_cast<size_t>(getpagesize());
        const std::string path = "/tmp/mollm_test_expert_cache_pool.bin";
        std::vector<uint8_t> bytes(24 * page);
        for (size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = static_cast<uint8_t>(i * 31 + i / page);
        { std::ofstream out(path, std::ios::binary);
          out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()); }
        for (bool locked : {false, true}) {
            MoeExpertCache cache, other;
            auto configure = [&](MoeExpertCache& c) {
                check(c.open(path, 40 * page, 2, false, locked) &&
                      c.set_global_capacity_pool(true), "open per-instance buffer pool");
                auto part = [&](const char* name, int layer, size_t offset, size_t size) {
                    auto x = spec(name, offset); x.layer = layer; x.num_experts = 1;
                    x.cols = static_cast<int>(size / sizeof(uint16_t)); x.data_bytes = size;
                    return x;
                };
                check(c.add_source(part("pg", 0, 0, 8 * page)) &&
                      c.add_source(part("pd", 0, 8 * page, 4 * page)) &&
                      c.add_source(part("sg", 1, 12 * page, 5 * page)) &&
                      c.add_source(part("sd", 1, 17 * page, 5 * page)), "register pool sources");
                check(!c.set_buffer_reuse_capacity(page + 1) &&
                      !c.set_buffer_reuse_capacity(20 * page), "reject invalid pool budgets");
                check(c.set_buffer_reuse_capacity(16 * page), "reserve idle and replacement bytes");
                check(c.stats().buffer_reserve_bytes == 28 * page &&
                      !c.set_global_capacity_pool(false), "pool budget requires global policy");
            };
            configure(cache); configure(other);
            auto* g = cache.find_source("pg"); auto* d = cache.find_source("pd");
            auto* sg = cache.find_source("sg"); auto* sd = cache.find_source("sd");
            ExpertLease lease;
            check(!cache.borrow(g, g, 0, lease), "pool pair margin excludes duplicate source aliases");
            check(cache.borrow(g, d, 0, lease), "borrow pool-backed expert");
            struct TestRegistration final : MoeExpertBufferRegistration {};
            int registrations = 0;
            const auto register_buffer = [&](void* address, size_t bytes)
                    -> std::unique_ptr<MoeExpertBufferRegistration> {
                check(address != nullptr && bytes >= page,
                      "registration receives readable allocation prefix");
                ++registrations;
                return std::make_unique<TestRegistration>();
            };
            MoeExpertRegisteredPair registered;
            check(!cache.get_or_register_borrowed_buffers(
                      ExpertLease{}, register_buffer, registered) &&
                  !registered.gate_up.registration && registrations == 0,
                  "unborrowed registration access is rejected");
            check(cache.get_or_register_borrowed_buffers(
                      lease, register_buffer, registered) &&
                  registered.gate_up.registration &&
                  registered.down.registration &&
                  registered.gate_up.payload_offset < registered.gate_up.active_bytes &&
                  registered.down.payload_offset < registered.down.active_bytes &&
                  registrations == 2,
                  "live lease creates two allocation registrations");
            auto* gate_registration = registered.gate_up.registration;
            auto* down_registration = registered.down.registration;
            check(cache.get_or_register_borrowed_buffers(
                      lease, register_buffer, registered) &&
                  registered.gate_up.registration == gate_registration &&
                  registered.down.registration == down_registration &&
                  registrations == 2,
                  "repeated access keeps the same registrations");
            check(!cache.evict(g, d, 0) && !cache.clear_resident() &&
                  !cache.set_buffer_reuse_capacity(0) &&
                  !cache.open(path, 40 * page), "pool cannot recycle pinned storage");
            lease = ExpertLease();
            check(cache.evict(g, d, 0) && cache.stats().reusable_buffer_bytes == 12 * page,
                  "evicted mappings remain inside the idle budget");
            Tensor gate, down;
            check(other.acquire(other.find_source("pg"), other.find_source("pd"), 0, gate, down) &&
                  other.stats().buffer_reuses == 0, "another cache cannot consume idle mappings");
            ExpertLease foreign_lease;
            check(other.borrow(other.find_source("pg"), other.find_source("pd"),
                               0, foreign_lease, false) &&
                  !cache.get_or_register_borrowed_buffers(
                      foreign_lease, register_buffer, registered) &&
                  !registered.gate_up.registration && registrations == 2,
                  "another cache cannot register through a foreign lease");
            foreign_lease.reset();
            check(cache.acquire(g, d, 0, gate, down) && cache.stats().buffer_reuses == 2,
                  "both expert components reuse exact page counts");
            check(cache.borrow(g, d, 0, lease, false) &&
                  cache.get_or_register_borrowed_buffers(
                      lease, register_buffer, registered) &&
                  registered.gate_up.registration == gate_registration &&
                  registered.down.registration == down_registration &&
                  registrations == 2,
                  "pooled allocations retain their registration owners");
            lease.reset();
            registered = {};
            check(std::memcmp(gate.data, bytes.data(), 8 * page) == 0 &&
                  std::memcmp(down.data, bytes.data() + 8 * page, 4 * page) == 0,
                  "reused locked and unlocked mappings contain exact payloads");
            for (int i = 0; i < 4; ++i) {
                check(cache.acquire(sg, sd, 0, gate, down), "replace with smaller expert");
                check(std::memcmp(gate.data, bytes.data() + 12 * page, 5 * page) == 0 &&
                      std::memcmp(down.data, bytes.data() + 17 * page, 5 * page) == 0,
                      "mixed-size pooled payload is correct");
                auto stats = cache.stats();
                check(stats.resident_bytes <= 12 * page &&
                      stats.reusable_buffer_bytes <= 16 * page &&
                      stats.resident_bytes + stats.reusable_buffer_bytes <= 40 * page,
                      "active and idle bytes respect the reserved budget");
                check(cache.evict(sg, sd, 0), "return smaller expert to pool");
                check(cache.acquire(g, d, 0, gate, down), "reload larger expert");
            }
            cache.reset_stats();
            check(cache.stats().buffer_reuses == 0, "reuse counters reset without losing mappings");
            check(cache.clear_resident() && cache.stats().resident_bytes == 0 &&
                  cache.stats().reusable_buffer_bytes == 0, "clear releases active and idle mappings");
            check(cache.open(path, 40 * page) && cache.stats().buffer_reserve_bytes == 0 &&
                  cache.stats().reusable_buffer_bytes == 0, "reopen resets pool policy and storage");
            check(other.clear_resident(), "second pool remains independent");
        }
        std::remove(path.c_str());
    }
#endif

    // Reject corrupt package metadata during registration, before an I/O
    // worker can turn it into a short read or an overflowing allocation.
    {
        MoeExpertCache cache;
        check(cache.open(path, 16), "open metadata-validation cache");
        auto past_end = spec("past_end", sizeof(contents));
        check(!cache.add_source(past_end), "reject expert data beyond package");
        check(cache.find_source("past_end") == nullptr,
              "rejected source is not registered");

        auto overflowing = spec("overflowing", 0);
        overflowing.data_bytes = std::numeric_limits<uint64_t>::max();
        check(!cache.add_source(overflowing), "reject overflowing expert extent");
        check(cache.find_source("overflowing") == nullptr,
              "overflowing source is not registered");

        auto short_stride = spec("short_stride", 0);
        short_stride.expert_stride = short_stride.data_bytes - 1;
        check(!cache.add_source(short_stride),
              "reject expert stride shorter than its data");
    }

    // Native GGUF blocks have no scale sidecar. Expert-major Q8_0 rows must
    // retain their exact bytes when read into the asynchronous cache.
    {
        const std::string gguf_path = "/tmp/mollm_test_expert_cache_gguf.bin";
        std::vector<uint8_t> bytes(4 * 34, 0);
        for (int block = 0; block < 4; ++block) {
            bytes[block * 34 + 1] = 0x3c; // fp16 scale = 1
            for (int col = 0; col < 32; ++col)
                bytes[block * 34 + 2 + col] =
                    static_cast<uint8_t>(block * 8 + col);
        }
        {
            std::ofstream out(gguf_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        auto gguf_spec = [](const char* name, uint64_t offset) {
            MoeExpertTensorSpec out;
            out.weight_ref = name;
            out.layer = 0;
            out.num_experts = 2;
            out.rows = 1;
            out.cols = 32;
            out.precision = Precision::GGUF_Q8_0;
            out.data_offset = offset;
            out.data_bytes = 34;
            return out;
        };
        MoeExpertCache cache;
        check(cache.open(gguf_path, bytes.size()), "open native GGUF cache");
        check(cache.add_source(gguf_spec("gguf_gate", 0)) &&
                  cache.add_source(gguf_spec("gguf_down", 68)),
              "register native GGUF expert sources");
        Tensor gate, down;
        check(cache.acquire(cache.find_source("gguf_gate"),
                            cache.find_source("gguf_down"), 1, gate, down),
              "load native GGUF expert one");
        float decoded[32];
        check(gate.prec == Precision::GGUF_Q8_0 &&
                  down.prec == Precision::GGUF_Q8_0 &&
                  std::memcmp(gate.data, bytes.data() + 34, 34) == 0 &&
                  std::memcmp(down.data, bytes.data() + 102, 34) == 0 &&
                  gguf_k_dequantize_block(
                      gate.prec, static_cast<const uint8_t*>(gate.data), decoded) &&
                  decoded[0] == 8.0f,
              "native GGUF cache preserves exact expert blocks");
        auto invalid = gguf_spec("gguf_wrong_size", 0);
        invalid.data_bytes = 33;
        check(!cache.add_source(invalid), "reject malformed GGUF block span");
    }

    // Direct BG128 blocks carry their own scales. The SSD cache should accept
    // a source without a duplicate scale sidecar and expose a tensor that
    // dispatches through the embedded-scale kernels.
    const std::string bg128_path = "/tmp/mollm_test_expert_cache_bg128.bin";
    {
        constexpr size_t block_bytes = 544;
        std::vector<uint8_t> bg128_contents(2 * block_bytes);
        {
            std::ofstream out(bg128_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bg128_contents.data()),
                      static_cast<std::streamsize>(bg128_contents.size()));
        }
        auto bg128_spec = [&](const char* name, uint64_t offset) {
            MoeExpertTensorSpec out;
            out.weight_ref = name;
            out.layer = 0;
            out.num_experts = 1;
            out.rows = 8;
            out.cols = 128;
            out.precision = Precision::INT4;
            out.flags = MappedFile::FLAG_INT4_BG128;
            out.group_size = 128;
            out.groups_per_row = 1;
            out.data_offset = offset;
            out.data_bytes = block_bytes;
            return out;
        };

        MoeExpertCache cache;
        check(cache.open(bg128_path, 2 * block_bytes),
              "open embedded-scale BG128 cache");
        check(cache.add_source(bg128_spec("bg128_gate", 0)) &&
                  cache.add_source(bg128_spec("bg128_down", block_bytes)),
              "add BG128 sources without scale sidecars");
        const MoeExpertTensorSource* gate = cache.find_source("bg128_gate");
        const MoeExpertTensorSource* down = cache.find_source("bg128_down");
        Tensor gu, dw;
        check(cache.acquire(gate, down, 0, gu, dw),
              "load embedded-scale BG128 expert");
        check(gu.scales == nullptr && dw.scales == nullptr &&
                  gu.is_q4_g128_packed && dw.is_q4_g128_packed,
              "BG128 expert tensors omit redundant sidecars");
        check(cache.stats().bytes_read == 2 * block_bytes,
              "BG128 cache reads only embedded-scale data");

        auto duplicate_scales = bg128_spec("bg128_duplicate_scales", 0);
        duplicate_scales.scales_offset = 0;
        duplicate_scales.scales_bytes = 8 * sizeof(float);
        check(!cache.add_source(duplicate_scales),
              "reject BG128 expert with duplicate scale sidecar");

        auto legacy = bg128_spec("legacy_q4dot", 0);
        legacy.flags = MappedFile::FLAG_INT4_Q4DOT_LEGACY;
        check(!cache.add_source(legacy),
              "reject legacy Q4DOT expert storage");
    }

    // Native MXFP4 experts keep one raw E8M0 byte per 32-value block.
    {
        const std::string mxfp4_path =
            "/tmp/mollm_test_expert_cache_mxfp4.bin";
        std::vector<uint8_t> bytes(34, 0x22); // E2M1 value 1 in both nibbles
        bytes[32] = 127; // gate scale = 1
        bytes[33] = 127; // down scale = 1
        {
            std::ofstream out(mxfp4_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        auto mx_spec = [](const char* name, uint64_t data_offset,
                          uint64_t scale_offset) {
            MoeExpertTensorSpec out;
            out.weight_ref = name;
            out.layer = 0;
            out.num_experts = 1;
            out.rows = 1;
            out.cols = 32;
            out.precision = Precision::MXFP4;
            out.group_size = 32;
            out.groups_per_row = 1;
            out.data_offset = data_offset;
            out.data_bytes = 16;
            out.scales_offset = scale_offset;
            out.scales_bytes = 1;
            return out;
        };
        MoeExpertCache cache;
        check(cache.open(mxfp4_path, bytes.size()),
              "open MXFP4 cache");
        check(cache.add_source(mx_spec("mx_gate", 0, 32)) &&
                  cache.add_source(mx_spec("mx_down", 16, 33)),
              "add MXFP4 sources");
        Tensor gate, down;
        check(cache.acquire(cache.find_source("mx_gate"),
                            cache.find_source("mx_down"), 0, gate, down),
              "load MXFP4 expert");
        check(gate.prec == Precision::MXFP4 && gate.e8m0_scales &&
                  gate.e8m0_scales[0] == 127 && gate.group_size == 32,
              "MXFP4 expert exposes raw E8M0 scale");
        float activation[32];
        for (float& value : activation) value = 1.0f;
        float output = 0.0f;
        Tensor a = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                  32, 1, 1, 1, activation);
        Tensor c = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                  1, 1, 1, 1, &output);
        kernel_matmul_fp32(a, gate, c);
        check(std::abs(output - 32.0f) < 0.25f,
              "paged MXFP4 expert dispatches through matmul");
    }

    // Offline-pair-packed NVFP4 experts must be accepted directly from the
    // package and exposed to every CPU dispatch without an online transpose.
    {
        constexpr int rows = 4;
        constexpr int cols = 32;
        constexpr size_t data_bytes = rows * cols / 2;
        constexpr size_t scale_bytes = rows * (cols / 16) +
                                       rows * sizeof(float);
        std::vector<uint8_t> rowmajor(data_bytes);
        for (size_t i = 0; i < rowmajor.size(); ++i)
            rowmajor[i] = static_cast<uint8_t>(i * 13 + 7);
        std::vector<uint8_t> pair_packed(data_bytes);
        check(pack_nvfp4_q8_pairs(
                  rowmajor.data(), pair_packed.data(), rows, cols),
              "pack NVFP4 SSD fixture");
        std::vector<uint8_t> scales(scale_bytes, 0x38);
        float* row_scales = reinterpret_cast<float*>(
            scales.data() + rows * (cols / 16));
        for (int row = 0; row < rows; ++row) row_scales[row] = 1.0f;
        const std::string nvfp4_path =
            "/tmp/mollm_test_expert_cache_nvfp4_pair.bin";
        {
            std::ofstream out(nvfp4_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(pair_packed.data()),
                      static_cast<std::streamsize>(pair_packed.size()));
            out.write(reinterpret_cast<const char*>(pair_packed.data()),
                      static_cast<std::streamsize>(pair_packed.size()));
            out.write(reinterpret_cast<const char*>(scales.data()),
                      static_cast<std::streamsize>(scales.size()));
            out.write(reinterpret_cast<const char*>(scales.data()),
                      static_cast<std::streamsize>(scales.size()));
        }
        auto nv_spec = [&](const char* name, uint64_t data_offset,
                           uint64_t scales_offset) {
            MoeExpertTensorSpec out;
            out.weight_ref = name;
            out.layer = 0;
            out.num_experts = 1;
            out.rows = rows;
            out.cols = cols;
            out.precision = Precision::NVFP4;
            out.flags = MappedFile::FLAG_NVFP4_Q8_PAIR;
            out.group_size = 16;
            out.groups_per_row = cols / 16;
            out.data_offset = data_offset;
            out.data_bytes = data_bytes;
            out.scales_offset = scales_offset;
            out.scales_bytes = scale_bytes;
            return out;
        };

        MoeExpertCache cache;
        check(cache.open(nvfp4_path, 2 * (data_bytes + scale_bytes)),
              "open pair-packed NVFP4 cache");
        auto calibrated_gate = nv_spec("nvfp4_gate", 0, 2 * data_bytes);
        calibrated_gate.input_scales_per_expert = 2;
        calibrated_gate.input_scales = {0.0013892765f, 0.0031854538f};
        auto invalid_calibration = calibrated_gate;
        invalid_calibration.weight_ref = "invalid_calibration";
        invalid_calibration.input_scales.pop_back();
        check(!cache.add_source(invalid_calibration), "reject incomplete activation calibration");
        for (float invalid : {0.f, -1.f, INFINITY, NAN}) {
            invalid_calibration = calibrated_gate;
            invalid_calibration.weight_ref = "invalid_calibration";
            invalid_calibration.input_scales[0] = invalid;
            check(!cache.add_source(invalid_calibration), "reject invalid activation calibration value");
        }
        check(cache.add_source(calibrated_gate) &&
              cache.add_source(nv_spec(
                  "nvfp4_down", data_bytes,
                  2 * data_bytes + scale_bytes)),
              "add pair-packed NVFP4 sources");
        const auto* calibrated_source = cache.find_source("nvfp4_gate");
        check(calibrated_source && calibrated_source->nvfp4_input_scales_per_expert == 2 &&
                  calibrated_source->nvfp4_input_scales == calibrated_gate.input_scales,
              "preserve distinct gate/up checkpoint activation scales");
        check(cache.find_source("nvfp4_down")->nvfp4_input_scales.empty(),
              "old sources remain explicitly uncalibrated");
        Tensor gate, down;
        check(cache.acquire(cache.find_source("nvfp4_gate"),
                            cache.find_source("nvfp4_down"),
                            0, gate, down),
              "load pair-packed NVFP4 expert");
        check(gate.nvfp4_q8_pair_data == gate.data &&
                  down.nvfp4_q8_pair_data == down.data,
              "pair-packed NVFP4 aliases cached package bytes");

        std::vector<float> activation(cols);
        for (int k = 0; k < cols; ++k)
            activation[k] = static_cast<float>(k - 15) / 16.0f;
        std::vector<float> expected(rows), actual(rows);
        Tensor input = Tensor::create(
            Precision::FP32, MemoryType::EXTERNAL,
            cols, 1, 1, 1, activation.data());
        Tensor reference = Tensor::create(
            Precision::NVFP4, MemoryType::EXTERNAL,
            rows, cols, 1, 1, rowmajor.data());
        reference.nvfp4_scales = scales.data();
        reference.nvfp4_row_scales = row_scales;
        reference.group_size = 16;
        reference.groups_per_row = cols / 16;
        reference.num_groups = rows * (cols / 16);
        Tensor expected_tensor = Tensor::create(
            Precision::FP32, MemoryType::EXTERNAL,
            rows, 1, 1, 1, expected.data());
        Tensor actual_tensor = Tensor::create(
            Precision::FP32, MemoryType::EXTERNAL,
            rows, 1, 1, 1, actual.data());
        kernel_matmul_fp32(input, reference, expected_tensor);
        kernel_matmul_fp32(input, gate, actual_tensor);
        for (int row = 0; row < rows; ++row) {
            if (std::abs(expected[row] - actual[row]) >= 1e-4f) {
                std::fprintf(stderr,
                             "NVFP4 SSD mismatch row=%d expected=%g actual=%g\n",
                             row, expected[row], actual[row]);
                check(false,
                      "pair-packed NVFP4 SSD matmul matches row-major");
            }
        }
        std::remove(nvfp4_path.c_str());
    }

    // Storage tensors may place each expert's data and scale sidecar in one
    // chunk. Verify that the explicit stride reaches the next expert rather
    // than treating the intervening sidecar bytes as matrix data.
    {
        const std::string interleaved_path =
            "/tmp/mollm_test_expert_cache_interleaved.bin";
        std::vector<uint16_t> interleaved(24, 0xffff);
        for (int expert = 0; expert < 3; ++expert) {
            interleaved[expert * 4] =
                static_cast<uint16_t>(0x3c00 + expert);
            interleaved[expert * 4 + 1] =
                static_cast<uint16_t>(0x4000 + expert);
            interleaved[12 + expert * 4] =
                static_cast<uint16_t>(0x4400 + expert);
            interleaved[12 + expert * 4 + 1] =
                static_cast<uint16_t>(0x4800 + expert);
        }
        {
            std::ofstream out(interleaved_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(interleaved.data()),
                      static_cast<std::streamsize>(
                          interleaved.size() * sizeof(uint16_t)));
        }
        auto gate_spec = spec("interleaved_gate", 0);
        auto down_spec = spec(
            "interleaved_down", 12 * sizeof(uint16_t));
        gate_spec.expert_stride = 4 * sizeof(uint16_t);
        down_spec.expert_stride = 4 * sizeof(uint16_t);
        MoeExpertCache cache;
        check(cache.open(interleaved_path, 8),
              "open expert-interleaved cache");
        check(cache.add_source(gate_spec) && cache.add_source(down_spec),
              "add expert-interleaved sources");
        Tensor gate, down;
        check(cache.acquire(cache.find_source("interleaved_gate"),
                            cache.find_source("interleaved_down"),
                            2, gate, down),
              "load strided expert");
        check(static_cast<const uint16_t*>(gate.data)[0] == 0x3c02 &&
                  static_cast<const uint16_t*>(down.data)[1] == 0x4802,
              "expert stride skips interleaved sidecar bytes");
    }

    {
        MoeExpertCache cache;
        check(cache.open(path, 16), "open cache");  // holds exactly two expert pairs
        check(cache.add_source(spec("./gate", 0)), "add gate source");
        check(cache.add_source(spec("./down", 6 * sizeof(uint16_t))), "add down source");
        const MoeExpertTensorSource* gate = cache.find_source("gate");
        const MoeExpertTensorSource* down = cache.find_source("./down");
        check(gate && down, "find normalized source refs");

        Tensor gu, dw;
        check(!cache.is_ready(gate, down, 1),
              "unrequested expert is not ready");
        check(cache.acquire(gate, down, 1, gu, dw), "load expert one");
        check(cache.is_ready(gate, down, 1),
              "acquired expert is ready");
        check(gu.prec == Precision::FP16 && gu.shape[0] == 1 && gu.shape[1] == 2,
              "gate expert tensor shape");
        const uint16_t* gu_data = static_cast<const uint16_t*>(gu.data);
        const uint16_t* dw_data = static_cast<const uint16_t*>(dw.data);
        check(gu_data[0] == 0x4200 && gu_data[1] == 0x4400, "gate bytes match expert one");
        check(dw_data[0] == 0x4900 && dw_data[1] == 0x4a00, "down bytes match expert one");

        check(cache.acquire(gate, down, 1, gu, dw), "cache hit expert one");
        check(cache.acquire(gate, down, 2, gu, dw), "load expert two");
        check(cache.acquire(gate, down, 0, gu, dw), "load expert zero and evict LRU");
        MoeExpertCache::Stats stats = cache.stats();
        check(stats.hits == 1 && stats.misses == 3, "hit/miss accounting");
        check(stats.evictions == 1, "LRU eviction accounting");
        check(stats.resident_bytes == 16, "cache capacity accounting");
        check(stats.bytes_read == 24, "pread byte accounting");
        check(stats.demand_load_bytes == 24 &&
                  stats.prefetch_load_bytes == 0,
              "demand and prefetch load bytes are separated");
        check(stats.expert_bytes_acquired == 32,
              "expert acquire bytes include cache hits");

        cache.reset_stats();
        check(cache.acquire(gate, down, 0, gu, dw),
              "acquire resident expert after statistics reset");
        stats = cache.stats();
        check(stats.bytes_read == 0 && stats.expert_bytes_acquired == 8 &&
                  stats.hits == 1,
              "statistics interval counts resident weight use without a load");
    }

    // A bounded route window can release a consumed pair and immediately make
    // room for the next expert without invalidating the still-needed entries.
    {
        MoeExpertCache cache;
        check(cache.open(path, 16, 2), "open sliding-window cache");
        check(cache.add_source(spec("gate", 0)), "add sliding-window gate source");
        check(cache.add_source(spec("down", 6 * sizeof(uint16_t))),
              "add sliding-window down source");
        const MoeExpertTensorSource* gate = cache.find_source("gate");
        const MoeExpertTensorSource* down = cache.find_source("down");
        check(gate && down, "find sliding-window sources");
        check(cache.request_many(gate, down, {0, 1, 2}), "queue sliding-window routes");
        check(cache.resident_count(gate, down, {0, 1, 2}) == 2,
              "initial window honors cache capacity");
        check(cache.contains(gate, down, 0) && cache.contains(gate, down, 1) &&
              !cache.contains(gate, down, 2), "initial window retains earliest routes");

        Tensor gu, dw;
        check(cache.acquire(gate, down, 0, gu, dw), "acquire sliding-window expert zero");
        check(cache.release(gate, down, 0), "release consumed expert zero");
        check(cache.request_many(gate, down, {1, 2}), "advance sliding-window prefetch");
        check(cache.resident_count(gate, down, {1, 2}) == 2,
              "advanced window contains remaining routes");
        check(cache.contains(gate, down, 1) && cache.contains(gate, down, 2),
              "advanced window retains ready future route");
        check(cache.acquire(gate, down, 2, gu, dw), "acquire prefetched expert two");
        check(static_cast<const uint16_t*>(gu.data)[0] == 0x4500,
              "advanced window preserves expert bytes");
    }

    // With room for all three pairs, request adjacent experts together and
    // verify independent expert-pair jobs preserve every tensor slice.
    {
        MoeExpertCache cache;
        check(cache.open(path, 24, 8), "open coalesced async cache");
        check(cache.add_source(spec("gate", 0)), "add coalesced gate source");
        check(cache.add_source(spec("down", 6 * sizeof(uint16_t))),
              "add coalesced down source");
        const MoeExpertTensorSource* gate = cache.find_source("gate");
        const MoeExpertTensorSource* down = cache.find_source("down");
        check(gate && down, "find coalesced sources");
        check(cache.request_many(gate, down, {0, 1, 2}),
              "queue adjacent coalesced expert requests");

        Tensor gu, dw;
        check(cache.acquire(gate, down, 0, gu, dw), "acquire coalesced expert zero");
        check(static_cast<const uint16_t*>(gu.data)[0] == 0x3c00 &&
              static_cast<const uint16_t*>(dw.data)[1] == 0x4800,
              "coalesced expert zero bytes match");
        check(cache.acquire(gate, down, 2, gu, dw), "acquire coalesced expert two");
        check(static_cast<const uint16_t*>(gu.data)[0] == 0x4500 &&
              static_cast<const uint16_t*>(dw.data)[1] == 0x4c00,
              "coalesced expert two bytes match");
        check(cache.acquire(gate, down, 1, gu, dw),
              "finish adjacent expert-pair requests");
        MoeExpertCache::Stats stats = cache.stats();
        check(stats.misses == 3 && stats.bytes_read == 24,
              "coalesced reads preserve miss and byte accounting");
    }

    // A one-entry cache cannot enqueue all requested experts at once. Verify
    // that the deferred requests are scheduled as earlier reads complete,
    // rather than blocking the caller before any compute can overlap them.
    {
        MoeExpertCache cache;
        check(cache.open(path, 8, 2), "open one-entry async cache");
        check(cache.add_source(spec("gate", 0)), "add async gate source");
        check(cache.add_source(spec("down", 6 * sizeof(uint16_t))), "add async down source");
        const MoeExpertTensorSource* gate = cache.find_source("gate");
        const MoeExpertTensorSource* down = cache.find_source("down");
        check(gate && down, "find async sources");
        check(cache.request_many(gate, down, {0, 1, 2}), "queue async expert requests");

        Tensor gu, dw;
        check(cache.acquire(gate, down, 0, gu, dw), "acquire queued expert zero");
        check(cache.acquire(gate, down, 1, gu, dw), "acquire deferred expert one");
        check(cache.acquire(gate, down, 2, gu, dw), "acquire deferred expert two");
        MoeExpertCache::Stats stats = cache.stats();
        check(stats.misses == 3, "deferred requests issue one read each");
        check(stats.evictions == 2, "one-entry cache evicts between deferred requests");
    }

    // Hash-routed layers know the next route exactly from the token id. Verify
    // that the cross-layer helper schedules only that lookup-table route and
    // that ordinary demand feedback records both ranks as useful.
    {
        MoeExpertCache cache;
        check(cache.open(path, 24, 2, true),
              "open exact hash-prefetch cache");
        check(cache.add_source(spec("hash_gate", 0)) &&
                  cache.add_source(
                      spec("hash_down", 6 * sizeof(uint16_t))),
              "add exact hash-prefetch sources");
        const MoeExpertTensorSource* gate =
            cache.find_source("hash_gate");
        const MoeExpertTensorSource* down =
            cache.find_source("hash_down");
        int32_t token_id = 1;
        const int32_t lookup[] = {
            0, 2,
            1, 2,
        };
        Tensor tokens = Tensor::create(
            Precision::INT32, MemoryType::EXTERNAL,
            1, 1, 1, 1, &token_id);
        Tensor table = Tensor::create(
            Precision::INT32, MemoryType::EXTERNAL,
            2, 2, 1, 1, const_cast<int32_t*>(lookup));
        check(schedule_moe_hash_cross_layer_prefetch(
                  tokens, table, gate, down, 3, 2),
              "schedule exact hash route");
        check(wait_until([&] {
                  return cache.contains(gate, down, 1) &&
                      cache.contains(gate, down, 2);
              }),
              "wait for exact hash prefetch");
        check(cache.contains(gate, down, 1) &&
                  cache.contains(gate, down, 2) &&
                  !cache.contains(gate, down, 0),
              "hash prefetch contains only the selected experts");
        check(cache.request_many(gate, down, {1, 2}),
              "evaluate exact hash prediction");
        Tensor gu, dw;
        check(cache.acquire(gate, down, 1, gu, dw) &&
                  cache.acquire(gate, down, 2, gu, dw),
              "acquire exact hash-prefetched experts");
        const auto stats = cache.stats();
        check(stats.cross_layer_tasks == 1 &&
                  stats.cross_layer_experts == 2 &&
                  stats.cross_layer_used == 2,
              "exact hash prefetch is fully useful");
        check(stats.cross_layer_rank_hits.size() == 2 &&
                  stats.cross_layer_rank_hits[0] == 1 &&
                  stats.cross_layer_rank_hits[1] == 1,
              "exact hash route reports perfect rank accuracy");
    }

    // A transient pread failure must not poison an expert entry permanently.
    // Restore the backing file and verify that the next acquire removes the
    // failed entry, queues a fresh read, and succeeds.
    {
        MoeExpertCache cache;
        check(cache.open(path, 8, 1), "open retry cache");
        check(cache.add_source(spec("retry_gate", 0)), "add retry gate source");
        check(cache.add_source(spec("retry_down", 6 * sizeof(uint16_t))),
              "add retry down source");
        const MoeExpertTensorSource* gate = cache.find_source("retry_gate");
        const MoeExpertTensorSource* down = cache.find_source("retry_down");

        {
            std::ofstream empty(path, std::ios::binary | std::ios::trunc);
        }
        Tensor gu, dw;
        ExpertLease failed;
        check(!cache.borrow(gate, down, 0, failed) && !failed,
              "failed borrow observes truncated-file read failure and releases its pin");
        check(!cache.contains(gate, down, 0),
              "failed entry is not reported as cached");

        {
            std::ofstream restored(path, std::ios::binary | std::ios::trunc);
            restored.write(reinterpret_cast<const char*>(contents),
                           sizeof(contents));
        }
        check(cache.acquire(gate, down, 0, gu, dw),
              "second acquire retries transient read failure");
        check(static_cast<const uint16_t*>(gu.data)[0] == 0x3c00 &&
                  static_cast<const uint16_t*>(dw.data)[1] == 0x4800,
              "retried expert bytes match");
    }

    // Shallow-favoring layout retains one streamable slot in every layer,
    // then gives the remaining budget to early MoE layers. With 32 bytes, two
    // layers need 8 bytes each for that baseline; layer zero gets the other
    // 16 bytes and can retain all three of its expert pairs.
    {
        MoeExpertCache cache;
        check(cache.open(path, 32, 2), "open shallow-favoring cache");
        auto gate0 = spec("gate0", 0);
        auto down0 = spec("down0", 6 * sizeof(uint16_t));
        auto gate1 = spec("gate1", 0);
        auto down1 = spec("down1", 6 * sizeof(uint16_t));
        gate1.layer = down1.layer = 1;
        check(cache.add_source(gate0) && cache.add_source(down0) &&
              cache.add_source(gate1) && cache.add_source(down1),
              "add shallow-favoring sources");
        check(cache.configure_shallow_favoring(1), "configure shallow-favoring layout");
        check(cache.layer_capacity_bytes(0) == 24 && cache.layer_capacity_bytes(1) == 8,
              "shallow layer receives the surplus cache budget");
        const MoeExpertTensorSource* g0 = cache.find_source("gate0");
        const MoeExpertTensorSource* d0 = cache.find_source("down0");
        const MoeExpertTensorSource* g1 = cache.find_source("gate1");
        const MoeExpertTensorSource* d1 = cache.find_source("down1");
        check(cache.request_many(g0, d0, {0, 1, 2}), "queue shallow layer routes");
        check(cache.request_many(g1, d1, {0, 1, 2}), "queue deep layer routes");
        check(cache.resident_count(g0, d0, {0, 1, 2}) == 3,
              "shallow layer retains all experts");
        check(cache.resident_count(g1, d1, {0, 1, 2}) == 1,
              "deep layer retains its streaming slot");
    }

    // A global pool lets one layer borrow capacity from every other layer.
    // Once layer zero fills the three-pair cache, loading a layer-one expert
    // evicts the global LRU rather than failing because layer one has no local
    // quota left.
    {
        MoeExpertCache cache;
        check(cache.open(path, 24, 2), "open global-pool cache");
        auto gate0 = spec("global_gate0", 0);
        auto down0 = spec("global_down0", 6 * sizeof(uint16_t));
        auto gate1 = spec("global_gate1", 0);
        auto down1 = spec("global_down1", 6 * sizeof(uint16_t));
        gate1.layer = down1.layer = 1;
        check(cache.add_source(gate0) && cache.add_source(down0) &&
              cache.add_source(gate1) && cache.add_source(down1),
              "add global-pool sources");
        check(cache.set_global_capacity_pool(true), "enable global capacity pool");
        const MoeExpertTensorSource* g0 = cache.find_source("global_gate0");
        const MoeExpertTensorSource* d0 = cache.find_source("global_down0");
        const MoeExpertTensorSource* g1 = cache.find_source("global_gate1");
        const MoeExpertTensorSource* d1 = cache.find_source("global_down1");
        check(cache.request_many(g0, d0, {0, 1, 2}), "fill global cache from layer zero");
        Tensor gu, dw;
        check(cache.acquire(g0, d0, 0, gu, dw) && cache.acquire(g0, d0, 1, gu, dw) &&
              cache.acquire(g0, d0, 2, gu, dw), "finish layer-zero global reads");
        check(cache.prefetch_many(g1, d1, {0}, {1.0f}),
              "submit cache-aware speculative request");
        check(!cache.contains(g1, d1, 0),
              "speculation does not evict current demand entries");
        check(wait_until([&] { return cache.stats().cross_layer_rejected == 1; }),
              "rejected speculation is accounted");
        cache.begin_forward_pass();
        check(cache.prefetch_many(g1, d1, {0}, {1.0f}),
              "borrow stale global space for predicted layer");
        check(wait_until([&] { return cache.contains(g1, d1, 0); }), "global pool admits the next layer");
        check(cache.resident_count(g0, d0, {0, 1, 2}) == 2,
              "global pool evicts one layer-zero LRU entry");
    }

    // A sequential global scan should preserve stale entries from nearer
    // future layers. Otherwise an early-layer miss evicts the very next
    // layer's cached route and a cache smaller than one full forward pass
    // collapses to zero hits.
    {
        MoeExpertCache cache;
        check(cache.open(path, 24, 2),
              "open forward-aware global cache");
        auto gate0 = spec("forward_gate0", 0);
        auto down0 = spec("forward_down0", 6 * sizeof(uint16_t));
        auto gate1 = spec("forward_gate1", 0);
        auto down1 = spec("forward_down1", 6 * sizeof(uint16_t));
        auto gate2 = spec("forward_gate2", 0);
        auto down2 = spec("forward_down2", 6 * sizeof(uint16_t));
        gate1.layer = down1.layer = 1;
        gate2.layer = down2.layer = 2;
        check(cache.add_source(gate0) && cache.add_source(down0) &&
                  cache.add_source(gate1) && cache.add_source(down1) &&
                  cache.add_source(gate2) && cache.add_source(down2),
              "add forward-aware cache sources");
        check(cache.set_global_capacity_pool(true),
              "enable forward-aware global pool");
        const MoeExpertTensorSource* g0 =
            cache.find_source("forward_gate0");
        const MoeExpertTensorSource* d0 =
            cache.find_source("forward_down0");
        const MoeExpertTensorSource* g1 =
            cache.find_source("forward_gate1");
        const MoeExpertTensorSource* d1 =
            cache.find_source("forward_down1");
        const MoeExpertTensorSource* g2 =
            cache.find_source("forward_gate2");
        const MoeExpertTensorSource* d2 =
            cache.find_source("forward_down2");
        Tensor gu, dw;
        check(cache.acquire(g1, d1, 0, gu, dw) &&
                  cache.acquire(g2, d2, 0, gu, dw) &&
                  cache.acquire(g2, d2, 1, gu, dw),
              "populate next-forward future routes");
        cache.begin_forward_pass();
        check(cache.request_many(g0, d0, {0}),
              "admit an early-layer miss");
        check(cache.acquire(g0, d0, 0, gu, dw),
              "acquire the early-layer miss");
        check(cache.contains(g1, d1, 0),
              "retain the nearest future-layer route");
        check(cache.request_many(g1, d1, {0}) &&
                  cache.acquire(g1, d1, 0, gu, dw),
              "reuse the retained future-layer route");
        check(cache.stats().hits == 1,
              "forward-aware eviction converts the next layer to a hit");
    }

    // Protect high-confidence routes across forward boundaries. This tiny
    // pool gives each layer room for only one retained route, so admitting a
    // changed early-layer route should sacrifice the farthest future layer,
    // not the immediately following layer.
    {
        MoeExpertCache cache;
        check(cache.open(path, 24, 2),
              "open retained-route global cache");
        auto gate0 = spec("retained_gate0", 0);
        auto down0 = spec("retained_down0", 6 * sizeof(uint16_t));
        auto gate1 = spec("retained_gate1", 0);
        auto down1 = spec("retained_down1", 6 * sizeof(uint16_t));
        auto gate2 = spec("retained_gate2", 0);
        auto down2 = spec("retained_down2", 6 * sizeof(uint16_t));
        gate1.layer = down1.layer = 1;
        gate2.layer = down2.layer = 2;
        check(cache.add_source(gate0) && cache.add_source(down0) &&
                  cache.add_source(gate1) && cache.add_source(down1) &&
                  cache.add_source(gate2) && cache.add_source(down2),
              "add retained-route cache sources");
        check(cache.set_global_capacity_pool(true),
              "enable retained-route global pool");
        const MoeExpertTensorSource* g0 =
            cache.find_source("retained_gate0");
        const MoeExpertTensorSource* d0 =
            cache.find_source("retained_down0");
        const MoeExpertTensorSource* g1 =
            cache.find_source("retained_gate1");
        const MoeExpertTensorSource* d1 =
            cache.find_source("retained_down1");
        const MoeExpertTensorSource* g2 =
            cache.find_source("retained_gate2");
        const MoeExpertTensorSource* d2 =
            cache.find_source("retained_down2");
        Tensor gu, dw;
        check(cache.retain_for_next_forward(g0, d0, {0, 1}) &&
                  cache.retain_for_next_forward(g1, d1, {0, 1}) &&
                  cache.retain_for_next_forward(g2, d2, {0, 1}),
              "record one retained route per layer");
        check(cache.acquire(g0, d0, 0, gu, dw) &&
                  cache.acquire(g1, d1, 0, gu, dw) &&
                  cache.acquire(g2, d2, 0, gu, dw),
              "populate retained routes");
        cache.begin_forward_pass();
        check(cache.retain_for_next_forward(g0, d0, {1, 0}),
              "replace the early layer retained route");
        check(cache.request_many(g0, d0, {1}) &&
                  cache.acquire(g0, d0, 1, gu, dw),
              "admit the changed retained route");
        check(cache.contains(g1, d1, 0),
              "retained policy preserves the nearest future layer");
        check(cache.request_many(g1, d1, {0}) &&
                  cache.acquire(g1, d1, 0, gu, dw),
              "reuse the retained next-layer route");
        check(cache.stats().hits == 1,
              "retained route produces a next-forward hit");
    }

    // Exact hash routes are known before their layer starts, so they should
    // not reserve the previous token's route. Clearing cross-token retention
    // must make the oldest former route entry evictable again.
    {
        MoeExpertCache cache;
        check(cache.open(path, 24, 2),
              "open exact-route retention cache");
        auto gate0 = spec("exact_retain_gate0", 0);
        auto down0 = spec("exact_retain_down0", 6 * sizeof(uint16_t));
        auto gate1 = spec("exact_retain_gate1", 0);
        auto down1 = spec("exact_retain_down1", 6 * sizeof(uint16_t));
        gate1.layer = down1.layer = 1;
        check(cache.add_source(gate0) && cache.add_source(down0) &&
                  cache.add_source(gate1) && cache.add_source(down1) &&
                  cache.set_global_capacity_pool(true),
              "configure exact-route retention cache");
        const MoeExpertTensorSource* g0 =
            cache.find_source("exact_retain_gate0");
        const MoeExpertTensorSource* d0 =
            cache.find_source("exact_retain_down0");
        const MoeExpertTensorSource* g1 =
            cache.find_source("exact_retain_gate1");
        const MoeExpertTensorSource* d1 =
            cache.find_source("exact_retain_down1");
        Tensor gu, dw;
        check(cache.retain_for_next_forward(g0, d0, {0, 1}) &&
                  cache.acquire(g0, d0, 0, gu, dw) &&
                  cache.acquire(g0, d0, 1, gu, dw) &&
                  cache.acquire(g1, d1, 0, gu, dw),
              "populate one retained and one ordinary route");
        cache.begin_forward_pass();
        check(cache.retain_for_next_forward(g0, d0, {0, 1}, false),
              "clear exact-route cross-token retention");
        check(cache.acquire(g1, d1, 0, gu, dw) &&
                  cache.acquire(g1, d1, 1, gu, dw),
              "admit a current-layer route after retention clear");
        check(!cache.contains(g0, d0, 0) &&
                  cache.contains(g1, d1, 0) &&
                  cache.contains(g1, d1, 1),
              "exact-route retention clear restores LRU eviction");
    }

    // Switch the global victim order according to cache pressure. When one
    // layer's fair share cannot hold its complete route, recycle a finished
    // layer before a stale future entry. Once the route fits, preserve the
    // current left-layer entry and evict stale residency instead.
    {
        auto run_pressure_case = [&](size_t capacity, bool expect_left_eviction,
                                     const char* label, bool refill = false) {
            MoeExpertCache cache;
            check(cache.open(path, capacity, 2), label);
            auto gate0 = spec("pressure_gate0", 0);
            auto down0 = spec("pressure_down0", 6 * sizeof(uint16_t));
            auto gate1 = spec("pressure_gate1", 0);
            auto down1 = spec("pressure_down1", 6 * sizeof(uint16_t));
            auto gate2 = spec("pressure_gate2", 0);
            auto down2 = spec("pressure_down2", 6 * sizeof(uint16_t));
            gate1.layer = down1.layer = 1;
            gate2.layer = down2.layer = 2;
            check(cache.add_source(gate0) && cache.add_source(down0) &&
                      cache.add_source(gate1) && cache.add_source(down1) &&
                      cache.add_source(gate2) && cache.add_source(down2),
                  "add pressure-adaptive cache sources");
            check(cache.set_global_capacity_pool(true),
                  "enable pressure-adaptive global pool");
            const MoeExpertTensorSource* g0 =
                cache.find_source("pressure_gate0");
            const MoeExpertTensorSource* d0 =
                cache.find_source("pressure_down0");
            const MoeExpertTensorSource* g1 =
                cache.find_source("pressure_gate1");
            const MoeExpertTensorSource* d1 =
                cache.find_source("pressure_down1");
            const MoeExpertTensorSource* g2 =
                cache.find_source("pressure_gate2");
            const MoeExpertTensorSource* d2 =
                cache.find_source("pressure_down2");
            Tensor gu, dw;
            check(cache.acquire(g0, d0, 0, gu, dw) &&
                      cache.acquire(g1, d1, 0, gu, dw) &&
                      cache.acquire(g2, d2, 0, gu, dw),
                  "populate pressure-adaptive cache");
            if (capacity >= 48) {
                check(cache.acquire(g0, d0, 1, gu, dw) &&
                          cache.acquire(g1, d1, 1, gu, dw) &&
                          cache.acquire(g2, d2, 1, gu, dw),
                      "fill roomy pressure-adaptive cache");
            }
            std::vector<ExpertLease> leases;
            if (refill) {
                // Block the cold route member until its one-expert retry.
                for (int id = 0; id < (capacity >= 48 ? 2 : 1); ++id) {
                    for (auto [gate, down] : {std::pair{g0, d0}, std::pair{g1, d1}, std::pair{g2, d2}}) {
                        check(cache.borrow(gate, down, id, leases.emplace_back()),
                              "pin occupied slots before the route");
                    }
                }
                check(cache.request_many(g1, d1, {0, 1, 2}), "record a wider route in the prior epoch");
            }
            cache.begin_forward_pass();
            check(cache.request_many(g0, d0, {0}) &&
                      cache.acquire(g0, d0, 0, gu, dw),
                  "mark current early-layer route");
            if (refill) check(cache.request_many(g1, d1, {0}), "start with one known route member");
            check(cache.request_many(g1, d1, {0, 2}), "submit complete middle-layer route");
            if (refill) {
                check(!cache.contains(g1, d1, 2), "full cache defers the missing route member");
                leases.clear();
                check(cache.request_many(g1, d1, {2}), "submit only the deferred expert");
            }
            check(cache.acquire(g1, d1, 0, gu, dw) &&
                      cache.acquire(g1, d1, 2, gu, dw),
                  "admit changed middle-layer route");
            check(cache.contains(g0, d0, 0) != expect_left_eviction,
                  expect_left_eviction
                      ? "tight cache recycles the finished layer"
                      : "roomy cache preserves the current finished layer");
            check(cache.contains(g2, d2, 0) == expect_left_eviction,
                  expect_left_eviction
                      ? "tight cache preserves stale future residency"
                      : "roomy cache recycles stale future residency");
        };
        run_pressure_case(24, true, "open tight pressure-adaptive cache");
        run_pressure_case(48, false, "open roomy pressure-adaptive cache");
        run_pressure_case(24, true, "one-expert retry preserves this epoch's full width", true);
        run_pressure_case(48, false, "a new epoch drops the previous wider route", true);
    }

    // Protect all resident members of a route before allocating its misses.
    // Otherwise the leading miss can evict expert zero before request_many()
    // reaches the trailing hit.
    {
        MoeExpertCache cache;
        check(cache.open(path, 16, 2), "open route-protection cache");
        check(cache.add_source(spec("route_gate", 0)) &&
                  cache.add_source(
                      spec("route_down", 6 * sizeof(uint16_t))),
              "add route-protection sources");
        check(cache.set_global_capacity_pool(true),
              "enable route-protection global pool");
        const MoeExpertTensorSource* gate =
            cache.find_source("route_gate");
        const MoeExpertTensorSource* down =
            cache.find_source("route_down");
        Tensor gu, dw;
        check(cache.acquire(gate, down, 0, gu, dw) &&
                  cache.acquire(gate, down, 1, gu, dw),
              "populate route-protection cache");
        cache.begin_forward_pass();
        check(cache.request_many(gate, down, {2, 0}),
              "request leading miss and trailing hit");
        check(cache.contains(gate, down, 0),
              "route admission retains its trailing cached hit");
        check(!cache.contains(gate, down, 1),
              "route admission evicts an expert outside the route");
    }

    // A backend handoff may discard CPU-resident payloads while retaining the
    // registered package sources and I/O workers for later prefill calls.
    {
        MoeExpertCache cache;
        check(cache.open(path, 16, 1), "open clear-resident cache");
        check(cache.add_source(spec("clear_gate", 0)) &&
              cache.add_source(spec("clear_down", 6 * sizeof(uint16_t))),
              "add clear-resident sources");
        const MoeExpertTensorSource* gate = cache.find_source("clear_gate");
        const MoeExpertTensorSource* down = cache.find_source("clear_down");
        Tensor gu, dw;
        check(cache.acquire(gate, down, 0, gu, dw),
              "populate clear-resident cache");
        check(cache.stats().resident_bytes == 8,
              "clear-resident cache is populated");
        check(cache.clear_resident(), "clear completed expert payloads");
        check(cache.stats().resident_bytes == 0 &&
              !cache.contains(gate, down, 0),
              "clear removes residency but keeps source lookup valid");
        check(cache.acquire(gate, down, 0, gu, dw),
              "reload after clear-resident");
    }

    // Cross-layer prediction feedback trims only a consistently inaccurate
    // tail rank. Use a zero-entry prefetch window so this test exercises the
    // policy without generating irrelevant I/O.
    {
        MoeExpertCache cache;
        check(cache.open(path, 16, 1), "open adaptive-prediction cache");
        check(cache.add_source(spec("adaptive_gate", 0)) &&
              cache.add_source(spec("adaptive_down", 6 * sizeof(uint16_t))),
              "add adaptive-prediction sources");
        const MoeExpertTensorSource* gate = cache.find_source("adaptive_gate");
        const MoeExpertTensorSource* down = cache.find_source("adaptive_down");
        for (int sample = 0; sample < 128; ++sample) {
            cache.begin_forward_pass();
            check(cache.prefetch_many(gate, down, {0, 1}, {1.0f, 0.5f}, 0),
                  "record adaptive prediction");
            check(cache.request_many(gate, down, {0}),
                  "evaluate adaptive prediction");
        }
        check(cache.recommended_prefetch_count(2) == 1,
              "adaptive policy removes inaccurate tail rank");
        const auto stats = cache.stats();
        check(stats.cross_layer_rank_attempts.size() == 2 &&
              stats.cross_layer_rank_attempts[0] == 128 &&
              stats.cross_layer_rank_hits[0] == 128 &&
              stats.cross_layer_rank_hits[1] == 0,
              "adaptive policy reports per-rank accuracy");
        cache.reset_stats();
        check(cache.recommended_prefetch_count(2) == 1,
              "statistics reset preserves learned prefetch policy");
    }

    // Logical load origin and eventual usefulness are independent events: a
    // prefill-interval prefetch can be consumed during a later decode interval.
    {
        MoeExpertCache cache;
        check(cache.open(path, 8, 1), "open useful-prefetch cache");
        check(cache.add_source(spec("useful_gate", 0)) &&
                  cache.add_source(spec("useful_down", 6 * sizeof(uint16_t))),
              "add useful-prefetch sources");
        const MoeExpertTensorSource* gate = cache.find_source("useful_gate");
        const MoeExpertTensorSource* down = cache.find_source("useful_down");
        check(cache.prefetch_many(gate, down, {0}, {1.0f}),
              "queue useful speculative expert");
        check(wait_until([&] { return cache.stats().bytes_read >= 8; }),
              "wait for useful speculative expert");
        Tensor gu, dw;
        check(cache.acquire(gate, down, 0, gu, dw),
              "consume useful speculative expert");
        const auto stats = cache.stats();
        check(stats.prefetch_load_bytes == 8 &&
                  stats.useful_prefetch_bytes == 8 &&
                  stats.expert_bytes_acquired == 8,
              "useful prefetch bytes are counted on first consumption");
    }

    // Track cache pollution separately from useful demand residency, and flag
    // an expert which has to be reloaded immediately after eviction.
    {
        MoeExpertCache cache;
        check(cache.open(path, 16, 1), "open cache-statistics cache");
        check(cache.add_source(spec("stats_gate", 0)) &&
              cache.add_source(spec("stats_down", 6 * sizeof(uint16_t))),
              "add cache-statistics sources");
        check(cache.set_global_capacity_pool(true),
              "enable cache-statistics global pool");
        const MoeExpertTensorSource* gate = cache.find_source("stats_gate");
        const MoeExpertTensorSource* down = cache.find_source("stats_down");
        check(cache.prefetch_many(gate, down, {0}, {1.0f}),
              "queue unused speculative expert");
        check(wait_until([&] { return cache.stats().bytes_read >= 8; }),
              "wait for unused speculative expert");

        Tensor gu, dw;
        check(cache.acquire(gate, down, 1, gu, dw),
              "fill cache beside speculative expert");
        cache.begin_forward_pass();
        check(cache.acquire(gate, down, 2, gu, dw),
              "evict stale unused speculation");
        check(cache.acquire(gate, down, 0, gu, dw),
              "reload recently evicted expert");
        const auto stats = cache.stats();
        check(stats.prefetch_load_bytes >= 8,
              "speculative-origin load bytes are counted separately");
        check(stats.unused_prefetch_bytes >= 8,
              "unused speculative bytes are counted on eviction");
        check(!stats.layers.empty() &&
              stats.layers[0].unused_prefetch_evictions >= 1,
              "unused speculative eviction is counted");
        check(stats.layers[0].short_term_reloads >= 1,
              "short-term reload is counted");
        check(stats.layers[0].demand_acquires == 3,
              "per-layer demand acquisitions are counted");
    }

    // A layer with a completely hot route need not copy/score activations.
    // A confirmed speculative first use is still a saved read.
    {
        MoeExpertCache cache;
        check(cache.open(path, 24, 1, true) &&
              cache.add_source(spec("hot_gate", 0)) &&
              cache.add_source(spec("hot_down", 6 * sizeof(uint16_t))), "set up hot-layer policy");
        const auto* gate = cache.find_source("hot_gate");
        const auto* down = cache.find_source("hot_down");
        auto consume = [&](int expert) {
            Tensor g, d;
            return cache.request_many(gate, down, {expert}) && cache.acquire(gate, down, expert, g, d);
        };
        check(consume(0), "initially load hot route");
        cache.begin_forward_pass();
        check(consume(0) && consume(0), "repeat a demand within one hot pass");
        cache.begin_forward_pass();
        check(cache.prefetch_epoch(gate, down, 1) != 0, "count each hot pass only once");
        check(consume(0), "finish second consecutive hot pass");
        cache.begin_forward_pass();
        check(cache.prefetch_epoch(gate, down, 1) == 0 &&
              cache.prefetch_epoch(gate, down, 1, true) != 0, "hot gate only skips approximate prediction");

        check(consume(1), "new route misses in a previously hot layer");
        cache.begin_forward_pass();
        check(cache.prefetch_epoch(gate, down, 1) != 0 && consume(1), "miss immediately restores prediction");
        cache.begin_forward_pass();
        cache.hint_experts(gate, down, cache.prefetch_epoch(gate, down, 1), {2}, {}, true);
        check(wait_until([&] { return cache.is_ready(gate, down, 2); }) && consume(2),
              "use newly prefetched expert after one hot pass");
        cache.begin_forward_pass();
        check(cache.prefetch_epoch(gate, down, 1) != 0, "helpful prefetch does not make layer look hot");
        check(consume(2), "hot pass after useful hint");
        cache.begin_forward_pass();
        check(consume(2), "second hot pass after useful hint");
        cache.begin_forward_pass();
        check(cache.prefetch_epoch(gate, down, 1) == 0 && cache.clear_resident() &&
              cache.prefetch_epoch(gate, down, 1) != 0, "clearing payloads reenables prediction");
    }

    std::remove(path.c_str());
    std::remove(bg128_path.c_str());
    if (failures == 0) std::printf("All MoE SSD cache tests passed!\n");
    return failures == 0 ? 0 : 1;
}
