#include "runtime/expert_stream.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* label) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); ++failures; }
}

// A provider with no SSD, package or cache behind it: readiness is a plain
// set of expert ids, and borrowing waits for that set to change.
class FakeExperts final : public ExpertProvider {
public:
    ExpertSource gate_source, down_source;
    std::vector<int> ready_ids;
    std::vector<int> requested;
    std::vector<int> borrowed;
    std::vector<int> native_borrowed;
    int pins = 0;
    int released = 0;
    int finished = 0;
    bool fail = false;

    FakeExperts() {
        gate_source.provider = down_source.provider = this;
        gate_source.layer = down_source.layer = 0;
    }

    void set_ready(std::vector<int> ids) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ready_ids = std::move(ids);
        }
        cv_.notify_all();
    }

    bool borrow(const ExpertSource*, const ExpertSource*, int expert,
                ExpertLease& lease, bool wait) override {
        std::unique_lock<std::mutex> lock(mutex_);
        if (fail) return false;
        if (!wait) {
            if (!is_ready_locked(expert)) return false;
        } else {
            cv_.wait(lock, [&] { return fail || is_ready_locked(expert); });
            if (fail) return false;
        }
        borrowed.push_back(expert);
        ++pins;
        float gate_weights[2] = {1.f, 2.f};
        float down_weights[1] = {3.f};
        Tensor gu = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                    2, 1, 1, 1, gate_weights);
        Tensor dw = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                    1, 1, 1, 1, down_weights);
        lease = ExpertLease(*this, &pins, gu, dw);
        return true;
    }

    bool borrow_native(const ExpertSource* gate, const ExpertSource* down,
                       int expert, ExpertLease& lease, bool wait) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            native_borrowed.push_back(expert);
        }
        return borrow(gate, down, expert, lease, wait);
    }

    bool request_many(const ExpertSource*, const ExpertSource*,
                      const std::vector<int>& ids) override {
        std::lock_guard<std::mutex> lock(mutex_);
        requested = ids;
        return true;
    }
    bool retain_for_next_forward(const ExpertSource*, const ExpertSource*,
                                 const std::vector<int>&, bool) override { return true; }
    size_t resident_count(const ExpertSource*, const ExpertSource*,
                          const std::vector<int>&) const override { return 0; }
    bool contains(const ExpertSource*, const ExpertSource*, int) const override { return true; }
    bool is_ready(const ExpertSource*, const ExpertSource*, int expert) const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return is_ready_locked(expert);
    }
    bool evict(const ExpertSource*, const ExpertSource*, int) override { return false; }

private:
    bool is_ready_locked(int expert) const {
        for (const int id : ready_ids) if (id == expert) return true;
        return false;
    }
    void release_lease(void*) noexcept override { --pins; ++released; }
    void release_consumed_lease(void* token, uint64_t) noexcept override {
        --*static_cast<int*>(token);
        ++finished;
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
};

// The layer's own route numbering stays the caller's: slot indices are handed
// back unchanged so a consumer can write each result to its fixed slot.
struct Layer {
    std::vector<int> wanted{1, 2, 3};
    std::vector<int> route_expert{3, 1, 3, 2};
    std::vector<float> route_weight{0.4f, 0.1f, 0.2f, 0.3f};
    std::vector<int> route_token{10, 11, 12, 13};
};

bool begin_stream(ExpertStream& stream, FakeExperts& provider, const Layer& layer,
                  bool with_shared = true, bool native = true, bool submit = true) {
    return stream.begin(&provider.gate_source, &provider.down_source, layer.wanted,
                        layer.route_expert, layer.route_weight, layer.route_token,
                        {}, with_shared, native, submit);
}

// The shared expert is the pipeline's first unit, so it is always available
// to overlap the reads that were just submitted.
void test_shared_is_first() {
    FakeExperts provider;
    provider.set_ready({1, 2, 3});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer), "begin accepts the demand");
    check(provider.requested == layer.wanted, "the whole demand is submitted at once");

    ExpertUnit unit = stream.poll();
    check(unit.kind == ExpertUnitKind::Shared, "the shared unit comes first");
    unit = stream.poll();
    check(unit.kind == ExpertUnitKind::Routed, "the resident experts follow");
    check(unit.experts == std::vector<int>({1, 2, 3}), "every ready expert is delivered");
    unit = stream.poll();
    check(unit.kind == ExpertUnitKind::Done, "the layer completes");
    check(!stream.outstanding(), "nothing is owed after the last unit");
}

// A resident expert is computed even when a lower id is still loading.
void test_resident_first_without_blocking() {
    FakeExperts provider;
    provider.set_ready({1, 3});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer), "begin accepts the demand");

    check(stream.poll().kind == ExpertUnitKind::Shared, "the shared unit comes first");
    ExpertUnit unit = stream.poll();
    check(unit.kind == ExpertUnitKind::Routed, "the ready experts are delivered");
    check(unit.experts == std::vector<int>({1, 3}), "only the ready experts are delivered");
    check(stream.outstanding(), "the loading expert is still owed");
    check(stream.poll().kind == ExpertUnitKind::Empty,
          "polling does not block while an expert is still loading");
}

// Routes are grouped by expert and keep the caller's order inside an expert.
void test_route_mapping() {
    FakeExperts provider;
    provider.set_ready({1, 3});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer), "begin accepts the demand");

    stream.poll();
    ExpertUnit unit = stream.poll();
    check(unit.kind == ExpertUnitKind::Routed, "the ready experts are delivered");
    check(unit.route_slot == std::vector<int>({1, 0, 2}),
          "routes are grouped by expert and keep the caller's order");
    check(unit.route_weight == std::vector<float>({0.1f, 0.4f, 0.2f}),
          "every route carries its router weight");
    check(unit.route_token == std::vector<int>({11, 10, 12}),
          "every route carries its token");
}

// The weights stay pinned until the caller retires the unit.
void test_lease_lifetime() {
    FakeExperts provider;
    provider.set_ready({1, 2, 3});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer), "begin accepts the demand");

    stream.poll();
    ExpertUnit unit = stream.poll();
    check(unit.kind == ExpertUnitKind::Routed, "the ready experts are delivered");
    check(provider.pins == 3, "the delivered experts are pinned");
    check(provider.finished == 0, "nothing is consumed before the caller retires");
    stream.retire(unit);
    check(provider.pins == 0, "retiring releases every lease");
    check(provider.finished == 3, "retiring marks the final weight use");
}

// A blocking take waits for the expert that is still loading. It returns the
// batch the provider woke it with, not everything that happens to be ready
// afterwards: merging would change how many experts a batch holds, and the
// number of experts held at once decides when the cache may evict.
void test_next_waits_for_the_missing_expert() {
    FakeExperts provider;
    provider.set_ready({1});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer), "begin accepts the demand");

    stream.poll();
    check(stream.poll().kind == ExpertUnitKind::Routed, "the resident expert arrives");
    check(stream.poll().kind == ExpertUnitKind::Empty, "the rest is still loading");

    std::thread loader([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        provider.set_ready({1, 2, 3});
    });
    ExpertUnit unit = stream.next();
    loader.join();
    check(unit.kind == ExpertUnitKind::Routed, "the blocking take returns the expert");
    check(unit.experts == std::vector<int>({2}),
          "the blocking take returns only the expert that woke it");
    ExpertUnit rest = stream.poll();
    check(rest.kind == ExpertUnitKind::Routed && rest.experts == std::vector<int>({3}),
          "the expert that arrived meanwhile comes with the next poll");
}

// A provider failure is terminal and visible to the caller.
void test_failure_is_terminal() {
    FakeExperts provider;
    provider.set_ready({});
    provider.fail = true;
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer), "begin accepts the demand");

    stream.poll();
    check(stream.next().kind == ExpertUnitKind::Failed, "the failure is reported");
    check(stream.poll().kind == ExpertUnitKind::Failed, "the failure is sticky");
}

// The native borrow path is what the CUDA backends need.
void test_native_borrow_is_forwarded() {
    FakeExperts provider;
    provider.set_ready({1, 2, 3});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer, true, true), "begin accepts the demand");
    stream.poll();
    stream.poll();
    check(provider.native_borrowed.size() == 3, "the native borrow path is used");
}

// A caller that already submitted the layer's demand does not submit it a
// second time: one submission reaches the workers exactly once. A second one
// would bump the cache's clock again and change the eviction order.
void test_already_submitted_demand_is_not_resubmitted() {
    FakeExperts provider;
    provider.set_ready({1, 2, 3});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer, true, true, /*submit=*/false),
          "begin accepts the demand");
    check(provider.requested.empty(), "the stream does not submit the demand again");
    check(stream.poll().kind == ExpertUnitKind::Shared, "the shared unit comes first");
    ExpertUnit unit = stream.poll();
    check(unit.kind == ExpertUnitKind::Routed, "the resident experts are delivered");
    check(unit.experts == std::vector<int>({1, 2, 3}), "every ready expert is delivered");
}
// A consumer that reduces in expert-id order takes the experts one at a
// time. The lease belongs to the caller and is released with it.
void test_take_expert_one_at_a_time() {
    FakeExperts provider;
    provider.set_ready({1, 2, 3});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer, true, true), "begin accepts the demand");

    ExpertLease lease;
    check(stream.take_expert(2, lease), "the expert is taken");
    check(static_cast<bool>(lease), "the lease owns the weights");
    check(provider.pins == 1, "the expert is pinned while the lease lives");
    check(provider.borrowed == std::vector<int>({2}), "the expert is taken in the asked order");
    {
        ExpertLease scoped;
        check(stream.take_expert(1, scoped), "the next expert is taken");
        check(provider.pins == 2, "both experts are pinned");
    }
    check(provider.pins == 1, "the scoped lease released its expert");
    check(stream.outstanding(), "the third expert is still owed");
}

// A non-blocking take only hands out an expert that is already there.
void test_take_expert_without_waiting() {
    FakeExperts provider;
    provider.set_ready({1});
    Layer layer;
    ExpertStream stream(provider);
    check(begin_stream(stream, provider, layer, true, true), "begin accepts the demand");

    ExpertLease missing;
    check(!stream.take_expert(3, missing, /*wait=*/false),
          "a missing expert is not taken");
    check(!static_cast<bool>(missing), "no lease is handed out");
    ExpertLease ready;
    check(stream.take_expert(1, ready, /*wait=*/false), "a resident expert is taken");
}
}  // namespace

int main() {
    test_shared_is_first();
    test_resident_first_without_blocking();
    test_route_mapping();
    test_lease_lifetime();
    test_next_waits_for_the_missing_expert();
    test_failure_is_terminal();
    test_native_borrow_is_forwarded();
    test_already_submitted_demand_is_not_resubmitted();
    test_take_expert_one_at_a_time();
    test_take_expert_without_waiting();
    if (!failures) std::puts("All expert stream tests passed!");
    return failures ? 1 : 0;
}
