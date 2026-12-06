#include "examples/cli_common.h"
#include "storage/roce_range_transport.h"
#include "storage/dual_source_transport.h"
#include "probe_link.h"
#include <fstream>
#include <map>
#include <atomic>
#include <thread>
#include <random>
#include <unistd.h>

// Count actual verbs calls, including registrations inside the transport.
static std::atomic<uint64_t> registered{}, released{};
extern "C" ibv_mr* __real_ibv_reg_mr(ibv_pd*, void*, size_t, int);
extern "C" int __real_ibv_dereg_mr(ibv_mr*);
extern "C" ibv_mr* __wrap_ibv_reg_mr(ibv_pd* pd, void* base, size_t len, int flags) {
    auto* mr = __real_ibv_reg_mr(pd, base, len, flags);
    if (mr) ++registered;
    return mr;
}
extern "C" int __wrap_ibv_dereg_mr(ibv_mr* mr) {
    int rc = __real_ibv_dereg_mr(mr);
    if (!rc) ++released;
    return rc;
}

// Expose registered expert regions at their absolute package offsets.
class ExpertRegions final : public mollm::RangeTransport, public std::enable_shared_from_this<ExpertRegions> {
public:
    ExpertRegions(std::shared_ptr<RangeTransport> wire, std::istream& in, bool register_pool, bool page_mapped)
        : wire_(std::move(wire)), register_pool_(register_pool) {
        size_t count;
        require(bool(in >> size_ >> count), "index header");
        uint64_t previous_packed_end = 0;
        for (size_t i = 0; i < count; ++i) {
            uint64_t offset, length, packed;
            require(bool(in >> offset >> length >> packed) && length && offset <= size_ &&
                    length <= size_ - offset && (page_mapped ? packed >= previous_packed_end : packed == previous_packed_end) &&
                    packed <= wire_->size() && length <= wire_->size()-packed &&
                    ranges_.emplace(offset, Range{length, packed}).second, "index range");
            previous_packed_end = packed + length;
        }
        require(count > 0 && (page_mapped || previous_packed_end == wire_->size()), "payload length");
        uint64_t logical_end = 0;
        for (const auto& [offset, range] : ranges_) {
            require(offset >= logical_end, "overlapping package offsets");
            logical_end = offset + range.bytes;
        }
    }
    uint64_t size() const override { return size_; }
    const char* kind() const override { return "roce-expert-regions"; }
    bool register_destination(void* base, size_t len, std::unique_ptr<mollm::DestinationRegistration>& token) override {
        ++pools;
        pool_bytes = len;
        if (!register_pool_) return true;
        return wire_->register_destination(base, len, token) && token;
    }
    void check_edges(const char* package) {
        std::ifstream local(package, std::ios::binary);
        std::array<char, 4096> reference{}, received{};
        std::unique_ptr<mollm::DestinationRegistration> registration;
        require(wire_->register_destination(received.data(), received.size(), registration), "register check buffer");
        for (const auto& [off, r] : ranges_) {
            const auto n = std::min<uint64_t>(received.size(), r.bytes);
            for (auto at : {off, off + r.bytes - n}) {
                local.seekg(at);
                require(bool(local.read(reference.data(), n)) && read(at, received.data(), n) &&
                        !std::memcmp(reference.data(), received.data(), n), "remote expert region content mismatch");
            }
        }
        // Exercise slot reuse, odd half lengths and a blocking read while the
        // queue owns both hardware slots. Each read has its own destination.
        if (auto queue = open_read_queue(8)) {
            const auto off = ranges_.begin()->first;
            require(queue->max_depth() == 2 && ranges_.begin()->second.bytes >= 2049, "queue check geometry");
            local.seekg(off);
            require(bool(local.read(reference.data(), 2049)), "read local reference for queue check");
            for (size_t i = 0; i < 2049; ++i) received[i] = static_cast<char>(~reference[i]);
            require(queue->submit(0, off, received.data(), 513) &&
                    !queue->submit(0, off, received.data(), 513) &&
                    queue->submit(1, off+513, received.data()+513, 1025), "queue admission");
            require(read(off+1538, received.data()+1538, 510), "blocking read with live queue");
            const auto first = queue->wait(), second = queue->wait();
            require(first.ok && second.ok && first.slot != second.slot, "two logical completions");
            require(queue->submit(first.slot, off+2048, received.data()+2048, 1), "reuse completed slot");
            queue.reset();  // Drain the one-byte read before inspecting its destination.
            require(!std::memcmp(reference.data(), received.data(), 2049), "queued odd-length ranges");
            std::cerr << "checked_striped_queue=1\n";
        }
        std::cerr << "checked_region_edges=" << 2 * ranges_.size() << '\n';
    }
    void measure_continuous(const char* package, size_t expert_bytes, unsigned paths) {
        std::vector<uint64_t> offsets;
        for (const auto& [start, range] : ranges_) {
            require(expert_bytes && range.bytes % expert_bytes == 0, "probe requires equal-size experts");
            for (uint64_t delta = 0; delta < range.bytes; delta += expert_bytes)
                offsets.push_back(start + delta);
        }
        std::vector<char> slots(2 * expert_bytes), expected(expert_bytes);
        std::unique_ptr<mollm::DestinationRegistration> registration;
        require(wire_->register_destination(slots.data(), slots.size(), registration), "register probe slots");
        std::ifstream local(package, std::ios::binary);
        for (unsigned rep = 0; rep < 3; ++rep) {
            constexpr size_t count = 2048;
            std::array<uint64_t, count> trace;
            std::mt19937 rng(811 + rep);
            for (auto& offset : trace) offset = offsets[rng() % offsets.size()];
            std::array<std::thread, 2> threads;
            std::array<bool, 2> ok{true, true};
            std::atomic<unsigned> ready{0};
            std::atomic<bool> go{false};
            for (unsigned i = 0; i < threads.size(); ++i) {
                threads[i] = std::thread([&, i] {
                    ++ready;
                    while (!go.load()) std::this_thread::yield();
                    for (size_t j = i; j < count; j += threads.size())
                        if (!read(trace[j], slots.data() + i * expert_bytes, expert_bytes)) {
                            ok[i] = false;
                            break;
                        }
                });
            }
            while (ready.load() != threads.size()) std::this_thread::yield();
            const auto start = std::chrono::steady_clock::now();
            go.store(true);
            for (auto& thread : threads) thread.join();
            const auto sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            for (unsigned i = 0; i < threads.size(); ++i) {
                local.seekg(trace[count-threads.size()+i]);
                require(ok[i] && local.read(expected.data(), expert_bytes) &&
                        !memcmp(expected.data(), slots.data()+i*expert_bytes, expert_bytes), "stream probe content");
            }
            std::cerr << "stream_probe paths=" << paths << " count=" << count << " bytes=" << expert_bytes
                      << " GB_s=" << (count*expert_bytes/sec/1e9) << '\n';
        }
    }
    std::atomic<uint64_t> queued_reads{0}, submitted_with_pending{0};
    unsigned pools = 0;
    size_t pool_bytes = 0;
private:
    struct Range { uint64_t bytes, packed; };
    bool locate(uint64_t offset, size_t bytes, uint64_t& packed) const {
        auto pos = ranges_.upper_bound(offset);
        if (pos == ranges_.begin()) return false;
        --pos;
        const auto delta = offset - pos->first;
        if (delta > pos->second.bytes || bytes > pos->second.bytes - delta) return false;
        packed = pos->second.packed + delta;
        return true;
    }
    ReadResult do_read(uint64_t offset, void* dst, size_t n) override {
        uint64_t packed;
        if (locate(offset, n, packed) && wire_->read(packed, dst, n)) return {true, n};
        std::cerr << "failed expert offset=" << offset << " bytes=" << n << '\n';
        return {false, 0};
    }

    class Queue final : public mollm::RangeReadQueue {
        struct Slot { size_t bytes; Clock::time_point start; };
        std::shared_ptr<ExpertRegions> src_;
        std::unique_ptr<mollm::RangeReadQueue> wire_;
        std::vector<Slot> slots_;
        size_t outstanding_ = 0;
    public:
        Queue(std::shared_ptr<ExpertRegions> src, std::unique_ptr<mollm::RangeReadQueue> wire, size_t depth)
            : src_(std::move(src)), wire_(std::move(wire)), slots_(std::min(depth, wire_->max_depth())) {}
        size_t max_depth() const override { return slots_.size(); }
        bool can_dispatch_hint() const override { return wire_->can_dispatch_hint(); }
        bool prefers_active_decode() const override { return wire_->prefers_active_decode(); }
        ~Queue() override { while (outstanding_) wait(); }
        bool submit(size_t slot, uint64_t offset, void* dst, size_t bytes) override {
            uint64_t packed;
            if (slot >= slots_.size() || !src_->locate(offset, bytes, packed) ||
                !wire_->submit(slot, packed, dst, bytes)) return false;
            slots_[slot] = {bytes, src_->begin_read(bytes)};
            src_->queued_reads.fetch_add(1, std::memory_order_relaxed);
            if (outstanding_) src_->submitted_with_pending.fetch_add(1, std::memory_order_relaxed);
            ++outstanding_;
            return true;
        }
        bool can_try_wait() const override { return wire_->can_try_wait(); }
        bool try_wait(Completion& done) override {
            if (!wire_->try_wait(done)) return false;
            retire(done);
            return true;
        }
        Completion wait() override { return retire(wire_->wait()); }
    private:
        Completion retire(Completion done) {
            const auto& s = slots_[done.slot];
            src_->finish_read(s.bytes, s.start, {done.ok, done.ok ? s.bytes : 0});
            --outstanding_;
            return done;
        }
    };

    std::unique_ptr<mollm::RangeReadQueue> open_read_queue(size_t depth) override {
        if (!register_pool_) return {};
        auto queue = wire_->open_read_queue(depth);
        if (!queue) return {};
        return std::make_unique<Queue>(shared_from_this(), std::move(queue), depth);
    }
    std::shared_ptr<RangeTransport> wire_;
    bool register_pool_;
    uint64_t size_;
    std::map<uint64_t, Range> ranges_;
};

int main(int argc, char** argv) try {
    require(argc == 5 || argc >= 9,
            "usage: decode cpu|cuda once|per_read package index|--full [cache_MiB workers tokens repeat [prompt]]");
    const int cache_mib = argc >= 9 ? std::stoi(argv[5]) : 4096;
    const int workers = argc >= 9 ? std::stoi(argv[6]) : 1;
    const int tokens = argc >= 9 ? std::stoi(argv[7]) : 8;
    const int repeat = argc >= 9 ? std::stoi(argv[8]) : 1;
    require(cache_mib > 0 && workers > 0 && tokens > 1 && repeat > 0, "invalid sweep parameters");
    const bool once = std::string(argv[2]) == "once";
    require(once || std::string(argv[2]) == "per_read", "registration mode");
    char scratch{};
    auto link = std::make_shared<Link>();
    const bool dual = std::getenv("MOLLM_ROCE_DUAL") != nullptr;
    link->open("rocep1s0f0", 5, &scratch, 1, false, dual ? 2 : 1);
    link->connect(dual ? 4 : 1);
    std::shared_ptr<Link> second;
    if (dual) {
        second = std::make_shared<Link>();
        second->open("roceP2p1s0f0", 5, &scratch, 1, false, 2);
        second->connect(4);
    }
    uint64_t addr, bytes;
    uint32_t key;
    require(bool(std::cin >> addr >> key >> bytes), "remote MR");
    // The handshake borrowed stdout. From here on give engine diagnostics
    // a normal log stream, keeping a dedicated control descriptor for the peer.
    const int control = dup(STDOUT_FILENO);
    require(control >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "isolate engine stdout");
    std::shared_ptr<mollm::RangeTransport> wire;
    std::shared_ptr<mollm::RoceRangeTransport> striped;
    auto primary = std::shared_ptr<ibv_qp>(link, link->qp);
    if (dual) {
        striped = mollm::make_striped_roce_transport(primary, std::shared_ptr<ibv_qp>(second, second->qp), addr, key, bytes);
        wire = striped;
    } else {
        wire = mollm::make_roce_transport(primary, addr, key, bytes);
    }
    require(bool(wire), "create transport");
    const bool full = std::string(argv[4]) == "--full";
    require(!full || once, "full package uses fixed destination registration");
    std::ifstream index;
    if (!full) index.open(argv[4]);
    auto src = std::make_shared<ExpertRegions>(wire, full ? std::cin : index, once, full);
    CliCommonOptions opts;
    opts.package_path = argv[3];
    opts.sampling.temperature = 0;
    opts.device = std::string(argv[1]) == "cpu" ? Device::CPU : Device::CUDA;
    opts.num_threads = 8;
    opts.n_ctx = 32768;
    opts.expert_cache_mb = cache_mib;
    opts.expert_decode_poll = std::getenv("MOLLM_ROCE_DISABLE_DECODE_POLL") == nullptr;
    opts.expert_io_workers = workers;
    opts.expert_cross_layer_prefetch = false;
    opts.weight_loading = WeightLoadingMode::MMAP;
    auto cfg = make_engine_config(opts);
    cfg.moe_expert_transport = src;
    std::shared_ptr<mollm::DualSourceTransport> mixed;
    std::shared_ptr<mollm::FileRangeTransport> disk;
    if (const char* name = std::getenv("MOLLM_DUAL_SOURCE_GRID")) {
        require(full && once && dual, "dual source requires a full paired package and two QPs");
        // Spark + EPYC calibration for a 2,780,160-byte paired expert; values
        // are local eighths for batches of zero through ten misses.
        const std::map<std::string, std::vector<unsigned>> grids{
            {"whole",  {0,0,0,0,8,8,8,8,8,16,16}},
            {"half",   {0,0,0,4,4,8,8,12,12,16,16}},
            {"eighth", {0,0,1,3,5,8,9,11,13,15,17}},
        };
        auto grid = grids.find(name);
        require(grid != grids.end(), "invalid dual-source split granularity");
        disk = mollm::FileRangeTransport::open(argv[3], mollm::FileReadMode::Direct);
        mixed = mollm::DualSourceTransport::create(src, disk, 2780160, grid->second);
        require(bool(mixed), "cannot create dual-source transport with local direct I/O");
        cfg.moe_expert_transport = mixed;
        std::cerr << "dual_source split_granularity=" << name << " workers=" << workers << '\n';
    }
    const auto accounting = mixed ? cfg.moe_expert_transport : wire;
    size_t probe_bytes = 0;
    const auto registered_start = registered.load(), released_start = released.load();
    {
        LLMEngine engine;
        require(engine.load(cfg), "load full engine");
        const size_t pool_bytes = engine.expert_cache_stats().slot_pool_bytes;
        require(src->pools == 1 && src->pool_bytes == pool_bytes, "range pool registration");
        require(pool_bytes > (size_t(cache_mib) << 20) - (2780160 + (mixed ? 8192 : 0)) &&
                pool_bytes <= (size_t(cache_mib) << 20), "fixed pool capacity");
        Tokenizer tokenizer;
        require(tokenizer.load(engine.config().tokenizer_path, engine.config().chat_template_path,
                               engine.package_metadata().at("architecture")), "load tokenizer");
        GenerationResult result;
        std::string error;
        require(dprintf(control, "loaded\n") > 0, "notify server");
        std::string ready;
        require(bool(std::cin >> ready) && ready == "ready", "server alive after model load");
        require(std::system("ping -q -c2 -i0.2 -M do -s8972 -W2 10.200.0.2 >&2") == 0,
                "post-load jumbo link probe");
        if (dual) require(std::system("ping -q -c2 -i0.2 -M do -s8972 -W2 10.200.0.6 >&2") == 0, "second post-load link probe");
        for (int input = 0; input < std::max(1, argc-9); ++input) {
            auto prompt = tokenizer.apply_chat({{"user", argc > 9 ? argv[9+input] : "Give me a short story"}}, opts.enable_thinking);
            for (int run = 0; run < repeat; ++run) {
                const auto start = accounting->stats();
                engine.reset_expert_cache_stats();
                mollm::TransportStats before_decode;
                std::array<uint64_t, 2> before_paths{};
                mollm::TransportStats before_disk, before_wire;
                uint64_t local_before = 0, splits_before = 0;
                uint64_t queued_before = 0, overlap_before = 0;
                if (!generate_tokens(engine, tokenizer, prompt, tokens, tokenizer.eos_id(), result, error,
                        {}, true, nullptr, -1, [&] {
                            before_decode = accounting->stats();
                            before_wire = wire->stats();
                            if (mixed) {
                                before_disk = disk->stats();
                                local_before = mixed->local_payload_bytes();
                                splits_before = mixed->split_reads();
                            }
                            queued_before = src->queued_reads.load();
                            overlap_before = src->submitted_with_pending.load();
                            if (dual) before_paths = {striped->path_bytes(0), striped->path_bytes(1)};
                            engine.reset_expert_cache_stats();
                        })) {
                    const auto failed = accounting->stats();
                    std::cerr << "generation failed: " << error << " completed=" << failed.completed
                              << " failures=" << failed.failures << " queued_remote=" << src->queued_reads
                              << " remote_bytes=" << wire->stats().transferred_bytes
                              << " local_bytes=" << (disk ? disk->stats().transferred_bytes : 0) << '\n';
                    throw std::runtime_error("generate");
                }
                const auto stats = engine.expert_cache_stats();
                const auto io = accounting->stats().since(before_decode);
                if (full && io.completed && std::getenv("MOLLM_ROCE_STREAM_PROBE"))
                    probe_bytes = io.transferred_bytes / io.completed;
                auto metrics = compute_generation_metrics(prompt.size(), result);
                require((metrics.decode_tokens == tokens - 1 || (full && result.hit_eos)) && io.completed == stats.misses &&
                        io.transferred_bytes == stats.bytes_read && !io.failures && !before_decode.since(start).failures && stats.cross_layer_tasks == 0 &&
                        (mixed || !io.direct_file_bytes) && !io.buffered_file_bytes, "decode accounting");
                const auto first = dual ? striped->path_bytes(0) - before_paths[0] : io.transferred_bytes;
                const auto second_bytes = dual ? striped->path_bytes(1) - before_paths[1] : 0;
                const auto remote_io = wire->stats().since(before_wire);
                const uint64_t local = mixed ? mixed->local_payload_bytes() - local_before : 0;
                require(!remote_io.failures && first + second_bytes == remote_io.transferred_bytes &&
                        remote_io.transferred_bytes + local == io.transferred_bytes, "per-source payload totals");
                if (mixed) {
                    const auto physical = disk->stats().since(before_disk);
                    require(!physical.failures && !physical.buffered_file_bytes &&
                            physical.transferred_bytes == physical.direct_file_bytes &&
                            physical.direct_file_bytes == io.direct_file_bytes && physical.direct_file_bytes >= local, "dual-source direct I/O accounting");
                    std::cerr << "dual_read remote_payload=" << remote_io.transferred_bytes
                              << " nvme_payload=" << local << " nvme_direct=" << physical.direct_file_bytes
                              << " split_experts=" << mixed->split_reads()-splits_before << '\n';
                }
                std::cerr << "read_bw paths=" << (dual ? 2 : 1) << " active_ns=" << io.active_ns
                          << " primary_bytes=" << first
                          << " secondary_bytes=" << second_bytes
                          << " queue_reads=" << src->queued_reads.load() - queued_before
                          << " submitted_with_pending=" << src->submitted_with_pending.load() - overlap_before << '\n';
                std::cerr << "tokens=";
                for (int id : result.token_ids) std::cerr << id << ',';
                std::cerr << "\nresult," << argv[1] << ',' << argv[2] << ',' << metrics.decode_tps << ','
                          << result.decode_ms << ',' << io.completed << ',' << io.transferred_bytes << ','
                          << pool_bytes << ',' << before_decode.since(start).completed << '\n';
            }
        }
    }
    if (mixed) {
        require(src->queued_reads.load() == wire->stats().completed && src->queued_reads > 0,
                "dual-source inference requires queued remote reads");
        std::cerr << "dual_session nvme_direct=" << disk->stats().direct_file_bytes
                  << " nvme_buffered=" << disk->stats().buffered_file_bytes << '\n';
    }
    const auto mr_count = registered.load() - registered_start;
    require(mr_count == (once ? (dual ? 2u : 1u) : wire->stats().completed * (dual ? 2u : 1u)) &&
            released.load() - released_start == mr_count, "MR lifetime and hot-path registration count");
    std::cerr << "registrations=" << mr_count << " deregistrations=" << released.load()-released_start << '\n';
    if (full && std::getenv("MOLLM_CHECK_EXPERT_EDGES")) src->check_edges(argv[3]);
    if (probe_bytes) src->measure_continuous(argv[3], probe_bytes, dual ? 2 : 1);
    require(dprintf(control, "done\n") > 0, "notify server");
    close(control);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
