#include "examples/cli_common.h"
#include "storage/roce_range_transport.h"
#include "probe_link.h"
#include <fstream>
#include <map>
#include <atomic>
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
class ExpertRegions final : public mollm::RangeTransport {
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
        std::cerr << "checked_region_edges=" << 2 * ranges_.size() << '\n';
    }
    unsigned pools = 0;
    size_t pool_bytes = 0;
private:
    struct Range { uint64_t bytes, packed; };
    ReadResult do_read(uint64_t offset, void* dst, size_t n) override {
        auto pos = ranges_.upper_bound(offset);
        if (pos != ranges_.begin()) {
            --pos;
            const auto delta = offset - pos->first;
            if (delta <= pos->second.bytes && n <= pos->second.bytes - delta &&
                wire_->read(pos->second.packed + delta, dst, n)) return {true, n};
        }
        std::cerr << "failed expert offset=" << offset << " bytes=" << n << '\n';
        return {false, 0};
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
    link->open("rocep1s0f0", 5, &scratch, 1, false);
    link->connect();
    uint64_t addr, bytes;
    uint32_t key;
    require(bool(std::cin >> addr >> key >> bytes), "remote MR");
    // The handshake borrowed stdout. From here on give engine diagnostics
    // a normal log stream, keeping a dedicated control descriptor for the peer.
    const int control = dup(STDOUT_FILENO);
    require(control >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "isolate engine stdout");
    auto wire = mollm::make_roce_transport(std::shared_ptr<ibv_qp>(link, link->qp), addr, key, bytes);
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
    opts.ssd_cache_mb = cache_mib;
    opts.ssd_io_workers = workers;
    opts.ssd_cross_layer_prefetch = false;
    opts.weight_loading = WeightLoadingMode::MMAP;
    auto cfg = make_engine_config(opts);
    cfg.moe_expert_transport = src;
    const auto registered_start = registered.load(), released_start = released.load();
    {
        LLMEngine engine;
        require(engine.load(cfg), "load full engine");
        const size_t pool_bytes = engine.moe_ssd_stats().slot_pool_bytes;
        require(src->pools == 1 && src->pool_bytes == pool_bytes, "range pool registration");
        require(pool_bytes > (size_t(cache_mib) << 20) - 2780160 &&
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
        for (int input = 0; input < std::max(1, argc-9); ++input) {
            auto prompt = tokenizer.apply_chat({{"user", argc > 9 ? argv[9+input] : "Give me a short story"}}, opts.enable_thinking);
            for (int run = 0; run < repeat; ++run) {
                const auto start = wire->stats();
                engine.reset_moe_ssd_stats();
                mollm::TransportStats before_decode;
                require(generate_tokens(engine, tokenizer, prompt, tokens, tokenizer.eos_id(), result, error,
                        {}, true, nullptr, -1, [&] {
                            before_decode = wire->stats();
                            engine.reset_moe_ssd_stats();
                        }), "generate");
                const auto stats = engine.moe_ssd_stats();
                const auto io = wire->stats().since(before_decode);
                auto metrics = compute_generation_metrics(prompt.size(), result);
                require((metrics.decode_tokens == tokens - 1 || (full && result.hit_eos)) && io.completed == stats.misses &&
                        io.transferred_bytes == stats.bytes_read && !io.failures && !before_decode.since(start).failures && stats.cross_layer_tasks == 0 &&
                        !io.direct_file_bytes && !io.buffered_file_bytes, "decode accounting");
                std::cerr << "tokens=";
                for (int id : result.token_ids) std::cerr << id << ',';
                std::cerr << "\nresult," << argv[1] << ',' << argv[2] << ',' << metrics.decode_tps << ','
                          << result.decode_ms << ',' << io.completed << ',' << io.transferred_bytes << ','
                          << pool_bytes << ',' << before_decode.since(start).completed << '\n';
            }
        }
    }
    const auto mr_count = registered.load() - registered_start;
    require(mr_count == (once ? 1 : wire->stats().completed) &&
            released.load() - released_start == mr_count, "MR lifetime and hot-path registration count");
    std::cerr << "registrations=" << mr_count << " deregistrations=" << released.load()-released_start << '\n';
    if (full && std::getenv("MOLLM_CHECK_EXPERT_EDGES")) src->check_edges(argv[3]);
    require(dprintf(control, "done\n") > 0, "notify server");
    close(control);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
