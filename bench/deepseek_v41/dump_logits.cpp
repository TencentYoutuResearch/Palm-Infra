#include "engine/engine.h"
#include "runtime/trace.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: dump_v41_logits PACKAGE cpu|cuda TOKENS.txt PREFILL_COUNT OUTPUT.f32\n";
        return 1;
    }
    std::ifstream input(argv[3]);
    std::vector<int> tokens;
    for (int id; input >> id;) tokens.push_back(id);
    const int prefill = std::stoi(argv[4]);
    const std::string_view device = argv[2];
    if (!input.eof() || prefill <= 0 || size_t(prefill) > tokens.size() ||
        (device != "cpu" && device != "cuda") ||
        std::any_of(tokens.begin(), tokens.end(), [](int id) { return id < 0 || id >= 129280; }))
        return 1;

    // Replay the same tokens to measure with a warm expert cache. A later
    // pass can also write logits to check the warm execution path itself.
    const char* pass_count = std::getenv("MOLLM_V41_PASSES");
    const int passes = pass_count && *pass_count ? std::atoi(pass_count) : 1;
    const char* logit_pass = std::getenv("MOLLM_V41_LOGITS_PASS");
    const int write_pass = logit_pass && *logit_pass ? std::atoi(logit_pass) : 1;
    if (passes < 1 || write_pass < 1 || write_pass > passes) return 1;

    EngineConfig cfg;
    cfg.package_path = argv[1];
    cfg.device = device == "cuda" ? Device::CUDA : Device::CPU;
    // MOLLM_V41_CACHE_GIB sizes the expert cache (default 32). The model has
    // 269 GiB of routed experts, so the cache decides how much of a run is I/O.
    const char* cache_gib = std::getenv("MOLLM_V41_CACHE_GIB");
    const long cache_size = cache_gib && *cache_gib ? std::atol(cache_gib) : 32;
    if (cache_size < 1 || cache_size > 1024) return 1;
    cfg.expert_cache_bytes = size_t(cache_size) << 30;
    cfg.n_ctx = 1024;
    cfg.num_threads = 16;
    cfg.weight_loading = WeightLoadingMode::MMAP;
    cfg.expert_cache_cross_layer_prefetch = false;
    cfg.lock_dense_weights = false;
    cfg.mtp_draft_tokens = 0;
    LLMEngine engine;
    if (!engine.load(cfg)) return 1;
    // MOLLM_TRACE_FILE=path records a Chrome trace of the prefill and decode steps.
    const char* trace_path = std::getenv("MOLLM_TRACE_FILE");
    if (trace_path && *trace_path) mollm_trace::start(trace_path);
    std::ofstream output(argv[5], std::ios::binary);
    const char* state_path = std::getenv("MOLLM_V41_DSPARK_STATES");
    std::ofstream state_file;
    if (state_path && *state_path) {
        state_file.open(state_path, std::ios::binary);
        if (!state_file) return 1;
    }
    Tensor draft_state;
    bool write_logits = true;
    auto forward = [&](const Tensor& hidden, size_t position, auto start) {
        if (!hidden.data) return false;
        std::vector<float> logits;
        {
            mollm_trace::ScopedEvent head("compute", "lm_head");
            logits = engine.run_lmhead_raw(hidden, static_cast<int>(hidden.shape[1]));
        }
        if (logits.size() != 129280 ||
            std::any_of(logits.begin(), logits.end(), [](float value) { return !std::isfinite(value); }))
            return false;
        if (write_logits)
            output.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
        if (write_logits && state_file.is_open()) {
            if (!draft_state.data || draft_state.prec != Precision::FP32) return false;
            state_file.write(static_cast<const char*>(draft_state.data), draft_state.nbytes());
            if (!state_file) return false;
        }
        std::cout << "position=" << position << " top1="
                  << (std::max_element(logits.begin(), logits.end()) - logits.begin())
                  << " ms=" << ms.count() << '\n' << std::flush;
        return bool(output);
    };
    for (int pass = 0; pass < passes; ++pass) {
        if (pass) {
            engine.reset();
            std::cout << "pass=" << pass + 1 << '\n';
        }
        write_logits = pass + 1 == write_pass;
        engine.reset_expert_cache_stats();
        Tensor* state = write_logits && state_file.is_open() ? &draft_state : nullptr;
        const auto start = std::chrono::steady_clock::now();
        {
            mollm_trace::ScopedEvent phase("bench", "prefill");
            auto hidden = engine.prefill_hidden(std::vector<int>(tokens.begin(), tokens.begin() + prefill),
                                               nullptr, nullptr, state);
            if (!forward(hidden, prefill - 1, start)) return 1;
        }
        for (size_t position = prefill; position < tokens.size(); ++position) {
            mollm_trace::ScopedEvent phase("bench", "decode");
            const auto begin = std::chrono::steady_clock::now();
            if (!forward(engine.decode_hidden(tokens[position], state), position, begin)) return 1;
        }
        // A pass with misses=0 and evictions=0 ran entirely on cached experts,
        // so its timings are compute only.
        const auto stats = engine.expert_cache_stats();
        std::cout << "pass " << pass + 1 << " expert cache: hits=" << stats.hits << " misses=" << stats.misses
                  << " evictions=" << stats.evictions << " read_gib=" << double(stats.bytes_read) / (1 << 30)
                  << (stats.misses || stats.evictions ? "" : " (all hit)") << '\n';
    }
    if (mollm_trace::enabled()) mollm_trace::write();
}
