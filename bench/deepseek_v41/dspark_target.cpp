#include "engine/engine.h"
#include "storage/range_transport.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {
template <typename T>
void write(std::ofstream& output, const T& value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

int next_token(LLMEngine& engine, const Tensor& hidden) {
    if (!hidden.data) return -1;
    const auto logits = engine.run_lmhead_raw(hidden, int(hidden.shape[1]));
    return logits.empty() ? -1 : int(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

void write_io(std::ofstream& output, const MoeExpertCache::Stats& before,
              const MoeExpertCache::Stats& after) {
    write(output, after.misses - before.misses);
    write(output, after.bytes_read - before.bytes_read);
    write(output, after.transport.transferred_bytes - before.transport.transferred_bytes);
    write(output, after.transport.direct_file_bytes - before.transport.direct_file_bytes);
    write(output, after.transport.buffered_file_bytes - before.transport.buffered_file_bytes);
}

void send_state(std::ofstream& output, int start, const LLMEngine::DsparkVerification& result,
                const MoeExpertCache::Stats& before = {}, const MoeExpertCache::Stats& after = {}) {
    write(output, int32_t(start));
    write(output, int32_t(result.committed));
    write(output, int32_t(result.next_token));
    write(output, int32_t(result.target_state.shape[0]));
    write(output, result.verify_ms);
    write(output, result.rollback_ms);
    write(output, uint64_t(result.checkpoint_bytes));
    write(output, int32_t(result.restored_prefix));
    write_io(output, before, after);
    output.write(static_cast<const char*>(result.target_state.data), result.target_state.nbytes());
    output.flush();
}

bool read_prompt(std::istream& input, size_t context, std::vector<int>& tokens) {
    for (std::string word; input >> word;) {
        int id;
        const auto parsed = std::from_chars(word.data(), word.data() + word.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != word.data() + word.size() ||
            id < 0 || id >= 129280 || tokens.size() + 1 >= context) return false;
        tokens.push_back(id);
    }
    return input.eof() && tokens.size() >= 2;
}

bool read_layers(std::string_view value, std::vector<int>& layers) {
    if (!layers.empty()) return false;
    for (;;) {
        const auto comma = value.find(',');
        const auto item = value.substr(0, comma);
        if (item.empty()) return false;
        int layer;
        const auto result = std::from_chars(item.data(), item.data() + item.size(), layer);
        if (result.ec != std::errc{} || result.ptr != item.data() + item.size() ||
            layer < 0 || (!layers.empty() && layer <= layers.back())) return false;
        layers.push_back(layer);
        if (comma == std::string_view::npos) return true;
        value.remove_prefix(comma + 1);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 6 || argc > 9) {
        std::cerr << "usage: dspark_target PACKAGE PROMPT.txt|- N_CTX CACHE_GIB RESPONSE_PIPE "
                     "[EXPERT_PACKAGE] [--dspark-layers=LAYER,...] [--ssd-mxfp4-aio]\n";
        return 1;
    }
    EngineConfig config;
    config.package_path = argv[1];
    config.device = Device::CUDA;
    config.device_fallback = DeviceFallbackPolicy::REQUIRE_REQUESTED;
    config.n_ctx = std::stoi(argv[3]);
    config.num_threads = 16;
    const int cache_gib = std::stoi(argv[4]);
    if (config.n_ctx < 1 || cache_gib < 1 || size_t(cache_gib) > (std::numeric_limits<size_t>::max() >> 30))
        return 1;
    config.expert_cache_bytes = size_t(cache_gib) << 30;
    config.weight_loading = WeightLoadingMode::MMAP;
    config.lock_dense_weights = false;
    config.expert_cache_cross_layer_prefetch = false;
    constexpr std::string_view layer_prefix = "--dspark-layers=";
    for (int i = 6; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option.substr(0, layer_prefix.size()) == layer_prefix) {
            if (!read_layers(option.substr(layer_prefix.size()), config.dspark_target_layers)) {
                std::cerr << "DSpark: expected unique target layers in increasing order\n";
                return 1;
            }
        } else if (option == "--ssd-mxfp4-aio") {
            config.ssd_mxfp4_aio = true;
        } else {
            if (config.moe_expert_transport) return 1;
            config.moe_expert_transport = mollm::FileRangeTransport::open(argv[i], mollm::FileReadMode::Direct);
            if (!config.moe_expert_transport) return 1;
        }
    }
    std::vector<int> prompt;
    if (std::string_view(argv[2]) != "-") {
        std::ifstream input(argv[2]);
        if (!read_prompt(input, size_t(config.n_ctx), prompt)) return 2;
    }

    LLMEngine engine;
    if (!engine.load(config)) return 3;
    std::ofstream output(argv[5], std::ios::binary);
    if (!output) return 4;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream request(line);
        std::string command;
        request >> command;
        if (command == "quit") break;
        if (command == "baseline") {
            int length;
            if (prompt.empty() || !(request >> length) || length < 1 ||
                size_t(length) > size_t(config.n_ctx) - prompt.size()) return 5;
            engine.reset();
            int token = next_token(engine, engine.prefill_hidden(prompt));
            std::vector<int32_t> ids{token};
            const auto before = engine.expert_cache_stats();
            const auto start = std::chrono::steady_clock::now();
            while (token >= 0 && ids.size() < size_t(length)) {
                token = next_token(engine, engine.decode_hidden(token));
                ids.push_back(token);
            }
            if (token < 0) return 6;
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            write(output, ms);
            write_io(output, before, engine.expert_cache_stats());
            output.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(int32_t));
            output.flush();
        } else if (command == "seed") {
            std::vector<int> inline_prompt;
            request >> std::ws;
            if (!request.eof() && !read_prompt(request, size_t(config.n_ctx), inline_prompt)) return 2;
            const auto& seed_prompt = inline_prompt.empty() ? prompt : inline_prompt;
            if (seed_prompt.empty()) return 2;
            engine.reset();
            LLMEngine::DsparkVerification result;
            result.next_token = next_token(engine, engine.prefill_hidden(seed_prompt, nullptr, nullptr, &result.target_state));
            if (result.next_token < 0 || !result.target_state.data) return 7;
            result.committed = int(seed_prompt.size());
            send_state(output, 0, result);
        } else if (command == "verify" || command == "verify-serial-host" || command == "verify-batch" ||
                   command == "verify-batch-prefix" || command == "verify-batch-moe" ||
                   command == "verify-batch-router" || command == "verify-batch-experts" ||
                   command == "verify-batch-experts-ready" || command == "verify-batch-layer-ready") {
            std::vector<int> block;
            for (int id; request >> id;) block.push_back(id);
            if (!request.eof() || block.empty() || block.size() > 6) return 8;
            const int start = engine.past_len();
            LLMEngine::DsparkVerification result;
            const auto before = engine.expert_cache_stats();
            auto moe = V41MoeVerification::PerToken;
            if (command == "verify-batch-moe") moe = V41MoeVerification::Batch;
            if (command == "verify-batch-router") moe = V41MoeVerification::SharedRouter;
            if (command == "verify-batch-experts") moe = V41MoeVerification::PairedExperts;
            if (command == "verify-batch-experts-ready") moe = V41MoeVerification::ReadyExperts;
            if (command == "verify-batch-layer-ready") moe = V41MoeVerification::LayerReadyExperts;
            const bool restore_prefix = command == "verify-batch-prefix" || moe != V41MoeVerification::PerToken;
            const bool serial = command == "verify" || command == "verify-serial-host";
            if (!engine.verify_dspark_greedy(block, result, !serial,
                                            restore_prefix, moe, command != "verify-serial-host")) return 9;
            if (!result.target_state.data || result.target_state.shape[1] != result.committed ||
                engine.past_len() != start + result.committed) return 10;
            send_state(output, start, result, before, engine.expert_cache_stats());
        } else {
            return 11;
        }
        if (!output) return 12;
    }
}
