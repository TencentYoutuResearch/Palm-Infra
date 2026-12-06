#include "engine/engine.h"
#include "engine/tokenizer.h"
#include "runtime/threading.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string package_path;
    std::string text;
    std::string text_file;
    int max_tokens = 256;
    int chunk_size = 256;
    int n_ctx = 4096;
    int threads = default_worker_threads();
    WeightLoadingMode weight_loading = WeightLoadingMode::RESIDENT;
    int expert_cache_mb = 0;
    int expert_io_workers = 8;
    std::string trace_path;
    std::string token_loss_path;
    std::string qsa_companion_dir;
    bool prepend_bos = false;
    bool tokenize_only = false;
    bool apply_chat_template = false;
    bool decode_token_by_token = false;
    int decode_after_prefill = 0;
    bool metal_ssd_full = false;
    bool require_native = false;
    bool offload_ple = false;
    bool cuda_prefill_reclaim = false;
    bool cuda_prefill_logical_batch = false;
    Device device = Device::CPU;
};

bool parse_int(const char* text, int& out) {
    if (!text || !*text) return false;
    char* end = nullptr;
    long value = std::strtol(text, &end, 10);
    if (!end || *end != '\0') return false;
    out = (int)value;
    return true;
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign((std::istreambuf_iterator<char>(f)),
               std::istreambuf_iterator<char>());
    return true;
}

void print_usage(const char* argv0) {
    std::printf("Usage: %s --package <file.mollm> (--text <text> | --text-file <path>) [options]\n", argv0);
    std::printf("Options:\n");
    std::printf("  --max-tokens <int>    Token cap after tokenization (default 256; 0 = no cap)\n");
    std::printf("  --chunk-size <int>    Prefill chunk size for CE passes (default 256)\n");
    std::printf("  --n-ctx <int>         Context size (default 4096)\n");
    std::printf("  --threads <int>       Worker threads (default: auto, %d here)\n",
                default_worker_threads());
    std::printf("  --device <cpu|metal|cuda>  Compute backend (default: cpu)\n");
    std::printf("  --require-native       Reject accelerator operator fallback\n");
    std::printf("  --qsa-companion <dir>  CUDA QSA weight bundle; context<=262144; memory-dependent\n");
    std::printf("  --mmap                Use mmap-backed package weights (default: resident)\n");
    std::printf("  --offload-ple         Resident experts/dense weights with pageable PLE tables\n");
    std::printf("  --cuda-prefill-reclaim  CUDA resident+PLE temporary reclamation; ctx<=4096, chunk<=1024, requires MOLLM_CUDA_HOST_HEADROOM_MB>=24576\n");
    std::printf("  --cuda-prefill-logical-batch  Experimental Qwen3.8 batching; requires reclaim, context independent of chunk<=2048\n");
    std::printf("  --expert-cache-mb <int>  MoE expert cache capacity\n");
    std::printf("  --expert-io-workers <int>  Expert read concurrency: queue depth or workers (default: 8)\n");
    std::printf("  --metal-ssd-full      Experimental full-Metal SSD decode\n");
    std::printf("  --trace <path.json>     Write Chrome Trace / Perfetto timing data\n");
    std::printf("  --dump-token-loss <path.csv>  Write position,target,CE rows\n");
    std::printf("  --prepend-bos         Prepend tokenizer BOS before scoring\n");
    std::printf("  --decode-token-by-token  Score through decode_hidden after the first token\n");
    std::printf("  --decode-after-prefill <int>  Prefill this many tokens, then score through decode_hidden\n");
    std::printf("  --tokenize-only       Read tokenizer/template only; no model weights or backend; print token ids and exit\n");
    std::printf("  --apply-chat-template Wrap text as one user turn before tokenization\n");
}

bool parse_args(int argc, char** argv, Options& opts, std::string& error) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto require_value = [&](const char* flag, const char*& value) -> bool {
            if (i + 1 >= argc) {
                error = std::string("missing value for ") + flag;
                return false;
            }
            value = argv[++i];
            return true;
        };

        const char* value = nullptr;
        if (arg == "--help" || arg == "-h") {
            error = "help";
            return false;
        } else if (arg == "--package") {
            if (!require_value("--package", value)) return false;
            opts.package_path = value;
        } else if (arg == "--text") {
            if (!require_value("--text", value)) return false;
            opts.text = value;
        } else if (arg == "--text-file") {
            if (!require_value("--text-file", value)) return false;
            opts.text_file = value;
        } else if (arg == "--max-tokens") {
            if (!require_value("--max-tokens", value)) return false;
            if (!parse_int(value, opts.max_tokens) || opts.max_tokens < 0) {
                error = "invalid value for --max-tokens";
                return false;
            }
        } else if (arg == "--chunk-size") {
            if (!require_value("--chunk-size", value)) return false;
            if (!parse_int(value, opts.chunk_size) || opts.chunk_size < 1) {
                error = "invalid value for --chunk-size";
                return false;
            }
        } else if (arg == "--n-ctx") {
            if (!require_value("--n-ctx", value)) return false;
            if (!parse_int(value, opts.n_ctx) || opts.n_ctx < 2) {
                error = "invalid value for --n-ctx";
                return false;
            }
        } else if (arg == "--threads") {
            if (!require_value("--threads", value)) return false;
            if (!parse_int(value, opts.threads) || opts.threads < 1) {
                error = "invalid value for --threads";
                return false;
            }
        } else if (arg == "--device") {
            if (i + 1 >= argc) { error = "--device requires a value"; return false; }
            std::string dev = argv[++i];
            if (dev == "cpu") opts.device = Device::CPU;
            else if (dev == "metal") {
                opts.device = Device::METAL;
            } else if (dev == "cuda") {
                opts.device = Device::CUDA;
            } else { error = std::string("unknown --device '") + dev + "' (cpu|metal|cuda)"; return false; }
        } else if (arg == "--qsa-companion") {
            if (!require_value("--qsa-companion", value)) return false;
            opts.qsa_companion_dir = value;
            if (opts.qsa_companion_dir.empty()) {
                error = "--qsa-companion directory must not be empty";
                return false;
            }
        } else if (arg == "--require-native") {
            opts.require_native = true;
        } else if (arg == "--mmap") {
            opts.weight_loading = WeightLoadingMode::MMAP;
        } else if (arg == "--offload-ple") {
            opts.offload_ple = true;
        } else if (arg == "--cuda-prefill-reclaim") {
            opts.cuda_prefill_reclaim = true;
        } else if (arg == "--cuda-prefill-logical-batch") {
            opts.cuda_prefill_logical_batch = true;
        } else if (arg == "--expert-cache-mb") {
            if (!require_value("--expert-cache-mb", value)) return false;
            if (!parse_int(value, opts.expert_cache_mb) || opts.expert_cache_mb < 1) {
                error = "invalid value for --expert-cache-mb";
                return false;
            }
        } else if (arg == "--expert-io-workers") {
            if (!require_value("--expert-io-workers", value)) return false;
            if (!parse_int(value, opts.expert_io_workers) || opts.expert_io_workers < 1) {
                error = "invalid value for --expert-io-workers";
                return false;
            }
        } else if (arg == "--metal-ssd-full") {
            opts.metal_ssd_full = true;
        } else if (arg == "--trace") {
            if (!require_value("--trace", value)) return false;
            opts.trace_path = value;
            if (opts.trace_path.empty()) {
                error = "--trace path must not be empty";
                return false;
            }
        } else if (arg == "--dump-token-loss") {
            if (!require_value("--dump-token-loss", value)) return false;
            opts.token_loss_path = value;
            if (opts.token_loss_path.empty()) {
                error = "--dump-token-loss path must not be empty";
                return false;
            }
        } else if (arg == "--prepend-bos") {
            opts.prepend_bos = true;
        } else if (arg == "--decode-token-by-token") {
            opts.decode_token_by_token = true;
        } else if (arg == "--decode-after-prefill") {
            if (!require_value("--decode-after-prefill", value)) return false;
            if (!parse_int(value, opts.decode_after_prefill) || opts.decode_after_prefill < 1) {
                error = "invalid value for --decode-after-prefill";
                return false;
            }
        } else if (arg == "--tokenize-only") {
            opts.tokenize_only = true;
        } else if (arg == "--apply-chat-template") {
            opts.apply_chat_template = true;
        } else {
            error = std::string("unknown argument: ") + arg;
            return false;
        }
    }

    if (opts.package_path.empty()) {
        error = "missing required --package";
        return false;
    }
    if (opts.text.empty() && opts.text_file.empty()) {
        error = "missing --text or --text-file";
        return false;
    }
    if (!opts.text.empty() && !opts.text_file.empty()) {
        error = "use only one of --text or --text-file";
        return false;
    }
    if (opts.decode_token_by_token && opts.decode_after_prefill) {
        error = "use only one of --decode-token-by-token or --decode-after-prefill";
        return false;
    }
    if (opts.require_native && opts.device == Device::CPU) {
        error = "--require-native requires an accelerator device";
        return false;
    }
    if (!opts.qsa_companion_dir.empty() &&
        (opts.device != Device::CUDA || opts.n_ctx < 1 || opts.n_ctx > mollm_qsa::max_context)) {
        error = "--qsa-companion requires CUDA text, ctx1..262144";
        return false;
    }
    if(opts.cuda_prefill_logical_batch&&
        (opts.device!=Device::CUDA||!opts.offload_ple||!opts.cuda_prefill_reclaim||
         opts.weight_loading!=WeightLoadingMode::RESIDENT||opts.expert_cache_mb||
         opts.n_ctx<1||opts.chunk_size>2048||opts.decode_after_prefill>2048)) {
        error="--cuda-prefill-logical-batch requires bounded CUDA resident+offload-PLE+reclaim, positive context, chunk/prefix<=2048";
        return false;
    }
    // Tokenization uses only package tokenizer sections. Defer build capability
    // checks until all options are parsed so --tokenize-only is order independent.
    if (!opts.tokenize_only) {
#ifndef MOLLM_METAL
        if (opts.device == Device::METAL) {
            error = "--device metal requires a build with -DMOLLM_METAL=ON"; return false;
        }
#endif
#ifndef MOLLM_CUDA
        if (opts.device == Device::CUDA) {
            error = "--device cuda requires a build with -DMOLLM_CUDA=ON"; return false;
        }
#endif
    }
    return true;
}

struct ScoringStep {
    int count;
    bool decode;
};

ScoringStep scoring_step(const Options& opts, int offset, int remaining) {
    const bool decode = offset > 0 && (opts.decode_token_by_token || opts.decode_after_prefill);
    const int requested = decode || opts.decode_token_by_token ? 1 :
        opts.decode_after_prefill ? opts.decode_after_prefill : opts.chunk_size;
    return {std::min(requested, remaining), decode};
}

float cross_entropy_for_target(const float* logits, int vocab, int target, bool& finite) {
    if (target < 0 || target >= vocab) {
        finite = false;
        return 0.0f;
    }

    float max_logit = logits[0];
    for (int i = 0; i < vocab; i++) {
        if (!std::isfinite(logits[i])) finite = false;
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    double sum_exp = 0.0;
    for (int i = 0; i < vocab; i++) {
        sum_exp += std::exp((double)logits[i] - (double)max_logit);
    }
    return (float)((double)max_logit + std::log(sum_exp) - (double)logits[target]);
}

std::vector<int> tokenize_text(const Options& opts,const Tokenizer& tokenizer,const std::string& text) {
    auto ids=opts.apply_chat_template?tokenizer.apply_chat(text):tokenizer.encode(text);
    if(opts.prepend_bos&&tokenizer.bos_id()>=0)ids.insert(ids.begin(),tokenizer.bos_id());
    if(opts.max_tokens>0&&ids.size()>size_t(opts.max_tokens))ids.resize(opts.max_tokens);
    return ids;
}

} // namespace

int main(int argc, char** argv) {
    Options opts;
    std::string error;
    if (!parse_args(argc, argv, opts, error)) {
        if (error != "help") std::fprintf(stderr, "ppl: %s\n", error.c_str());
        print_usage(argv[0]);
        return error == "help" ? 0 : 1;
    }

    std::string text = opts.text;
    if (!opts.text_file.empty() && !read_file(opts.text_file, text)) {
        std::fprintf(stderr, "ppl: failed to read %s\n", opts.text_file.c_str());
        return 1;
    }

    if(opts.tokenize_only) {
        Tokenizer tokenizer;
        if(!tokenizer.load_package(opts.package_path)) {
            std::fprintf(stderr,"ppl: failed to load package tokenizer\n");return 1;
        }
        const auto ids=tokenize_text(opts,tokenizer,text);
        std::printf("tokens=%zu\ntoken_ids=",ids.size());
        for(size_t i=0;i<ids.size();++i)std::printf("%s%d",i?",":"",ids[i]);
        std::printf("\n");return 0;
    }

    LLMEngine engine;
    EngineConfig cfg;
    cfg.package_path = opts.package_path;
    cfg.n_ctx = opts.n_ctx;
    cfg.num_threads = opts.threads;
    cfg.sampling.temperature = 0.0f;
    cfg.weight_loading = opts.weight_loading;
    cfg.offload_ple = opts.offload_ple;
    cfg.qsa_companion_dir = opts.qsa_companion_dir;
    cfg.cuda_prefill_reclaim = opts.cuda_prefill_reclaim;
    cfg.cuda_prefill_logical_batch = opts.cuda_prefill_logical_batch;
    if (opts.cuda_prefill_reclaim && opts.chunk_size > (opts.cuda_prefill_logical_batch?2048:1024)) {
        std::fprintf(stderr, "ppl: --cuda-prefill-reclaim requires chunk<=1024\n");
        return 1;
    }
    cfg.expert_cache_bytes = static_cast<size_t>(opts.expert_cache_mb) * 1024 * 1024;
    cfg.expert_cache_io_workers = opts.expert_io_workers;
    cfg.metal_ssd_full = opts.metal_ssd_full;
    cfg.trace_path = opts.trace_path;
    cfg.device = opts.device;
    cfg.device_fallback = opts.device == Device::CPU
        ? DeviceFallbackPolicy::ALLOW_CPU
        : DeviceFallbackPolicy::REQUIRE_REQUESTED;
    cfg.operator_fallback = opts.require_native
        ? OperatorFallbackPolicy::REQUIRE_NATIVE
        : OperatorFallbackPolicy::ALLOW_REFERENCE;
    if (!engine.load(cfg)) {
        std::fprintf(stderr, "ppl: failed to load package\n");
        return 1;
    }
    if (engine.config().tokenizer_path.empty()) {
        std::fprintf(stderr, "ppl: package did not expose a tokenizer\n");
        return 1;
    }

    Tokenizer tokenizer;
    const auto architecture_it =
        engine.package_metadata().find("architecture");
    const std::string architecture =
        architecture_it != engine.package_metadata().end()
            ? architecture_it->second
            : std::string();
    if (!tokenizer.load(engine.config().tokenizer_path,
                        engine.config().chat_template_path, architecture)) {
        std::fprintf(stderr, "ppl: failed to load tokenizer\n");
        return 1;
    }
    const auto rwkv_template =
        engine.package_metadata().find("rwkv_chat_template");
    if (rwkv_template != engine.package_metadata().end() &&
        rwkv_template->second == "rwkv_legacy") {
        tokenizer.set_rwkv_legacy_chat_template(true);
    }

    std::vector<int> token_ids=tokenize_text(opts,tokenizer,text);
    if ((int)token_ids.size() < 2) {
        std::fprintf(stderr, "ppl: need at least 2 tokens after tokenization\n");
        return 1;
    }
    if ((int)token_ids.size() > opts.n_ctx) {
        std::fprintf(stderr, "ppl: tokens=%zu exceeds n_ctx=%d\n",
                     token_ids.size(), opts.n_ctx);
        return 1;
    }
    engine.reset();
    const int n_tokens = (int)token_ids.size();
    int n_targets = 0;
    int chunks = 0;
    bool finite = true;
    double total_ce = 0.0;
    const int scoring_chunk_size =
        opts.decode_after_prefill ? opts.decode_after_prefill :
        opts.decode_token_by_token ? 1 : opts.chunk_size;
    std::ofstream token_loss;
    if (!opts.token_loss_path.empty()) {
        token_loss.open(opts.token_loss_path);
        if (!token_loss) {
            std::fprintf(stderr, "ppl: failed to open %s\n",
                         opts.token_loss_path.c_str());
            return 1;
        }
        token_loss << std::setprecision(std::numeric_limits<double>::max_digits10);
        token_loss << "position,target,ce\n";
    }

    auto start = std::chrono::steady_clock::now();
    for (int offset = 0; offset < n_tokens - 1;) {
        const auto step = scoring_step(opts, offset, n_tokens - offset);
        int chunk = step.count;
        std::vector<int> chunk_ids(token_ids.begin() + offset,
                                   token_ids.begin() + offset + chunk);

        Tensor hidden;
        if (step.decode)
            hidden = engine.decode_hidden(chunk_ids[0]);
        else
            hidden = engine.prefill_hidden(chunk_ids);
        if (!hidden.data) {
            std::fprintf(stderr, "ppl: prefill_hidden failed at offset %d\n", offset);
            return 1;
        }

        std::vector<float> logits = engine.run_lmhead_raw(
            hidden, chunk, /*all_positions=*/true);
        if (logits.empty()) {
            std::fprintf(stderr, "ppl: lm_head failed at offset %d\n", offset);
            return 1;
        }

        int vocab = (int)logits.size() / chunk;
        if (vocab <= 0 || (int)logits.size() != vocab * chunk) {
            std::fprintf(stderr, "ppl: invalid logits shape at offset %d\n", offset);
            return 1;
        }

        for (int pos = 0; pos < chunk; pos++) {
            int global_pos = offset + pos;
            int target_pos = global_pos + 1;
            if (target_pos >= n_tokens) break;
            const float* p = logits.data() + pos * vocab;
            const float token_ce =
                cross_entropy_for_target(p, vocab, token_ids[target_pos], finite);
            total_ce += token_ce;
            if (token_loss)
                token_loss << global_pos << ',' << token_ids[target_pos] << ','
                           << token_ce << '\n';
            n_targets++;
        }
        chunks++;
        offset += chunk;
    }
    auto end = std::chrono::steady_clock::now();

    if (n_targets <= 0) {
        std::fprintf(stderr, "ppl: no targets scored\n");
        return 1;
    }

    double ce = total_ce / n_targets;
    double ppl = std::exp(ce);
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::printf("package=%s\n", opts.package_path.c_str());
    std::printf("threads=%d\n", opts.threads);
    std::printf("tokens=%d\n", n_tokens);
    std::printf("targets=%d\n", n_targets);
    std::printf("chunks=%d\n", chunks);
    std::printf("chunk_size=%d\n", scoring_chunk_size);
    std::printf("decode_token_by_token=%s\n",
                opts.decode_token_by_token ? "true" : "false");
    std::printf("decode_after_prefill=%d\n", opts.decode_after_prefill);
    std::printf("ce=%.6f\n", ce);
    std::printf("ppl=%.6f\n", ppl);
    std::printf("finite=%s\n", finite ? "true" : "false");
    std::printf("elapsed_ms=%.2f\n", ms);
    std::printf("tokens_per_s=%.2f\n", ms > 0.0 ? (1000.0 * n_tokens / ms) : 0.0);

    return finite && std::isfinite(ce) && std::isfinite(ppl) ? 0 : 1;
}
