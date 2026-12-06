#pragma once

#include "engine/engine.h"
#include "engine/tokenizer.h"

#include <functional>
#include <string>
#include <vector>

struct CliCommonOptions {
    std::string package_path;   // .mollm single-file package (required)
    std::string prompt;
    std::string prompt_file;  // read prompt text from file (--prompt-file)
    std::string image_path;   // one static image for Qwen3.5-VL (--image)
    int image_max_pixels = EngineConfig::kDefaultImageMaxPixels;
    int prompt_tokens = 0;   // >0: use N dummy tokens instead of --prompt text
    int max_new_tokens = 2048;
    bool enable_thinking = true;
    int n_ctx = 16384;
    int rope_dim = 64;
    float rope_theta = 10000000.f;
    int num_threads = default_worker_threads();
    bool profile = false;
    bool print_token_ids = false; // opt-in bench diagnostic, outside timed generation
    int warmup = 1;
    int repeat = 1;             // benchmark timed runs after one model load
    bool static_padded = false;  // pad short prompts to graph_seq_len (A/B vs DYNAMIC)
    int prefill_chunk_size = 0;  // 0: package default; larger sizes require dynamic shapes
    Device device = Device::CPU;  // compute backend (--device cpu|metal|cuda)
    bool require_native = false;  // reject accelerator operator fallback
    WeightLoadingMode weight_loading = WeightLoadingMode::RESIDENT;
    bool offload_ple = false;
    bool cuda_prefill_reclaim = false;
    bool cuda_prefill_logical_batch = false;
    bool load_warmup = true;     // touch mmap'd package weights after load
    // Needed because SSD offload suppresses the default whole-package warmup,
    // but an explicit --load-warmup can still warm only dense mmap weights.
    bool load_warmup_explicit = false;
    // SSD expert offload benefits from keeping the always-used dense weights
    // resident. Native GGUF can opt in separately when memory permits.
    bool lock_dense_weights = true;
    bool pin_gguf_dense_weights = false;
    bool lock_expert_cache = kDefaultLockExpertCache;
    int expert_cache_mb = 0;        // >0: page routed MoE experts from package
    int expert_io_workers = 8;      // dedicated pread workers for MoE SSD cache
    bool expert_cross_layer_prefetch = true;   // next-layer predictor (with global pool)
    int expert_shallow_cache_layers = 0;  // early MoE layers with priority cache quota
    bool expert_global_cache = true;   // dynamically shared cache capacity across layers
    bool metal_dense = false;       // selected Hy4 Q5 projections, CPU graph
    bool metal_moe_ffn = false;     // resident IQ2/IQ3 decode batches
    bool metal_ssd_full = false;    // full-Metal decode with direct Metal I/O
    std::string trace_path;      // optional Chrome Trace / Perfetto JSON output
    int mtp_draft_tokens = 0;    // >0: use packaged single-head MTP
    std::string mtp_companion_dir;
    std::string qsa_companion_dir;

    SamplingParams sampling;

    // bench output format: "kv" (default, machine-parseable) or "human"
    // (aligned summary blocks). Ignored by chat.
    std::string output_format = "kv";
    bool expert_decode_poll = true;
    bool ssd_io_decode_poll = false;
};

struct GenerationResult {
    std::vector<int> token_ids;
    std::string text;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    bool hit_eos = false;
};

struct GenerationMetrics {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int decode_tokens = 0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double total_ms = 0.0;
};

bool parse_common_args(int argc, char** argv, CliCommonOptions& opts,
                       std::string& error);
void print_common_usage(const char* program_name, const char* extra_usage = nullptr);
EngineConfig make_engine_config(const CliCommonOptions& opts);
bool load_runtime(const CliCommonOptions& opts, Tokenizer& tokenizer,
                  LLMEngine& engine, std::string& error);
std::string decode_piece(const Tokenizer& tokenizer, int token_id);
GenerationMetrics compute_generation_metrics(size_t prompt_tokens,
                                             const GenerationResult& result);
bool generate_tokens(LLMEngine& engine, const Tokenizer& tokenizer,
                     const std::vector<int>& prompt_ids, int max_new_tokens,
                     int eos_id, GenerationResult& result, std::string& error,
                     const std::function<void(int, const std::string&)>& on_token = {},
                     bool reset_context = true,
                     const VisionEmbedding* vision = nullptr,
                     int image_token_id = -1,
                     const std::function<void()>& on_prefill_complete = {});

/// Apply Qwen3.5 ChatML template: wrap user message with special tokens.
/// Format: <|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n
std::vector<int> apply_chat_template(const Tokenizer& tokenizer,
                                      const std::string& user_message,
                                      const std::string& system_prompt = "You are a helpful assistant.");
