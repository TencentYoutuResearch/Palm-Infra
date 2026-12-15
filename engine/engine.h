#pragma once
#include "core/qsa_limits.h"

#include "graph/graph.h"
#include "graph/execute.h"
#include "core/cache_layout.h"
#include "core/prepared_weight.h"
#include "runtime/backend.h"
#include "runtime/host_matmul_backend.h"
#include "runtime/accelerator_backend.h"
#include "engine/sampler.h"
#include "core/tensor.h"
#include "runtime/threading.h"
#include "storage/moe_expert_cache/cache.h"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ---------------------------------------------------------------------------
// mollm — LLM inference engine
//
// Multi-graph: prefill graph (seq_len=N) + decode graph (seq_len=1).
// KV cache with embedded metadata header.
// Weights shared between graphs via path-dedup mapping.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// EngineConfig
// ---------------------------------------------------------------------------

enum class WeightLoadingMode {
    MMAP,
    RESIDENT,
};

enum class Device {
    CPU,
    METAL,
    CUDA,
};

// Controls what happens when the requested accelerator was not compiled in,
// cannot be initialized, or does not support the loaded model. Library users
// retain the historical CPU fallback by default; command-line tools require an
// explicitly selected accelerator so benchmarks cannot silently measure CPU.
enum class DeviceFallbackPolicy {
    ALLOW_CPU,
    REQUIRE_REQUESTED,
};

#if defined(__APPLE__)
inline constexpr bool kDefaultLockExpertCache = true;
#else
inline constexpr bool kDefaultLockExpertCache = false;
#endif

struct EngineConfig {
    static constexpr int kMinImageMaxPixels = 256 * 256;
    static constexpr int kDefaultImageMaxPixels = 512 * 512;
    static constexpr int kAbsoluteImageMaxPixels = 1024 * 1024;

    std::string package_path;         // .mollm single-file package (required)
    Device device = Device::CPU;      // METAL requires the MOLLM_METAL option
    DeviceFallbackPolicy device_fallback =
        DeviceFallbackPolicy::ALLOW_CPU;
    OperatorFallbackPolicy operator_fallback =
        OperatorFallbackPolicy::ALLOW_REFERENCE;
    int n_ctx = 4096;                 // max sequence length
    int rope_dim = 64;
    float rope_theta = 500000.f;
    int num_threads = default_worker_threads();
    WeightLoadingMode weight_loading = WeightLoadingMode::RESIDENT;
    // CPU/CUDA resident mode: demand-page PLE, eagerly load and lock all experts,
    // and wire dense weights/layouts instead of copying the entire package.
    bool offload_ple = false;
    // Opt-in bounded CUDA resident+PLE-offload temporary reclamation.
    // Ordinary mode: context<=4096, sequence<=1024. Logical mode: independent
    // context capacity, configurable sequence<=2048,
    // and >=24GiB host guard.
    bool cuda_prefill_reclaim = false;
    // Experimental CUDA/Qwen3.8 batching: configurable chunks<=2048,
    // independent context capacity. Long KV uses shape-eligible attention paths.
    bool cuda_prefill_logical_batch = false;
    // MoE expert cache budget. A non-zero value enables demand loading for
    // packages carrying `moe_expert_storage` metadata.
    size_t expert_cache_bytes = 0;
    int expert_cache_io_workers = 8;
    // Optional expert source using the same absolute weight offsets as the local
    // package and covering its entire weights section.
    std::shared_ptr<mollm::RangeTransport> moe_expert_transport;
    // Decode-only next-layer gate prefetch. Enabled with the shared expert pool.
    bool expert_cache_cross_layer_prefetch = true;
    // Number of early MoE layers to prioritize in the expert cache.
    // Zero retains equal per-layer partitions.
    int expert_cache_shallow_cache_layers = 0;
    // Shared capacity across all MoE layers. Disable to reproduce the legacy
    // equal-per-layer cache.
    bool expert_cache_global_pool = true;
    // Wire dense mmap pages so expert traffic cannot evict them. Used by expert
    // offload and by the explicit native-GGUF dense pinning option below.
    bool lock_dense_weights = true;
    // Opt in to pinning native GGUF dense weights even without expert
    // offload. Routed expert tensors remain pageable.
    bool pin_gguf_dense_weights = false;
    // Expert buffers are anonymous memory. On macOS, wiring them prevents the
    // VM compressor from turning old cache hits into expensive decompressions.
    bool lock_expert_cache = kDefaultLockExpertCache;
    // Experimental full-Metal decode for SSD-offloaded MoE packages. Expert
    // weights are loaded directly into Shared Metal buffers.
    bool metal_ssd_full = false;
    bool metal_dense = false; // selected Hy4 Q5 decode projections; CPU graph/KV/MoE
    bool metal_moe_ffn = false; // selected resident IQ2/IQ3 decode batches
    // Optional Chrome Trace / Perfetto JSON path. Empty disables tracing.
    std::string trace_path;
    // Experimental single-head MTP speculation. Zero keeps the ordinary
    // generation path even when the package contains an MTP graph.
    int mtp_draft_tokens = 0;
    // Optional local streamed MTP bundle; shares target embedding/head.
    std::string mtp_companion_dir;
    // DeepSeek V4.1 backbone layers whose incoming HC residuals feed DSpark.
    std::vector<int> dspark_target_layers;
    // Missing QSA indexer weights; rewrites only the in-memory text graph.
    std::string qsa_companion_dir;

    SamplingParams sampling;

    // Output-only: set by load() from embedded package assets.
    // Callers use both paths so chat formatting follows the package's actual
    // template instead of guessing from its special-token vocabulary.
    std::string tokenizer_path;
    std::string chat_template_path;

    // When true, load the decode graph as the prefill graph too (so prefill()
    // runs the seq=1 graph). Used by test_e2e; enabled automatically for the
    // current RWKV v7 correctness-first path.
    bool use_decode_as_prefill = false;

    // When true, prefill pads short prompts to graph_seq_len (build-time
    // seq_len, typically 256) instead of running with the actual token count.
    // Stateful ops still receive n_real_tokens to skip padding positions.
    // For A/B benchmark comparison against DYNAMIC mode.
    bool static_padded = false;
    // 0 uses the package's prefill batch size. Larger overrides require a
    // symbolic sequence dimension and dynamic (unpadded) execution.
    int prefill_chunk_size = 0;
    // CPU vision attention is quadratic in the number of image patches.
    // Resize ordinary high-resolution photos to a practical default budget.
    int image_max_pixels = kDefaultImageMaxPixels;
    // CUDA decode may poll the expert ready queue and I/O submitter for
    // transports that prefer active waiting (currently dual-QP RoCE).
    bool moe_expert_decode_poll = true;
    // Opt in to worker-only polling for the Linux direct-AIO queue during CUDA decode.
    bool ssd_io_decode_poll = false;
    bool ssd_mxfp4_aio = false;
};

struct VisionEmbedding {
    std::vector<float> values; // token-major [tokens, hidden_size]
    int tokens = 0;
    int hidden_size = 0;
    int grid_t = 0;
    int grid_h = 0;
    int grid_w = 0;
};

// ---------------------------------------------------------------------------
// LLMEngine
// ---------------------------------------------------------------------------

namespace mollm { struct EngramIO; }

class LLMEngine {
public:
    LLMEngine();
    ~LLMEngine();

    /// Load prefill and decode graphs, initialise shared weights and KV caches.
    bool load(const EngineConfig& cfg);

    /// Process a full sequence of tokens (prefill).
    int prefill(const std::vector<int>& token_ids);

    /// Prefill one Qwen3.5 prompt containing exactly `vision.tokens`
    /// occurrences of image_token_id. The corresponding token embeddings are
    /// replaced by the vision encoder output and text RoPE uses Qwen's 3-axis
    /// multimodal positions.
    int prefill_with_image(const std::vector<int>& token_ids,
                           int image_token_id,
                           const VisionEmbedding& vision,
                           std::string* error = nullptr);

    /// Like prefill() but returns the raw hidden states instead of the sampled token.
    /// Used by tests for perplexity computation.
    /// Optional DSpark target states use engine-owned storage, until the next capture.
    Tensor prefill_hidden(const std::vector<int>& token_ids,
                          std::vector<float>* all_logits = nullptr,
                          std::vector<int>* all_top1 = nullptr,
                          Tensor* dspark_target_state = nullptr);
    /// Experimental V4.1 CUDA text prefill. Advance two causal tiles to each
    /// layer's router, then execute a single MoE over their combined rows.
    Tensor prefill_hidden_paired(const std::vector<int>& token_ids, int first_tile);

    /// Like decode() but returns the raw hidden state instead of the sampled token.
    /// Optional DSpark target states use the same storage as prefill_hidden().
    Tensor decode_hidden(int token_id, Tensor* dspark_target_state = nullptr);

    /// Process a single token (decode step).
    int decode(int token_id);

    /// Verify a short MTP draft while processing token_id. Every returned
    /// token is sampled by the target model; MTP only batches target work.
    bool speculative_decode(int token_id, std::vector<int>& output_tokens,
                            int max_output_tokens = 17,
                            int stop_token_id = -1);

    struct DsparkVerification {
        Tensor target_state;
        int committed = 0; // Includes the already selected anchor token.
        int next_token = -1;
        double verify_ms = 0;
        double rollback_ms = 0;
        size_t checkpoint_bytes = 0;
        bool restored_prefix = false;
    };

    /// Greedily verify [anchor, draft...] and commit only the matching prefix.
    /// The caller supplies the current target-selected anchor. Batch selects
    /// experimental short-prefill verification instead of serial decode.
    /// When requested, restore recorded prefix states on a batch rejection.
    /// The returned target state remains valid until the next state capture.
    bool verify_dspark_greedy(const std::vector<int>& block, DsparkVerification& result,
                             bool batch = false, bool restore_prefix = false,
                             V41MoeVerification moe = V41MoeVerification::PerToken,
                             bool device_top1 = true);

    /// Run the packaged Qwen3.5 vision tower on processor-compatible flattened
    /// patches. `pixel_values` is token-major [grid_t*grid_h*grid_w, patch_dim].
    bool encode_vision_patches(const std::vector<float>& pixel_values,
                               int grid_t, int grid_h, int grid_w,
                               VisionEmbedding& output,
                               std::string* error = nullptr);

    /// Decode and preprocess one image using the package's Qwen3.5 processor
    /// metadata, then run the packaged vision tower.
    bool encode_image_file(const std::string& path, VisionEmbedding& output,
                           std::string* error = nullptr);

    /// Reset KV cache and past length.
    void reset();

    const EngineConfig& config() const { return cfg_; }
    const SamplingParams& sampling_params() const { return sampler_.params(); }
    bool set_sampling_params(const SamplingParams& params,
                             std::string* error = nullptr) {
        if (!sampler_.configure(params, error, true)) return false;
        cfg_.sampling = params;
        return true;
    }
    int past_len() const { return past_len_; }
    bool has_vision_encoder() const { return !graph_vision_.nodes.empty(); }
    bool has_mtp() const { return !graph_mtp_.nodes.empty(); }
    struct MtpStats {
        static constexpr size_t kMaxDraftDepth = 16;
        uint64_t steps = 0;
        uint64_t draft_calls = 0;
        uint64_t drafted = 0;
        uint64_t accepted = 0;
        uint64_t fallback_steps = 0;
        uint64_t verify_tokens = 0;
        uint64_t sync_tokens = 0;
        uint64_t recurrent_checkpoint_bytes = 0;
        uint64_t recurrent_prefix_only_steps = 0;
        uint64_t recurrent_prefix_plan_fallbacks = 0;
        uint64_t recurrent_device_checkpoint_bytes = 0;
        uint64_t recurrent_rollbacks = 0;
        uint64_t recurrent_replay_tokens = 0;
        double recurrent_checkpoint_ms = 0.0;
        double recurrent_rollback_ms = 0.0;
        std::array<uint64_t, kMaxDraftDepth> attempts_by_depth{};
        std::array<uint64_t, kMaxDraftDepth> drafted_by_depth{};
        std::array<uint64_t, kMaxDraftDepth> accepted_by_depth{};
        double total_ms = 0.0;
        double draft_ms = 0.0;
        double draft_model_ms = 0.0;
        double verify_ms = 0.0;
        double sample_ms = 0.0;
        double sync_ms = 0.0;
    };
    const MtpStats& mtp_stats() const { return mtp_stats_; }
    // Package-level metadata fields (model_name, architecture, quantization,
    // num_layers, hidden_size, num_heads, n_ctx, vocab_size, prefill_seq_len).
    // Empty for packages without a metadata JSON section.
    const std::unordered_map<std::string, std::string>& package_metadata() const {
        return package_metadata_;
    }
    void set_profile_enabled(bool enabled);
    void reset_profiles();
    const ExecContext& prefill_exec_ctx() const { return exec_ctx_prefill_; }
    const ExecContext& decode_exec_ctx() const { return exec_ctx_decode_; }

    /// BufferPool memory stats (for leak detection in benchmarks).
    /// Returns {active_bytes, peak_bytes, acquire_count, release_count} from the prefill graph's pool.
    struct PoolStats { size_t active, peak, acquires, releases, freelist; };
    PoolStats prefill_pool_stats() const {
        return {graph_prefill_.runtime.pool.active_bytes(),
                graph_prefill_.runtime.pool.peak_bytes(),
                graph_prefill_.runtime.pool.acquire_count(),
                graph_prefill_.runtime.pool.release_count(),
                graph_prefill_.runtime.pool.pool_bytes()};
    }
    PoolStats decode_pool_stats() const {
        return {graph_decode_.runtime.pool.active_bytes(),
                graph_decode_.runtime.pool.peak_bytes(),
                graph_decode_.runtime.pool.acquire_count(),
                graph_decode_.runtime.pool.release_count(),
                graph_decode_.runtime.pool.pool_bytes()};
    }

    /// Release all non-INPUT/CONSTANT POOLED tensors from the prefill graph's
    /// pool. Called after prefill() completes to release the last chunk's
    /// intermediate buffers (which won't be reset by a subsequent
    /// execute_graph call since there's no next chunk).
    void release_prefill_buffers();

    /// Keep expert I/O active across token calls in a single generation.
    /// Finish the scope before destroying the engine or loading another model.
    [[nodiscard]] ExpertDecodeScope scoped_expert_decode() {
        return ExpertDecodeScope(cfg_.device == Device::CUDA && cfg_.moe_expert_decode_poll
                                ? expert_cache_.get() : nullptr);
    }

    /// Park worker threads (drop idle CPU). Auto-resumes on next prefill/decode.
    void park_workers() { thread_pool_.park(); }

    /// Touch mmap'd package weight pages so first-token latency does not pay
    /// lazy page-in cost. Returns the number of bytes covered.
    size_t warmup_package_weights();
    bool package_weights_mmap_backed() const {
        return package_weights_base_ != nullptr && !package_weights_resident_;
    }
    bool expert_offload_enabled() const { return expert_cache_ != nullptr; }
    uint64_t host_matmul_dispatches() const {
        return host_matmul_backend_ ? host_matmul_backend_->completed_dispatches() : 0;
    }
    uint64_t host_moe_batches() const {
        return metal_host_moe_backend_
            ? metal_host_moe_backend_->completed_host_moe_batches() : 0;
    }
    MoeExpertCache::Stats expert_cache_stats() const {
        return expert_cache_ ? expert_cache_->stats() : MoeExpertCache::Stats{};
    }
    void reset_expert_cache_stats() {
        if (expert_cache_) expert_cache_->reset_stats();
    }
    /// Return raw logits. If all_positions=true, returns vocab_size*seq_len
    /// floats (seq_len blocks of vocab_size). Otherwise just the last position.
    std::vector<float> run_lmhead_raw(const Tensor& hidden, int n_tokens = 1,
                                       bool all_positions = false);

private:
    void prepare_accelerator_prefill_weights();
    bool decode_uses_metal_expert_cache() const;
    void release_vision_buffers();

    EngineConfig cfg_;
    Sampler sampler_;
    Graph graph_prefill_;
    Graph graph_decode_;
    Graph graph_vision_;
    Graph graph_mtp_;
    ExecContext exec_ctx_prefill_;
    ExecContext exec_ctx_decode_;
    ExecContext exec_ctx_vision_;
    ExecContext exec_ctx_mtp_;
    ThreadPool thread_pool_;
    std::unique_ptr<Backend> cpu_backend_;  // owned by engine; assigned to ExecContexts
    // Active graph-resident accelerator. The engine is deliberately unaware
    // of backend-specific resource types.
    std::unique_ptr<AcceleratorBackend> accelerator_backend_;
    std::unique_ptr<HostMatmulBackend> host_matmul_backend_;
    std::unique_ptr<Backend> metal_host_moe_backend_;
    int past_len_ = 0;
    int mtp_past_len_ = 0;
    MtpStats mtp_stats_;

    // Shared mmap'd weight files (path → MappedFile)
    std::unordered_map<std::string, size_t> weight_map_;  // path → index into shared_weights_
    std::vector<MappedFile> shared_weights_;

    // .mollm package: raw mmap of the whole file
    std::shared_ptr<mollm::EngramIO> engram_io_;
    void* package_mmap_ = nullptr;
    size_t package_mmap_size_ = 0;
    const uint8_t* package_weights_base_ = nullptr;
    size_t package_weights_size_ = 0;
    bool package_weights_resident_ = false;
    std::vector<uint8_t> package_weights_storage_;
    // weight filename → (offset, size) within weights region
    std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> package_weight_map_;
    // Aggregate expert ranges (relative to package_weights_base_) bypassed by
    // SSD offload. Dense-only warmup must leave these untouched.
    // Package-relative weight ranges intentionally excluded from dense mmap
    // warmup/mlock: paged experts and source tensors replaced by CPU
    // sidecars.
    std::vector<std::pair<uint64_t, uint64_t>>
        mmap_weight_exclusion_ranges_;
    std::vector<std::pair<void*, size_t>> locked_dense_ranges_;
    // Optional demand-paged storage for routed MoE experts.
    std::unique_ptr<MoeExpertCache> expert_cache_;
    bool native_expert_provider_ = false;
    // Full package-level metadata JSON fields (model_name, architecture,
    // quantization, num_layers, hidden_size, num_heads, n_ctx, vocab_size,
    // prefill_seq_len, ...). Populated in load_package(); exposed via
    // package_metadata() for CLI banner / display.
    std::unordered_map<std::string, std::string> package_metadata_;

    // Temp files extracted from the package (cleaned up in destructor).
    std::vector<std::string> temp_files_;

    // Load-time matmul layouts (path/layout suffix → packed buffer).
    std::unordered_map<std::string, std::vector<uint8_t>> packed_weights_;
    // Typed backend-specific layouts. Tensors borrow entries from this
    // engine-lifetime store; new backends should register layouts here rather
    // than add sidecar fields to Tensor.
    PreparedWeightMap prepared_weights_;

    // Engine-owned contiguous copy returned by prefill_hidden/decode_hidden.
    // Valid until the next hidden-output call on this engine.
    std::vector<uint8_t> hidden_output_copy_;
    std::vector<uint8_t> mtp_hidden_output_copy_;
    std::vector<uint8_t> target_mtp_state_copy_;
    std::vector<float> dspark_target_state_copy_;
    std::vector<float> dspark_verified_state_copy_;
    std::vector<uint8_t> draft_mtp_state_copy_;
    Tensor target_mtp_state_;
    Tensor draft_mtp_state_;
    Tensor mtp_draft_hidden_device_;
    std::vector<float> mtp_pending_hidden_;

    // Engine-lifetime storage for KV cache and recurrent state. Graph pools
    // are reserved for per-execution temporaries.
    BufferPool persistent_pool_;

    // KV cache tensor pointers (per layer)
    struct CachePair {
        // Standard KV cache (full attention layers)
        Tensor* k = nullptr;
        Tensor* v = nullptr;
        Tensor* latent = nullptr;  // Hy4 MLA: one shared [kv_rank + rope, n_ctx]
        int latent_width = 0;
        int k_head_dim = 0;
        int k_num_heads = 0;
        int v_head_dim = 0;
        int v_num_heads = 0;

        // GDN recurrent state (linear attention layers)
        Tensor* gdn_state = nullptr;   // [v_dim, k_dim, num_heads] FP32
        Tensor* gdn_conv = nullptr;     // [groups, kernel-1] FP32
        int gdn_v_dim = 0;
        int gdn_k_dim = 0;
        int gdn_num_heads = 0;
        int gdn_conv_groups = 0;
        int gdn_conv_kernel = 0;

        Tensor* rwkv_state = nullptr;
        Tensor* rwkv_att_shift = nullptr;
        Tensor* rwkv_ffn_shift = nullptr;

        bool is_linear_attn = false;
    };
    std::vector<CachePair> caches_;
    std::vector<CachePair> mtp_caches_;
    // Plain model-specific persistent tensors keyed by their serialized
    // `aux_state<N>` input id.
    std::unordered_map<int, Tensor*> auxiliary_states_;
    std::unordered_map<int, Tensor*> mtp_auxiliary_states_;
    // Append-only QSA states are causally bounded by KV length, unlike recurrent state.
    std::unordered_set<int> qsa_append_states_;

    /// Embed tokens.
    Tensor embed(const std::vector<int>& token_ids, int pad_to = 0);

    Tensor build_causal_mask(int seq_len, int past_len,
                             bool initialize = true);
    void generate_rope_cache(int seq_len, int start_pos,
                             Tensor& cos, Tensor& sin);
    void generate_multimodal_rope_cache(int seq_len, int token_offset,
                                        Tensor& cos, Tensor& sin);
    bool prepare_multimodal_positions(const std::vector<int>& token_ids,
                                      int image_token_id,
                                      const VisionEmbedding& vision,
                                      std::string* error);

    /// Run lm_head on the last hidden state.
    int run_lmhead(const Tensor& hidden, int n_tokens = 1,
                   bool finish_accelerator_graph = false);
    bool decode_outputs(int token_id, Tensor* hidden, Tensor* dspark_target_state,
                        int* greedy_top1, bool device_top1);

    /// Feed inputs, run graph, extract output.
    Tensor run_graph(Graph& graph, ExecContext& exec_ctx,
                     const Tensor& hidden, const Tensor& mask,
                     const Tensor& cos, const Tensor& sin,
                     const Tensor* token_ids = nullptr,
                     bool defer_accelerator_end = false,
                     const Tensor* target_hidden = nullptr,
                     int graph_position = -1,
                     int stop_after_node_index = -1);

    Tensor run_mtp_tokens(const std::vector<int>& token_ids,
                          const Tensor& target_hidden, int position,
                          int* draft_token = nullptr, float* draft_probability = nullptr);
    bool update_mtp_cache(const std::vector<int>& token_ids,
                          const Tensor& target_hidden, int position);
    bool execute_mtp_tokens(const std::vector<int>& token_ids,
                            const Tensor& target_hidden, int position,
                            bool cache_only, Tensor* hidden_output,
                            int* draft_token, float* draft_probability = nullptr);
    bool sync_mtp(const std::vector<int>& token_ids,
                  const Tensor& verified_hidden, int position,
                  int preserved_prefix = 0);
    void set_cache_length(std::vector<CachePair>& caches, int length);

    /// Transactional public-load implementation and shared teardown path.
    bool load_impl(const EngineConfig& cfg);
    void clear_model_state();

    /// Load a single graph and set up its CONSTANT nodes from shared weights.
    bool load_graph(Graph& g, ExecContext& exec_ctx, const char* path,
                    bool already_loaded = false);
    bool load_mtp_companion();
    bool load_package(const std::string& path, std::string& pf_path,
                      std::string& dc_path, std::string& vi_path,
                      std::string& mtp_path,
                      std::string& tok_path, std::string& jinja_path);
    size_t lock_dense_package_weights();

    /// Allocate KV cache buffers with metadata header.
    bool allocate_caches(Graph& g, ExecContext& exec_ctx,
                         std::vector<CachePair>& caches, int n_ctx);
    Backend* persistent_backend() const;
    bool set_cache_lengths(std::vector<CachePair>& caches, uint64_t length);

    /// Process a chunk within the limit validated by prefill().
    /// Called by prefill() in a loop for chunked prefill.
    int prefill_chunk(const std::vector<int>& token_ids, int past);

    // weight tensors
    Tensor* embed_weight_ = nullptr;   // [vocab_size, hidden_dim], row-major FP16/FP32 for lookup
    Tensor* lm_head_weight_ = nullptr; // [vocab_size, hidden_dim], regular matmul weight
    bool lm_head_fp32_acc_ = false;
    Tensor* vision_pos_embed_ = nullptr; // [positions, vision_hidden]

    const VisionEmbedding* active_vision_ = nullptr;
    int active_image_token_id_ = -1;
    int active_vision_cursor_ = 0;
    int multimodal_base_past_ = 0;
    int rope_position_delta_ = 0;
    std::vector<int> multimodal_position_ids_; // axis-major [3, prompt_tokens]
};
