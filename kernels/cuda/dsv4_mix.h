#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mollm_cuda {
// V4.1 Flash Engram injection for four 5120-column residual streams.
cudaError_t launch_engram_inject(const float* residual, const float* projection, const float* q,
                                  const float* k, float* out, int tokens, float epsilon,
                                  cudaStream_t stream, bool single_row_reduction = false);

// Four-stream Sinkhorn HC, FP32 coefficients, BF16 hidden boundaries.
// One partial per partition for 24 projections and the residual sum of squares.
constexpr int hc_partitions = 8;
constexpr int hc_pre_scratch_floats = 25 * hc_partitions;
struct HcMeanSources {
    static constexpr int max_layers = 8;
    const float* residuals[max_layers]{};
};
cudaError_t launch_hc_means(HcMeanSources sources, int layers, int tokens, int hidden,
                           float* output, cudaStream_t stream);
struct HcBranchNorm {
    const float* weight;
    float* output;
    float epsilon;
    bool done = false;
};
cudaError_t launch_hc_pre4(const float* x, const float* weight, const float* scale, const float* bias,
                           int hidden, int iters, float rms_eps, float sink_eps, float* scratch,
                           float* out, cudaStream_t stream, int tokens = 1,
                           bool carry_pre_mix = false, const float* previous = nullptr,
                           HcBranchNorm* branch_norm = nullptr);
cudaError_t launch_hc_head4(const float* x, const float* weight, const float* scale, const float* bias,
                            int hidden, float rms_eps, float hc_eps, float* scratch, float* out,
                            cudaStream_t stream, int tokens = 1);
cudaError_t launch_hc_post4(const float* branch, const float* residual, const float* packed, int hidden,
                            float* out, cudaStream_t stream, int tokens = 1, bool carry_pre_mix = false);
cudaError_t launch_hc_post4_moe(const float* routed, const float* shared, int top_k, float* branch,
                                const float* residual, const float* packed, int hidden,
                                float* out, cudaStream_t stream);
cudaError_t launch_hc_collapse4(const float* x, const float* packed, int hidden, float* out,
                                cudaStream_t stream, int tokens = 1);
struct CompressorDecode {
    int inner, dim, ratio, copies, position, rotary;
    float norm_eps;
    bool rotate;
    float cosine[32], sine[32];
};
// On a group boundary, pool the completed rows, emit one compressed KV,
// then advance the overlapped state. Scratch and cache are caller-owned.
cudaError_t reset_compressor(float* kv, float* scores, size_t state_elements, float* cache,
                             size_t cache_elements, cudaStream_t stream);
cudaError_t launch_compressor_decode(const CompressorDecode& p, const float* x, const float* kv_weight,
                                     const float* gate_weight, const float* ape, const float* norm,
                                     float* kv_state, float* score_state, float* cache, float* emitted,
                                     cudaStream_t stream, int emitted_before = 0);
// The query is preprojected into mutable workspace. Mirrors the eight
// FP16 accumulator chains of the prepared head-weight projection.
cudaError_t pruned_index_scratch(int count, size_t& bytes);
cudaError_t launch_indexer128(const CompressorDecode& query_rope, float* query, const float* x,
                              const void* head_weight, const float* keys, int heads, int available,
                              int top_k, float* head_scores, float* scores, int* indices,
                              cudaStream_t stream, void* ordering = nullptr, size_t ordering_bytes = 0);

constexpr int v41_index_width = 128;
constexpr int v41_index_max_visible = 1024;
struct V41IndexDecode {
    int heads, visible, rotary, top_k;
    int candidate_mode, candidate_width, block_size, keep_blocks;
    int mask_extent = 0; // Zero limits the output mask to this row's visible keys.
    float head_scale;
    float query_cos[32], query_sin[32], key_cos[32], key_sin[32];
};
// new_key is null on steps that do not append a compressed key.
// Scratch holds heads * v41_index_width + visible floats.
cudaError_t launch_v41_index_decode(const V41IndexDecode&, const float* query, const float* weights,
    const float* new_key, float* key_cache, uint8_t* candidates, int32_t* indices,
    float* scratch, cudaStream_t stream);

struct V41CompressorDecode {
    int width, position, ratio, rotary;
    float epsilon;
    float cosine[32], sine[32];
};
cudaError_t launch_v41_compressor_decode(const V41CompressorDecode&, const float* projected,
    const float* gates, const float* norm, float* partial, float* cache, float* latent,
    cudaStream_t stream);

} // namespace mollm_cuda
