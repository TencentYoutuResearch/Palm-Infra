#pragma once
#include <cuda_runtime_api.h>

namespace mollm_cuda {
// V4.1 Flash Engram injection for four 5120-column residual streams.
cudaError_t launch_engram_inject(const float* residual, const float* projection, const float* q,
                                  const float* k, float* out, int tokens, float epsilon,
                                  cudaStream_t stream);

// Four-stream Sinkhorn HC, FP32 coefficients, BF16 hidden boundaries.
// One partial per partition for 24 projections and the residual sum of squares.
constexpr int hc_partitions = 8;
constexpr int hc_pre_scratch_floats = 25 * hc_partitions;
cudaError_t launch_hc_pre4(const float* x, const float* weight, const float* scale, const float* bias,
                           int hidden, int iters, float rms_eps, float sink_eps, float* scratch,
                           float* out, cudaStream_t stream, int tokens = 1,
                           bool carry_pre_mix = false, const float* previous = nullptr,
                           bool reference_projection = false);
cudaError_t launch_hc_head4(const float* x, const float* weight, const float* scale, const float* bias,
                            int hidden, float rms_eps, float hc_eps, float* scratch, float* out,
                            cudaStream_t stream, int tokens = 1);
cudaError_t launch_hc_post4(const float* branch, const float* residual, const float* packed, int hidden,
                            float* out, cudaStream_t stream, int tokens = 1, bool carry_pre_mix = false);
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

} // namespace mollm_cuda
