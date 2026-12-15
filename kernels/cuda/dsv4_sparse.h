#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace mollm_cuda {
// Decode specialization for a 512-wide head, interleaved trailing RoPE and
// shared KV. The host supplies the same YaRN angles used by the CPU executor.
struct SparseDecode512 {
    int heads, window, ratio, capacity, selected, position, rotary, max_keys;
    float scale, eps;
    float cosine[32], sine[32];
    // DeepSeek V4.1: the whole rotated KV vector is quantized in 32-wide FP8
    // blocks, the query is not normalized, and the softmax runs over 64-slot
    // tiles with a running maximum. Its window keeps masked slots:
    // leading_slots empty ones before the visible positions, then padding up
    // to window_slots.
    bool full_kv = false;
    int leading_slots = 0, window_slots = 0;
};
struct SparsePackedKvWorkspace {
    uint16_t* values = nullptr;
    unsigned* inexact = nullptr;
};
cudaError_t launch_dsv4_sparse512(const SparseDecode512&, const float* query, const float* kv,
                                  const float* sink, float* window, const float* compressed,
                                  const int32_t* selected, int* key_rows, float* out,
                                  cudaStream_t stream, float* score_workspace = nullptr,
                                  SparsePackedKvWorkspace packed_kv = {});
// Full-KV prefill with consecutive positions and identical geometry.
// The host supplies per-row RoPE and padding. One stream owns the workspace.
size_t sparse_prefill_bytes(const SparseDecode512& p, int tokens);
cudaError_t launch_dsv4_sparse_prefill(const SparseDecode512* rows, int tokens,
    const float* query, const float* kv, const float* sink, float* window,
    const float* compressed, const int32_t* indices, float* out,
    void* scratch, size_t bytes, cudaStream_t stream);

// Replaces each value with the device's expf, in place. The buffer is host
// memory. Returns false when the device could not serve the call.
bool dsv4_reference_exp_device(float* values, size_t count);
} // namespace mollm_cuda
