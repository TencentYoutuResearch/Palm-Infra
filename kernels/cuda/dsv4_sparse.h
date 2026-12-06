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
};
cudaError_t launch_dsv4_sparse512(const SparseDecode512&, const float* query, const float* kv,
                                  const float* sink, float* window, const float* compressed,
                                  const int32_t* selected, int* key_rows, float* out,
                                  cudaStream_t stream, float* score_workspace = nullptr);
// Replaces each value with the device's expf, in place. The buffer is host
// memory. Returns false when the device could not serve the call.
bool dsv4_reference_exp_device(float* values, size_t count);
} // namespace mollm_cuda
