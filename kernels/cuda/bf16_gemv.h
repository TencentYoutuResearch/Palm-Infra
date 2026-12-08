#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace mollm_cuda {
inline constexpr int v41_bf16_head_rows = 129280;
inline constexpr int v41_bf16_head_inner = 5120;

// Convert an FP32 matrix to BF16 on the device. exact is set to 1 when every
// value was already a BF16 value (its low 16 bits are zero), else to 0.
cudaError_t convert_fp32_to_bf16_checked(const float* input, void* output, size_t elements, int* exact,
                                         cudaStream_t stream);
// y[row] = sum_k W[row][k] * x[k] for a row-major BF16 matrix and one FP32
// activation row, accumulated in FP32. inner must be a multiple of 8 and at
// most bf16_gemv_max_inner(); W and x 16-byte aligned.
int bf16_gemv_max_inner();
cudaError_t launch_bf16_gemv(const float* x, const void* weights, float* y, int rows, int inner,
                             cudaStream_t stream);

struct PackedBf16GemvWeight {
    void* payload = nullptr;
    uint32_t* groups = nullptr;
    size_t bytes = 0;
};

// Prepare a lossless device copy of an FP32 matrix whose values are exactly
// BF16. A successful call may leave the view empty if packing cannot save space.
// The caller owns both allocations of a nonempty view. The stream is drained
// before returning, so the caller can release or reuse the input afterwards.
cudaError_t pack_bf16_gemv_weight(const float* input, int rows, int inner,
                                 PackedBf16GemvWeight& packed, cudaStream_t stream);
cudaError_t pack_native_bf16_gemv_weight(const uint16_t* input, int rows, int inner,
                                        PackedBf16GemvWeight& packed, cudaStream_t stream);
cudaError_t launch_packed_bf16_gemv(const float* x, const PackedBf16GemvWeight& weights,
                                   float* y, int rows, int inner, cudaStream_t stream);
// Two to six consecutive activation rows share weight loads and retain the scalar FMA order.
cudaError_t launch_packed_bf16_gemv_batch(const float* x, const PackedBf16GemvWeight& weights,
                                        float* y, int tokens, int rows, int inner, cudaStream_t stream);
} // namespace mollm_cuda
