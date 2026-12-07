#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace mollm_cuda {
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
} // namespace mollm_cuda
