#pragma once

#include <cuda_runtime.h>
#include "kernels/cuda/bf16.cuh"

namespace mollm_cuda::detail {

// RMSNorm in the arithmetic order of PyTorch's CUDA reduction, which the
// DeepSeek V4.1 reference uses: x.square().mean(-1), then rsqrt, then two
// separate multiplies. Verified against PyTorch 2.12 for widths 128..5120 and
// 1..2048 rows.
//   - One block of `blockDim.x` threads per row. PyTorch picks that width from
//     the row count (see rms_norm_reference_threads).
//   - Elements are read as 4-float vectors. Vector v goes to thread v mod
//     threads, element i of it to that thread's accumulator i. The four are
//     combined as ((a0 + a1) + a2) + a3.
//   - Threads are combined pairwise, the upper half onto the lower, down to
//     one warp through shared memory and then by shuffles.
//   - The mean is the sum times 1/width, not a division.
// Nothing here may be contracted into a fused multiply-add.
__device__ __forceinline__ void rms_norm_reference_row(const float* source, const float* weight,
                                                     float* output, int width, float epsilon,
                                                     bool round_output) {
    const int threads = blockDim.x, id = threadIdx.x;
    float sums[4] = {0.f, 0.f, 0.f, 0.f};
    for (int vector = id; vector * 4 + 3 < width; vector += threads)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float value = source[vector * 4 + i];
            sums[i] = __fadd_rn(sums[i], __fmul_rn(value, value));
        }
    float value = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
    __shared__ float partial[512];
    if (threads > 32) {
        partial[id] = value;
        __syncthreads();
        for (int offset = threads / 2; offset >= 32; offset /= 2) {
            // At each level, reads and writes use opposite halves.
            if (id < offset) {
                value = __fadd_rn(value, partial[id + offset]);
                partial[id] = value;
            }
            __syncthreads();
        }
    }
    if (id < 32) {
        for (int offset = 16; offset > 0; offset /= 2)
            value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, offset));
        if (id == 0) partial[0] = value;
    }
    __syncthreads();
    const float mean = __fmul_rn(partial[0], 1.0f / float(width));
    const float inverse = rsqrtf(__fadd_rn(mean, epsilon));
    for (int column = id; column < width; column += threads) {
        const float value = __fmul_rn(weight[column], __fmul_rn(source[column], inverse));
        output[column] = round_output ? round_bf16(value) : value;
    }
}

} // namespace mollm_cuda::detail
