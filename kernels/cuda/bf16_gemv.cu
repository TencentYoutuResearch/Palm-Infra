#include "kernels/cuda/bf16_gemv.h"

#include <cuda_bf16.h>
#include <cstdint>

namespace mollm_cuda {
namespace {
constexpr int max_inner = 12288;  // the activation row lives in 48 KiB of shared memory

__global__ void fp32_to_bf16_checked(const float* input, __nv_bfloat16* output, size_t elements, int* exact) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += size_t(gridDim.x) * blockDim.x) {
        const unsigned bits = __float_as_uint(input[i]);
        if (bits & 0xffffu) *exact = 0;
        output[i] = __ushort_as_bfloat16(static_cast<unsigned short>(bits >> 16));
    }
}

__device__ __forceinline__ float bf16_low(unsigned word) { return __uint_as_float(word << 16); }
__device__ __forceinline__ float bf16_high(unsigned word) { return __uint_as_float(word & 0xffff0000u); }

// One warp per row, eight rows per block. Each lane reads 16 bytes (eight
// weights) per step and loads its next chunk before using the current one.
__global__ void bf16_gemv(const float* x, const uint4* weights, float* y, int rows, int inner) {
    extern __shared__ float4 activation[];
    const int chunks = inner / 8;
    for (int i = threadIdx.x; i < inner / 4; i += blockDim.x)
        activation[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const uint4* w = weights + size_t(row) * chunks;
    float sum = 0.f;
    uint4 next = lane < chunks ? w[lane] : uint4{};
    for (int c = lane; c < chunks; c += 32) {
        const uint4 cur = next;
        if (c + 32 < chunks) next = w[c + 32];
        const float4 a0 = activation[2 * c], a1 = activation[2 * c + 1];
        sum = fmaf(a0.x, bf16_low(cur.x), sum);
        sum = fmaf(a0.y, bf16_high(cur.x), sum);
        sum = fmaf(a0.z, bf16_low(cur.y), sum);
        sum = fmaf(a0.w, bf16_high(cur.y), sum);
        sum = fmaf(a1.x, bf16_low(cur.z), sum);
        sum = fmaf(a1.y, bf16_high(cur.z), sum);
        sum = fmaf(a1.z, bf16_low(cur.w), sum);
        sum = fmaf(a1.w, bf16_high(cur.w), sum);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane) y[row] = sum;
}
} // namespace

cudaError_t convert_fp32_to_bf16_checked(const float* input, void* output, size_t elements, int* exact,
                                         cudaStream_t stream) {
    if (!input || !output || !exact) return cudaErrorInvalidValue;
    const int one = 1;
    cudaError_t status = cudaMemcpyAsync(exact, &one, sizeof(one), cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    fp32_to_bf16_checked<<<2048, 256, 0, stream>>>(input, static_cast<__nv_bfloat16*>(output), elements, exact);
    return cudaGetLastError();
}

int bf16_gemv_max_inner() { return max_inner; }

cudaError_t launch_bf16_gemv(const float* x, const void* weights, float* y, int rows, int inner,
                             cudaStream_t stream) {
    if (!x || !weights || !y || rows <= 0 || inner <= 0 || inner % 8 || inner > max_inner ||
        reinterpret_cast<uintptr_t>(x) % 16 || reinterpret_cast<uintptr_t>(weights) % 16)
        return cudaErrorInvalidValue;
    bf16_gemv<<<1 + (rows - 1) / 8, 256, size_t(inner) * sizeof(float), stream>>>(
        x, static_cast<const uint4*>(weights), y, rows, inner);
    return cudaGetLastError();
}
} // namespace mollm_cuda
