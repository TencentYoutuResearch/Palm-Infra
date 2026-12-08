#include "kernels/cuda/bf16_gemv.h"

#include <cuda_bf16.h>
#include <climits>
#include <cstdint>

namespace mollm_cuda {
namespace {
constexpr int max_inner = 12288;  // the activation row lives in 48 KiB of shared memory
constexpr int values_per_group = 256;
constexpr int chunks_per_group = values_per_group / 8;
constexpr uint32_t bf16_group_fallback = 1u << 31;

struct PackCounts {
    unsigned fallback;
    unsigned inexact;
};

// A warp classifies one group. The BF16 sign and mantissa fit in one byte.
// Normal exponents use four-bit deltas; delta 15 represents exponent zero,
// including signed zero and subnormals. Wider ranges keep the original bits.
__device__ __forceinline__ unsigned bf16_source_bits(float value) { return __float_as_uint(value); }
__device__ __forceinline__ unsigned bf16_source_bits(uint16_t value) { return unsigned(value) << 16; }

template <typename Source>
__global__ void classify_bf16_groups(const Source* input, uint32_t* descriptors,
                                     unsigned groups, PackCounts* counts) {
    const unsigned group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (group >= groups) return;
    const int lane = threadIdx.x % 32;
    const auto* source = input + size_t(group) * values_per_group + lane * 8;
    unsigned minimum = 256, maximum = 0, low_bits = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned bits = bf16_source_bits(source[i]);
        const unsigned exponent = (bits >> 23) & 255;
        low_bits |= bits & 0xffffu;
        if (exponent != 0) minimum = min(minimum, exponent);
        maximum = max(maximum, exponent);
    }
#if __CUDA_ARCH__ >= 800
    minimum = __reduce_min_sync(0xffffffffu, minimum);
    maximum = __reduce_max_sync(0xffffffffu, maximum);
#else
    for (int offset = 16; offset; offset /= 2) {
        minimum = min(minimum, __shfl_down_sync(0xffffffffu, minimum, offset));
        maximum = max(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
#endif
    const bool inexact = __any_sync(0xffffffffu, low_bits != 0);
    if (lane == 0) {
        if (inexact) atomicOr(&counts->inexact, 1u);
        if (maximum == 255 || (maximum && maximum - minimum > 14))
            descriptors[group] = bf16_group_fallback | atomicAdd(&counts->fallback, 1u);
        else
            descriptors[group] = maximum ? minimum : 0;
    }
}

template <typename Source>
__global__ void pack_bf16_groups(const Source* input, uint2* significands, uint32_t* exponents,
                                 uint4* fallback, const uint32_t* descriptors, size_t chunks) {
    const size_t chunk = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= chunks) return;
    const uint32_t descriptor = descriptors[chunk / chunks_per_group];
    const auto* source = input + chunk * 8;
    if (descriptor & bf16_group_fallback) {
        uint4 raw;
        raw.x = (bf16_source_bits(source[0]) >> 16) | (bf16_source_bits(source[1]) & 0xffff0000u);
        raw.y = (bf16_source_bits(source[2]) >> 16) | (bf16_source_bits(source[3]) & 0xffff0000u);
        raw.z = (bf16_source_bits(source[4]) >> 16) | (bf16_source_bits(source[5]) & 0xffff0000u);
        raw.w = (bf16_source_bits(source[6]) >> 16) | (bf16_source_bits(source[7]) & 0xffff0000u);
        fallback[size_t(descriptor & ~bf16_group_fallback) * chunks_per_group +
                 chunk % chunks_per_group] = raw;
    } else {
        uint2 packed{};
        uint32_t deltas = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned bits = bf16_source_bits(source[i]);
            const unsigned exponent = (bits >> 23) & 255;
            const unsigned sign_mantissa = ((bits >> 24) & 128) | ((bits >> 16) & 127);
            if (i < 4) packed.x |= sign_mantissa << (i * 8);
            else packed.y |= sign_mantissa << ((i - 4) * 8);
            deltas |= (exponent ? exponent - descriptor : 15) << (i * 4);
        }
        significands[chunk] = packed;
        exponents[chunk] = deltas;
    }
}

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

__global__ void packed_bf16_gemv(const float* x, const uint2* significands, const uint32_t* exponents,
                                 const uint4* fallback, const uint32_t* descriptors,
                                 float* y, int rows, int inner) {
    extern __shared__ float4 activation[];
    for (int i = threadIdx.x; i < inner / 4; i += blockDim.x)
        activation[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const int chunks = inner / 8;
    const size_t start = size_t(row) * chunks;
    const uint32_t* row_descriptors = descriptors + start / chunks_per_group;
    float sum = 0.f;
    for (int c = lane; c < chunks; c += 32) {
        const uint32_t descriptor = row_descriptors[c / chunks_per_group];
        const float4 a0 = activation[2 * c], a1 = activation[2 * c + 1];
        if (descriptor & bf16_group_fallback) {
            const uint4 raw = fallback[size_t(descriptor & ~bf16_group_fallback) * chunks_per_group + lane];
            sum = fmaf(a0.x, bf16_low(raw.x), sum);
            sum = fmaf(a0.y, bf16_high(raw.x), sum);
            sum = fmaf(a0.z, bf16_low(raw.y), sum);
            sum = fmaf(a0.w, bf16_high(raw.y), sum);
            sum = fmaf(a1.x, bf16_low(raw.z), sum);
            sum = fmaf(a1.y, bf16_high(raw.z), sum);
            sum = fmaf(a1.z, bf16_low(raw.w), sum);
            sum = fmaf(a1.w, bf16_high(raw.w), sum);
        } else {
            const uint2 packed = significands[start + c];
            const unsigned deltas = exponents[start + c];
            const float values[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned sm = i < 4 ? packed.x >> (i * 8) : packed.y >> ((i - 4) * 8);
                const unsigned delta = (deltas >> (i * 4)) & 15;
                const unsigned exponent = delta == 15 ? 0 : descriptor + delta;
                const unsigned bits = ((sm & 128) << 24) | (exponent << 23) | ((sm & 127) << 16);
                sum = fmaf(values[i], __uint_as_float(bits), sum);
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane) y[row] = sum;
}

template <int tokens>
__global__ void packed_bf16_gemv_batch(const float4* x, const uint2* significands,
                                      const uint32_t* exponents, const uint4* fallback,
                                      const uint32_t* descriptors, float* y, int rows, int inner) {
    extern __shared__ float4 activation[];
    const int vectors = inner / 4, chunks = inner / 8;
    // Keep the old shared-memory pair path. Wider batches use cached global
    // activation loads to avoid reserving up to 120 KiB of shared memory per block.
    if constexpr (tokens == 2) {
        for (int i = threadIdx.x; i < tokens * vectors; i += blockDim.x)
            activation[i] = x[i];
        __syncthreads();
    }
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const size_t start = size_t(row) * chunks;
    const uint32_t* row_descriptors = descriptors + start / chunks_per_group;
    float sums[tokens] = {};
    for (int c = lane; c < chunks; c += 32) {
        const uint32_t descriptor = row_descriptors[c / chunks_per_group];
        float weights[8];
        if (descriptor & bf16_group_fallback) {
            const uint4 raw = fallback[size_t(descriptor & ~bf16_group_fallback) * chunks_per_group + lane];
            weights[0] = bf16_low(raw.x); weights[1] = bf16_high(raw.x);
            weights[2] = bf16_low(raw.y); weights[3] = bf16_high(raw.y);
            weights[4] = bf16_low(raw.z); weights[5] = bf16_high(raw.z);
            weights[6] = bf16_low(raw.w); weights[7] = bf16_high(raw.w);
        } else {
            const uint2 packed = significands[start + c];
            const unsigned deltas = exponents[start + c];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned sm = i < 4 ? packed.x >> (i * 8) : packed.y >> ((i - 4) * 8);
                const unsigned delta = (deltas >> (i * 4)) & 15;
                const unsigned exponent = delta == 15 ? 0 : descriptor + delta;
                weights[i] = __uint_as_float(((sm & 128) << 24) | (exponent << 23) | ((sm & 127) << 16));
            }
        }
#pragma unroll
        for (int token = 0; token < tokens; ++token) {
            const auto* input = (tokens == 2 ? activation : x) + token * vectors;
            const float4 a0 = input[2 * c];
            const float4 a1 = input[2 * c + 1];
            const float values[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) sums[token] = fmaf(values[i], weights[i], sums[token]);
        }
    }
#pragma unroll
    for (int token = 0; token < tokens; ++token) {
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            sums[token] += __shfl_down_sync(0xffffffffu, sums[token], offset);
        if (!lane) y[size_t(token) * rows + row] = sums[token];
    }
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

template <typename Source>
static cudaError_t pack_bf16_weight(const Source* input, int rows, int inner,
                                 PackedBf16GemvWeight& packed, cudaStream_t stream) {
    if (!input || rows <= 0 || inner <= 0 || inner > max_inner || inner % values_per_group ||
        packed.payload || packed.groups)
        return cudaErrorInvalidValue;
    const size_t elements = size_t(rows) * inner;
    const size_t groups = elements / values_per_group;
    if (groups > INT_MAX || elements > SIZE_MAX / 2) return cudaErrorInvalidValue;
    const size_t descriptors_bytes = groups * sizeof(uint32_t);
    uint32_t* descriptors = nullptr;
    auto status = cudaMalloc(&descriptors, descriptors_bytes + sizeof(PackCounts));
    if (status != cudaSuccess) return status;
    auto* counts = reinterpret_cast<PackCounts*>(descriptors + groups);
    PackCounts host_counts{};
    status = cudaMemsetAsync(counts, 0, sizeof(PackCounts), stream);
    if (status == cudaSuccess) {
        classify_bf16_groups<<<(groups + 7) / 8, 256, 0, stream>>>(input, descriptors, groups, counts);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(&host_counts, counts, sizeof(host_counts), cudaMemcpyDeviceToHost, stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(stream);

    const size_t significand_bytes = elements;
    const size_t exponent_bytes = elements / 2;
    const size_t payload_bytes = significand_bytes + exponent_bytes +
                                 size_t(host_counts.fallback) * values_per_group * sizeof(uint16_t);
    if (status != cudaSuccess || host_counts.inexact || payload_bytes + descriptors_bytes >= elements * 2) {
        cudaFree(descriptors);
        return status;
    }

    uint8_t* payload = nullptr;
    status = cudaMalloc(&payload, payload_bytes);
    if (status == cudaSuccess) {
        const size_t chunks = elements / 8;
        pack_bf16_groups<<<(chunks + 255) / 256, 256, 0, stream>>>(
            input, reinterpret_cast<uint2*>(payload), reinterpret_cast<uint32_t*>(payload + significand_bytes),
            reinterpret_cast<uint4*>(payload + significand_bytes + exponent_bytes), descriptors, chunks);
        status = cudaGetLastError();
        if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
    }
    if (status != cudaSuccess) {
        if (payload) cudaFree(payload);
        cudaFree(descriptors);
        return status;
    }
    packed = {payload, descriptors, payload_bytes + descriptors_bytes + sizeof(PackCounts)};
    return cudaSuccess;
}

cudaError_t pack_bf16_gemv_weight(const float* input, int rows, int inner,
                                 PackedBf16GemvWeight& packed, cudaStream_t stream) {
    return pack_bf16_weight(input, rows, inner, packed, stream);
}

cudaError_t pack_native_bf16_gemv_weight(const uint16_t* input, int rows, int inner,
                                        PackedBf16GemvWeight& packed, cudaStream_t stream) {
    return pack_bf16_weight(input, rows, inner, packed, stream);
}

cudaError_t launch_packed_bf16_gemv(const float* x, const PackedBf16GemvWeight& weights,
                                   float* y, int rows, int inner, cudaStream_t stream) {
    if (!x || !y || !weights.payload || !weights.groups || rows <= 0 || inner <= 0 ||
        inner > max_inner || inner % values_per_group || reinterpret_cast<uintptr_t>(x) % 16)
        return cudaErrorInvalidValue;
    const size_t elements = size_t(rows) * inner;
    const auto* payload = static_cast<const uint8_t*>(weights.payload);
    packed_bf16_gemv<<<1 + (rows - 1) / 8, 256, size_t(inner) * sizeof(float), stream>>>(
        x, reinterpret_cast<const uint2*>(payload), reinterpret_cast<const uint32_t*>(payload + elements),
        reinterpret_cast<const uint4*>(payload + elements + elements / 2), weights.groups, y, rows, inner);
    return cudaGetLastError();
}

template <int tokens>
static cudaError_t launch_packed_bf16_batch(const float* x, const PackedBf16GemvWeight& weights,
                                          float* y, int rows, int inner, cudaStream_t stream) {
    const size_t elements = size_t(rows) * inner;
    const auto* payload = static_cast<const uint8_t*>(weights.payload);
    const size_t shared_bytes = tokens == 2 ? size_t(inner) * 2 * sizeof(float) : 0;
    packed_bf16_gemv_batch<tokens><<<1 + (rows - 1) / 8, 256, shared_bytes, stream>>>(
        reinterpret_cast<const float4*>(x), reinterpret_cast<const uint2*>(payload),
        reinterpret_cast<const uint32_t*>(payload + elements),
        reinterpret_cast<const uint4*>(payload + elements + elements / 2), weights.groups, y, rows, inner);
    return cudaGetLastError();
}

cudaError_t launch_packed_bf16_gemv_batch(const float* x, const PackedBf16GemvWeight& weights,
                                        float* y, int tokens, int rows, int inner, cudaStream_t stream) {
    if (!x || !y || !weights.payload || !weights.groups || rows <= 0 || inner <= 0 ||
        inner > max_inner || (tokens == 2 && inner > max_inner / 2) ||
        inner % values_per_group || reinterpret_cast<uintptr_t>(x) % 16)
        return cudaErrorInvalidValue;
    switch (tokens) {
        case 2: return launch_packed_bf16_batch<2>(x, weights, y, rows, inner, stream);
        case 3: return launch_packed_bf16_batch<3>(x, weights, y, rows, inner, stream);
        case 4: return launch_packed_bf16_batch<4>(x, weights, y, rows, inner, stream);
        case 5: return launch_packed_bf16_batch<5>(x, weights, y, rows, inner, stream);
        case 6: return launch_packed_bf16_batch<6>(x, weights, y, rows, inner, stream);
        default: return cudaErrorInvalidValue;
    }
}
} // namespace mollm_cuda
