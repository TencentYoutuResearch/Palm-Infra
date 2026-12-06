#include "kernels/cuda/fp8_decode.h"
#include "kernels/cuda/fp8.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "kernels/cuda/bf16.cuh"
#if CUDART_VERSION >= 11080
#include <cuda_fp8.h>
#endif
#include <climits>
#include <algorithm>

namespace mollm_cuda {
namespace {
__global__ void quantize_q8(const float* x, int k, int8_t* out, float* scales) {
    x += size_t(blockIdx.y) * k;
    out += size_t(blockIdx.y) * k;
    scales += size_t(blockIdx.y) * (k / 32);
    __shared__ float reduction[128];
    int i = blockIdx.x * 128 + threadIdx.x;
    float v = i < k ? x[i] : 0.f;
    float scale = detail::activation_e8m0_scale(detail::block_reduce_max<128>(fabsf(v), reduction));
    float coeff = detail::round_e4m3(v / scale);
    float amax = detail::warp_max(fabsf(coeff));
    if (i >= k) return;
    out[i] = static_cast<int8_t>(__float2int_rn(coeff * (amax > 0 ? 127.f / amax : 0.f)));
    if ((i & 31) == 0) scales[i / 32] = scale * (amax > 0 ? amax / 127.f : 1.f);
}

// Accumulate the integer dots in ascending group order, as in the CPU Q8-dot path.
template <bool Round = false>
__global__ void q8_decode(const int* x, const float* xs, const int* weights, const float* ws, float* y,
                          int rows, int groups) {
    // Two lanes fetch one full 32-byte group. Across a half warp the
    // eight adjacent rows are coalesced. Keep scalar FP32 group order.
    x += size_t(blockIdx.y) * groups * 8;
    xs += size_t(blockIdx.y) * groups;
    y += size_t(blockIdx.y) * rows;
    constexpr int group_tile = 128;
    __shared__ int dots[group_tile][8];
    const int lane = threadIdx.x % 2;
    const int row = (threadIdx.x / 2) % 8;
    float sum = 0.f;
    for (int base = 0; base < groups; base += group_tile) {
        const int end = min(group_tile, groups - base);
        for (int g = threadIdx.x / 16; g < end; g += blockDim.x / 16) {
            size_t block = (size_t(blockIdx.x) * groups + base + g) * 8 + row;
            int4 w, a;
            memcpy(&w, weights + block * 8 + lane * 4, sizeof(w));
            memcpy(&a, x + (base + g) * 8 + lane * 4, sizeof(a));
            int dot = __dp4a(w.x, a.x, 0);
            dot = __dp4a(w.y, a.y, dot);
            dot = __dp4a(w.z, a.z, dot);
            dot = __dp4a(w.w, a.w, dot);
            dot += __shfl_down_sync(__activemask(), dot, 1, 2);
            if (!lane) dots[g][row] = dot;
        }
        __syncthreads();
        if (threadIdx.x < 8 && blockIdx.x * 8 + threadIdx.x < rows) {
            int n = blockIdx.x * 8 + threadIdx.x;
            for (int g = 0; g < end; ++g)
                sum = fmaf(float(dots[g][threadIdx.x]), xs[base + g] * ws[size_t(n) * groups + base + g],
                           sum);
        }
        __syncthreads();
    }
    if (threadIdx.x < 8 && blockIdx.x * 8 + threadIdx.x < rows)
        y[blockIdx.x * 8 + threadIdx.x] = Round ? detail::round_bf16(sum) : sum;
}

__global__ void shared_swiglu(float* gate, const float* up, int n, float limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gate += size_t(blockIdx.y) * n;
    up += size_t(blockIdx.y) * n;
    float g = detail::round_bf16(gate[i]), u = detail::round_bf16(up[i]);
    if (limit > 0) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    gate[i] = detail::round_bf16((g / (1.f + expf(-g))) * u);
}

__device__ float decode_e4m3(uint8_t code) {
#if CUDART_VERSION >= 11080
    return __half2float(static_cast<__half>(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
#else
    const unsigned magnitude = code & 127, exponent = magnitude >> 3;
    if (magnitude == 127) return __uint_as_float(0x7fc00000u);
    float v = exponent ? __uint_as_float(((exponent + 120) << 23) | ((magnitude & 7) << 20))
                       : float(magnitude) / 512.0f;
    return code & 128 ? -v : v;
#endif
}
__global__ void unpack_grouped_bf16(const uint8_t* codes, const uint8_t* scales,
                                   int inner, size_t elements, __nv_bfloat16* output) {
    const size_t row_stride = 1 + (inner - 1) / 32;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += size_t(gridDim.x) * blockDim.x) {
        const size_t row = i / inner;
        const int col = int(i % inner);
        const uint8_t exponent = scales[(row / 32) * row_stride + col / 32];
        output[i] = __float2bfloat16_rn(decode_e4m3(codes[i]) * detail::e8m0(exponent));
    }
}

__global__ void quantize_grouped_bf16_input(const float* input, __nv_bfloat16* output,
                                             size_t elements) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float value = input[i];
    const float scale = detail::activation_e8m0_scale(detail::warp_max(fabsf(value)));
    output[i] = __float2bfloat16_rn(detail::round_e4m3(value / scale) * scale);
}

template <typename Source>
__global__ void cast_to_bf16(const Source* input, __nv_bfloat16* output, size_t elements) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = __float2bfloat16(float(input[i]));
}

__global__ void widen_grouped_bf16_output(const __nv_bfloat16* input, float* output,
                                            size_t elements) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = __bfloat162float(input[i]);
}

__global__ void unpack_grouped_half(const uint8_t* codes, const uint8_t* scales, int rows,
                                    int k, size_t elements, __half* packed) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += size_t(gridDim.x) * blockDim.x) {
        const size_t tile_element = i / 8;
        const int row = int(tile_element / k * 8 + i % 8), col = int(tile_element % k);
        float v = 0;
        if (row < rows) {
            const auto exponent = scales[size_t(row / 128) * (1 + (k - 1) / 128) + col / 128];
            v = detail::round_bf16(decode_e4m3(codes[size_t(row) * k + col]) * detail::e8m0(exponent));
        }
        packed[i] = __float2half_rn(v);
    }
}

// One warp reads a row of the checkpoint in 128-byte transactions. Output
// group boundaries and the 128x128 E8M0 tile boundaries are independent.
template <bool Half>
__global__ void grouped_fp8(const float* x, const uint8_t* weights, const uint8_t* scales, float* y,
                            int n, int rank, int k) {
    x += size_t(blockIdx.y) * (n / rank) * k;
    y += size_t(blockIdx.y) * n;
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= n) return;
    const int lane = threadIdx.x % 32;
    const auto* w = reinterpret_cast<const uint32_t*>(weights + size_t(row) * k);
    const auto* a = reinterpret_cast<const float4*>(x + size_t(row / rank) * k);
    const int tiles = 1 + (k - 1) / 128;
    const uint8_t* s = scales + size_t(row / 128) * tiles;
    float sum = 0;
    for (int i = lane; i < k / 4; i += 32) {
        const unsigned word = w[i];
        const float4 v = a[i];
        const float data[] = {v.x, v.y, v.z, v.w};
        const float scale = detail::e8m0(s[i / 32]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // E4M3 times a power of two is exactly BF16 for normal values.
            float weight = detail::round_bf16(decode_e4m3(uint8_t(word >> (j * 8))) * scale);
            if constexpr (Half) weight = __half2float(__float2half_rn(weight));
            sum = fmaf(data[j], weight, sum);
        }
    }
    sum = detail::warp_reduce_sum(sum);
    if (!lane) y[row] = sum;
}
} // namespace

cudaError_t unpack_grouped_fp8_bf16(const uint8_t* codes, const uint8_t* scales,
                                   int rows, int inner, void* packed, cudaStream_t stream) {
    const size_t elements = size_t(rows) * inner;
    unpack_grouped_bf16<<<unsigned(std::min((elements + 255) / 256, size_t(4096))), 256, 0, stream>>>(
        codes, scales, inner, elements, static_cast<__nv_bfloat16*>(packed));
    return cudaGetLastError();
}

cudaError_t quantize_grouped_fp8_bf16(const float* input, void* packed,
                                     int width, int tokens, cudaStream_t stream) {
    const size_t elements = size_t(width) * tokens;
    quantize_grouped_bf16_input<<<unsigned((elements + 255) / 256), 256, 0, stream>>>(
        input, static_cast<__nv_bfloat16*>(packed), elements);
    return cudaGetLastError();
}

cudaError_t cast_half_to_bf16(const void* input, void* output, size_t elements, cudaStream_t stream) {
    cast_to_bf16<__half><<<unsigned((elements + 255) / 256), 256, 0, stream>>>(
        static_cast<const __half*>(input), static_cast<__nv_bfloat16*>(output), elements);
    return cudaGetLastError();
}

cudaError_t cast_float_to_bf16(const float* input, void* output, size_t elements, cudaStream_t stream) {
    cast_to_bf16<float><<<unsigned((elements + 255) / 256), 256, 0, stream>>>(
        input, static_cast<__nv_bfloat16*>(output), elements);
    return cudaGetLastError();
}

cudaError_t widen_grouped_bf16(const void* input, float* output,
                                size_t elements, cudaStream_t stream) {
    widen_grouped_bf16_output<<<unsigned((elements + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input), output, elements);
    return cudaGetLastError();
}

cudaError_t unpack_grouped_fp8_half(const uint8_t* codes, const uint8_t* scales, int rows,
                                    int inner, void* packed, cudaStream_t stream) {
    if (!codes || !scales || !packed || rows <= 0 || inner <= 0) return cudaErrorInvalidValue;
    const size_t elements = ((size_t(rows) + 7) / 8) * 8 * inner;
    const size_t blocks = (elements + 255) / 256;
    unpack_grouped_half<<<unsigned(blocks < 4096 ? blocks : 4096), 256, 0, stream>>>(
        codes, scales, rows, inner, elements, static_cast<__half*>(packed));
    return cudaGetLastError();
}

size_t fp8_q8_decode_scratch(int inner) {
    return inner > 0 && inner % 32 == 0 ? size_t(inner) + size_t(inner / 32) * sizeof(float) : 0;
}
cudaError_t launch_fp8_q8_decode(const float* x, const int8_t* weights, const float* scales, float* y,
                                 int rows, int inner, void* scratch, cudaStream_t stream, int tokens) {
    if (!x || !weights || !scales || !y || !scratch || rows <= 0 || tokens <= 0 ||
        tokens > 65535 || !fp8_q8_decode_scratch(inner))
        return cudaErrorInvalidValue;
    auto* q = static_cast<int8_t*>(scratch);
    auto* xs = reinterpret_cast<float*>(q + size_t(tokens) * inner);
    quantize_q8<<<dim3(1 + (inner - 1) / 128, tokens), 128, 0, stream>>>(x, inner, q, xs);
    q8_decode<<<dim3(1 + (rows - 1) / 8, tokens), 256, 0, stream>>>(reinterpret_cast<const int*>(q), xs,
                                                      reinterpret_cast<const int*>(weights), scales, y,
                                                      rows, inner / 32);
    return cudaGetLastError();
}
size_t fp8_shared_scratch_bytes(int hidden, int intermediate) {
    if (!fp8_q8_decode_scratch(hidden) || !fp8_q8_decode_scratch(intermediate)) return 0;
    return size_t(intermediate) * 2 * sizeof(float) +
           fp8_q8_decode_scratch(std::max(hidden, intermediate));
}
cudaError_t launch_fp8_shared_ffn(const float* x, Q8DecodeMatrix gate, Q8DecodeMatrix up,
                                  Q8DecodeMatrix down, float* output, int hidden, int intermediate,
                                  float limit, void* scratch, cudaStream_t stream, int tokens) {
    if (tokens < 1 || tokens > 65535 || !x || !output || !scratch ||
        !fp8_shared_scratch_bytes(hidden, intermediate) || !gate.codes ||
        !gate.scales || !up.codes || !up.scales || !down.codes || !down.scales)
        return cudaErrorInvalidValue;
    auto* g = static_cast<float*>(scratch);
    auto* u = g + size_t(tokens) * intermediate;
    auto* q = reinterpret_cast<int8_t*>(u + size_t(tokens) * intermediate);
    auto* codes = reinterpret_cast<const int*>(q);
    auto* scales = reinterpret_cast<float*>(q + size_t(tokens) * hidden);
    quantize_q8<<<dim3(1 + (hidden - 1) / 128, tokens), 128, 0, stream>>>(x, hidden, q, scales);
    int tiles = 1 + (intermediate - 1) / 8;
    q8_decode<<<dim3(tiles, tokens), 256, 0, stream>>>(codes, scales, reinterpret_cast<const int*>(gate.codes),
                                         gate.scales, g, intermediate, hidden / 32);
    q8_decode<<<dim3(tiles, tokens), 256, 0, stream>>>(codes, scales, reinterpret_cast<const int*>(up.codes),
                                         up.scales, u, intermediate, hidden / 32);
    shared_swiglu<<<dim3(1 + (intermediate - 1) / 128, tokens), 128, 0, stream>>>(g, u, intermediate, limit);
    scales = reinterpret_cast<float*>(q + size_t(tokens) * intermediate);
    quantize_q8<<<dim3(1 + (intermediate - 1) / 128, tokens), 128, 0, stream>>>(g, intermediate, q, scales);
    q8_decode<true><<<dim3(1 + (hidden - 1) / 8, tokens), 256, 0, stream>>>(
        codes, scales, reinterpret_cast<const int*>(down.codes), down.scales, output, hidden,
        intermediate / 32);
    return cudaGetLastError();
}
cudaError_t launch_grouped_fp8_decode(const float* x, const uint8_t* weights, const uint8_t* scales,
                                      float* y, int groups, int rank, int inner, bool emulate_half,
                                      cudaStream_t stream, int tokens) {
    if (tokens <= 0 || tokens > 65535 || !x || !weights || !scales || !y ||
        groups <= 0 || rank <= 0 || groups > INT_MAX / rank ||
        inner <= 0 || inner % 4 || reinterpret_cast<uintptr_t>(weights) % 4 ||
        reinterpret_cast<uintptr_t>(x) % alignof(float4))
        return cudaErrorInvalidValue;
    int rows = groups * rank, blocks = 1 + (rows - 1) / 8;
    if (emulate_half)
        grouped_fp8<true><<<dim3(blocks, tokens), 256, 0, stream>>>(x, weights, scales, y, rows, rank, inner);
    else
        grouped_fp8<false><<<dim3(blocks, tokens), 256, 0, stream>>>(x, weights, scales, y, rows, rank, inner);
    return cudaGetLastError();
}
} // namespace mollm_cuda
