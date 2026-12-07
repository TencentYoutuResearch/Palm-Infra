#include "kernels/cuda/fp8_decode.h"
#include "kernels/cuda/fp8.cuh"
#include <cuda_fp16.h>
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

cudaError_t unpack_grouped_fp8_half(const uint8_t* codes, const uint8_t* scales, int rows,
                                    int inner, void* packed, cudaStream_t stream) {
    if (!codes || !scales || !packed || rows <= 0 || inner <= 0) return cudaErrorInvalidValue;
    const size_t elements = ((size_t(rows) + 7) / 8) * 8 * inner;
    const size_t blocks = (elements + 255) / 256;
    unpack_grouped_half<<<unsigned(blocks < 4096 ? blocks : 4096), 256, 0, stream>>>(
        codes, scales, rows, inner, elements, static_cast<__half*>(packed));
    return cudaGetLastError();
}

// ---- DeepSeek V4.1: E4M3 weights and activations in 32-wide E8M0 blocks ----
namespace {
// Quantize each 32-element block of a row to E4M3 with a power-of-two scale
// and write the dequantized values back as FP32, as the reference's act_quant
// followed by its GEMM's scale multiply.
__global__ void fp8_block32_activation(const float* x, int k, float* out) {
    const int index = blockIdx.x * 128 + threadIdx.x;
    x += size_t(blockIdx.y) * k;
    out += size_t(blockIdx.y) * k;
    const float value = index < k ? x[index] : 0.f;
    const float scale = detail::activation_e8m0_scale(detail::warp_max(fabsf(value)));
    if (index < k) out[index] = detail::round_e4m3(value / scale) * scale;
}

// y[token][row] = sum over 32-wide blocks of (dot of the block) * weight scale.
// One warp per row; each lane takes every 32nd block, so a lane reads 32
// contiguous weight bytes at a time. The activation row and the E4M3 decode
// table sit in shared memory.
// Two E4M3 codes to two floats with the hardware conversion, exactly: every
// E4M3 value, subnormals included, is a normal FP16 value.
__device__ __forceinline__ float2 e4m3x2(unsigned pair) {
    const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

struct Block32Rows {
    const uint8_t* codes;
    const uint8_t* scales;
    float* y;
    int rows;
};

// y = W x for E4M3 weights with 32x32 E8M0 tiles, one or two matrices in one
// launch (the shared expert's gate and up read the same activation). One warp
// per row, eight rows per block. Each lane loads its next 32-wide block before
// it multiplies the current one, and the activation row sits in shared memory
// with 33 floats per block so lanes on different blocks hit different banks.
//
// Measured on GB10 against the previous form (one matrix per launch, table
// decode, no prefetch, unpadded staging): the large projections went from
// 213-220 to 221-229 GB/s and the shared expert from 189-197 to 210-224.
// Splitting a row across several warps to fill the GPU for small matrices
// made them slower: every extra block stages the whole activation again.
//
// With groups, rows [g * rows_per_group, (g + 1) * rows_per_group) read the
// g-th k-wide slice of the activation row (the grouped output projection).
template <bool Round>
__global__ void fp8_block32_gemm(const float* activation, Block32Rows first, Block32Rows second,
                                 int k, int rows_per_group, int activation_width) {
    extern __shared__ float a[];
    const int groups = k / 32;
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    // rows_per_group is a multiple of 8, so a block's rows share a slice.
    activation += size_t(blockIdx.y) * activation_width + size_t(blockIdx.x * 8 / rows_per_group) * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) a[(i / 32) * 33 + i % 32] = activation[i];
    __syncthreads();
    const bool in_first = row < first.rows;
    const Block32Rows& m = in_first ? first : second;
    const int local = in_first ? row : row - first.rows;
    if (local >= m.rows) return;
    const uint8_t* weight_row = m.codes + size_t(local) * k;
    const uint8_t* scale_row = m.scales + size_t(local / 32) * groups;
    int group = lane;
    uint4 low{}, high{};
    unsigned scale = 0;
    if (group < groups) {
        const uint4* packed = reinterpret_cast<const uint4*>(weight_row + size_t(group) * 32);
        low = packed[0];
        high = packed[1];
        scale = scale_row[group];
    }
    float sum = 0.f;
    while (group < groups) {
        const int next = group + 32;
        uint4 next_low{}, next_high{};
        unsigned next_scale = 0;
        if (next < groups) {
            const uint4* packed = reinterpret_cast<const uint4*>(weight_row + size_t(next) * 32);
            next_low = packed[0];
            next_high = packed[1];
            next_scale = scale_row[next];
        }
        const unsigned words[8] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
        const float* block = a + group * 33;
        float partial = 0.f;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            const float2 w = e4m3x2((words[i / 4] >> (8 * (i % 4))) & 0xffffu);
            partial = fmaf(block[i], w.x, partial);
            partial = fmaf(block[i + 1], w.y, partial);
        }
        sum = fmaf(partial, detail::e8m0(scale), sum);
        low = next_low;
        high = next_high;
        scale = next_scale;
        group = next;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane) m.y[size_t(blockIdx.y) * m.rows + local] = Round ? detail::round_bf16(sum) : sum;
}

template <bool Round>
void launch_block32_rows(const float* activation, Block32Rows first, Block32Rows second, int k,
                         int tokens, cudaStream_t stream, int groups = 1) {
    const int rows = first.rows + second.rows;
    fp8_block32_gemm<Round><<<dim3(1 + (rows - 1) / 8, tokens), 256, size_t(k / 32) * 33 * sizeof(float), stream>>>(
        activation, first, second, k, groups > 1 ? rows / groups : rows + 8, groups * k);
}

template <bool Round>
void launch_block32_gemm(const float* activation, Fp8Block32Matrix w, float* y, int rows, int k,
                         int tokens, cudaStream_t stream, int groups = 1) {
    launch_block32_rows<Round>(activation, {w.codes, w.scales, y, rows}, {nullptr, nullptr, nullptr, 0}, k,
                               tokens, stream, groups);
}

bool block32_shape(int rows, int k, int tokens) {
    // The padded activation row (33 floats per 32) must fit in 48 KiB.
    return rows > 0 && k > 0 && k % 32 == 0 && (k / 32) * 33 <= 12288 && tokens > 0 && tokens <= 65535;
}
} // namespace

size_t fp8_block32_scratch(int inner, int tokens, int groups) {
    return block32_shape(1, inner, tokens) && groups > 0 && groups <= INT_MAX / inner
               ? size_t(groups) * inner * tokens * sizeof(float) : 0;
}

cudaError_t launch_fp8_block32_projection(const float* x, Fp8Block32Matrix weight, float* y, int rows,
                                          int inner, void* scratch, cudaStream_t stream, int tokens,
                                          int groups) {
    if (!block32_shape(rows, inner, tokens) || !fp8_block32_scratch(inner, tokens, groups) ||
        rows % groups || (groups > 1 && (rows / groups) % 32) ||
        !x || !y || !scratch || !weight.codes || !weight.scales ||
        reinterpret_cast<uintptr_t>(weight.codes) % alignof(uint4))
        return cudaErrorInvalidValue;
    auto* activation = static_cast<float*>(scratch);
    const int width = groups * inner;
    fp8_block32_activation<<<dim3(1 + (width - 1) / 128, tokens), 128, 0, stream>>>(x, width, activation);
    launch_block32_gemm<false>(activation, weight, y, rows, inner, tokens, stream, groups);
    return cudaGetLastError();
}

size_t fp8_block32_shared_scratch(int hidden, int intermediate, int tokens) {
    if (!block32_shape(intermediate, hidden, tokens) || !block32_shape(hidden, intermediate, tokens)) return 0;
    return (size_t(2) * intermediate + std::max(hidden, intermediate)) * tokens * sizeof(float);
}

cudaError_t launch_fp8_block32_shared_ffn(const float* x, Fp8Block32Matrix gate, Fp8Block32Matrix up,
                                          Fp8Block32Matrix down, float* output, int hidden,
                                          int intermediate, float limit, void* scratch,
                                          cudaStream_t stream, int tokens) {
    if (!fp8_block32_shared_scratch(hidden, intermediate, tokens) || !x || !output || !scratch ||
        !gate.codes || !gate.scales || !up.codes || !up.scales || !down.codes || !down.scales)
        return cudaErrorInvalidValue;
    auto* g = static_cast<float*>(scratch);
    auto* u = g + size_t(tokens) * intermediate;
    auto* activation = u + size_t(tokens) * intermediate;
    fp8_block32_activation<<<dim3(1 + (hidden - 1) / 128, tokens), 128, 0, stream>>>(x, hidden, activation);
    // Gate and up read the same activation: one launch covers both.
    launch_block32_rows<false>(activation, {gate.codes, gate.scales, g, intermediate},
                               {up.codes, up.scales, u, intermediate}, hidden, tokens, stream);
    // Rounds gate and up to BF16, clamps, and leaves round(silu(gate) * up) in g.
    shared_swiglu<<<dim3(1 + (intermediate - 1) / 128, tokens), 128, 0, stream>>>(g, u, intermediate, limit);
    fp8_block32_activation<<<dim3(1 + (intermediate - 1) / 128, tokens), 128, 0, stream>>>(
        g, intermediate, activation);
    launch_block32_gemm<true>(activation, down, output, hidden, intermediate, tokens, stream);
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
