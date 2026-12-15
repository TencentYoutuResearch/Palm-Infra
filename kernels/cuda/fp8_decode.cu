#include "kernels/cuda/fp8_planes.cuh"
#include "kernels/cuda/fp8_decode.h"
#include "kernels/cuda/fp8.cuh"
#include <type_traits>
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

__device__ float shared_swiglu_value(float gate, float up, float limit) {
    float g = detail::round_bf16(gate), u = detail::round_bf16(up);
    if (limit > 0) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return detail::round_bf16((g / (1.f + expf(-g))) * u);
}

template<bool Quantize = false>
__global__ void shared_swiglu(float* gate, const float* up, int n, float limit, float* activation = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t at = size_t(blockIdx.y) * n + i;
    const float value = shared_swiglu_value(gate[at], up[at], limit);
    if constexpr (Quantize)
        activation[at] = detail::fp8_block32_round(value);
    else
        gate[at] = value;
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
    const float converted = detail::fp8_block32_round(value);
    if (index < k) out[index] = converted;
}

__global__ void fp8_activation_and_router_input(const float* x, int hidden, float* activation, float* router) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t position = size_t(blockIdx.y) * hidden + index;
    const float value = index < hidden ? x[position] : 0.f;
    const float converted = detail::fp8_block32_round(value);
    if (index < hidden) {
        router[position] = value;
        activation[position] = converted;
    }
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

template <typename Stored>
__device__ __forceinline__ float fp8_stage_value(Stored value) {
    if constexpr (std::is_same_v<Stored, uint16_t>) return __uint_as_float(uint32_t(value) << 16);
    else return value;
}

// y = W x for E4M3 weights with 32x32 E8M0 tiles, one or two matrices in one
// launch (the shared expert's gate and up read the same activation). Each warp
// computes one row. Each lane loads its next 32-wide block before it multiplies
// the current one, and the activation row sits in shared memory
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
template <bool Round, int Warps, bool QuantizeInput = false, int Tokens = 1>
__global__ __launch_bounds__(Warps * 32) void fp8_block32_gemm(
    const float* activation, Block32Rows first, Block32Rows second,
    int k, int rows_per_group, int activation_width) {
    using Stored = std::conditional_t<(Tokens > 1), uint16_t, float>;
    extern __shared__ uint32_t shared_words[];
    auto* a = reinterpret_cast<Stored*>(shared_words);
    const int groups = k / 32;
    const int stride = groups * 33;
    const int row = blockIdx.x * Warps + threadIdx.x / 32, lane = threadIdx.x % 32;
    // Each block stays within one group and stages that group's input slice.
    activation += size_t(blockIdx.y) * Tokens * activation_width + size_t(blockIdx.x * Warps / rows_per_group) * k;
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            float value = activation[size_t(token) * activation_width + i];
            if constexpr (QuantizeInput) value = detail::fp8_block32_round(value);
            const int slot = token * stride + (i / 32) * 33 + i % 32;
            // Scaled E4M3 values already have zero low FP32 bits.
            if constexpr (Tokens > 1) a[slot] = __float_as_uint(value) >> 16;
            else a[slot] = value;
        }
    }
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
    float sums[Tokens] = {};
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
        const auto* block = a + group * 33;
        float partial[Tokens] = {};
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            const float2 w = e4m3x2((words[i / 4] >> (8 * (i % 4))) & 0xffffu);
#pragma unroll
            for (int token = 0; token < Tokens; ++token) {
                const auto* row_activation = block + token * stride;
                partial[token] = fmaf(fp8_stage_value(row_activation[i]), w.x, partial[token]);
                partial[token] = fmaf(fp8_stage_value(row_activation[i + 1]), w.y, partial[token]);
            }
        }
#pragma unroll
        for (int token = 0; token < Tokens; ++token)
            sums[token] = fmaf(partial[token], detail::e8m0(scale), sums[token]);
        low = next_low;
        high = next_high;
        scale = next_scale;
        group = next;
    }
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            sums[token] += __shfl_down_sync(0xffffffffu, sums[token], offset);
        if (!lane)
            m.y[(size_t(blockIdx.y) * Tokens + token) * m.rows + local] =
                Round ? detail::round_bf16(sums[token]) : sums[token];
    }
}

__device__ __forceinline__ uint32_t fp8_exception_mask(PackedFp8Block32Matrix compressed, size_t group) {
    const uint2 tile = reinterpret_cast<const uint2*>(compressed.directory)[group / 32];
    const uint32_t bit = 1u << (group % 32);
    if (!(tile.x & bit)) return 0;
    return compressed.exceptions[tile.y + __popc(tile.x & (bit - 1))];
}

struct CompactBlock {
    uint32_t words[8]{};
    uint32_t mask = 0;
};
__device__ __forceinline__ CompactBlock load_compact_block(PackedFp8Block32Matrix weight, size_t block) {
    const auto* address = weight.codes + block * 7;
    CompactBlock result;
#pragma unroll
    for (int i = 0; i < 7; ++i) result.words[i] = address[i];
    result.mask = fp8_exception_mask(weight, block);
    return result;
}
__device__ __forceinline__ float fp8_compact_partial(const CompactBlock& weight, const float* activation) {
    const auto* words = weight.words;
    const uint32_t mask = weight.mask;
    float result = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
        constexpr uint32_t pair_mask = (1u << 14) - 1;
        const int offset = 7 * i;
        const uint32_t pair = __funnelshift_r(words[offset / 32], words[offset / 32 + 1], offset % 32) & pair_mask;
        const uint32_t code_bits = (pair & 0x3f) | ((pair & 0x1fc0) << 1) | ((pair & 0x2000) << 2);
        const uint32_t high = 0x4040u ^ ((mask >> i & 1u) << 6) ^ ((mask >> (i + 1) & 1u) << 14);
        const float2 codes = e4m3x2(code_bits | high);
        result = fmaf(activation[i], codes.x, result);
        result = fmaf(activation[i + 1], codes.y, result);
    }
    return result;
}

template <int Warps, bool Round>
__global__ __launch_bounds__(32 * Warps) void fp8_exception_gemm(const float* x, PackedFp8Block32Matrix w,
    float* y, int k, int rows_per_group, int rows, int activation_width) {
    extern __shared__ float a[];
    const int groups = k / 32;
    const int first = blockIdx.x * Warps;
    x += size_t(blockIdx.y) * activation_width + size_t(first / rows_per_group) * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        a[(i / 32) * 33 + i % 32] = x[i];
    __syncthreads();
    const int lane = threadIdx.x % 32;
    const int row = first + threadIdx.x / 32;
    if (row >= rows) return;
    const auto* scales = w.scales + size_t(row / 32) * groups;
    float sum = 0.f;
    const size_t offset = size_t(row) * groups;
    CompactBlock current;
    if (lane < groups) current = load_compact_block(w, offset + lane);
    for (int g = lane; g < groups; g += 32) {
        CompactBlock next;
        if (g + 32 < groups) next = load_compact_block(w, offset + g + 32);
        const float dot = fp8_compact_partial(current, a + g * 33);
        sum = fmaf(dot, detail::e8m0(scales[g]), sum);
        current = next;
    }
#pragma unroll
    for (int step = 16; step > 0; step /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (!lane) y[size_t(blockIdx.y) * rows + row] = Round ? detail::round_bf16(sum) : sum;
}

template <int Tokens, int Stride, typename Stored, typename Select>
__device__ __forceinline__ void fp8_exponent_plane_dot(
    const Fp8ExponentPlaneMatrix& weight, size_t block, uint32_t offset, unsigned tags,
    Select select, const Stored* activation, float scale, float (&sums)[Tokens]) {
    float dots[Tokens] = {};
    detail::decode_plane_pairs(weight, block, offset, tags, select, [&](int i, uint32_t pair) {
        const float2 value = e4m3x2(pair);
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            const auto* row = activation + token * Stride;
            if constexpr (std::is_same_v<Stored, uint32_t>) {
                const unsigned pair_bits = row[i / 2];
                dots[token] = fmaf(__uint_as_float(pair_bits << 16), value.x, dots[token]);
                dots[token] = fmaf(__uint_as_float(pair_bits & 0xffff0000u), value.y, dots[token]);
            } else {
                dots[token] = fmaf(fp8_stage_value(row[i]), value.x, dots[token]);
                dots[token] = fmaf(fp8_stage_value(row[i + 1]), value.y, dots[token]);
            }
        }
    });
#pragma unroll
    for (int token = 0; token < Tokens; ++token)
        sums[token] = fmaf(dots[token], scale, sums[token]);
}

// One 32-bit shared load feeds two FMAs. A 17-word stride keeps lanes
// in different banks. The 8192 x 6 case needs the tighter 33-half layout.
template <int Inner, int Tokens>
struct PlaneStage {
    static constexpr bool paired = Tokens >= 3 && !(Inner == 8192 && Tokens == 6);
    using Stored = std::conditional_t<paired, uint32_t, std::conditional_t<(Tokens > 2), uint16_t, float>>;
    static constexpr int pitch = paired ? 17 : 33;
    static constexpr int stride = Inner / 32 * pitch;
    static constexpr int bytes = stride * Tokens * sizeof(Stored);
};

template <int Inner, int Warps, bool Round, int Tokens = 1, bool SelectorsInPadding = false>
__global__ __launch_bounds__(Warps * 32) void fp8_exponent_plane_gemm(
    const float* x, Fp8ExponentPlaneMatrix weight, float* y, int rows_per_group, int rows, int width) {
    using Stage = PlaneStage<Inner, Tokens>;
    using Stored = typename Stage::Stored;
    extern __shared__ uint32_t shared_words[];
    auto* activation = reinterpret_cast<Stored*>(shared_words);
    constexpr int groups = Inner / 32, bands = (groups + 31) / 32;
    constexpr int activation_stride = Stage::stride;
    uint32_t* selectors = nullptr;
    if constexpr (SelectorsInPadding) {
        // Six 8192-wide rows fill the GB10 opt-in shared memory budget.
        // The 16-bit selectors fit in the padding of the first activation row.
        static_assert(Tokens > 2 && groups >= 16);
    } else {
        __shared__ uint32_t table[16];
        selectors = table;
    }
    const int first = blockIdx.x * Warps;
    if (threadIdx.x < 16) {
        unsigned selector = 0, next = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool present = (threadIdx.x >> i) & 1u;
            selector |= (present ? next++ : 4u) << (i * 4);
        }
        if constexpr (SelectorsInPadding)
            activation[threadIdx.x * 33 + 32] = selector;
        else
            selectors[threadIdx.x] = selector;
    }
    x += size_t(blockIdx.y) * Tokens * width + size_t(first / rows_per_group) * Inner;
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const auto* input = x + size_t(token) * width;
        // Scaled E4M3 inputs have zero low 16 FP32 bits.
        if constexpr (Stage::paired) {
            for (int i = threadIdx.x; i < Inner / 2; i += blockDim.x) {
                const float2 pair = make_float2(input[2 * i], input[2 * i + 1]);
                activation[token * activation_stride + i / 16 * Stage::pitch + i % 16] =
                    __byte_perm(__float_as_uint(pair.x), __float_as_uint(pair.y), 0x7632);
            }
        } else {
            for (int i = threadIdx.x; i < Inner; i += blockDim.x) {
                const int slot = token * activation_stride + i / 32 * Stage::pitch + i % 32;
                if constexpr (Tokens > 2) activation[slot] = __float_as_uint(input[i]) >> 16;
                else activation[slot] = input[i];
            }
        }
    }
    __syncthreads();
    const int row = first + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const auto* scales = weight.scales + size_t(row / 32) * groups;
    const auto select = [&](unsigned flags) {
        if constexpr (SelectorsInPadding) return uint32_t(activation[flags * 33 + 32]);
        else return selectors[flags];
    };
    float sums[Tokens] = {};
#pragma unroll
    for (int band = 0; band < bands; ++band) {
        const int g = band * 32 + lane;
        if (g >= groups) break;
        const size_t block = size_t(row) * groups + g;
        const unsigned tags = weight.tags[block];
        const unsigned bytes = __popc(tags);
        unsigned prefix = bytes;
        const unsigned active = __activemask();
#pragma unroll
        for (int stride = 1; stride < 32; stride *= 2) {
            const unsigned previous = __shfl_up_sync(active, prefix, stride);
            if (lane >= stride) prefix += previous;
        }
        const uint32_t offset = weight.offsets[size_t(row) * bands + band] + prefix - bytes;
        fp8_exponent_plane_dot<Tokens, activation_stride>(weight, block, offset, tags, select,
            activation + g * Stage::pitch, detail::e8m0(scales[g]), sums);
    }
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
#pragma unroll
        for (int step = 16; step > 0; step /= 2)
            sums[token] += __shfl_down_sync(0xffffffffu, sums[token], step);
        if (!lane)
            y[(size_t(blockIdx.y) * Tokens + token) * rows + row] =
                Round ? detail::round_bf16(sums[token]) : sums[token];
    }
}

template <bool Round, int Warps = 8, bool QuantizeInput = false>
void launch_block32_rows(const float* activation, Block32Rows first, Block32Rows second, int k,
                         int tokens, cudaStream_t stream, int groups = 1) {
    const int rows = first.rows + second.rows;
    const int width = groups > 1 ? rows / groups : rows + Warps;
    const size_t shared_bytes = size_t(k / 32) * 33 * sizeof(float);
    fp8_block32_gemm<Round, Warps, QuantizeInput><<<dim3(1 + (rows - 1) / Warps, tokens),
        Warps * 32, shared_bytes, stream>>>(activation, first, second, k, width, groups * k);
}

template <bool Round, int Warps = 8, bool QuantizeInput = false>
void launch_block32_gemm(const float* activation, Fp8Block32Matrix w, float* y, int rows, int k,
                         int tokens, cudaStream_t stream, int groups = 1) {
    launch_block32_rows<Round, Warps, QuantizeInput>(
        activation, {w.codes, w.scales, y, rows}, {nullptr, nullptr, nullptr, 0}, k, tokens, stream, groups);
}

template <bool Round, int Tokens, int Warps>
bool launch_block32_reuse(const float* activation, Block32Rows first, Block32Rows second,
                          int k, cudaStream_t stream) {
    const size_t bytes = size_t(k / 32) * 33 * Tokens * sizeof(uint16_t);
    if (bytes > 48 * 1024 &&
        cudaFuncSetAttribute(fp8_block32_gemm<Round, Warps, false, Tokens>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const int rows = first.rows + second.rows;
    fp8_block32_gemm<Round, Warps, false, Tokens>
        <<<dim3(1 + (rows - 1) / Warps), Warps * 32, bytes, stream>>>(activation, first, second, k, rows, k);
    return true;
}

template <bool Round, int Warps = 16>
void launch_block32_projection_rows(const float* activation, Block32Rows first, Block32Rows second,
                                     int k, int tokens, cudaStream_t stream, bool reuse_weights) {
    if (reuse_weights) {
        bool launched = false;
        switch (tokens) {
            case 2: launched = launch_block32_reuse<Round, 2, Warps>(activation, first, second, k, stream); break;
            case 3: launched = launch_block32_reuse<Round, 3, Warps>(activation, first, second, k, stream); break;
            case 4: launched = launch_block32_reuse<Round, 4, Warps>(activation, first, second, k, stream); break;
            case 5: launched = launch_block32_reuse<Round, 5, Warps>(activation, first, second, k, stream); break;
            case 6: launched = launch_block32_reuse<Round, 6, Warps>(activation, first, second, k, stream); break;
        }
        if (launched) return;
    }
    launch_block32_rows<Round>(activation, first, second, k, tokens, stream);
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
                                          int groups, bool round_output, bool tune_decode,
                                          bool reuse_weights) {
    if (!block32_shape(rows, inner, tokens) || !fp8_block32_scratch(inner, tokens, groups) ||
        rows % groups || (groups > 1 && (rows / groups) % 32) ||
        !x || !y || !scratch || !weight.codes || !weight.scales ||
        reinterpret_cast<uintptr_t>(weight.codes) % alignof(uint4))
        return cudaErrorInvalidValue;
    // The smaller V4.1 input projections can quantize once per block
    // while staging the input. Larger projections prepare it once globally.
    if (tune_decode && tokens == 1 && groups == 1 && inner == 5120 &&
        (rows == 512 || rows == 1280)) {
        if (round_output)
            launch_block32_gemm<true, 32, true>(x, weight, y, rows, inner, tokens, stream);
        else
            launch_block32_gemm<false, 32, true>(x, weight, y, rows, inner, tokens, stream);
        return cudaGetLastError();
    }
    auto* activation = static_cast<float*>(scratch);
    const int width = groups * inner;
    fp8_block32_activation<<<dim3(1 + (width - 1) / 128, tokens), 128, 0, stream>>>(x, width, activation);
    // Query and Engram projections benefit from one weight scan per block.
    // The smaller 512-row KV projection does better with the per-token kernel.
    const bool query_projection = rows == 1280 && inner == 5120;
    const bool engram_projection = rows == 25600 && inner == 6144;
    if (reuse_weights && (query_projection || engram_projection) && groups == 1 && tokens >= 2 && tokens <= 6) {
        const Block32Rows projection{weight.codes, weight.scales, y, rows};
        const Block32Rows empty{nullptr, nullptr, nullptr, 0};
        if (round_output)
            launch_block32_projection_rows<true, 32>(activation, projection, empty, inner, tokens, stream, true);
        else
            launch_block32_projection_rows<false, 32>(activation, projection, empty, inner, tokens, stream, true);
        return cudaGetLastError();
    }
    if (tune_decode && tokens == 1 && inner >= 4096 && rows >= 512 && groups > 1) {
        // A wider block shares one staging load across more rows of the group.
        if (round_output)
            launch_block32_gemm<true, 32>(activation, weight, y, rows, inner, tokens, stream, groups);
        else
            launch_block32_gemm<false, 32>(activation, weight, y, rows, inner, tokens, stream, groups);
        return cudaGetLastError();
    }
    if (round_output)
        launch_block32_gemm<true>(activation, weight, y, rows, inner, tokens, stream, groups);
    else
        launch_block32_gemm<false>(activation, weight, y, rows, inner, tokens, stream, groups);
    return cudaGetLastError();
}

cudaError_t launch_packed_fp8_block32_projection(const float* x, PackedFp8Block32Matrix weight,
    float* y, int rows, int inner, void* scratch, cudaStream_t stream, int tokens,
    int groups, bool round_output) {
    if (!block32_shape(rows, inner, tokens) || !fp8_block32_scratch(inner, tokens, groups) ||
        !x || !y || !scratch || !weight.codes || !weight.scales ||
        !weight.directory || !weight.exceptions ||
        rows % groups || (rows / groups) % 32)
        return cudaErrorInvalidValue;
    auto* activation = static_cast<float*>(scratch);
    const int width = groups * inner;
    fp8_block32_activation<<<dim3(1 + (width - 1) / 128, tokens), 128, 0, stream>>>(
        x, width, activation);
    const size_t shared = size_t(inner / 32) * 33 * sizeof(float);
    const int rows_per_group = rows / groups;
    auto launch = [&](auto warps, auto round) {
        constexpr int count = decltype(warps)::value;
        fp8_exception_gemm<count, decltype(round)::value>
            <<<dim3(rows / count, tokens), count * 32, shared, stream>>>(
                activation, weight, y, inner, rows_per_group, rows, width);
    };
    auto select = [&](auto warps) {
        if (round_output) launch(warps, std::true_type{});
        else launch(warps, std::false_type{});
    };
    if (inner >= 4096) select(std::integral_constant<int, 32>{});
    else select(std::integral_constant<int, 8>{});
    return cudaGetLastError();
}

cudaError_t launch_fp8_exponent_plane_projection(const float* x, Fp8ExponentPlaneMatrix weight,
    float* y, int rows, int inner, void* scratch, cudaStream_t stream, int tokens,
    int groups, bool round_output, int shared_weight_rows) {
    if ((inner != 1280 && inner != 4096 && inner != 8192) ||
        !block32_shape(rows, inner, tokens) || !fp8_block32_scratch(inner, tokens, groups) ||
        rows % groups || (rows / groups) % 32 || shared_weight_rows < 1 || shared_weight_rows > 6 ||
        !x || !y || !scratch ||
        !weight.codes || !weight.tags || !weight.offsets || !weight.corrections || !weight.scales)
        return cudaErrorInvalidValue;
    auto* activation = static_cast<float*>(scratch);
    const int width = groups * inner;
    fp8_block32_activation<<<dim3(1 + (width - 1) / 128, tokens), 128, 0, stream>>>(
        x, width, activation);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    const int rows_per_group = rows / groups;
    auto launch = [&](auto k, auto warps, auto round) {
        constexpr int k_width = decltype(k)::value, count = decltype(warps)::value;
        constexpr bool rounded = decltype(round)::value;
        constexpr int reuse_warps = k_width == 1280 ? 16 : count;
        int done = 0;
        auto launch_rows = [&](auto size) {
            constexpr int chunk = decltype(size)::value;
            constexpr int threads = (chunk == 1 ? count : reuse_warps) * 32;
            constexpr int bytes = PlaneStage<k_width, chunk>::bytes;
            constexpr bool selectors_in_padding = k_width == 8192 && chunk == 6;
            constexpr int selector_bytes = selectors_in_padding ? 0 : 16 * sizeof(uint32_t);
            const int blocks = (tokens - done) / chunk;
            if (shared_weight_rows < chunk || !blocks) return cudaSuccess;
            if constexpr (bytes + selector_bytes > 48 * 1024) {
                if (cudaFuncSetAttribute(
                    fp8_exponent_plane_gemm<k_width, threads / 32, rounded, chunk, selectors_in_padding>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
                    cudaGetLastError();
                    return cudaSuccess;
                }
            }
            fp8_exponent_plane_gemm<k_width, threads / 32, rounded, chunk, selectors_in_padding>
                <<<dim3(rows / (threads / 32), blocks), threads, bytes, stream>>>(
                    activation + size_t(done) * width, weight, y + size_t(done) * rows,
                    rows_per_group, rows, width);
            done += chunk * blocks;
            return cudaGetLastError();
        };
        // A grid handles all complete token groups. Smaller launches consume
        // the tail or take over when a larger shared-memory request fails.
        if (shared_weight_rows >= 3) {
            if (const auto status = launch_rows(std::integral_constant<int, 6>{}); status != cudaSuccess)
                return status;
            // If the wide 8192 projection could not opt in to enough shared
            // memory, its six rows can still share weights in two groups of three.
            if (tokens != 6 || k_width != 8192 || shared_weight_rows < 6) {
                if (const auto status = launch_rows(std::integral_constant<int, 5>{}); status != cudaSuccess)
                    return status;
                if (const auto status = launch_rows(std::integral_constant<int, 4>{}); status != cudaSuccess)
                    return status;
            }
            if (const auto status = launch_rows(std::integral_constant<int, 3>{}); status != cudaSuccess)
                return status;
        }
        if (const auto status = launch_rows(std::integral_constant<int, 2>{}); status != cudaSuccess)
            return status;
        return launch_rows(std::integral_constant<int, 1>{});
    };
    auto select = [&](auto round) {
        if (inner == 1280) return launch(std::integral_constant<int, 1280>{}, std::integral_constant<int, 8>{}, round);
        if (inner == 4096) return launch(std::integral_constant<int, 4096>{}, std::integral_constant<int, 32>{}, round);
        return launch(std::integral_constant<int, 8192>{}, std::integral_constant<int, 32>{}, round);
    };
    return round_output ? select(std::true_type{}) : select(std::false_type{});
}

cudaError_t launch_shared_swiglu(float* gate, const float* up, int width, int tokens,
                                  float limit, cudaStream_t stream) {
    shared_swiglu<false><<<dim3((width + 127) / 128, tokens), 128, 0, stream>>>(gate, up, width, limit);
    return cudaGetLastError();
}

size_t fp8_block32_shared_scratch(int hidden, int intermediate, int tokens) {
    if (!block32_shape(intermediate, hidden, tokens) || !block32_shape(hidden, intermediate, tokens)) return 0;
    return (size_t(2) * intermediate + std::max(hidden, intermediate)) * tokens * sizeof(float);
}

cudaError_t launch_fp8_block32_shared_ffn(const float* x, Fp8Block32Matrix gate, Fp8Block32Matrix up,
                                          Fp8Block32Matrix down, float* output, int hidden,
                                          int intermediate, float limit, void* scratch,
                                          cudaStream_t stream, int tokens, Fp8RouterStage router,
                                          bool reuse_weights) {
    if (!fp8_block32_shared_scratch(hidden, intermediate, tokens) || !x || !output || !scratch ||
        !gate.codes || !gate.scales || !up.codes || !up.scales || !down.codes || !down.scales ||
        (router.mapped_input && !router.ready))
        return cudaErrorInvalidValue;
    auto* g = static_cast<float*>(scratch);
    auto* u = g + size_t(tokens) * intermediate;
    auto* activation = u + size_t(tokens) * intermediate;
    const int blocks = 1 + (hidden - 1) / 128;
    if (router.mapped_input) {
        fp8_activation_and_router_input<<<dim3(blocks, tokens), 128, 0, stream>>>(
            x, hidden, activation, router.mapped_input);
        // The CPU may read the router input while the projections continue.
        const auto recorded = cudaEventRecord(router.ready, stream);
        if (recorded != cudaSuccess) return recorded;
    } else {
        fp8_block32_activation<<<dim3(blocks, tokens), 128, 0, stream>>>(x, hidden, activation);
    }
    // Gate and up read the same activation: one launch covers both.
    launch_block32_projection_rows<false>(activation, {gate.codes, gate.scales, g, intermediate},
        {up.codes, up.scales, u, intermediate}, hidden, tokens, stream, reuse_weights);
    // Preserve the BF16 gate, up, and SwiGLU boundaries before down-input quantization.
    shared_swiglu<true><<<dim3(1 + (intermediate - 1) / 128, tokens), 128, 0, stream>>>(
        g, u, intermediate, limit, activation);
    launch_block32_projection_rows<true>(activation, {down.codes, down.scales, output, hidden},
        {nullptr, nullptr, nullptr, 0}, intermediate, tokens, stream, reuse_weights);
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
    shared_swiglu<false><<<dim3(1 + (intermediate - 1) / 128, tokens), 128, 0, stream>>>(g, u, intermediate, limit);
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
