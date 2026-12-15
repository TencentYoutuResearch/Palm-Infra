#include "kernels/cuda/mxfp4.h"
#include "kernels/cuda/bf16.cuh"
#include "kernels/cuda/fp8.cuh"
#include <cuda_runtime.h>
#include <type_traits>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#if CUDART_VERSION >= 11080
#include <cuda_fp8.h>
#endif

namespace mollm_cuda {
namespace {
// Two signed-byte dot products preserve the CPU reference's E4M3 activation
// approximation, including the finer residual from each 32-value group.
struct alignas(16) ActivationBlock {
    int8_t primary[32], residual[32];
    float scale, residual_scale;
};

struct alignas(16) ExactActivationBlock {
    int8_t low[32], middle[32], high[32];
    float scale;
};

// E4M3 codes for the tensor-core path: the instruction takes them as they are.
struct alignas(4) CodeActivationBlock {
    uint8_t code[32];
    float scale;
};

struct Mxfp4ExpertRows {
    Mxfp4Matrix gate_up, down;
    float weights[mxfp4_v41_expert_rows_capacity];
};

struct CompactExpertRows : Mxfp4ExpertRows {};
struct PrefillExpertRows : Mxfp4ExpertRows {
    int top_k;
    int slots[mxfp4_v41_expert_rows_capacity];
};

template<typename Jobs>
__device__ __forceinline__ float down_input_weight(const Jobs& jobs, int slot) {
    if constexpr (std::is_same_v<Jobs, Mxfp4Jobs>) return jobs.experts[slot].down_input_weight;
    else return jobs.weights[slot];
}

template <bool Down, typename Block, typename Jobs = Mxfp4Jobs>
__global__ void quantize_input(Jobs jobs, const float* input, int k, float limit,
                               Block* output) {
    __shared__ float reduction[128];
    const int index = blockIdx.x * 128 + threadIdx.x;
    const int job = blockIdx.y;
    if constexpr (Down && std::is_same_v<Jobs, Mxfp4V41Batch>) {
        // All threads of an inactive block exit before reading unwritten gate/up rows.
        if (!(jobs.active_slots & (uint64_t{1} << job))) return;
    }
    float x = 0.0f;
    if (index < k) {
        if constexpr (Down) {
            const float* gate_up = input + size_t(job) * 2 * k;
            float gate = gate_up[index], up = gate_up[k + index];
            if (limit > 0.0f) {
                gate = fminf(gate, limit);
                up = fminf(fmaxf(up, -limit), limit);
            }
            // SiLU as the reference evaluates it: a division, not a reciprocal.
            x = detail::round_bf16((gate / (1.0f + expf(-gate))) * up *
                                   down_input_weight(jobs, job));
        } else {
            x = input[size_t(job) * k + index];
        }
    }
    constexpr bool codes = std::is_same_v<Block, CodeActivationBlock>;
    constexpr bool exact = std::is_same_v<Block, ExactActivationBlock> || codes;
    const float maximum = exact ? detail::warp_max(fabsf(x))
                                : detail::block_reduce_max<128>(fabsf(x), reduction);
    const float fp8_scale = detail::activation_e8m0_scale(maximum);
    const float coefficient = detail::round_e4m3(x / fp8_scale);
    const int lane = index % 32;
    if constexpr (codes) {
        if (index >= k) return;
        auto& block = output[size_t(job) * (k / 32) + index / 32];
        block.code[lane] = __nv_cvt_float_to_fp8(coefficient, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0) block.scale = fp8_scale;
    } else if constexpr (exact) {
        if (index >= k) return;
        auto& block = output[size_t(job) * (k / 32) + index / 32];
        // Every finite E4M3 number is an integer multiple of 2^-9. Split
        // that signed integer into three base-128 digits for DP4A.
        const int integer = __float2int_rn(coefficient * 512.f);
        const int magnitude = abs(integer);
        const int sign = integer < 0 ? -1 : 1;
        block.low[lane] = sign * (magnitude & 127);
        block.middle[lane] = sign * ((magnitude >> 7) & 127);
        block.high[lane] = sign * (magnitude >> 14);
        if (lane == 0) block.scale = fp8_scale * (1.f / 512.f);
    } else {
        const float group_max = detail::warp_max(fabsf(coefficient));
        const float scale = fp8_scale * (group_max > 0 ? group_max / 127.0f : 1.0f);
        const int primary = __float2int_rn(coefficient * (group_max > 0 ? 127.0f / group_max : 0.0f));
        const float residual = fmaf(-float(primary), scale, coefficient * fp8_scale);
        const float rmax = detail::warp_max(fabsf(residual));
        if (index >= k) return;
        auto& block = output[size_t(job) * (k / 32) + index / 32];
        block.primary[lane] = static_cast<int8_t>(primary);
        block.residual[lane] =
            static_cast<int8_t>(__float2int_rn(residual * (rmax > 0 ? 127.0f / rmax : 0.0f)));
        if (lane == 0) {
            block.scale = scale;
            block.residual_scale = rmax > 0 ? rmax / 127.0f : 1.0f;
        }
    }
}

// Decode four E2M1 nibbles into signed byte lanes for one DP4A.
__device__ int coefficients(unsigned nibbles) {
    unsigned magnitude = __byte_perm(0x03020100u, 0x0c080604u, nibbles & 0x7777u);
    unsigned sign = __byte_perm(0u, 0xffffffffu, (nibbles >> 1) & 0x4444u);
    return __vsub4(magnitude ^ sign, sign);
}

__device__ __forceinline__ float scaled_exact_dot(int low, int mid, int high, float scale) {
    // Match the checkpoint dot: truncate the integer sum toward zero to 24 bits.
    const int total = low + mid * 128 + high * 16384;
    unsigned magnitude = total < 0 ? unsigned(-total) : unsigned(total);
    const int excess = 8 - __clz(magnitude);
    if (excess > 0) magnitude = (magnitude >> excess) << excess;
    return (total < 0 ? -float(magnitude) : float(magnitude)) * scale;
}

__device__ __forceinline__ float exact_block_dot(uint4 group, const ExactActivationBlock& a) {
    const unsigned words[] = {group.x, group.y, group.z, group.w};
    int primary = 0, residual = 0, high = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int w = coefficients(words[i / 2] >> (16 * (i % 2)));
        int q, r, upper;
        memcpy(&q, a.low + 4 * i, sizeof(q));
        memcpy(&r, a.middle + 4 * i, sizeof(r));
        memcpy(&upper, a.high + 4 * i, sizeof(upper));
        primary = __dp4a(w, q, primary);
        residual = __dp4a(w, r, residual);
        high = __dp4a(w, upper, high);
    }
    return scaled_exact_dot(primary, residual, high, a.scale);
}

__device__ __forceinline__ int load_digits(const int8_t* digits) {
    int value;
    memcpy(&value, digits, sizeof(value));
    return value;
}

template <int count>
__device__ __forceinline__ void exact_block_dot_group(
    uint4 group, const ExactActivationBlock* (&activation)[count], int index,
    float weight_scale, float (&sums)[count]) {
    const unsigned words[] = {group.x, group.y, group.z, group.w};
    int low[count] = {}, middle[count] = {}, high[count] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int w = coefficients(words[i / 2] >> (16 * (i % 2)));
#pragma unroll
        for (int token = 0; token < count; ++token) {
            const auto& row = activation[token][index];
            low[token] = __dp4a(w, load_digits(row.low + 4 * i), low[token]);
            middle[token] = __dp4a(w, load_digits(row.middle + 4 * i), middle[token]);
            high[token] = __dp4a(w, load_digits(row.high + 4 * i), high[token]);
        }
    }
#pragma unroll
    for (int token = 0; token < count; ++token)
        sums[token] += scaled_exact_dot(low[token], middle[token], high[token],
                                       activation[token][index].scale) * weight_scale;
}

template <bool Down, typename Block, bool CompactScales = false>
__global__ void project(Mxfp4Jobs jobs, const Block* input, int k, int rows, float* output, bool separate_inputs) {
    constexpr bool exact = std::is_same_v<Block, ExactActivationBlock>;
    constexpr int tile = 128;
    if constexpr (CompactScales) {
        k = Down ? 2304 : 5120;
        rows = Down ? 5120 : 4608;
    }
    __shared__ float values[4][tile];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * (blockDim.x / 32) + warp, job = blockIdx.y, groups = k / 32;
    if (Down || separate_inputs) input += size_t(job) * groups;
    if constexpr (exact) {
        // Every row reads the whole activation, and with three digits per value
        // that is seven times the bytes of a weight row. Stage it in shared
        // memory once per block; the launcher gives such a block 32 rows.
        extern __shared__ uint4 staged[];
        const auto* source = reinterpret_cast<const uint4*>(input);
        const int words = groups * int(sizeof(Block) / sizeof(uint4));
        for (int i = threadIdx.x; i < words; i += blockDim.x) staged[i] = source[i];
        __syncthreads();
        input = reinterpret_cast<const Block*>(staged);
    }
    if (row >= rows) return;
    const auto matrix = Down ? jobs.experts[job].down : jobs.experts[job].gate_up;
    const auto* codes = matrix.codes + size_t(row) * (k / 2);
    const auto* scales = matrix.scales + size_t(row) * groups;
    const auto* compact = CompactScales
        ? matrix.compact_scales + size_t(row) * (1 + (groups + 31) / 32) : nullptr;
    const bool use_raw = !CompactScales || compact[0];
    float sum = 0;
    for (int start = 0; start < groups; start += tile) {
        int size = min(tile, groups - start);
        // Load a lane's next 16-byte group and its scale before working on the
        // current one, so each lane keeps a load in flight.
        auto load = [&](int index, uint4& group, unsigned& scale) {
            const uint8_t* packed = codes + index * 16;
            if (CompactScales || (reinterpret_cast<uintptr_t>(packed) & 15u) == 0)
                group = *reinterpret_cast<const uint4*>(packed);
            else
                memcpy(&group, packed, sizeof(group));
            scale = use_raw ? scales[index] : 120u + ((compact[1 + index / 32] >> lane) & 1u);
        };
        uint4 next_group{};
        unsigned next_scale = 0;
        if (lane < size) load(start + lane, next_group, next_scale);
        for (int g = lane; g < size; g += 32) {
            int index = start + g;
            const auto& a = input[index];
            const uint4 group = next_group;
            const unsigned group_scale = next_scale;
            if (g + 32 < size) load(index + 32, next_group, next_scale);
            float dot;
            if constexpr (exact) {
                dot = exact_block_dot(group, a);
            } else {
                const unsigned words[] = {group.x, group.y, group.z, group.w};
                int primary = 0, residual = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int w = coefficients(words[i / 2] >> (16 * (i % 2)));
                    int q, r;
                    memcpy(&q, a.primary + 4 * i, sizeof(q));
                    memcpy(&r, a.residual + 4 * i, sizeof(r));
                    primary = __dp4a(w, q, primary);
                    residual = __dp4a(w, r, residual);
                }
                dot = fmaf(float(residual), a.residual_scale, float(primary) * a.scale);
            }
            const float scaled = dot * (0.5f * detail::e8m0(group_scale));
            // The 32-wide variant adds each lane's blocks in the lane and
            // combines the lanes at the end. Summing all blocks in order on
            // one lane left the other 31 waiting on 160 serial additions.
            if constexpr (exact) sum += scaled;
            else values[warp][g] = scaled;
        }
        if constexpr (!exact) {
            __syncwarp();
            if (!lane)
                for (int g = 0; g < size; ++g)
                    sum += values[warp][g];
            __syncwarp();
        }
    }
    if constexpr (exact) {
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (!lane) output[size_t(job) * rows + row] = detail::round_bf16(sum);
}

// Share each weight tile across several routes, preserving the reduction
// order of each row.
template <bool Down, int count = 1, typename Jobs = Mxfp4Jobs>
__global__ __launch_bounds__(count > 1 || Down ? 512 : 1024)
void project_compact_v41(Jobs jobs, const ExactActivationBlock* input, float* output, int group_offset = 0) {
    constexpr int rows = Down ? 5120 : 4608;
    constexpr int groups = Down ? 72 : 160;
    constexpr int warps = count > 1 || Down ? 16 : 32;
    constexpr int steps = (groups + 31) / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps + threadIdx.x / 32;
    const int job = blockIdx.y;
    extern __shared__ uint4 staged[];
    int slots[count] = {job};
    int input_rows[count] = {Down ? job : 0};
    Mxfp4Matrix matrix;
    if constexpr (std::is_same_v<Jobs, Mxfp4V41Batch>) {
        const auto& entry = jobs.groups[group_offset + job];
        matrix = Down ? entry.down : entry.gate_up;
#pragma unroll
        for (int token = 0; token < count; ++token) {
            slots[token] = entry.slots[token];
            input_rows[token] = Down ? slots[token] : slots[token] / jobs.top_k;
        }
    } else if constexpr (std::is_base_of_v<Mxfp4ExpertRows, Jobs>) {
        matrix = Down ? jobs.down : jobs.gate_up;
#pragma unroll
        for (int token = 0; token < count; ++token) {
            const int local = group_offset + job * count + token;
            slots[token] = input_rows[token] = local;
            if constexpr (std::is_same_v<Jobs, PrefillExpertRows>) {
                if constexpr (Down) slots[token] = jobs.slots[local];
                else input_rows[token] = jobs.slots[local] / jobs.top_k;
            }
        }
    } else {
        matrix = Down ? jobs.experts[job].down : jobs.experts[job].gate_up;
    }
    constexpr int words = groups * (sizeof(ExactActivationBlock) / sizeof(uint4));
    const ExactActivationBlock* activation[count];
#pragma unroll
    for (int token = 0; token < count; ++token) {
        const auto* source = reinterpret_cast<const uint4*>(input + input_rows[token] * groups);
        for (int i = threadIdx.x; i < words; i += blockDim.x)
            staged[token * words + i] = source[i];
        activation[token] = reinterpret_cast<const ExactActivationBlock*>(staged + token * words);
    }
    __syncthreads();

    const auto* codes = reinterpret_cast<const uint4*>(matrix.codes) + size_t(row) * groups;
    const auto* scales = matrix.scales + size_t(row) * groups;
    constexpr bool raw_only = std::is_same_v<Jobs, Mxfp4ExpertRows> ||
                              std::is_same_v<Jobs, PrefillExpertRows>;
    const auto* compact = raw_only ? nullptr : matrix.compact_scales + size_t(row) * (1 + steps);
    const bool use_raw = raw_only || compact[0];
    constexpr int read_depth = std::is_same_v<Jobs, Mxfp4Jobs> ? 2 : 4;
    uint4 prefetched[read_depth];
    unsigned prefetched_scale[read_depth];
    auto load = [&](int index, int slot) {
        prefetched[slot] = codes[index];
        prefetched_scale[slot] = use_raw ? scales[index] : 120u + ((compact[1 + index / 32] >> lane) & 1u);
    };
    load(lane, 0);
    load(lane + 32, 1);
    if constexpr (read_depth > 2) {
        if (lane + 64 < groups) load(lane + 64, 2);
        if constexpr (!Down) load(lane + 96, 3);
    }

    float sums[count] = {};
#pragma unroll
    for (int step = 0; step < steps; ++step) {
        const int index = step * 32 + lane;
        if (index >= groups) break;
        const int slot = step % read_depth;
        const uint4 group = prefetched[slot];
        const unsigned scale = prefetched_scale[slot];
        const int next = index + 32 * read_depth;
        if (next < groups) load(next, slot);
        const float weight_scale = 0.5f * detail::e8m0(scale);
        if constexpr (count == 1) sums[0] += exact_block_dot(group, activation[0][index]) * weight_scale;
        else exact_block_dot_group(group, activation, index, weight_scale, sums);
    }
#pragma unroll
    for (int token = 0; token < count; ++token) {
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            sums[token] += __shfl_down_sync(0xffffffffu, sums[token], offset);
        if (!lane) output[size_t(slots[token]) * rows + row] = detail::round_bf16(sums[token]);
    }
}

__device__ void pack_scale_row(const uint8_t* source, uint32_t* destination, int groups, int lane) {
    bool raw = false;
    for (int start = 0; start < groups; start += 32) {
        const int column = start + lane;
        const uint8_t scale = column < groups ? source[column] : 120;
        raw |= __any_sync(0xffffffffu, scale != 120 && scale != 121);
        const uint32_t mask = __ballot_sync(0xffffffffu, scale == 121);
        if (!lane) destination[1 + start / 32] = mask;
    }
    if (!lane) destination[0] = raw;
}

__global__ void pack_v41_scales(Mxfp4ScalePackJobs jobs) {
    const auto& job = jobs.experts[blockIdx.y];
    if (!job.compact) return;
    const bool down = blockIdx.z != 0;
    const int groups = down ? 72 : 160;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= (down ? 5120 : 4608)) return;
    const auto* raw = down ? job.down_scales : job.gate_scales;
    auto* packed = job.compact + (down ? mxfp4_v41_gate_scale_words : 0);
    pack_scale_row(raw + size_t(row) * groups,
                   packed + size_t(row) * (1 + (groups + 31) / 32), groups, threadIdx.x % 32);
}

__device__ __forceinline__ unsigned scale_bits4(unsigned word) {
    const unsigned equal = __vcmpeq4(word, 0x79797979u);
    return (equal & 1u) | ((equal >> 7) & 2u) | ((equal >> 14) & 4u) | ((equal >> 21) & 8u);
}

template<bool Down>
__device__ __forceinline__ void pack_v41_scale_vectors(const Mxfp4ScalePackJob& job) {
    constexpr int groups = Down ? 72 : 160;
    constexpr int words = (groups + 31) / 32;
    // Eight lanes per row. Each active lane produces a complete 32-bit scale mask.
    const int lane = threadIdx.x % 8;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= (Down ? 5120 : 4608)) return;
    const auto* raw = (Down ? job.down_scales : job.gate_scales) + size_t(row) * groups;
    auto* packed = job.compact + (Down ? mxfp4_v41_gate_scale_words : 0) + size_t(row) * (words + 1);
    bool unusual = false;
    if (lane < words) {
        const auto* input = reinterpret_cast<const uint2*>(raw) + lane * 4;
        unsigned mask = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!Down || lane < words - 1 || i == 0) {
                const auto values = input[i];
                constexpr unsigned common = 0x78787878u;
                constexpr unsigned upper = 0xfefefefeu;
                unusual |= (((values.x | values.y) & upper) != common ||
                            ((values.x & values.y) & upper) != common);
                mask |= (scale_bits4(values.x) | (scale_bits4(values.y) << 4)) << (8 * i);
            }
        }
        packed[1 + lane] = mask;
    }
    const unsigned row_mask = 0xffu << (threadIdx.x % 32 / 8 * 8);
    const unsigned unusual_lanes = __ballot_sync(0xffffffffu, unusual);
    if (!lane) packed[0] = (unusual_lanes & row_mask) != 0;
}

__global__ void pack_v41_scales_aligned(Mxfp4ScalePackJobs jobs) {
    const auto& job = jobs.experts[blockIdx.y];
    if (!job.compact) return;
    if (blockIdx.z == 0) pack_v41_scale_vectors<false>(job);
    else pack_v41_scale_vectors<true>(job);
}

// ---- Tensor-core projection ----
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Four E2M1 nibbles (low nibble first) to four E4M3 codes. Every E2M1 value
// is an E4M3 value, so the weights lose nothing.
__device__ __forceinline__ unsigned e2m1_to_e4m3(unsigned nibbles) {
    // 0, 0.5, 1, 1.5 | 2, 3, 4, 6 as E4M3 magnitudes, selected per nibble.
    const unsigned magnitude = __byte_perm(0x3c383000u, 0x4c484440u, nibbles & 0x7777u);
    const unsigned sign = __byte_perm(0u, 0x80808080u, (nibbles >> 1) & 0x4444u);
    return magnitude | sign;
}

__device__ __forceinline__ void mma_e4m3(float* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
#endif

// y[row] = sum over 32-wide blocks of (weights . activation) * scales, one
// m16n8k32 instruction per block and 16 rows: weights are the instruction's
// rows, the token its first column. This is the reference's own arithmetic,
// each block dot on a tensor core and the scaled partials added in block
// order. Opt-in for now: see launch_mxfp4_ffn for why it is not yet faster.
template <bool Down>
__global__ void project_tensor_core(Mxfp4Jobs jobs, const CodeActivationBlock* input, int k, int rows,
                                    float* output, bool separate_inputs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ unsigned char shared[];
    const int job = blockIdx.y, groups = k / 32;
    auto* scales_a = reinterpret_cast<float*>(shared);
    unsigned char* codes_a = shared + size_t(groups) * sizeof(float);
    if (Down || separate_inputs) input += size_t(job) * groups;
    for (int i = threadIdx.x; i < k; i += blockDim.x) codes_a[i] = input[i / 32].code[i % 32];
    for (int i = threadIdx.x; i < groups; i += blockDim.x) scales_a[i] = input[i].scale;
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane >> 2, t = lane & 3;
    const int row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 16 + g;  // and row + 8
    if (row - g >= rows) return;
    const auto matrix = Down ? jobs.experts[job].down : jobs.experts[job].gate_up;
    const bool low_valid = row < rows, high_valid = row + 8 < rows;
    const uint8_t* low_codes = matrix.codes + size_t(low_valid ? row : 0) * (k / 2);
    const uint8_t* high_codes = matrix.codes + size_t(high_valid ? row + 8 : 0) * (k / 2);
    const uint8_t* low_scales = matrix.scales + size_t(low_valid ? row : 0) * groups;
    const uint8_t* high_scales = matrix.scales + size_t(high_valid ? row + 8 : 0) * groups;
    float sum_low = 0.f, sum_high = 0.f;
    for (int group = 0; group < groups; ++group) {
        unsigned a[4], b[2] = {0u, 0u};
        uint16_t n0, n1, n2, n3;
        memcpy(&n0, low_codes + group * 16 + t * 2, 2);
        memcpy(&n1, high_codes + group * 16 + t * 2, 2);
        memcpy(&n2, low_codes + group * 16 + 8 + t * 2, 2);
        memcpy(&n3, high_codes + group * 16 + 8 + t * 2, 2);
        a[0] = e2m1_to_e4m3(n0);
        a[1] = e2m1_to_e4m3(n1);
        a[2] = e2m1_to_e4m3(n2);
        a[3] = e2m1_to_e4m3(n3);
        if (g == 0) {
            memcpy(&b[0], codes_a + group * 32 + t * 4, 4);
            memcpy(&b[1], codes_a + group * 32 + 16 + t * 4, 4);
        }
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        mma_e4m3(c, a, b);
        // Column 0 of the result is the token; it lands on the lanes with t == 0.
        if (t == 0) {
            const float scale = scales_a[group];
            sum_low = __fadd_rn(sum_low, __fmul_rn(__fmul_rn(c[0], scale), detail::e8m0(low_scales[group])));
            sum_high = __fadd_rn(sum_high, __fmul_rn(__fmul_rn(c[2], scale), detail::e8m0(high_scales[group])));
        }
    }
    if (t == 0) {
        if (low_valid) output[size_t(job) * rows + row] = detail::round_bf16(sum_low);
        if (high_valid) output[size_t(job) * rows + row + 8] = detail::round_bf16(sum_high);
    }
#endif
}

bool valid_shape(int hidden, int intermediate, int jobs) {
    return hidden > 0 && hidden % 32 == 0 && intermediate > 0 && intermediate % 32 == 0 &&
           intermediate <= INT_MAX / 2 && jobs > 0 && jobs <= Mxfp4Jobs::capacity;
}

template <typename Block, bool CompactScales = false>
cudaError_t launch_projections(const Mxfp4Jobs& jobs, int count, const float* input, int hidden,
                               int intermediate, float limit, void* scratch, float* output,
                               cudaStream_t stream, bool separate_inputs) {
    auto* x = static_cast<Block*>(scratch);
    const int input_rows = separate_inputs ? count : 1;
    auto* activation = x + size_t(input_rows) * (hidden / 32);
    auto* gate_up = reinterpret_cast<float*>(activation + size_t(count) * (intermediate / 32));
    quantize_input<false><<<dim3(1 + (hidden - 1) / 128, input_rows), 128, 0, stream>>>(jobs, input, hidden, limit, x);
    if constexpr (std::is_same_v<Block, CodeActivationBlock>) {
        // 8 warps x 16 rows per block; shared memory holds one activation row.
        auto shared = [](int k) { return size_t(k / 32) * sizeof(float) + size_t(k); };
        project_tensor_core<false><<<dim3(1 + (2 * intermediate - 1) / 128, count), 256, shared(hidden), stream>>>(
            jobs, x, hidden, 2 * intermediate, gate_up, separate_inputs);
        quantize_input<true><<<dim3(1 + (intermediate - 1) / 128, count), 128, 0, stream>>>(jobs, gate_up, intermediate, limit, activation);
        project_tensor_core<true><<<dim3(1 + (hidden - 1) / 128, count), 256, shared(intermediate), stream>>>(
            jobs, activation, intermediate, hidden, output, true);
        return cudaGetLastError();
    } else if constexpr (std::is_same_v<Block, ExactActivationBlock>) {
        // Stage the activation in shared memory for all rows in the block.
        static_assert(sizeof(ExactActivationBlock) % sizeof(uint4) == 0);
        auto shared = [](int k) { return size_t(k / 32) * sizeof(ExactActivationBlock); };
        const bool fixed_decode = CompactScales && !separate_inputs;
        if (fixed_decode)
            project_compact_v41<false><<<dim3(2 * intermediate / 32, count), 1024, shared(hidden), stream>>>(
                jobs, x, gate_up);
        else
            project<false, Block, CompactScales><<<dim3(1 + (2 * intermediate - 1) / 32, count), 1024, shared(hidden), stream>>>(
                jobs, x, hidden, 2 * intermediate, gate_up, separate_inputs);
        quantize_input<true><<<dim3(1 + (intermediate - 1) / 128, count), 128, 0, stream>>>(
            jobs, gate_up, intermediate, limit, activation);
        if (fixed_decode)
            project_compact_v41<true><<<dim3(hidden / 16, count), 512, shared(intermediate), stream>>>(
                jobs, activation, output);
        else
            project<true, Block, CompactScales><<<dim3(1 + (hidden - 1) / 32, count), 1024, shared(intermediate), stream>>>(
                jobs, activation, intermediate, hidden, output, true);
        return cudaGetLastError();
    } else {
        project<false><<<dim3((2 * intermediate) / 4, count), 128, 0, stream>>>(jobs, x, hidden, 2 * intermediate, gate_up, separate_inputs);
        quantize_input<true><<<dim3(1 + (intermediate - 1) / 128, count), 128, 0, stream>>>(jobs, gate_up, intermediate, limit, activation);
        project<true><<<dim3(hidden / 4, count), 128, 0, stream>>>(jobs, activation, intermediate, hidden, output, true);
        return cudaGetLastError();
    }
}
} // namespace

cudaError_t pack_mxfp4_v41_scales(const Mxfp4ScalePackJobs& jobs, int count, cudaStream_t stream) {
    if (count <= 0 || count > Mxfp4Jobs::capacity) return cudaErrorInvalidValue;
    const bool aligned = std::all_of(jobs.experts, jobs.experts + count, [](const Mxfp4ScalePackJob& job) {
        return !job.compact || !((reinterpret_cast<uintptr_t>(job.gate_scales) |
                                  reinterpret_cast<uintptr_t>(job.down_scales)) & (alignof(uint2) - 1));
    });
    if (aligned) {
        constexpr int threads = 256;
        pack_v41_scales_aligned<<<dim3(5120 / (threads / 8), count, 2), threads, 0, stream>>>(jobs);
    } else {
        pack_v41_scales<<<dim3(5120 / 8, count, 2), 256, 0, stream>>>(jobs);
    }
    return cudaGetLastError();
}

size_t mxfp4_ffn_scratch_bytes(int hidden, int intermediate, int jobs, bool separate_inputs,
                              Mxfp4ActivationScale scale) {
    if (!valid_shape(hidden, intermediate, jobs)) return 0;
    // The 32-wide kernel stages one activation row in shared memory.
    if (scale == Mxfp4ActivationScale::Group32 &&
        size_t(std::max(hidden, intermediate) / 32) * sizeof(ExactActivationBlock) > 48 * 1024)
        return 0;
    const size_t block_bytes = scale == Mxfp4ActivationScale::Group32
                                   ? std::max(sizeof(ExactActivationBlock), sizeof(CodeActivationBlock))
                                   : sizeof(ActivationBlock);
    return (size_t(separate_inputs ? jobs : 1) * (hidden / 32) + size_t(jobs) * (intermediate / 32)) * block_bytes +
           size_t(jobs) * 2 * intermediate * sizeof(float);
}

size_t mxfp4_v41_batch_scratch(int tokens, int top_k) {
    if (tokens < 2 || tokens > Mxfp4V41Batch::max_tokens || top_k < 1 || top_k > Mxfp4Jobs::capacity)
        return 0;
    const size_t routes = size_t(tokens) * top_k;
    return (size_t(tokens) * 160 + routes * 72) * sizeof(ExactActivationBlock) +
           routes * 4608 * sizeof(float);
}

template <int width, typename Jobs = Mxfp4V41Batch>
static bool can_stage_v41_group() {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    struct GroupSupport { int device = -1; bool supported = false; };
    static thread_local GroupSupport cached;
    if (cached.device != device) {
        constexpr int shared = width * 160 * sizeof(ExactActivationBlock);
        const auto status = cudaFuncSetAttribute(project_compact_v41<false, width, Jobs>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
        cached = {device, status == cudaSuccess};
        if (status != cudaSuccess) cudaGetLastError();
    }
    return cached.supported;
}

bool plan_mxfp4_v41_batch(const Mxfp4Jobs* rows, int tokens, int top_k, Mxfp4V41Batch& batch, int max_group) {
    if (!mxfp4_v41_batch_scratch(tokens, top_k)) return false;
    const uint64_t all = (uint64_t{1} << (tokens * top_k)) - 1;
    if (!plan_mxfp4_v41_subset(rows, tokens, top_k, all, batch, max_group)) return false;
    return batch.counts[1] || batch.counts[2] || batch.counts[3] || batch.counts[4];
}

bool plan_mxfp4_v41_subset(const Mxfp4Jobs* rows, int tokens, int top_k, uint64_t active_slots,
                           Mxfp4V41Batch& batch, int max_group) {
    static_assert(Mxfp4V41Batch::max_routes < 64);
    if (!rows || !mxfp4_v41_batch_scratch(tokens, top_k) || !active_slots ||
        (active_slots >> (tokens * top_k)) || max_group < 2 ||
        max_group > Mxfp4RouteGroup::max_slots) return false;
    if (max_group >= 5 && (tokens < 5 || !can_stage_v41_group<5>())) max_group = 4;
    if (max_group >= 4 && (tokens < 4 || !can_stage_v41_group<4>())) max_group = 3;
    if (max_group >= 3 && (tokens < 3 || !can_stage_v41_group<3>())) max_group = 2;
    batch = {};
    batch.tokens = tokens;
    batch.top_k = top_k;
    const int routes = tokens * top_k;
    Mxfp4RouteGroup groups[Mxfp4V41Batch::max_routes];
    int group_count = 0;
    batch.active_slots = active_slots;
    uint64_t assigned = ~active_slots;
    const auto expert = [&](int slot) -> const Mxfp4Expert& {
        return rows[slot / top_k].experts[slot % top_k];
    };
    const auto supports = [](const Mxfp4Matrix& m) {
        return m.codes && m.scales && m.compact_scales &&
               !(reinterpret_cast<uintptr_t>(m.codes) & 15u);
    };
    const auto same = [](const Mxfp4Matrix& a, const Mxfp4Matrix& b) {
        return a.codes == b.codes && a.scales == b.scales && a.compact_scales == b.compact_scales;
    };
    for (int first = 0; first < routes; ++first) {
        if (!((active_slots >> first) & 1u)) continue;
        const auto& a = expert(first);
        if (!supports(a.gate_up) || !supports(a.down)) return false;
        batch.weights[first] = a.down_input_weight;
        if ((assigned >> first) & 1u) continue;
        int slots[Mxfp4V41Batch::max_tokens] = {first};
        int matches = 1;
        for (int row = first / top_k + 1; row < tokens; ++row) {
            for (int candidate = row * top_k; candidate < (row + 1) * top_k; ++candidate) {
                if ((assigned >> candidate) & 1u) continue;
                const auto& b = expert(candidate);
                if (same(a.gate_up, b.gate_up) && same(a.down, b.down)) {
                    slots[matches++] = candidate;
                    break;
                }
            }
            if (max_group == 2 && matches == 2) break;
        }
        // Prefer smaller balanced groups when the largest supported group
        // would still require two scans.
        int count = std::min(matches, max_group);
        if (matches == 4 && count == 3) count = 2;
        if ((matches == 5 && count == 4) || (matches == 6 && count > 3)) count = 3;
        auto& group = groups[group_count++];
        group = {a.gate_up, a.down, {}, count};
        for (int i = 0; i < count; ++i) {
            group.slots[i] = slots[i];
            assigned |= uint64_t(1) << slots[i];
        }
        ++batch.counts[count - 1];
    }
    int offsets[Mxfp4RouteGroup::max_slots] = {};
    for (int i = 1; i < Mxfp4RouteGroup::max_slots; ++i)
        offsets[i] = offsets[i - 1] + batch.counts[i - 1];
    for (int i = 0; i < group_count; ++i) {
        const auto& group = groups[i];
        batch.groups[offsets[group.count - 1]++] = group;
    }
    return true;
}

template <bool down, int count, typename Jobs>
static void project_v41_group(const Jobs& batch, int groups, int offset,
                              const ExactActivationBlock* activation, float* output, cudaStream_t stream) {
    constexpr int rows = down ? 5120 : 4608;
    constexpr int threads = count > 1 || down ? 512 : 1024;
    constexpr int shared = (down ? 72 : 160) * sizeof(ExactActivationBlock) * count;
    if (groups)
        project_compact_v41<down, count><<<dim3(rows / (threads / 32), groups), threads,
                                             shared, stream>>>(batch, activation, output, offset);
}

cudaError_t launch_mxfp4_v41_batch(const Mxfp4V41Batch& batch, const float* input, float limit,
                                   void* scratch, float* output, cudaStream_t stream) {
    if (!input || !scratch || !output || !mxfp4_v41_batch_scratch(batch.tokens, batch.top_k))
        return cudaErrorInvalidValue;
    constexpr int hidden = 5120, intermediate = 2304;
    const int routes = batch.tokens * batch.top_k;
    int group_offsets[Mxfp4RouteGroup::max_slots] = {};
    int total_groups = 0, total_slots = 0;
    for (int i = 0; i < Mxfp4RouteGroup::max_slots; ++i) {
        const int count = batch.counts[i];
        const int width = i + 1;
        if (count < 0 || count > routes / width) return cudaErrorInvalidValue;
        group_offsets[i] = total_groups;
        total_groups += count;
        total_slots += count * width;
    }
    if (!total_slots || (batch.active_slots >> routes) ||
        total_slots != __builtin_popcountll(batch.active_slots)) return cudaErrorInvalidValue;
    auto* x = static_cast<ExactActivationBlock*>(scratch);
    auto* activation = x + size_t(batch.tokens) * (hidden / 32);
    auto* gate_up = reinterpret_cast<float*>(activation + size_t(routes) * (intermediate / 32));
    quantize_input<false, ExactActivationBlock><<<dim3(hidden / 128, batch.tokens), 128, 0, stream>>>(
        batch, input, hidden, limit, x);
    project_v41_group<false, 1>(batch, batch.counts[0], group_offsets[0], x, gate_up, stream);
    project_v41_group<false, 2>(batch, batch.counts[1], group_offsets[1], x, gate_up, stream);
    project_v41_group<false, 3>(batch, batch.counts[2], group_offsets[2], x, gate_up, stream);
    project_v41_group<false, 4>(batch, batch.counts[3], group_offsets[3], x, gate_up, stream);
    project_v41_group<false, 5>(batch, batch.counts[4], group_offsets[4], x, gate_up, stream);
    quantize_input<true, ExactActivationBlock><<<dim3(intermediate / 128, routes), 128, 0, stream>>>(
        batch, gate_up, intermediate, limit, activation);
    project_v41_group<true, 1>(batch, batch.counts[0], group_offsets[0], activation, output, stream);
    project_v41_group<true, 2>(batch, batch.counts[1], group_offsets[1], activation, output, stream);
    project_v41_group<true, 3>(batch, batch.counts[2], group_offsets[2], activation, output, stream);
    project_v41_group<true, 4>(batch, batch.counts[3], group_offsets[3], activation, output, stream);
    project_v41_group<true, 5>(batch, batch.counts[4], group_offsets[4], activation, output, stream);
    return cudaGetLastError();
}

size_t mxfp4_v41_expert_rows_scratch(int rows) {
    if (rows < 1 || rows > mxfp4_v41_expert_rows_capacity) return 0;
    return size_t(rows) * ((160 + 72) * sizeof(ExactActivationBlock) + 4608 * sizeof(float));
}

template <bool down, typename Jobs>
static void project_v41_expert_rows(const Jobs& expert, int rows, bool wide, bool triple,
                                    const ExactActivationBlock* activation, float* output,
                                    cudaStream_t stream) {
    const int full = wide ? rows / 4 : 0;
    project_v41_group<down, 4>(expert, full, 0, activation, output, stream);
    int offset = full * 4;
    if (triple) {
        project_v41_group<down, 3>(expert, 1, offset, activation, output, stream);
        return;
    }
    const int pairs = (rows - offset) / 2;
    project_v41_group<down, 2>(expert, pairs, offset, activation, output, stream);
    offset += pairs * 2;
    project_v41_group<down, 1>(expert, rows - offset, offset, activation, output, stream);
}

size_t mxfp4_v41_prefill_input_bytes(int tokens) {
    return tokens > 0 && tokens <= 65535 ? size_t(tokens) * 160 * sizeof(ExactActivationBlock) : 0;
}

cudaError_t prepare_mxfp4_v41_prefill(const float* input, int tokens, void* packed, cudaStream_t stream) {
    if (!input || !packed || !mxfp4_v41_prefill_input_bytes(tokens)) return cudaErrorInvalidValue;
    quantize_input<false, ExactActivationBlock><<<dim3(40, tokens), 128, 0, stream>>>(
        Mxfp4Jobs{}, input, 5120, 0.f, static_cast<ExactActivationBlock*>(packed));
    return cudaGetLastError();
}

cudaError_t launch_mxfp4_v41_prefill_rows(const Mxfp4Expert& expert, int rows, const float* weights,
    const int* slots, int top_k, const void* packed, float limit, void* scratch, float* routed,
    cudaStream_t stream) {
    if (!mxfp4_v41_expert_rows_scratch(rows) || !weights || !slots || top_k < 1 ||
        !packed || !scratch || !routed) return cudaErrorInvalidValue;
    PrefillExpertRows jobs{};
    jobs.gate_up = expert.gate_up;
    jobs.down = expert.down;
    jobs.top_k = top_k;
    std::copy_n(weights, rows, jobs.weights);
    std::copy_n(slots, rows, jobs.slots);
    const bool wide = rows >= 3 && can_stage_v41_group<4, PrefillExpertRows>();
    const bool triple = wide && rows % 4 == 3 && can_stage_v41_group<3, PrefillExpertRows>();
    auto* activation = static_cast<ExactActivationBlock*>(scratch);
    auto* gate_up = reinterpret_cast<float*>(activation + size_t(rows) * 72);
    project_v41_expert_rows<false>(jobs, rows, wide, triple,
                                   static_cast<const ExactActivationBlock*>(packed), gate_up, stream);
    quantize_input<true, ExactActivationBlock><<<dim3(18, rows), 128, 0, stream>>>(
        jobs, gate_up, 2304, limit, activation);
    project_v41_expert_rows<true>(jobs, rows, wide, triple, activation, routed, stream);
    return cudaGetLastError();
}

template<typename Jobs>
static cudaError_t launch_expert_rows(const Mxfp4Expert& expert, int rows, const float* weights,
                                        const float* input, float limit, void* scratch, float* output,
                                        cudaStream_t stream) {
    if (!mxfp4_v41_expert_rows_scratch(rows) || !weights || !input || !scratch || !output)
        return cudaErrorInvalidValue;
    Jobs jobs{};
    jobs.gate_up = expert.gate_up;
    jobs.down = expert.down;
    std::copy_n(weights, rows, jobs.weights);
    const bool wide = rows >= 3 && can_stage_v41_group<4, Jobs>();
    const bool triple = wide && rows % 4 == 3 && can_stage_v41_group<3, Jobs>();
    auto* x = static_cast<ExactActivationBlock*>(scratch);
    auto* activation = x + size_t(rows) * 160;
    auto* gate_up = reinterpret_cast<float*>(activation + size_t(rows) * 72);
    quantize_input<false, ExactActivationBlock><<<dim3(5120 / 128, rows), 128, 0, stream>>>(
        jobs, input, 5120, limit, x);
    project_v41_expert_rows<false>(jobs, rows, wide, triple, x, gate_up, stream);
    quantize_input<true, ExactActivationBlock><<<dim3(2304 / 128, rows), 128, 0, stream>>>(
        jobs, gate_up, 2304, limit, activation);
    project_v41_expert_rows<true>(jobs, rows, wide, triple, activation, output, stream);
    return cudaGetLastError();
}

cudaError_t launch_mxfp4_v41_expert_rows(const Mxfp4Expert& expert, int rows, const float* weights,
                                        const float* input, float limit, void* scratch, float* output,
                                        cudaStream_t stream) {
    if (expert.gate_up.compact_scales && expert.down.compact_scales)
        return launch_expert_rows<CompactExpertRows>(expert, rows, weights, input, limit, scratch, output, stream);
    return launch_expert_rows<Mxfp4ExpertRows>(expert, rows, weights, input, limit, scratch, output, stream);
}

bool mxfp4_tensor_core_enabled() {
    static const bool requested = std::getenv("MOLLM_CUDA_MXFP4_TENSOR_CORE") != nullptr;
    if (!requested) return false;

    // The selected kernel image must contain the FP8 instructions. A newer
    // device may still be running code compiled from sm_80 PTX.
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, project_tensor_core<false>) == cudaSuccess &&
           attributes.ptxVersion >= 89;
}

cudaError_t launch_mxfp4_ffn(const Mxfp4Jobs& jobs, int count, const float* input, int hidden,
                             int intermediate, float limit, void* scratch, float* output,
                             cudaStream_t stream, bool separate_inputs, Mxfp4ActivationScale scale) {
    if (!valid_shape(hidden, intermediate, count) || !input || !scratch || !output)
        return cudaErrorInvalidValue;
    if (scale == Mxfp4ActivationScale::Group32) {
        // MOLLM_CUDA_MXFP4_TENSOR_CORE selects the tensor-core kernel. Its output
        // is bit-identical to the integer-dot kernel's, but as written it is
        // about three times slower for one token: each lane fetches two bytes
        // per row per block from sixteen separate rows, eight times the load
        // instructions of the DP4A kernel and none of them contiguous. It needs
        // the weights staged through shared memory with wide loads first, and
        // then pays off mainly when several tokens share one expert.
        if (mxfp4_tensor_core_enabled())
            return launch_projections<CodeActivationBlock>(jobs, count, input, hidden, intermediate,
                                                           limit, scratch, output, stream, separate_inputs);
        if (hidden == 5120 && intermediate == 2304 &&
            std::all_of(jobs.experts, jobs.experts + count, [](const Mxfp4Expert& job) {
                return job.gate_up.compact_scales && job.down.compact_scales &&
                       !((reinterpret_cast<uintptr_t>(job.gate_up.codes) |
                          reinterpret_cast<uintptr_t>(job.down.codes)) & 15u);
            }))
            return launch_projections<ExactActivationBlock, true>(jobs, count, input, hidden, intermediate,
                                                                  limit, scratch, output, stream, separate_inputs);
        return launch_projections<ExactActivationBlock>(jobs, count, input, hidden, intermediate,
                                                        limit, scratch, output, stream, separate_inputs);
    }
    return launch_projections<ActivationBlock>(jobs, count, input, hidden, intermediate,
                                               limit, scratch, output, stream, separate_inputs);
}
} // namespace mollm_cuda
