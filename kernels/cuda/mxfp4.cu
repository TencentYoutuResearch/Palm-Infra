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

template <bool Down, typename Block>
__global__ void quantize_input(Mxfp4Jobs jobs, const float* input, int k, float limit,
                               Block* output) {
    __shared__ float reduction[128];
    const int index = blockIdx.x * 128 + threadIdx.x;
    const int job = blockIdx.y;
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
                                   jobs.experts[job].down_input_weight);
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

template <bool Down, typename Block>
__global__ void project(Mxfp4Jobs jobs, const Block* input, int k, int rows, float* output, bool separate_inputs) {
    constexpr bool exact = std::is_same_v<Block, ExactActivationBlock>;
    constexpr int tile = 128;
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
    float sum = 0;
    for (int start = 0; start < groups; start += tile) {
        int size = min(tile, groups - start);
        // Load a lane's next 16-byte group and its scale before working on the
        // current one, so each lane keeps a load in flight.
        auto load = [&](int index, uint4& group, unsigned& scale) {
            const uint8_t* packed = codes + index * 16;
            if ((reinterpret_cast<uintptr_t>(packed) & 15u) == 0)
                group = *reinterpret_cast<const uint4*>(packed);
            else
                memcpy(&group, packed, sizeof(group));
            scale = scales[index];
        };
        uint4 next_group{};
        unsigned next_scale = 0;
        if (lane < size) load(start + lane, next_group, next_scale);
        for (int g = lane; g < size; g += 32) {
            int index = start + g;
            const auto& a = input[index];
            int primary = 0, residual = 0, high = 0;
            const uint4 group = next_group;
            const unsigned group_scale = next_scale;
            if (g + 32 < size) load(index + 32, next_group, next_scale);
            unsigned words[] = {group.x, group.y, group.z, group.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int w = coefficients(words[i / 2] >> (16 * (i % 2)));
                int q, r;
                if constexpr (exact) {
                    int upper;
                    memcpy(&q, a.low + 4 * i, sizeof(q));
                    memcpy(&r, a.middle + 4 * i, sizeof(r));
                    memcpy(&upper, a.high + 4 * i, sizeof(upper));
                    high = __dp4a(w, upper, high);
                } else {
                    memcpy(&q, a.primary + 4 * i, sizeof(q));
                    memcpy(&r, a.residual + 4 * i, sizeof(r));
                }
                primary = __dp4a(w, q, primary);
                residual = __dp4a(w, r, residual);
            }
            float dot;
            if constexpr (exact) {
                // The checkpoint's FP4 GEMM issues one tensor-core
                // instruction per group, which truncates the exact sum
                // toward zero to 24 bits. No single product is cut: the
                // largest operand exponents here sum to 20, below the 25
                // the instruction keeps.
                const int total = primary + residual * 128 + high * 16384;
                unsigned magnitude = total < 0 ? unsigned(-total) : unsigned(total);
                const int excess = 8 - __clz(magnitude);
                if (excess > 0) magnitude = (magnitude >> excess) << excess;
                dot = (total < 0 ? -float(magnitude) : float(magnitude)) * a.scale;
            }
            else
                dot = fmaf(float(residual), a.residual_scale, float(primary) * a.scale);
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

// ---- Tensor-core projection ----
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

// y[row] = sum over 32-wide blocks of (weights . activation) * scales, one
// m16n8k32 instruction per block and 16 rows: weights are the instruction's
// rows, the token its first column. This is the reference's own arithmetic,
// each block dot on a tensor core and the scaled partials added in block
// order. Opt-in for now: see launch_mxfp4_ffn for why it is not yet faster.
template <bool Down>
__global__ void project_tensor_core(Mxfp4Jobs jobs, const CodeActivationBlock* input, int k, int rows,
                                    float* output, bool separate_inputs) {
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
}

bool valid_shape(int hidden, int intermediate, int jobs) {
    return hidden > 0 && hidden % 32 == 0 && intermediate > 0 && intermediate % 32 == 0 &&
           intermediate <= INT_MAX / 2 && jobs > 0 && jobs <= Mxfp4Jobs::capacity;
}

template <typename Block>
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
        // 32 rows per block, with the activation staged in shared memory.
        static_assert(sizeof(ExactActivationBlock) % sizeof(uint4) == 0);
        auto shared = [](int k) { return size_t(k / 32) * sizeof(ExactActivationBlock); };
        project<false><<<dim3(1 + (2 * intermediate - 1) / 32, count), 1024, shared(hidden), stream>>>(
            jobs, x, hidden, 2 * intermediate, gate_up, separate_inputs);
        quantize_input<true><<<dim3(1 + (intermediate - 1) / 128, count), 128, 0, stream>>>(jobs, gate_up, intermediate, limit, activation);
        project<true><<<dim3(1 + (hidden - 1) / 32, count), 1024, shared(intermediate), stream>>>(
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
        static const bool tensor_core = std::getenv("MOLLM_CUDA_MXFP4_TENSOR_CORE") != nullptr;
        if (tensor_core)
            return launch_projections<CodeActivationBlock>(jobs, count, input, hidden, intermediate,
                                                           limit, scratch, output, stream, separate_inputs);
        return launch_projections<ExactActivationBlock>(jobs, count, input, hidden, intermediate,
                                                        limit, scratch, output, stream, separate_inputs);
    }
    return launch_projections<ActivationBlock>(jobs, count, input, hidden, intermediate,
                                               limit, scratch, output, stream, separate_inputs);
}
} // namespace mollm_cuda
