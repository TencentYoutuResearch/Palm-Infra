#include "kernels/cuda/mxfp4.h"
#include "kernels/cuda/bf16.cuh"
#include "kernels/cuda/fp8.cuh"
#include <cuda_runtime.h>
#include <type_traits>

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
    constexpr bool exact = std::is_same_v<Block, ExactActivationBlock>;
    const float maximum = exact ? detail::warp_max(fabsf(x))
                                : detail::block_reduce_max<128>(fabsf(x), reduction);
    const float fp8_scale = detail::activation_e8m0_scale(maximum);
    const float coefficient = detail::round_e4m3(x / fp8_scale);
    const int lane = index % 32;
    if constexpr (exact) {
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
    const int row = blockIdx.x * 4 + warp, job = blockIdx.y, groups = k / 32;
    if (row >= rows) return;
    const auto matrix = Down ? jobs.experts[job].down : jobs.experts[job].gate_up;
    const auto* codes = matrix.codes + size_t(row) * (k / 2);
    const auto* scales = matrix.scales + size_t(row) * groups;
    if (Down || separate_inputs) input += size_t(job) * groups;
    float sum = 0;
    for (int start = 0; start < groups; start += tile) {
        int size = min(tile, groups - start);
        for (int g = lane; g < size; g += 32) {
            int index = start + g;
            const uint8_t* packed = codes + index * 16;
            const auto& a = input[index];
            int primary = 0, residual = 0, high = 0;
            uint4 group;
            if ((reinterpret_cast<uintptr_t>(packed) & 15u) == 0)
                group = *reinterpret_cast<const uint4*>(packed);
            else
                memcpy(&group, packed, sizeof(group));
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
            values[warp][g] = dot * (0.5f * detail::e8m0(scales[index]));
        }
        __syncwarp();
        if (!lane)
            for (int g = 0; g < size; ++g)
                sum += values[warp][g];
        __syncwarp();
    }
    if (!lane) output[size_t(job) * rows + row] = detail::round_bf16(sum);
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
    project<false><<<dim3((2 * intermediate) / 4, count), 128, 0, stream>>>(jobs, x, hidden, 2 * intermediate, gate_up, separate_inputs);
    quantize_input<true><<<dim3(1 + (intermediate - 1) / 128, count), 128, 0, stream>>>(jobs, gate_up, intermediate, limit, activation);
    project<true><<<dim3(hidden / 4, count), 128, 0, stream>>>(jobs, activation, intermediate, hidden, output, true);
    return cudaGetLastError();
}
} // namespace

size_t mxfp4_ffn_scratch_bytes(int hidden, int intermediate, int jobs, bool separate_inputs,
                              Mxfp4ActivationScale scale) {
    if (!valid_shape(hidden, intermediate, jobs)) return 0;
    const size_t block_bytes = scale == Mxfp4ActivationScale::Group32
                                   ? sizeof(ExactActivationBlock) : sizeof(ActivationBlock);
    return (size_t(separate_inputs ? jobs : 1) * (hidden / 32) + size_t(jobs) * (intermediate / 32)) * block_bytes +
           size_t(jobs) * 2 * intermediate * sizeof(float);
}

cudaError_t launch_mxfp4_ffn(const Mxfp4Jobs& jobs, int count, const float* input, int hidden,
                             int intermediate, float limit, void* scratch, float* output,
                             cudaStream_t stream, bool separate_inputs, Mxfp4ActivationScale scale) {
    if (!valid_shape(hidden, intermediate, count) || !input || !scratch || !output)
        return cudaErrorInvalidValue;
    if (scale == Mxfp4ActivationScale::Group32)
        return launch_projections<ExactActivationBlock>(jobs, count, input, hidden, intermediate,
                                                        limit, scratch, output, stream, separate_inputs);
    return launch_projections<ActivationBlock>(jobs, count, input, hidden, intermediate,
                                               limit, scratch, output, stream, separate_inputs);
}
} // namespace mollm_cuda
