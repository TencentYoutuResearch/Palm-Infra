#include "kernels/cuda/dsv4_mix.h"
#include "kernels/cuda/dsv4_rope.cuh"
#include <math_constants.h>
#include <cmath>
#include <cub/device/device_radix_sort.cuh>
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include <cuda_fp16.h>
#include "kernels/cuda/bf16.cuh"
#include "kernels/cuda/fp8.cuh"

namespace mollm_cuda {
namespace {
__global__ void hc_projections(const float* x, const float* weights, int k, float* scratch) {
    x += size_t(blockIdx.z) * k;
    scratch += size_t(blockIdx.z) * hc_pre_scratch_floats;
    const float* w = blockIdx.x + 1 == gridDim.x ? x : weights + size_t(blockIdx.x) * k;
    float s = 0;
    for (int j = blockIdx.y * blockDim.x + threadIdx.x; j < k; j += gridDim.y * blockDim.x)
        s = fmaf(x[j], w[j], s);
    __shared__ float reduction[256];
    s = detail::block_reduce_sum<256>(s, reduction);
    if (!threadIdx.x) scratch[blockIdx.y * 25 + blockIdx.x] = s;
}

__global__ void hc_reference_square_mean(const float* x, float* scratch, int wide, int reduction_width) {
    // The reference squares first, then reduces four contiguous streams per lane.
    const int id = threadIdx.x;
    const int row = blockIdx.x;
    float sums[4] = {};
    for (int idx = id * 4; idx < wide; idx += 512 * 4)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float value = x[size_t(row) * wide + idx + k];
            sums[k] = __fadd_rn(sums[k], __fmul_rn(value, value));
        }
    __shared__ float partial[512];
    float value=((sums[0] + sums[1]) + sums[2]) + sums[3];
    partial[id] = value;
    for (int shift = reduction_width / 2; shift >= 32; shift /= 2) {
        __syncthreads();
        if ((id % reduction_width) < shift) {
            value += partial[id + shift];
            partial[id] = value;
        }
    }
    __syncthreads();
    for (int shift = 16; shift > 0; shift /= 2)
        value += __shfl_down_sync(0xffffffff, value, shift);
    if (id % reduction_width == 0) partial[id] = value;
    for (int shift = 256; shift >= reduction_width; shift /= 2) {
        __syncthreads();
        if (id < shift && id % reduction_width == 0) {
            value += partial[id + shift];
            partial[id] = value;
        }
    }
    if (id == 0)
        scratch[size_t(row) * hc_pre_scratch_floats + 24] = value * (1.f / wide);
}

__global__ void hc_coefficients(float* mix, const float* scale, const float* base, float* post, int wide,
                                int iters, float rms_eps, float eps, int parts, bool carry_pre_mix, bool reference_projection) {
    mix += size_t(blockIdx.x) * hc_pre_scratch_floats;
    post += size_t(blockIdx.x) * (wide / 4 + 20 + (carry_pre_mix ? 4 : 0));
    if (!reference_projection && threadIdx.x < 25) {
        float sum = mix[threadIdx.x];
        for (int p = 1; p < parts; ++p)
            sum += mix[p * 25 + threadIdx.x];
        mix[threadIdx.x] = sum;
    }
    __syncthreads();
    if (threadIdx.x >= 16) return;
    int j = threadIdx.x, row = j / 4, col = j % 4;
    const float norm = reference_projection ? rsqrtf(mix[24] + rms_eps)
                                            : 1.f / sqrtf(mix[24] / wide + rms_eps);
    if (j < 4) {
        mix[j] = 1.f / (1.f + expf(-fmaf(mix[j] * norm, scale[0], base[j]))) + eps;
        post[j] = 2.f / (1.f + expf(-fmaf(mix[4 + j] * norm, scale[1], base[4 + j])));
        if (carry_pre_mix) post[20 + j] = mix[j];
    }
    // Lanes 0..15 own all matrix entries. Keep row/column reductions
    // ordered across four entries just as in the CPU Sinkhorn solve.
    constexpr unsigned mask = 0xffff;
    float v = fmaf(mix[8 + j] * norm, scale[2], base[8 + j]);
    float largest = fmaxf(v, __shfl_xor_sync(mask, v, 1));
    largest = fmaxf(largest, __shfl_xor_sync(mask, largest, 2));
    v = expf(v - largest);
    for (int i = 0; i < iters; ++i) {
        float rsum = 0;
        if (reference_projection) {
            rsum = v + __shfl_xor_sync(mask, v, 2);
            rsum += __shfl_xor_sync(mask, rsum, 1);
        } else {
            for (int k = 0; k < 4; ++k)
                rsum += __shfl_sync(mask, v, row * 4 + k);
        }
        v = i == 0 ? v / rsum + eps : v / (rsum + eps);
        float csum = 0;
        if (reference_projection) {
            csum = v + __shfl_xor_sync(mask, v, 8);
            csum += __shfl_xor_sync(mask, csum, 4);
        } else {
            for (int k = 0; k < 4; ++k)
                csum += __shfl_sync(mask, v, k * 4 + col);
        }
        v /= csum + eps;
    }
    post[4 + j] = v;
}

__global__ void hc_head_coefficients(float* mix, const float* scale, const float* base,
                                     int wide, int parts, float rms_eps, float hc_eps) {
    mix += size_t(blockIdx.x) * hc_pre_scratch_floats;
    int lane = threadIdx.x;
    if (lane >= 4) return;
    float projection = 0, square_sum = 0;
    for (int i = 0; i < parts; ++i) {
        projection += mix[25 * i + lane];
        square_sum += mix[25 * i + 4];
    }
    float norm = 1.f / sqrtf(square_sum / wide + rms_eps);
    mix[lane] = 1.f / (1.f + expf(-fmaf(projection * norm, scale[0], base[lane]))) + hc_eps;
}
__global__ void hc_reduce4(const float* x, const float* pre, int h, float* out, int output_stride,
                          int coefficient_stride, bool carry_pre_mix) {
    x += size_t(blockIdx.y) * 4 * h;
    out += size_t(blockIdx.y) * output_stride;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h) return;
    if (!pre) {
        out[i] = detail::round_bf16(x[i]);
        return;
    }
    pre += size_t(blockIdx.y) * coefficient_stride;
    float sum = 0;
    for (int s = 0; s < 4; ++s) {
        const float value = x[size_t(s) * h + i];
        // V4.1's reference multiplies the streams first, then reduces them.
        sum = carry_pre_mix ? __fadd_rn(sum, __fmul_rn(value, pre[s]))
                            : fmaf(value, pre[s], sum);
    }
    out[i] = detail::round_bf16(sum);
}
__global__ void hc_post4(const float* branch, const float* residual, const float* post, int h,
                         float* out, bool carry_pre_mix) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h) return;
    branch += size_t(blockIdx.y) * h;
    residual += size_t(blockIdx.y) * 4 * h;
    post += size_t(blockIdx.y) * (h + 20 + (carry_pre_mix ? 4 : 0));
    out += size_t(blockIdx.y) * 4 * h;
    float r[4];
    for (int s = 0; s < 4; ++s)
        r[s] = residual[size_t(s) * h + i];
    for (int s = 0; s < 4; ++s) {
        float sum = 0;
        for (int j = 0; j < 4; ++j) {
            const float coefficient = post[4 + j * 4 + s];
            sum = carry_pre_mix ? __fadd_rn(sum, __fmul_rn(r[j], coefficient))
                                : fmaf(r[j], coefficient, sum);
        }
        const float combined = carry_pre_mix ? __fadd_rn(__fmul_rn(branch[i], post[s]), sum)
                                             : fmaf(branch[i], post[s], sum);
        out[size_t(s) * h + i] = detail::round_bf16(combined);
    }
}
__global__ void compressor_append(const float* x, const float* kv, const float* gate, const float* ape,
                                  int k, int n, float* kv_out, float* score_out, float* emitted, int emitted_before) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    const float* w = (blockIdx.y ? gate : kv) + size_t(row) * k;
    float dot = 0;
    for (int i = lane; i < k; i += 32)
        dot = fmaf(x[i], w[i], dot);
    dot = detail::warp_reduce_sum(dot);
    if (!lane) {
        if (blockIdx.y)
            score_out[row] = dot + ape[row];
        else
            kv_out[row] = dot;
        if (emitted && !row && !blockIdx.y) *emitted = float(emitted_before);
    }
}
__device__ float mx4_round(float v) {
    constexpr float magnitude[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    float x = fabsf(v), best = x;
    int nearest = 0;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        float d = fabsf(x - magnitude[i]);
        if (d < best || (d == best && !(i & 1) && (nearest & 1))) {
            nearest = i;
            best = d;
        }
    }
    return copysignf(magnitude[nearest], v);
}

// Each block owns a full power-of-two head, one element per lane.
__device__ float quantized_hadamard(float v, float* tmp, int dim) {
    int d = threadIdx.x;
    for (int span = 1; span < dim; span *= 2) {
        tmp[d] = v;
        __syncthreads();
        float other = tmp[d ^ span];
        __syncthreads();
        v = (d & span) ? other - v : v + other;
    }
    v = detail::round_bf16(v * (1.f / sqrtf(float(dim))));
    float maximum = detail::warp_max(fabsf(v));
    float scale = exp2f(ceilf(log2f(fmaxf(maximum, 6.f * 0x1p-126f) / 6.f)));
    return mx4_round(v / scale) * scale;
}
__global__ void compressor_pool(CompressorDecode p, const float* kv, const float* score,
                                const float* norm, float* cache, float* emitted, int emitted_before) {
    __shared__ float values[512], temp[512], inv;
    int d = threadIdx.x, n = p.copies * p.dim, rows = p.copies * p.ratio;
    float maximum = -CUDART_INF_F;
    for (int r = 0; r < rows; ++r) {
        size_t j = size_t(r) * n + (r >= p.ratio ? p.dim : 0) + d;
        maximum = fmaxf(maximum, score[j]);
    }
    float den = 0, num = 0;
    for (int r = 0; r < rows; ++r) {
        size_t j = size_t(r) * n + (r >= p.ratio ? p.dim : 0) + d;
        float w = expf(score[j] - maximum);
        den += w;
        num = fmaf(w, kv[j], num);
    }
    float v = detail::round_bf16(den > 0 ? num / den : 0.f);
    values[d] = v;
    __syncthreads();
    if (!d) {
        float ss = 0;
        for (int i = 0; i < p.dim; ++i)
            ss = fmaf(values[i], values[i], ss);
        inv = 1.f / sqrtf(ss / p.dim + p.norm_eps);
        if (emitted) *emitted = float(emitted_before + 1);
    }
    __syncthreads();
    temp[d] = detail::round_bf16(v * (inv * norm[d]));
    __syncthreads();
    v = detail::round_bf16(detail::rotate_pair(temp, p.dim, d, p.rotary, p.cosine, p.sine));
    if (p.rotate)
        v = quantized_hadamard(v, values, p.dim);
    else {
        float m = detail::warp_reduce_max(fabsf(v));
        if (d % 32 == 0) values[d / 32] = m;
        __syncthreads();
        if (d < p.dim - p.rotary && (p.dim - p.rotary) % 64 == 0) {
            int base = (d / 64) * 2;
            float scale = detail::activation_e8m0_scale(fmaxf(values[base], values[base + 1]));
            v = detail::round_e4m3(v / scale) * scale;
        }
    }
    cache[size_t(p.position / p.ratio) * p.dim + d] = v;
}
__global__ void clear_scores(float* scores, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        scores[i] = -CUDART_INF_F;
}
__global__ void compressor_advance(float* kv, float* score, size_t half) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= half) return;
    kv[i] = kv[half + i];
    score[i] = score[half + i];
    score[half + i] = -CUDART_INF_F;
}

__global__ void index_query(CompressorDecode p, float* query) {
    __shared__ float values[128], tmp[128];
    const int d = threadIdx.x;
    auto* q = query + size_t(blockIdx.x) * 128;
    values[d] = detail::round_bf16(q[d]);
    __syncthreads();
    float v = detail::round_bf16(detail::rotate_pair(values, 128, d, p.rotary, p.cosine, p.sine));
    q[d] = quantized_hadamard(v, tmp, 128);
}
__global__ void index_head_weights(const float* x, const __half* weight, int k, int heads, float* out) {
    int head = blockIdx.x, lane = threadIdx.x;
    __half sum = __float2half(0.f);
    weight += size_t(head) * k;
    for (int j = lane; j < k; j += 8)
        sum = __hfma(__float2half_rn(x[j]), weight[j], sum);
    for (int d = 1; d <= 4; d *= 2) {
        float rhs = __shfl_down_sync(0xff, __half2float(sum), d, 8);
        sum = __hadd(sum, __float2half_rn(rhs));
    }
    if (!lane)
        out[head] = detail::round_bf16(detail::round_bf16(__half2float(sum)) *
                                       (1.f / sqrtf(float(128 * heads))));
}
__global__ void index_scores(const float* q, const float* keys, const float* weights, int heads,
                             float* scores) {
    __shared__ float partial[64];
    int head = threadIdx.x / 8, lane = threadIdx.x % 8;
    float dot = 0;
    for (int i = lane; i < 128; i += 8)
        dot = fmaf(q[size_t(head) * 128 + i], keys[size_t(blockIdx.x) * 128 + i], dot);
    dot += __shfl_down_sync(0xffffffff, dot, 4, 8);
    dot += __shfl_down_sync(0xffffffff, dot, 1, 8);
    dot += __shfl_down_sync(0xffffffff, dot, 2, 8);
    if (!lane) partial[head] = detail::round_bf16(fmaxf(0.f, detail::round_bf16(dot)) * weights[head]);
    __syncthreads();
    if (!threadIdx.x) {
        float sum = 0;
        for (int h = 0; h < heads; ++h)
            sum += partial[h];
        scores[blockIdx.x] = detail::round_bf16(sum);
    }
}
__global__ void init_index_ids(int* ids, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) ids[i] = i;
}
size_t index_arrays_bytes(int count) {
    return (size_t(count) * (sizeof(float) + 2 * sizeof(int)) + 255) & ~size_t(255);
}
__global__ void order_index(const float* scores, int count, int top_k, int* output) {
    __shared__ float value[512];
    __shared__ int id[512];
    const int i = threadIdx.x;
    value[i] = i < count ? scores[i] : -CUDART_INF_F;
    id[i] = i;
    __syncthreads();
    for (int width = 2; width <= blockDim.x; width *= 2) {
        for (int stride = width / 2; stride; stride /= 2) {
            int j = i ^ stride;
            if (i < j) {
                bool before = value[i] > value[j] || (value[i] == value[j] && id[i] < id[j]);
                if (before == ((i & width) != 0)) {
                    float s = value[i];
                    value[i] = value[j];
                    value[j] = s;
                    int ix = id[i];
                    id[i] = id[j];
                    id[j] = ix;
                }
            }
            __syncthreads();
        }
    }
    for (int j = i; j < top_k; j += blockDim.x)
        output[j] = j < count ? id[j] : -1;
}

struct EngramSums {
    float dot, hidden_square, key_square;
    __device__ EngramSums add(EngramSums other) const {
        return {dot + other.dot, hidden_square + other.hidden_square,
                key_square + other.key_square};
    }
};

__global__ void engram_inject(const float* hidden, const float* projection,
                              const float* q, const float* k, float* out,
                              int width, int copies, float eps, float scale) {
    const int token = blockIdx.x;
    const int copy = blockIdx.y;
    const int begin = copy * width;
    const int id = threadIdx.x;
    hidden += (size_t(token) * copies + copy) * width;
    out += (size_t(token) * copies + copy) * width;
    projection += size_t(token) * (copies + 1) * width;
    q += begin;
    k += begin;
    const float* key = projection + begin;
    const float* value = projection + copies * width;
    // Accumulate four contiguous columns per lane. Keep the multiply
    // rounding points used by the reference's unfused elementwise ops.
    EngramSums partial[4] = {};
    for (int i = id * 4; i < width; i += blockDim.x * 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = i + j;
            const float h = hidden[pos];
            const float t = detail::round_bf16(key[pos]);
            const float w = q[pos] * k[pos];
            partial[j].dot += __fmul_rn(__fmul_rn(h, w), t);
            partial[j].hidden_square += __fmul_rn(h, h);
            partial[j].key_square += __fmul_rn(t, t);
        }
    }
    EngramSums sum = partial[0].add(partial[1]).add(partial[2]).add(partial[3]);
    __shared__ EngramSums scratch[128];
    if (blockDim.x > 32) {
        scratch[id] = sum;
        for (int step = blockDim.x / 2; step >= 32; step /= 2) {
            __syncthreads();
            if (id < step) {
                sum = sum.add(scratch[id + step]);
                scratch[id] = sum;
            }
        }
    }
    for (int step = 16; step > 0; step /= 2) {
        const EngramSums other = {
            __shfl_down_sync(0xffffffff, sum.dot, step),
            __shfl_down_sync(0xffffffff, sum.hidden_square, step),
            __shfl_down_sync(0xffffffff, sum.key_square, step),
        };
        sum = sum.add(other);
    }
    __shared__ float gate;
    if (id == 0) {
        const float inverse_width = 1.f / width;
        const float h_mean = sum.hidden_square * inverse_width;
        const float k_mean = sum.key_square * inverse_width;
        const float inv_h = rsqrtf(h_mean + eps);
        const float inv_k = rsqrtf(k_mean + eps);
        const float score = sum.dot * (inv_h * inv_k) * scale;
        const float root = copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score);
        gate = 1.f / (1.f + expf(-root));
    }
    __syncthreads();
    for (int i = id; i < width; i += blockDim.x)
        out[i] = detail::round_bf16(
            __fadd_rn(hidden[i], __fmul_rn(gate, detail::round_bf16(value[i]))));
}

} // namespace

cudaError_t launch_engram_inject(const float* residual, const float* projection, const float* q,
                                  const float* k, float* out, int tokens, float epsilon,
                                  cudaStream_t stream) {
    constexpr int width = 5120;
    constexpr int copies = 4;
    // For the 5120-column reduction, the reference assigns a power-of-two
    // number of lanes per (token, copy), with a 32-lane lower bound.
    const int threads = tokens == 1 ? 128 : tokens < 4 ? 64 : 32;
    const float scale = static_cast<float>(1.0 / std::sqrt(double(width)));
    engram_inject<<<dim3(tokens, copies), threads, 0, stream>>>(
        residual, projection, q, k, out, width, copies, epsilon, scale);
    return cudaGetLastError();
}

cudaError_t launch_hc_pre4(const float* x, const float* w, const float* scale, const float* bias, int h,
                           int iters, float re, float se, float* scratch, float* out,
                           cudaStream_t stream, int tokens, bool carry_pre_mix, const float* previous, bool reference_projection) {
    const int parts = h >= 1024 ? hc_partitions : 1;
    if (reference_projection) {
        int reduction_width = 512;
        for (int rows = tokens; rows >= 2 && reduction_width > 32; rows /= 2)
            reduction_width /= 2;
        hc_reference_square_mean<<<tokens, 512, 0, stream>>>(x, scratch, 4 * h, reduction_width);
    } else {
        hc_projections<<<dim3(25, parts, tokens), 256, 0, stream>>>(x, w, 4 * h, scratch);
    }
    hc_coefficients<<<tokens, 32, 0, stream>>>(scratch, scale, bias, out + h, 4 * h,
                                               iters, re, se, parts, carry_pre_mix, reference_projection);
    const int packed_stride = h + 20 + (carry_pre_mix ? 4 : 0);
    const float* coefficients = carry_pre_mix ? (previous ? previous + h + 20 : nullptr) : scratch;
    const int coefficient_stride = carry_pre_mix ? packed_stride : hc_pre_scratch_floats;
    hc_reduce4<<<dim3(1 + (h - 1) / 128, tokens), 128, 0, stream>>>(
        x, coefficients, h, out, packed_stride, coefficient_stride, carry_pre_mix);
    return cudaGetLastError();
}
cudaError_t launch_hc_head4(const float* x, const float* w, const float* scale, const float* base,
                            int h, float rms_eps, float hc_eps, float* scratch, float* out,
                            cudaStream_t stream, int tokens) {
    const int parts = h >= 1024 ? hc_partitions : 1;
    hc_projections<<<dim3(5, parts, tokens), 256, 0, stream>>>(x, w, 4 * h, scratch);
    hc_head_coefficients<<<tokens, 32, 0, stream>>>(scratch, scale, base, 4 * h, parts, rms_eps, hc_eps);
    hc_reduce4<<<dim3(1 + (h - 1) / 128, tokens), 128, 0, stream>>>(
        x, scratch, h, out, h, hc_pre_scratch_floats, false);
    return cudaGetLastError();
}
cudaError_t launch_hc_post4(const float* branch, const float* residual, const float* packed, int h,
                            float* out, cudaStream_t stream, int tokens, bool carry_pre_mix) {
    hc_post4<<<dim3(1 + (h - 1) / 128, tokens), 128, 0, stream>>>(
        branch, residual, packed + h, h, out, carry_pre_mix);
    return cudaGetLastError();
}
cudaError_t launch_hc_collapse4(const float* x, const float* packed, int h, float* out,
                                cudaStream_t stream, int tokens) {
    hc_reduce4<<<dim3(1 + (h - 1) / 128, tokens), 128, 0, stream>>>(
        x, packed + h + 20, h, out, h, h + 24, true);
    return cudaGetLastError();
}
cudaError_t reset_compressor(float* kv, float* scores, size_t state_elements, float* cache,
                             size_t cache_elements, cudaStream_t stream) {
    auto status = cudaMemsetAsync(kv, 0, state_elements * sizeof(float), stream);
    if (status != cudaSuccess) return status;
    status = cudaMemsetAsync(cache, 0, cache_elements * sizeof(float), stream);
    if (status != cudaSuccess) return status;
    clear_scores<<<min(size_t(1024), (state_elements + 255) / 256), 256, 0, stream>>>(scores, state_elements);
    return cudaGetLastError();
}
cudaError_t launch_compressor_decode(const CompressorDecode& p, const float* x, const float* kv,
                                     const float* gate, const float* ape, const float* norm,
                                     float* kv_out, float* score_out, float* cache, float* emitted,
                                     cudaStream_t stream, int emitted_before) {
    int n = p.dim * p.copies, phase = p.position % p.ratio, dst = (p.copies - 1) * p.ratio + phase;
    compressor_append<<<dim3(1 + (n - 1) / 8, 2), 256, 0, stream>>>(
        x, kv, gate, ape + size_t(phase) * n, p.inner, n, kv_out + size_t(dst) * n,
        score_out + size_t(dst) * n, emitted, emitted_before);
    if (phase == p.ratio - 1) {
        compressor_pool<<<1, p.dim, 0, stream>>>(p, kv_out, score_out, norm, cache, emitted, emitted_before);
        if (p.copies == 2) {
            size_t half = size_t(p.ratio) * n;
            compressor_advance<<<1 + (half - 1) / 256, 256, 0, stream>>>(kv_out, score_out, half);
        }
    }
    return cudaGetLastError();
}
cudaError_t pruned_index_scratch(int count, size_t& bytes) {
    size_t cub_bytes = 0;
    auto status = cub::DeviceRadixSort::SortPairsDescending(nullptr, cub_bytes,
        static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
        static_cast<const int*>(nullptr), static_cast<int*>(nullptr), count);
    bytes = index_arrays_bytes(count) + cub_bytes;
    return status;
}
cudaError_t launch_indexer128(const CompressorDecode& p, float* query, const float* x,
                              const void* weights, const float* keys, int heads, int available,
                              int top_k, float* head_scores, float* scores, int* indices,
                              cudaStream_t stream, void* ordering, size_t ordering_bytes) {
    if (available) {
        index_query<<<heads, 128, 0, stream>>>(p, query);
        index_head_weights<<<heads, 8, 0, stream>>>(x, static_cast<const __half*>(weights), p.inner,
                                                    heads, head_scores);
        index_scores<<<available, heads * 8, 0, stream>>>(query, keys, head_scores, heads, scores);
    }
    if (available > top_k) {
        // Stable radix sorting orders equal scores by ascending original id.
        // At a tied cutoff, use the same partition as the CPU reference to
        // preserve the chosen subset on the current standard library.
        const size_t arrays = index_arrays_bytes(available);
        if (!ordering || ordering_bytes <= arrays || top_k < 1) return cudaErrorInvalidValue;
        auto* sorted = static_cast<float*>(ordering);
        auto* ids = reinterpret_cast<int*>(sorted + available);
        int* sorted_ids = ids + available;
        auto* tmp = static_cast<unsigned char*>(ordering) + arrays;
        size_t tmp_bytes = ordering_bytes - arrays;
        init_index_ids<<<1 + (available - 1) / 256, 256, 0, stream>>>(ids, available);
        auto err = cub::DeviceRadixSort::SortPairsDescending(tmp, tmp_bytes, scores, sorted,
                                        ids, sorted_ids, available, 0, sizeof(float) * 8, stream);
        if (err != cudaSuccess) return err;
        float boundary[2];
        err = cudaMemcpyAsync(boundary, sorted + top_k - 1, sizeof(boundary), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess || (err = cudaStreamSynchronize(stream)) != cudaSuccess) return err;
        if (boundary[0] != boundary[1])
            return cudaMemcpyAsync(indices, sorted_ids, size_t(top_k) * sizeof(int), cudaMemcpyDeviceToDevice, stream);
        std::vector<float> host_scores(available);
        std::vector<int> order;
        std::vector<int32_t> selected(top_k);
        err = cudaMemcpyAsync(host_scores.data(), scores, size_t(available) * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess || (err = cudaStreamSynchronize(stream)) != cudaSuccess) return err;
        dsv4_select_scored_indices(host_scores.data(), available, top_k, order, selected.data());
        err = cudaMemcpyAsync(indices, selected.data(), size_t(top_k) * sizeof(int), cudaMemcpyHostToDevice, stream);
        return err == cudaSuccess ? cudaStreamSynchronize(stream) : err;
    }
    int threads = 32;
    while (threads < available)
        threads *= 2;
    order_index<<<1, threads, 0, stream>>>(scores, available, top_k, indices);
    return cudaGetLastError();
}

} // namespace mollm_cuda
