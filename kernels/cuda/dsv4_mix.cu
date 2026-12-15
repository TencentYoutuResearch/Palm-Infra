#include "kernels/cuda/dsv4_mix.h"
#include "kernels/cuda/dsv4_rope.cuh"
#include <math_constants.h>
#include <cmath>
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include <cuda_fp16.h>
#include "kernels/cuda/bf16.cuh"
#include "kernels/cuda/fp8.cuh"
#include "kernels/cuda/rms_norm_reference.cuh"
#include "kernels/cuda/moe_reduce.cuh"

namespace mollm_cuda {
namespace {
__global__ void hc_means(HcMeanSources sources, int layers, int hidden, float* output) {
    const int channel = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (channel >= hidden) return;
    const auto* input = sources.residuals[blockIdx.z] + size_t(blockIdx.y) * 4 * hidden + channel;
    // Match the host loop, including the first addition to positive zero.
    float sum = 0.f;
    for (int copy = 0; copy < 4; ++copy) sum = __fadd_rn(sum, input[size_t(copy) * hidden]);
    output[(size_t(blockIdx.y) * layers + blockIdx.z) * hidden + channel] =
        detail::round_bf16(__fmul_rn(sum, 0.25f));
}
template<bool Carry>
__device__ float hc_reduce_value(const float* x, const float* pre, int h, int i) {
    if (!pre) return detail::round_bf16(x[i]);
    float sum = 0;
    for (int stream = 0; stream < 4; ++stream) {
        const float value = x[size_t(stream) * h + i];
        // V4.1 multiplies the streams first, then reduces them.
        sum = Carry ? __fadd_rn(sum, __fmul_rn(value, pre[stream])) : fmaf(value, pre[stream], sum);
    }
    return detail::round_bf16(sum);
}

template<bool ReduceCarry = false>
__global__ void hc_projections(const float* x, const float* weights, int k, float* scratch,
                               const float* previous_pre = nullptr, float* reduced = nullptr) {
    x += size_t(blockIdx.z) * k;
    scratch += size_t(blockIdx.z) * hc_pre_scratch_floats;
    constexpr int pre_projections = 25;
    const int projections = ReduceCarry ? pre_projections : gridDim.x;
    if constexpr (ReduceCarry) {
        if (blockIdx.x >= pre_projections) {
            const int block = (blockIdx.x - pre_projections) * gridDim.y + blockIdx.y;
            const int i = block * blockDim.x + threadIdx.x;
            const int h = k / 4;
            if (i < h) reduced[i] = hc_reduce_value<true>(x, previous_pre, h, i);
            return;
        }
    }
    const float* w = blockIdx.x + 1 == projections ? x : weights + size_t(blockIdx.x) * k;
    float s = 0;
    for (int j = blockIdx.y * blockDim.x + threadIdx.x; j < k; j += gridDim.y * blockDim.x)
        s = fmaf(x[j], w[j], s);
    __shared__ float reduction[256];
    s = detail::block_reduce_sum<256>(s, reduction);
    if (!threadIdx.x) scratch[blockIdx.y * 25 + blockIdx.x] = s;
}

template<bool Normalize = false>
__global__ void hc_coefficients(float* mix, const float* scale, const float* base, float* post, int wide,
                                int iters, float rms_eps, float eps, int parts, bool carry_pre_mix,
                                const float* norm_weight = nullptr, float* norm_output = nullptr,
                                float norm_epsilon = 0.f) {
    if constexpr (Normalize) {
        if (blockIdx.x == 1) {
            detail::rms_norm_reference_row(post - wide / 4, norm_weight, norm_output,
                                           wide / 4, norm_epsilon, true);
            return;
        }
    }
    mix += size_t(blockIdx.x) * hc_pre_scratch_floats;
    post += size_t(blockIdx.x) * (wide / 4 + 20 + (carry_pre_mix ? 4 : 0));
    if (threadIdx.x < 25) {
        float sum = mix[threadIdx.x];
        for (int p = 1; p < parts; ++p)
            sum += mix[p * 25 + threadIdx.x];
        mix[threadIdx.x] = sum;
    }
    __syncthreads();
    if (threadIdx.x >= 16) return;
    int j = threadIdx.x, row = j / 4, col = j % 4;
    float norm = 1.f / sqrtf(mix[24] / wide + rms_eps);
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
        for (int k = 0; k < 4; ++k)
            rsum += __shfl_sync(mask, v, row * 4 + k);
        v = i == 0 ? v / rsum + eps : v / (rsum + eps);
        float csum = 0;
        for (int k = 0; k < 4; ++k)
            csum += __shfl_sync(mask, v, k * 4 + col);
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
    if (pre) pre += size_t(blockIdx.y) * coefficient_stride;
    out[i] = carry_pre_mix ? hc_reduce_value<true>(x, pre, h, i)
                          : hc_reduce_value<false>(x, pre, h, i);
}
template<bool CombineMoe = false>
__global__ void hc_post4(const float* branch, const float* residual, const float* post, int h,
                         float* out, bool carry_pre_mix, const float* routed = nullptr,
                         const float* shared = nullptr, int top_k = 0, float* branch_output = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h) return;
    float mixed;
    if constexpr (CombineMoe) {
        const float sum = detail::moe_routed_sum(routed, i, h, top_k);
        mixed = detail::round_bf16(__fadd_rn(sum, shared[i]));
        branch_output[i] = mixed;
    } else {
        mixed = branch[size_t(blockIdx.y) * h + i];
    }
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
        const float combined = carry_pre_mix ? __fadd_rn(__fmul_rn(mixed, post[s]), sum)
                                             : fmaf(mixed, post[s], sum);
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

__global__ void v41_compressor_token(V41CompressorDecode p, const float* projected,
    const float* gates, const float* norm, float* partial, float* cache, float* latent) {
    __shared__ float values[512];
    __shared__ float inverse;
    const int d = threadIdx.x;
    float value = projected[d];
    if (p.ratio == 2) {
        if (!(p.position & 1)) {
            partial[d] = value;
            partial[p.width + d] = gates[d];
            latent[d] = 0.f;
            return;
        }
        const float a = partial[p.width + d], b = gates[d];
        const float maximum = a < b ? b : a;
        const float first = expf(a - maximum), second = expf(b - maximum);
        const float sum = first + second;
        value = __fadd_rn(__fmul_rn(partial[d], __fdiv_rn(first, sum)),
                          __fmul_rn(value, __fdiv_rn(second, sum)));
    }
    values[d] = detail::round_bf16(value);
    __syncthreads();
    if (!d) {
        // Match the default CPU path's double accumulation and FP32 mean.
        double squares = 0.0;
        for (int i = 0; i < p.width; ++i)
            squares = __fma_rn(double(values[i]), double(values[i]), squares);
        const float mean = static_cast<float>(squares / double(p.width));
        inverse = __fdiv_rn(1.f, __fsqrt_rn(mean + p.epsilon));
    }
    __syncthreads();
    const float normalized = detail::round_bf16(values[d] * inverse * norm[d]);
    latent[d] = values[d] = normalized;
    __syncthreads();
    const float rotated = detail::round_bf16(detail::rotate_pair(values, p.width, d,
        p.rotary, p.cosine, p.sine));
    float maximum = fabsf(rotated);
    for (int offset = 8; offset; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset, 16));
    const float scale = detail::round_e4m3(__fdiv_rn(fmaxf(maximum, 6.f * 0x1p-9f), 6.f));
    cache[size_t(p.position / p.ratio) * p.width + d] =
        detail::round_bf16(mx4_round(__fdiv_rn(rotated, scale)) * scale);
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

__global__ void v41_index_prepare(V41IndexDecode p, const float* query, const float* new_key,
                                  float* cache, float* rotated) {
    constexpr int width = v41_index_width;
    __shared__ float values[width];
    const int d = threadIdx.x;
    const int head = blockIdx.x;
    const bool key = head == p.heads;
    values[d] = key ? new_key[d] : detail::round_bf16(query[size_t(head) * width + d]);
    __syncthreads();
    const float v = detail::round_bf16(detail::rotate_pair(values, width, d, p.rotary,
        key ? p.key_cos : p.query_cos, key ? p.key_sin : p.query_sin));
    const float maximum = detail::warp_max(fabsf(v));
    const float scale = exp2f(ceilf(log2f(__fdiv_rn(fmaxf(maximum, 6.f * 0x1p-126f), 6.f))));
    const float value = detail::round_bf16(mx4_round(__fdiv_rn(v, scale)) * scale);
    if (key)
        cache[size_t(p.visible - 1) * width + d] = value;
    else
        rotated[size_t(d) * p.heads + head] = value;
}

__global__ void v41_index_scores_exact(V41IndexDecode p, const float* query,
    const float* cache, const float* weights, float* scores) {
    constexpr int width = v41_index_width;
    __shared__ float partial[64];
    const int head = threadIdx.x;
    const float* key = cache + size_t(blockIdx.x) * width;
    float dot = 0.f;
    // The CPU path accumulates independently rounded products in column
    // order. Parallelize keys and heads without changing that reduction.
    for (int d = 0; d < width; ++d)
        dot = __fadd_rn(dot, __fmul_rn(query[size_t(d) * p.heads + head], key[d]));
    const float rounded = detail::round_bf16(dot);
    const float weight = detail::round_bf16(detail::round_bf16(weights[head]) * p.head_scale);
    partial[head] = detail::round_bf16((rounded < 0.f ? 0.f : rounded) * weight);
    __syncthreads();
    if (!head) {
        float sum = 0.f;
        for (int h = 0; h < p.heads; ++h) sum += partial[h];
        scores[blockIdx.x] = detail::round_bf16(sum);
    }
}

constexpr int v41_index_threads = 128;
constexpr int v41_index_items = v41_index_max_visible / v41_index_threads;
using V41IndexSort = cub::BlockRadixSort<float, v41_index_threads, v41_index_items, int>;
using V41IndexScan = cub::BlockScan<int, v41_index_threads>;

__global__ void v41_index_candidate_mask(V41IndexDecode p, const float* scores, uint8_t* mask) {
    __shared__ V41IndexSort::TempStorage scratch;
    __shared__ uint8_t selected[v41_index_max_visible];
    const int lane = threadIdx.x;
    const int blocks = p.visible ? 1 + (p.visible - 1) / p.block_size : 0;
    float maxima[v41_index_items];
    int ids[v41_index_items];
    for (int i = 0; i < v41_index_items; ++i) {
        const int id = lane * v41_index_items + i;
        float maximum = -CUDART_INF_F;
        if (id < blocks) {
            const int begin = id * p.block_size;
            for (int j = begin; j < begin + min(p.block_size, p.visible - begin); ++j)
                maximum = fmaxf(maximum, scores[j]);
            if (id == blocks - 1) maximum = CUDART_INF_F;
            selected[id] = maximum != -CUDART_INF_F && blocks <= p.keep_blocks;
        }
        maxima[i] = maximum;
        ids[i] = id;
    }
    __syncthreads();
    if (blocks > p.keep_blocks) {
        V41IndexSort(scratch).SortDescending(maxima, ids);
        for (int i = 0; i < v41_index_items; ++i)
            if (lane * v41_index_items + i < p.keep_blocks && maxima[i] != -CUDART_INF_F)
                selected[ids[i]] = 1;
        __syncthreads();
    }
    const int extent = p.mask_extent ? p.mask_extent : p.visible;
    for (int i = lane; i < p.candidate_width; i += v41_index_threads) {
        const int block = i / p.block_size;
        mask[i] = i < extent && block < blocks ? selected[block] : 0;
    }
}

__global__ void v41_index_select(V41IndexDecode p, const float* scores, const uint8_t* mask,
                                 int32_t* indices) {
    __shared__ union {
        V41IndexSort::TempStorage sort;
        V41IndexScan::TempStorage scan;
    } scratch;
    __shared__ uint8_t selected[v41_index_max_visible];
    const int lane = threadIdx.x;
    if (p.visible > p.top_k) {
        float values[v41_index_items];
        int ids[v41_index_items];
        for (int i = 0; i < v41_index_items; ++i) {
            const int id = lane * v41_index_items + i;
            const float score = id < p.visible ? scores[id] : -CUDART_INF_F;
            const bool eligible = isfinite(score) && (!mask || mask[id]);
            values[i] = eligible ? (score == 0.f ? 0.f : score) : -CUDART_INF_F;
            ids[i] = id;
            selected[id] = 0;
        }
        __syncthreads();
        V41IndexSort(scratch.sort).SortDescending(values, ids);
        for (int i = 0; i < v41_index_items; ++i)
            if (lane * v41_index_items + i < p.top_k && values[i] != -CUDART_INF_F)
                selected[ids[i]] = 1;
        __syncthreads();
    }
    int written = 0;
    for (int start = 0; start < p.visible; start += v41_index_threads) {
        const int id = start + lane;
        const int keep = id < p.visible && (p.visible > p.top_k ? selected[id] != 0
                         : isfinite(scores[id]) && (!mask || mask[id]));
        int offset, count;
        V41IndexScan(scratch.scan).ExclusiveSum(keep, offset, count);
        if (keep) indices[written + offset] = id;
        written += count;
        __syncthreads();
    }
    for (int slot = written + lane; slot < p.top_k; slot += v41_index_threads)
        indices[slot] = -1;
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
                                  cudaStream_t stream, bool single_row_reduction) {
    constexpr int width = 5120;
    constexpr int copies = 4;
    // For the 5120-column reduction, the reference assigns a power-of-two
    // number of lanes per (token, copy), with a 32-lane lower bound. Target
    // verification uses the decode tree for each row of the candidate block.
    const int threads = single_row_reduction || tokens == 1 ? 128 : tokens < 4 ? 64 : 32;
    const float scale = static_cast<float>(1.0 / std::sqrt(double(width)));
    engram_inject<<<dim3(tokens, copies), threads, 0, stream>>>(
        residual, projection, q, k, out, width, copies, epsilon, scale);
    return cudaGetLastError();
}

cudaError_t launch_hc_pre4(const float* x, const float* w, const float* scale, const float* bias, int h,
                           int iters, float re, float se, float* scratch, float* out,
                           cudaStream_t stream, int tokens, bool carry_pre_mix, const float* previous,
                           HcBranchNorm* branch_norm) {
    const int parts = h >= 1024 ? hc_partitions : 1;
    const int packed_stride = h + 20 + (carry_pre_mix ? 4 : 0);
    const float* coefficients = carry_pre_mix ? (previous ? previous + h + 20 : nullptr) : scratch;
    const int coefficient_stride = carry_pre_mix ? packed_stride : hc_pre_scratch_floats;
    const uintptr_t input_address = reinterpret_cast<uintptr_t>(x);
    const uintptr_t output_address = reinterpret_cast<uintptr_t>(out);
    const uintptr_t previous_address = reinterpret_cast<uintptr_t>(previous);
    const auto disjoint = [](uintptr_t a, size_t a_bytes, uintptr_t b, size_t b_bytes) {
        return a < b ? b - a >= a_bytes : a - b >= b_bytes;
    };
    const size_t packed_bytes = size_t(packed_stride) * sizeof(float);
    const bool reduce_carry = carry_pre_mix && tokens == 1 &&
        disjoint(input_address, size_t(h) * 4 * sizeof(float), output_address, packed_bytes) &&
        (!previous || disjoint(previous_address, packed_bytes, output_address, packed_bytes));
    if (reduce_carry) {
        // The current projections and the collapse using the previous mix
        // write disjoint regions and can run in separate blocks of one grid.
        const int extra = 1 + (h - 1) / (parts * 256);
        hc_projections<true><<<dim3(25 + extra, parts), 256, 0, stream>>>(
            x, w, 4 * h, scratch, coefficients, out);
    } else {
        hc_projections<false><<<dim3(25, parts, tokens), 256, 0, stream>>>(x, w, 4 * h, scratch);
    }
    const bool normalize = branch_norm && branch_norm->weight && branch_norm->output && reduce_carry && h == 5120;
    if (branch_norm) branch_norm->done = normalize;
    if (normalize) {
        // Coefficients and the branch's normalized prefix write independent
        // outputs after the previous launch materializes the reduced vector.
        hc_coefficients<true><<<2, 512, 0, stream>>>(scratch, scale, bias, out + h, 4 * h,
            iters, re, se, parts, carry_pre_mix, branch_norm->weight, branch_norm->output,
            branch_norm->epsilon);
    } else {
        hc_coefficients<false><<<tokens, 32, 0, stream>>>(scratch, scale, bias, out + h, 4 * h,
            iters, re, se, parts, carry_pre_mix);
    }
    if (!reduce_carry)
        hc_reduce4<<<dim3(1 + (h - 1) / 128, tokens), 128, 0, stream>>>(
            x, coefficients, h, out, packed_stride, coefficient_stride, carry_pre_mix);
    return cudaGetLastError();
}
cudaError_t launch_hc_head4(const float* x, const float* w, const float* scale, const float* base,
                            int h, float rms_eps, float hc_eps, float* scratch, float* out,
                            cudaStream_t stream, int tokens) {
    const int parts = h >= 1024 ? hc_partitions : 1;
    hc_projections<false><<<dim3(5, parts, tokens), 256, 0, stream>>>(x, w, 4 * h, scratch);
    hc_head_coefficients<<<tokens, 32, 0, stream>>>(scratch, scale, base, 4 * h, parts, rms_eps, hc_eps);
    hc_reduce4<<<dim3(1 + (h - 1) / 128, tokens), 128, 0, stream>>>(
        x, scratch, h, out, h, hc_pre_scratch_floats, false);
    return cudaGetLastError();
}
cudaError_t launch_hc_post4(const float* branch, const float* residual, const float* packed, int h,
                            float* out, cudaStream_t stream, int tokens, bool carry_pre_mix) {
    hc_post4<false><<<dim3(1 + (h - 1) / 128, tokens), 128, 0, stream>>>(
        branch, residual, packed + h, h, out, carry_pre_mix);
    return cudaGetLastError();
}
cudaError_t launch_hc_post4_moe(const float* routed, const float* shared, int top_k, float* branch,
                                const float* residual, const float* packed, int h,
                                float* out, cudaStream_t stream) {
    hc_post4<true><<<1 + (h - 1) / 128, 128, 0, stream>>>(
        nullptr, residual, packed + h, h, out, true, routed, shared, top_k, branch);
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

cudaError_t launch_v41_index_decode(const V41IndexDecode& p, const float* query, const float* weights,
    const float* new_key, float* key_cache, uint8_t* candidates, int32_t* indices,
    float* scratch, cudaStream_t stream) {
    if ((p.heads != 32 && p.heads != 64) || p.visible < 0 || p.visible > v41_index_max_visible ||
        p.top_k <= 0 || p.top_k > v41_index_max_visible || p.rotary < 0 || p.rotary > 64 ||
        p.rotary % 2 || p.candidate_mode < -1 || p.candidate_mode > 1 ||
        (p.candidate_mode && (!candidates || p.candidate_width < p.visible ||
                             p.candidate_width > INT_MAX - v41_index_threads)) ||
        (p.candidate_mode == 1 && (p.block_size <= 0 || p.keep_blocks <= 0 ||
            (p.mask_extent && (p.mask_extent < p.visible || p.mask_extent > p.candidate_width)))) ||
        !query || !weights || !key_cache || !indices || !scratch || (new_key && !p.visible))
        return cudaErrorInvalidValue;
    float* scores = scratch + p.heads * v41_index_width;
    if (p.visible) {
        v41_index_prepare<<<p.heads + (new_key != nullptr), v41_index_width, 0, stream>>>(
            p, query, new_key, key_cache, scratch);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        v41_index_scores_exact<<<p.visible, p.heads, 0, stream>>>(p, scratch, key_cache, weights, scores);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    if (p.candidate_mode == 1) {
        v41_index_candidate_mask<<<1, v41_index_threads, 0, stream>>>(p, scores, candidates);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    v41_index_select<<<1, v41_index_threads, 0, stream>>>(p, scores,
        p.candidate_mode == -1 ? candidates : nullptr, indices);
    return cudaGetLastError();
}

cudaError_t launch_v41_compressor_decode(const V41CompressorDecode& p, const float* projected,
    const float* gates, const float* norm, float* partial, float* cache, float* latent,
    cudaStream_t stream) {
    if (!projected || !norm || !cache || !latent || (p.ratio == 2 && (!gates || !partial)) ||
        (p.ratio != 1 && p.ratio != 2) || (p.width != 128 && p.width != 512) ||
        p.position < 0 || p.rotary < 0 || p.rotary > 64 || p.rotary % 2 || !(p.epsilon > 0))
        return cudaErrorInvalidValue;
    v41_compressor_token<<<1, p.width, 0, stream>>>(p, projected, gates, norm, partial, cache, latent);
    return cudaGetLastError();
}

cudaError_t launch_hc_means(HcMeanSources sources, int layers, int tokens, int hidden,
                           float* output, cudaStream_t stream) {
    constexpr int threads = 256;
    if (!output || layers <= 0 || layers > HcMeanSources::max_layers ||
        tokens <= 0 || tokens > 65535 || hidden <= 0) return cudaErrorInvalidValue;
    hc_means<<<dim3((unsigned(hidden) + threads - 1) / threads, tokens, layers), threads, 0, stream>>>(
        sources, layers, hidden, output);
    return cudaGetLastError();
}

} // namespace mollm_cuda
