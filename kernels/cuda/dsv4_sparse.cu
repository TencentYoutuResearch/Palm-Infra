#include "kernels/cuda/dsv4_sparse.h"
#include <climits>
#include <mutex>
#include <type_traits>
#include "kernels/cuda/dsv4_rope.cuh"
#include "kernels/cuda/fp8.cuh"
#include "kernels/cuda/bf16.cuh"
#include "kernels/cuda/reduction.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace mollm_cuda {
namespace {
constexpr int dim = 512;
__device__ float rotate(const float* input, int col, const SparseDecode512& p, bool inverse) {
    return detail::rotate_pair(input, dim, col, p.rotary, p.cosine, p.sine, inverse);
}
// Decode passes one row by value. Prefill indexes a device array so all
// positions can run concurrently without changing the reduction order.
template <class Params>
__device__ __forceinline__ const SparseDecode512& row_params(const Params& params, int row) {
    if constexpr (std::is_pointer_v<Params>) return params[row];
    else return params;
}

template <class Params>
__global__ void prepare_window(Params params, const float* kv, const int32_t* selected,
                               float* window, int* key_rows, unsigned* packed_inexact, float* ring = nullptr) {
    constexpr bool batch = std::is_pointer_v<Params>;
    const int row = blockIdx.x;
    const auto& p = row_params(params, row);
    const int span = p.window + (batch ? gridDim.x : 0);
    if constexpr (batch) {
        kv += size_t(row) * dim;
        if (selected) selected += size_t(row) * p.selected;
        key_rows += size_t(row) * (p.max_keys + 1);
    }
    __shared__ float warp_maxima[16];
    __shared__ int warp_last_key[16];
    const int j = threadIdx.x;
    if (!j && packed_inexact) *packed_inexact = 0;
    float v = detail::round_bf16(rotate(kv, j, p, false));
    float m = detail::warp_reduce_max(fabsf(v));
    if (j % 32 == 0) warp_maxima[j / 32] = m;
    __syncthreads();
    if (p.full_kv) {
        // One warp is one 32-wide block.
        const float scale = detail::activation_e8m0_scale(__shfl_sync(0xffffffffu, m, 0));
        v = detail::round_bf16(detail::round_e4m3(v / scale) * scale);
    } else if (j < dim - p.rotary && (dim - p.rotary) % 64 == 0) {
        int block = 2 * (j / 64);
        float scale = detail::activation_e8m0_scale(fmaxf(warp_maxima[block], warp_maxima[block + 1]));
        v = detail::round_e4m3(v / scale) * scale;
    }
    const size_t slot_index = size_t(p.position % p.window) * dim + j;
    if constexpr (batch) {
        // Retain all current rows for attention. Only the last writer for
        // each ring slot publishes its value to the next call.
        window[size_t(p.window + row) * dim + j] = v;
        if (row + p.window >= gridDim.x) ring[slot_index] = v;
    } else {
        window[slot_index] = v;
    }
    if (p.full_kv) {
        // V4.1 keeps every slot in place, masked ones as -1, exactly as the
        // reference lays out its window and top-k indices, so each thread can
        // write its own entries.
        const int first = max(0, p.position - p.window + 1);
        const int visible = p.position - first + 1;
        const int window_count = max(p.leading_slots + visible, p.window_slots);
        const int compressed_count = p.ratio > 0 ? (selected ? p.selected : min(p.capacity, (p.position + 1) / p.ratio)) : 0;
        for (int i = j; i < window_count; i += blockDim.x) {
            const int slot = i - p.leading_slots;
            const int position = first + slot;
            const int local = position - (p.position - row);
            key_rows[1 + i] = slot < 0 || slot >= visible ? -1 :
                (batch && local >= 0 ? p.window + local : position % p.window);
        }
        int last_key = -1;
        for (int i = j; i < compressed_count; i += blockDim.x) {
            const int idx = selected ? selected[i] : i;
            const bool valid = idx >= 0 && idx < p.capacity;
            key_rows[1 + window_count + i] = valid ? span + idx : -1;
            if (valid) last_key = i;
        }
        if (selected && compressed_count) {
            for (int offset = 16; offset; offset /= 2)
                last_key = max(last_key, __shfl_down_sync(0xffffffffu, last_key, offset));
            if (j % 32 == 0) warp_last_key[j / 32] = last_key;
            __syncthreads();
            if (!j) {
                for (int warp = 1; warp < dim / 32; ++warp)
                    last_key = max(last_key, warp_last_key[warp]);
                // Keep holes and the original tile boundaries before the
                // last key. Fully masked trailing tiles have zero weight.
                key_rows[0] = window_count + last_key + 1;
            }
        } else if (!j) {
            key_rows[0] = window_count + compressed_count;
        }
        return;
    }
    if (!j) {
        int count = 0;
        for (int i = 0; i < p.leading_slots; ++i) key_rows[1 + count++] = -1;
        for (int i = max(0, p.position - p.window + 1); i <= p.position; ++i)
            key_rows[1 + count++] = i % p.window;
        while (count < p.window_slots) key_rows[1 + count++] = -1;
        if (p.ratio > 0) {
            int n = selected ? p.selected : min(p.capacity, (p.position + 1) / p.ratio);
            for (int i = 0; i < n; ++i) {
                int idx = selected ? selected[i] : i;
                if (idx >= 0 && idx < p.capacity) key_rows[1 + count++] = p.window + idx;
            }
        }
        key_rows[0] = count;
    }
}
__device__ const float* key(int index, const float* window, const float* compressed, int size) {
    return index < size ? window + size_t(index) * dim : compressed + size_t(index - size) * dim;
}

// Gather the selected rows once, so every head can read the same BF16
// workspace. The original FP32 states remain available for fallback.
template <bool Vectorized>
__global__ void pack_visible_kv(int window_size, const float* window, const float* compressed,
                                const int* keys, uint16_t* values, unsigned* inexact) {
    const int count = keys[0];
    unsigned low_bits = 0;
    for (int j = blockIdx.x; j < count; j += gridDim.x) {
        const int row = keys[1 + j];
        if (row < 0) continue;
        const float* source = key(row, window, compressed, window_size);
        const size_t result = size_t(j) * dim;
        if constexpr (Vectorized) {
            // The 128-thread launch gives each thread four consecutive values.
            const auto v = reinterpret_cast<const uint4*>(source)[threadIdx.x];
            auto* target = reinterpret_cast<unsigned*>(values + result) + 2 * threadIdx.x;
            target[0] = __byte_perm(v.x, v.y, 0x7632);
            target[1] = __byte_perm(v.z, v.w, 0x7632);
            low_bits |= (v.x | v.y | v.z | v.w) & 0xffffu;
        } else {
            for (int d = threadIdx.x; d < dim; d += blockDim.x) {
                const unsigned bits = __float_as_uint(source[d]);
                values[result + d] = bits >> 16;
                low_bits |= bits & 0xffffu;
            }
        }
    }
    if (__any_sync(0xffffffffu, low_bits != 0) && threadIdx.x % 32 == 0)
        atomicExch(inexact, 1u);
}

// DeepSeek V4.1 sparse attention for one head, all steps in parallel.
//   - Scores: eight lanes per key, each 64 dimensions with stride 8, reduced
//     by the same three shuffles as the shared V4 kernel. Position 17 of the
//     15-token prompt is a near tie in the reference (top-1 probability
//     0.505), and a wider per-lane split moved our answer across it, so this
//     part keeps the previous arithmetic.
//   - Softmax over 64-slot tiles with a running maximum, exactly as the
//     reference: tile t weighs its keys by bf16(exp(s - M_t)), and both the
//     denominator and the partial output are rescaled by exp(M_(t-1) - M_t)
//     when the next tile raises the maximum.
//   - Values: threads own one or two output dimensions and walk the tiles
//     in order, rescaling each partial sum between tiles.
constexpr int v41_threads = dim;

// All threads participate. The final barrier also permits reuse of the
// temporary tile arrays by the next head in a grouped prefill block.
__device__ __forceinline__ void tile_softmax(float* scores, int count, int first_tile,
                                             int tiles, float sink, float* correction, float& denominator) {
    __shared__ float tile_max[64], tile_sum[64];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    for (int tile = first_tile + warp; tile < tiles; tile += v41_threads / 32) {
        float m = -CUDART_INF_F;
        for (int j = tile * 64 + lane; j < min(count, tile * 64 + 64); j += 32) m = fmaxf(m, scores[j]);
        m = detail::warp_reduce_max(m);
        if (!lane) tile_max[tile] = m;
    }
    __syncthreads();
    if (!t) {
        float running = -1e30f;
        for (int tile = first_tile; tile < tiles; ++tile) {
            const float next = fmaxf(running, tile_max[tile]);
            correction[tile] = expf(running - next);
            tile_max[tile] = next;
            running = next;
        }
    }
    __syncthreads();
    // Each tile's probabilities, relative to the maximum up to that tile.
    for (int tile = first_tile + warp; tile < tiles; tile += v41_threads / 32) {
        const int end = min(count, tile * 64 + 64);
        float total = 0.f;
        for (int j = tile * 64 + lane; j < end; j += 32) {
            const float probability = expf(scores[j] - tile_max[tile]);
            total += probability;
            scores[j] = detail::round_bf16(probability);
        }
        total = detail::warp_reduce_sum(total);
        if (!lane) tile_sum[tile] = total;
    }
    __syncthreads();
    if (!t) {
        float sum = 0.f;
        for (int tile = first_tile; tile < tiles; ++tile) sum = fmaf(sum, correction[tile], tile_sum[tile]);
        denominator = sum + expf(sink - tile_max[tiles - 1]);
    }
    __syncthreads();
}

__device__ __forceinline__ float reduce_key_dot(float dot) {
    const unsigned mask = __activemask();
    dot += __shfl_down_sync(mask, dot, 4, 8);
    dot += __shfl_down_sync(mask, dot, 1, 8);
    return dot + __shfl_down_sync(mask, dot, 2, 8);
}

// Prefill has enough positions to share each KV load across several heads.
// Give each head its own scores and rescaling factors, keeping the per-head
// dot product, softmax and value accumulation in the single-head order.
template <int Heads>
__global__ void __launch_bounds__(v41_threads) sparse_prefill_heads(
        const SparseDecode512* params, const float* query, const float* sink,
        const float* window, const float* compressed, const int* keys, float* out) {
    const auto& p = params[blockIdx.y];
    const int span = p.window + gridDim.y;
    const int first = blockIdx.x * Heads;
    const size_t base = (size_t(blockIdx.y) * p.heads + first) * dim;
    keys += size_t(blockIdx.y) * (p.max_keys + 1);
    const int t = threadIdx.x, count = keys[0], lane = t % 8;
    const int first_tile = p.leading_slots / 64, tiles = (count + 63) / 64;
    __shared__ float q[Heads][dim], temp[dim], correction[Heads][64], denominator[Heads];
    extern __shared__ float scores[];
#pragma unroll
    for (int h = 0; h < Heads; ++h)
        q[h][t] = detail::round_bf16(rotate(query + base + h * dim, t, p, false));
    __syncthreads();
    for (int j = first_tile * 64 + t / 8; j < count; j += v41_threads / 8) {
        const int row = keys[1 + j];
        if (row < 0) {
#pragma unroll
            for (int h = 0; h < Heads; ++h)
                if (!lane) scores[h * p.max_keys + j] = -CUDART_INF_F;
            continue;
        }
        const float* k = key(row, window, compressed, span);
        float dots[Heads] = {};
#pragma unroll 16
        for (int d = lane; d < dim; d += 8) {
            const float value = k[d];
#pragma unroll
            for (int h = 0; h < Heads; ++h) dots[h] = fmaf(q[h][d], value, dots[h]);
        }
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            const float dot = reduce_key_dot(dots[h]);
            if (!lane) scores[h * p.max_keys + j] = dot * p.scale;
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < Heads; ++h)
        tile_softmax(scores + h * p.max_keys, count, first_tile, tiles, sink[first + h],
                     correction[h], denominator[h]);

    float sums[Heads] = {};
    for (int tile = first_tile; tile < tiles; ++tile) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) sums[h] *= correction[h][tile];
        const int end = min(count, tile * 64 + 64);
        for (int j = max(tile * 64, p.leading_slots); j < end; ++j) {
            const int row = keys[1 + j];
            if (row < 0) continue;
            const float value = key(row, window, compressed, span)[t];
#pragma unroll
            for (int h = 0; h < Heads; ++h)
                sums[h] = fmaf(scores[h * p.max_keys + j], value, sums[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        if (h) __syncthreads();
        temp[t] = detail::round_bf16(sums[h] / denominator[h]);
        __syncthreads();
        out[base + h * dim + t] = detail::round_bf16(rotate(temp, t, p, true));
    }
}

enum class V41ValueLoop { Scalar, DenseWindow, Paired, ShortWindow };
template <bool PackedKV, V41ValueLoop Values = V41ValueLoop::Scalar, class Params = SparseDecode512>
__global__ void __launch_bounds__(v41_threads) sparse_heads_v41(
        Params params, const float* query, const float* sink, const float* window,
        const float* compressed, const int* keys, float* out, float* workspace, SparsePackedKvWorkspace packed) {
    constexpr bool batch = std::is_pointer_v<Params>;
    const auto& p = row_params(params, blockIdx.y);
    const int span = p.window + (batch ? gridDim.y : 0);
    if constexpr (batch) {
        const size_t offset = size_t(blockIdx.y) * p.heads * dim;
        query += offset;
        out += offset;
        keys += size_t(blockIdx.y) * (p.max_keys + 1);
    }
    __shared__ float q[dim], temp[dim];
    __shared__ float correction[64], denominator;
    extern __shared__ float local_scores[];
    float* scores = workspace ? workspace + size_t(blockIdx.x) * p.max_keys : local_scores;
    const int t = threadIdx.x, head = blockIdx.x, count = keys[0];
    const int tiles = (count + 63) / 64;
    const bool use_packed_kv = PackedKV && !*packed.inexact;
    // Leading padding contributes neither to the maximum nor to either sum.
    // Keep the absolute tile number so the first populated tile retains its
    // original slot and reduction order.
    const int first_tile = p.leading_slots / 64;
    query += size_t(head) * dim;
    q[t] = detail::round_bf16(rotate(query, t, p, false));
    __syncthreads();
    // A block scores one 64-slot tile at a time, with eight lanes per key.
    const int key_lane = t % 8;
    for (int j = 64 * first_tile + t / 8; j < count; j += v41_threads / 8) {
        int row;
        if constexpr (Values == V41ValueLoop::ShortWindow) {
            // Before the ring wraps, the valid window slots map to consecutive rows.
            row = j < p.window ? (j >= p.leading_slots ? j - p.leading_slots : -1) : keys[1 + j];
        } else {
            row = keys[1 + j];
        }
        if (row < 0) {
            if (!key_lane) scores[j] = -CUDART_INF_F;
            continue;
        }
        float dot = 0.f;
        if (use_packed_kv) {
            const uint16_t* k = packed.values + size_t(j) * dim;
#pragma unroll 16
            for (int d = key_lane; d < dim; d += 8)
                dot = fmaf(q[d], __uint_as_float(unsigned(k[d]) << 16), dot);
        } else {
            const float* k = key(row, window, compressed, span);
#pragma unroll 16
            for (int d = key_lane; d < dim; d += 8)
                dot = fmaf(q[d], k[d], dot);
        }
        dot = reduce_key_dot(dot);
        if (!key_lane) scores[j] = dot * p.scale;
    }
    __syncthreads();
    tile_softmax(scores, count, first_tile, tiles, sink[head], correction, denominator);
    if constexpr (Values == V41ValueLoop::Paired || Values == V41ValueLoop::ShortWindow) {
        if (t < dim / 2) {
            const int column = 2 * t;
            float low = 0.f, high = 0.f;
            for (int tile = first_tile; tile < tiles; ++tile) {
                low *= correction[tile];
                high *= correction[tile];
                int begin = max(tile * 64, p.leading_slots);
                const int end = min(count, tile * 64 + 64);
                if constexpr (Values == V41ValueLoop::ShortWindow) {
                    const int dense_end = min(end, p.window);
#pragma unroll 4
                    for (int j = begin; j < dense_end; ++j) {
                        const auto* address = window + size_t(j - p.leading_slots) * dim + column;
                        const float2 value = *reinterpret_cast<const float2*>(address);
                        const float score = scores[j];
                        low = fmaf(score, value.x, low);
                        high = fmaf(score, value.y, high);
                    }
                    begin = max(begin, p.window);
                }
#pragma unroll 4
                for (int j = begin; j < end; ++j) {
                    const int row = keys[1 + j];
                    if (row < 0) continue;
                    const float score = scores[j];
                    if (use_packed_kv) {
                        const auto* values = packed.values + size_t(j) * dim + column;
                        const unsigned pair = *reinterpret_cast<const unsigned*>(values);
                        low = fmaf(score, __uint_as_float(pair << 16), low);
                        high = fmaf(score, __uint_as_float(pair & 0xffff0000u), high);
                    } else if constexpr (Values == V41ValueLoop::ShortWindow) {
                        const auto* address = compressed + size_t(row - p.window) * dim + column;
                        const float2 value = *reinterpret_cast<const float2*>(address);
                        low = fmaf(score, value.x, low);
                        high = fmaf(score, value.y, high);
                    } else {
                        const float* value = key(row, window, compressed, span) + column;
                        low = fmaf(score, value[0], low);
                        high = fmaf(score, value[1], high);
                    }
                }
            }
            temp[column] = detail::round_bf16(low / denominator);
            temp[column + 1] = detail::round_bf16(high / denominator);
        }
    } else {
        float sum = 0.f;
        for (int tile = first_tile; tile < tiles; ++tile) {
            sum *= correction[tile];
            const int begin = max(tile * 64, p.leading_slots);
            const int end = min(count, tile * 64 + 64);
            if constexpr (Values == V41ValueLoop::DenseWindow) {
                if (use_packed_kv && end <= p.window) {
#pragma unroll 8
                    for (int j = begin; j < end; ++j) {
                        const auto value = __uint_as_float(unsigned(packed.values[size_t(j) * dim + t]) << 16);
                        sum = fmaf(scores[j], value, sum);
                    }
                    continue;
                }
            }
            const auto add_value = [&](int j) {
                const int row = keys[1 + j];
                if (row >= 0) {
                    const float value = use_packed_kv
                        ? __uint_as_float(unsigned(packed.values[size_t(j) * dim + t]) << 16)
                        : key(row, window, compressed, span)[t];
                    sum = fmaf(scores[j], value, sum);
                }
            };
            if constexpr (Values == V41ValueLoop::DenseWindow) {
#pragma unroll 4
                for (int j = begin; j < end; ++j) add_value(j);
            } else {
                for (int j = begin; j < end; ++j) add_value(j);
            }
        }
        temp[t] = detail::round_bf16(sum / denominator);
    }
    __syncthreads();
    out[size_t(head) * dim + t] = detail::round_bf16(rotate(temp, t, p, true));
}
__global__ void sparse_heads(SparseDecode512 p, const float* query, const float* sink,
                             const float* window, const float* compressed, const int* keys, float* out, float* workspace) {
    __shared__ float q[dim], temp[dim], inverse;
    extern __shared__ float local_scores[];
    float* scores = workspace ? workspace + size_t(blockIdx.x) * p.max_keys : local_scores;
    const int t = threadIdx.x, head = blockIdx.x, count = keys[0];
    query += size_t(head) * dim;
    for (int i = t; i < dim; i += blockDim.x)
        temp[i] = detail::round_bf16(query[i] * query[i]);
    __syncthreads();
    if (!t) {
        float sum = 0;
        for (int i = 0; i < dim; ++i)
            sum += temp[i];
        float variance = detail::round_bf16(detail::round_bf16(sum / dim) + p.eps);
        inverse = detail::round_bf16(1.f / sqrtf(variance));
    }
    __syncthreads();
    for (int i = t; i < dim; i += blockDim.x)
        temp[i] = p.full_kv ? query[i] : detail::round_bf16(query[i] * inverse);
    __syncthreads();
    for (int i = t; i < dim; i += blockDim.x)
        q[i] = detail::round_bf16(rotate(temp, i, p, false));
    __syncthreads();
    for (int j = t / 8; j < count; j += blockDim.x / 8) {
        if (keys[1 + j] < 0) {
            if (!(t % 8)) scores[j] = -CUDART_INF_F;
            continue;
        }
        const float* k = key(keys[1 + j], window, compressed, p.window);
        float dot = 0;
        const int lane = t % 8;
        for (int d = lane; d < dim; d += 8)
            dot = fmaf(q[d], k[d], dot);
        const unsigned mask = __activemask();
        dot += __shfl_down_sync(mask, dot, 4, 8);
        dot += __shfl_down_sync(mask, dot, 1, 8);
        dot += __shfl_down_sync(mask, dot, 2, 8);
        if (!lane) scores[j] = dot * p.scale;
    }
    __syncthreads();
    // The maximum excludes the sink. Probabilities round to BF16 only
    // for the value projection; the denominator keeps the FP32 values.
    if (!t && p.full_kv) {
        // Online softmax over 64-slot tiles, as the reference kernel: each
        // tile is taken relative to the running maximum so far, its
        // probabilities are rounded to BF16 for the value product, and
        // earlier tiles are rescaled when the maximum grows. The rescaling
        // is folded into the earlier tiles' weights afterwards.
        float running = -1e30f, denom = 0.f;
        for (int begin = 0; begin < count; begin += 64) {
            const int end = min(begin + 64, count);
            float next = running;
            for (int j = begin; j < end; ++j) next = fmaxf(next, scores[j]);
            const float correction = expf(running - next);
            float tile = 0.f;
            for (int j = begin; j < end; ++j) {
                const float value = expf(scores[j] - next);
                tile += value;
                scores[j] = detail::round_bf16(value);
            }
            denom = fmaf(denom, correction, tile);
            if (correction != 1.f)
                for (int j = 0; j < begin; ++j) scores[j] *= correction;
            running = next;
        }
        inverse = denom + expf(sink[head] - running);
    } else if (!t) {
        float maximum = scores[0];
        for (int j = 1; j < count; ++j)
            maximum = fmaxf(maximum, scores[j]);
        float denom = expf(sink[head] - maximum);
        for (int j = 0; j < count; ++j) {
            float value = expf(scores[j] - maximum);
            denom += value;
            scores[j] = detail::round_bf16(value);
        }
        inverse = denom > 0 ? 1.f / denom : 1.f;
    }
    __syncthreads();
    for (int d = t; d < dim; d += blockDim.x) {
        float sum = 0;
        for (int j = 0; j < count; ++j)
            if (keys[1 + j] >= 0)
                sum = fmaf(scores[j], key(keys[1 + j], window, compressed, p.window)[d], sum);
        // V4.1 divides by the denominator; V4 multiplies by its reciprocal.
        temp[d] = detail::round_bf16(p.full_kv ? sum / inverse : sum * inverse);
    }
    __syncthreads();
    for (int i = t; i < dim; i += blockDim.x)
        out[size_t(head) * dim + i] = detail::round_bf16(rotate(temp, i, p, true));
}
// expf as the checkpoint's generated kernels evaluate it. Its last step is the
// hardware ex2 approximation, so the host cannot stand in for it.
__global__ void reference_exp(float* values, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) values[i] = expf(values[i]);
}
} // namespace

bool dsv4_reference_exp_device(float* values, size_t count) {
    if (!count) return true;
    if (count > size_t(INT_MAX) * 256) return false;
    static std::mutex mutex;
    static float* buffer = nullptr;
    static size_t capacity = 0;
    std::lock_guard<std::mutex> lock(mutex);
    if (count > capacity) {
        if (buffer) cudaFree(buffer);
        buffer = nullptr;
        capacity = 0;
        void* allocation = nullptr;
        if (cudaMalloc(&allocation, count * sizeof(float)) != cudaSuccess) return false;
        buffer = static_cast<float*>(allocation);
        capacity = count;
    }
    cudaStream_t stream = cudaStreamPerThread;
    if (cudaMemcpyAsync(buffer, values, count * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    reference_exp<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(buffer, count);
    return cudaGetLastError() == cudaSuccess &&
           cudaMemcpyAsync(values, buffer, count * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
           cudaStreamSynchronize(stream) == cudaSuccess;
}

size_t sparse_prefill_bytes(const SparseDecode512& p, int tokens) {
    if (!p.full_kv || tokens < 2 || tokens > 65535 || p.window < 1 || p.heads < 1 ||
        p.max_keys > 4096 || p.max_keys < p.window || p.selected < 0 ||
        p.selected > p.max_keys - p.window || p.capacity > INT_MAX - p.window - tokens)
        return 0;
    return size_t(tokens) * (sizeof(p) + (p.max_keys + 1) * sizeof(int)) +
           size_t(p.window + tokens) * dim * sizeof(float);
}

cudaError_t launch_dsv4_sparse_prefill(const SparseDecode512* rows, int tokens,
    const float* query, const float* kv, const float* sink, float* window,
    const float* compressed, const int32_t* indices, float* out,
    void* scratch, size_t bytes, cudaStream_t stream) {
    const auto& p = rows[0];
    const size_t required = sparse_prefill_bytes(p, tokens);
    if (!required || bytes < required || !scratch || (p.ratio && (!compressed || !indices)))
        return cudaErrorInvalidValue;
    auto* params = static_cast<SparseDecode512*>(scratch);
    auto* keys = reinterpret_cast<int*>(params + tokens);
    auto* values = reinterpret_cast<float*>(keys + size_t(tokens) * (p.max_keys + 1));
    auto err = cudaMemcpyAsync(params, rows, tokens * sizeof(p), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    // Snapshot the previous ring before any parallel writes. At position
    // zero no query can reference the snapshot, but unused ring slots reset.
    const size_t ring_bytes = size_t(p.window) * dim * sizeof(float);
    err = p.position ? cudaMemcpyAsync(values, window, ring_bytes, cudaMemcpyDeviceToDevice, stream)
                     : cudaMemsetAsync(window, 0, ring_bytes, stream);
    if (err != cudaSuccess) return err;
    prepare_window<<<tokens, dim, 0, stream>>>(params, kv, indices, values, keys, nullptr, window);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    // Stay within 48 KiB per block including the per-head query and
    // softmax state. Short batches retain more parallelism one head at a time.
    if (tokens >= 64 && p.heads % 8 == 0 && p.max_keys <= 768) {
        sparse_prefill_heads<8><<<dim3(p.heads / 8, tokens), v41_threads, 8 * p.max_keys * sizeof(float), stream>>>(
            params, query, sink, values, compressed, keys, out);
        return cudaGetLastError();
    }
    if (tokens >= 64 && p.heads % 4 == 0 && p.max_keys <= 2048) {
        sparse_prefill_heads<4><<<dim3(p.heads / 4, tokens), v41_threads, 4 * p.max_keys * sizeof(float), stream>>>(
            params, query, sink, values, compressed, keys, out);
        return cudaGetLastError();
    }
    const dim3 grid(p.heads, tokens);
    sparse_heads_v41<false><<<grid, v41_threads, p.max_keys * sizeof(float), stream>>>(
        params, query, sink, values, compressed, keys, out, nullptr, {});
    return cudaGetLastError();
}

cudaError_t launch_dsv4_sparse512(const SparseDecode512& p, const float* query, const float* kv,
                                  const float* sink, float* window, const float* compressed,
                                  const int32_t* indices, int* key_rows, float* out,
                                  cudaStream_t stream, float* workspace, SparsePackedKvWorkspace packed) {
    if (p.position == 0) {
        auto err = cudaMemsetAsync(window, 0, size_t(p.window) * dim * sizeof(float), stream);
        if (err != cudaSuccess) return err;
    }
    const bool pack_kv = p.full_kv && packed.values && packed.inexact;
    prepare_window<<<1, dim, 0, stream>>>(p, kv, indices, window, key_rows, pack_kv ? packed.inexact : nullptr);
    if (pack_kv) {
        auto err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        const bool full_window = p.position >= p.window && p.leading_slots == 0;
        const bool paired = full_window && (reinterpret_cast<uintptr_t>(packed.values) % alignof(unsigned) == 0);
        const bool vector_sources = !((reinterpret_cast<uintptr_t>(window) |
                                      reinterpret_cast<uintptr_t>(compressed)) & (alignof(uint4) - 1));
        if (paired && vector_sources)
            pack_visible_kv<true><<<64, 128, 0, stream>>>(p.window, window, compressed, key_rows,
                                                        packed.values, packed.inexact);
        else
            pack_visible_kv<false><<<64, 128, 0, stream>>>(p.window, window, compressed, key_rows,
                                                         packed.values, packed.inexact);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        const size_t shared = workspace ? 0 : size_t(p.max_keys) * sizeof(float);
        if (full_window && !p.ratio)
            sparse_heads_v41<true, V41ValueLoop::DenseWindow><<<p.heads, v41_threads, shared, stream>>>(
                p, query, sink, window, compressed, key_rows, out, workspace, packed);
        else if (paired)
            sparse_heads_v41<true, V41ValueLoop::Paired><<<p.heads, v41_threads, shared, stream>>>(
                p, query, sink, window, compressed, key_rows, out, workspace, packed);
        else
            sparse_heads_v41<true><<<p.heads, v41_threads, shared, stream>>>(
                p, query, sink, window, compressed, key_rows, out, workspace, packed);
    } else if (p.full_kv) {
        const size_t shared = workspace ? 0 : size_t(p.max_keys) * sizeof(float);
        const bool short_window = p.position > 0 && p.position < p.window &&
            p.leading_slots == p.window - p.position - 1 && p.window_slots == 0 &&
            !((reinterpret_cast<uintptr_t>(window) | reinterpret_cast<uintptr_t>(compressed)) &
              (alignof(float2) - 1));
        if (short_window)
            sparse_heads_v41<false, V41ValueLoop::ShortWindow><<<p.heads, v41_threads, shared, stream>>>(
                p, query, sink, window, compressed, key_rows, out, workspace, {});
        else
            sparse_heads_v41<false><<<p.heads, v41_threads, shared, stream>>>(
                p, query, sink, window, compressed, key_rows, out, workspace, {});
    } else
        sparse_heads<<<p.heads, 128, workspace ? 0 : size_t(p.max_keys) * sizeof(float), stream>>>(
            p, query, sink, window, compressed, key_rows, out, workspace);
    return cudaGetLastError();
}
} // namespace mollm_cuda
