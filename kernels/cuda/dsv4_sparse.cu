#include "kernels/cuda/dsv4_sparse.h"
#include <climits>
#include <mutex>
#include "kernels/cuda/dsv4_rope.cuh"
#include "kernels/cuda/fp8.cuh"
#include "kernels/cuda/bf16.cuh"
#include <cuda_runtime.h>

namespace mollm_cuda {
namespace {
constexpr int dim = 512;
__device__ float rotate(const float* input, int col, const SparseDecode512& p, bool inverse) {
    return detail::rotate_pair(input, dim, col, p.rotary, p.cosine, p.sine, inverse);
}
__global__ void prepare_window(SparseDecode512 p, const float* kv, const int32_t* selected,
                               float* window, int* key_rows) {
    __shared__ float warp_maxima[16];
    const int j = threadIdx.x;
    float v = detail::round_bf16(rotate(kv, j, p, false));
    float m = detail::warp_reduce_max(fabsf(v));
    if (j % 32 == 0) warp_maxima[j / 32] = m;
    __syncthreads();
    if (j < dim - p.rotary && (dim - p.rotary) % 64 == 0) {
        int block = 2 * (j / 64);
        float scale = detail::activation_e8m0_scale(fmaxf(warp_maxima[block], warp_maxima[block + 1]));
        v = detail::round_e4m3(v / scale) * scale;
    }
    window[size_t(p.position % p.window) * dim + j] = v;
    if (!j) {
        int count = 0;
        for (int i = max(0, p.position - p.window + 1); i <= p.position; ++i)
            key_rows[1 + count++] = i % p.window;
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
        temp[i] = detail::round_bf16(query[i] * inverse);
    __syncthreads();
    for (int i = t; i < dim; i += blockDim.x)
        q[i] = detail::round_bf16(rotate(temp, i, p, false));
    __syncthreads();
    for (int j = t / 8; j < count; j += blockDim.x / 8) {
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
    if (!t) {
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
            sum = fmaf(scores[j], key(keys[1 + j], window, compressed, p.window)[d], sum);
        temp[d] = detail::round_bf16(sum * inverse);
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

cudaError_t launch_dsv4_sparse512(const SparseDecode512& p, const float* query, const float* kv,
                                  const float* sink, float* window, const float* compressed,
                                  const int32_t* indices, int* key_rows, float* out,
                                  cudaStream_t stream, float* workspace) {
    if (p.position == 0) {
        auto err = cudaMemsetAsync(window, 0, size_t(p.window) * dim * sizeof(float), stream);
        if (err != cudaSuccess) return err;
    }
    prepare_window<<<1, dim, 0, stream>>>(p, kv, indices, window, key_rows);
    sparse_heads<<<p.heads, 128, workspace ? 0 : size_t(p.max_keys) * sizeof(float), stream>>>(
        p, query, sink, window, compressed, key_rows, out, workspace);
    return cudaGetLastError();
}
} // namespace mollm_cuda
