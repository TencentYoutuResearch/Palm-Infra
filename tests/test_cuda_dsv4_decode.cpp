#include "core/bf16.h"
#include <cuda_fp16.h>
#include "kernels/cpu/moe/moe.h"
#include "runtime/threading.h"
#include "kernels/cpu/hyper_connection.h"
#include "kernels/cpu/matmul/matmul.h"
#include "kernels/cpu/matmul/matmul_internal.h"
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include "kernels/cpu/models/deepseek_v41.h"
#include "kernels/cuda/bf16_gemv.h"
#include "kernels/cuda/dsv4_mix.h"
#include "kernels/cuda/dsv4_sparse.h"
#include "kernels/cuda/fp8_decode.h"
#include "kernels/cuda/mxfp8_prefill.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
void check(bool ok, const char* where) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", where);
        std::exit(1);
    }
}
void cuda_check(cudaError_t e) { check(e == cudaSuccess, cudaGetErrorString(e)); }

template <class T> struct Array {
    T* data = nullptr;
    int size;
    explicit Array(int n) : size(n) {
        cuda_check(cudaMallocManaged(reinterpret_cast<void**>(&data), sizeof(T) * n));
        std::fill_n(data, n, T{});
    }
    ~Array() { cudaFree(data); }
    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;
};

void close(const char* what, const float* actual, const float* expected, int n, float atol,
           float rtol = 0) {
    for (int i = 0; i < n; ++i) {
        if (actual[i] == expected[i]) continue;
        if (std::isfinite(actual[i]) && std::isfinite(expected[i]) &&
            std::abs(actual[i] - expected[i]) <= atol + rtol * std::abs(expected[i]))
            continue;
        std::fprintf(stderr, "%s[%d] GPU %.9g CPU %.9g\n", what, i, actual[i], expected[i]);
        std::exit(1);
    }
}

std::mt19937 rng(719);
void fill(Array<float>& a, float scale = 1) {
    for (int i = 0; i < a.size; ++i)
        a.data[i] = (static_cast<int>(rng() % 1025) - 512) * scale / 512;
}
Tensor mat(float* f, int n, int k = 1) {
    return Tensor::create(Precision::FP32, MemoryType::EXTERNAL, n, k, 1, 1, f);
}

void check_hc_means() {
    constexpr int layers = 3, tokens = 5, hidden = 257, copies = 4;
    Array<float> first(tokens * copies * hidden), second(first.size), third(first.size);
    Array<float> result(layers * tokens * hidden);
    std::vector<float> expected(result.size);
    float* residuals[] = {first.data, second.data, third.data};
    const float tiny = std::numeric_limits<float>::denorm_min() * 65536.f;
    for (int layer = 0; layer < layers; ++layer) {
        for (int row = 0; row < tokens; ++row) {
            auto* input = residuals[layer] + row * copies * hidden;
            for (int channel = 0; channel < hidden; ++channel) {
                float values[] = {1e8f, 1.f, -1e8f, float(layer + row + channel)};
                if (channel == 0) std::fill_n(values, copies, -0.f);
                if (channel == 1) std::fill_n(values, copies, 1.00390625f);
                if (channel == 2) std::fill_n(values, copies, tiny);
                float sum = 0.f;
                for (int copy = 0; copy < copies; ++copy) {
                    input[copy * hidden + channel] = values[copy];
                    sum += values[copy];
                }
                expected[(row * layers + layer) * hidden + channel] = mollm_round_to_bf16(sum / copies);
            }
        }
    }
    mollm_cuda::HcMeanSources sources{{first.data, second.data, third.data}};
    cuda_check(mollm_cuda::launch_hc_means(sources, layers, tokens, hidden, result.data, cudaStreamPerThread));
    cuda_check(cudaStreamSynchronize(cudaStreamPerThread));
    check(std::memcmp(expected.data(), result.data, expected.size() * sizeof(float)) == 0,
          "HC means match host accumulation order, BF16 rounding and output layout");
}

void check_packed_bf16_gemv() {
    constexpr int rows = 11, inner = 768, groups = rows * inner / 256;
    Array<float> x(inner), weight(rows * inner), plain(rows), packed_out(rows);
    Array<uint16_t> raw(rows * inner);
    fill(x);
    const auto set_value = [&](int i, unsigned sign, unsigned exponent, unsigned fraction) {
        raw.data[i] = (sign << 15) | (exponent << 7) | fraction;
        const uint32_t bits = unsigned(raw.data[i]) << 16;
        std::memcpy(weight.data + i, &bits, sizeof(bits));
    };
    for (int group = 0; group < groups; ++group) {
        for (int i = 0; i < 256; ++i) {
            // The first row reaches all three cases: subnormals and signed
            // zeros, a 15-exponent range, and an uncompressed group.
            const unsigned exponent = group == 0 ? 0 : group == 2 ? 100 + i % 17 : 118 + i % 15;
            set_value(group * 256 + i, i % 2, exponent, i % 128);
        }
    }
    mollm_cuda::PackedBf16GemvWeight packed;
    const auto stream = cudaStreamPerThread;
    cuda_check(mollm_cuda::pack_bf16_gemv_weight(weight.data, rows, inner, packed, stream));
    check(packed.payload && packed.groups && packed.bytes < size_t(rows) * inner * 2,
          "lossless BF16 packing");
    cuda_check(mollm_cuda::launch_bf16_gemv(x.data, raw.data, plain.data, rows, inner, stream));
    cuda_check(mollm_cuda::launch_packed_bf16_gemv(x.data, packed, packed_out.data, rows, inner, stream));
    cuda_check(cudaStreamSynchronize(stream));
    check(std::memcmp(plain.data, packed_out.data, rows * sizeof(float)) == 0, "packed BF16 GEMV exact");
    cuda_check(cudaFree(packed.payload));
    cuda_check(cudaFree(packed.groups));
    packed = {};

    cuda_check(mollm_cuda::pack_native_bf16_gemv_weight(raw.data, rows, inner, packed, stream));
    check(packed.payload && packed.groups, "pack native BF16 weights");
    cuda_check(mollm_cuda::launch_packed_bf16_gemv(x.data, packed, packed_out.data, rows, inner, stream));
    cuda_check(cudaStreamSynchronize(stream));
    check(std::memcmp(plain.data, packed_out.data, rows * sizeof(float)) == 0,
          "native BF16 packing preserves output bits");
    constexpr int max_tokens = 6;
    Array<float> batch_input(max_tokens * inner), batch_output(max_tokens * rows), batch_reference(max_tokens * rows);
    fill(batch_input);
    for (int token = 0; token < max_tokens; ++token)
        cuda_check(mollm_cuda::launch_packed_bf16_gemv(batch_input.data + token * inner,
            packed, batch_reference.data + token * rows, rows, inner, stream));
    for (int tokens = 2; tokens <= max_tokens; ++tokens) {
        cuda_check(mollm_cuda::launch_packed_bf16_gemv_batch(batch_input.data, packed, batch_output.data,
                                                            tokens, rows, inner, stream));
        cuda_check(cudaStreamSynchronize(stream));
        check(std::memcmp(batch_output.data, batch_reference.data, tokens * rows * sizeof(float)) == 0,
              "batched BF16 verification preserves scalar results");
    }
    cuda_check(cudaFree(packed.payload));
    cuda_check(cudaFree(packed.groups));
    packed = {};

    weight.data[inner + 1] = std::nextafter(weight.data[inner + 1], 1.0f);
    cuda_check(mollm_cuda::pack_bf16_gemv_weight(weight.data, rows, inner, packed, stream));
    check(!packed.payload && !packed.groups, "reject non-BF16 weights");
    for (int i = 0; i < rows * inner; ++i) set_value(i, i % 2, 100 + i % 17, 0);
    cuda_check(mollm_cuda::pack_bf16_gemv_weight(weight.data, rows, inner, packed, stream));
    check(!packed.payload && !packed.groups, "reject unprofitable BF16 packing");
}

void check_lossless_fp8_gemv() {
    constexpr int rows = 64, inner = 128, groups = 2, tokens = 2;
    constexpr int count = rows * inner;
    Array<float> x(tokens * groups * inner), scratch(x.size), plain(tokens * rows), packed_out(tokens * rows);
    Array<uint8_t> raw(count), scales(count / 1024);
    Array<uint32_t> packed(count / 32 * 7), directory(count / 1024 * 2), exceptions(count / 32);
    fill(x);
    unsigned next_exception = 0;
    for (int block = 0; block < count / 32; ++block) {
        auto* tile = directory.data + block / 32 * 2;
        if (block % 32 == 0) tile[1] = next_exception;
        uint32_t mask = 0;
        for (int lane = 0; lane < 32; ++lane) {
            const int i = block * 32 + lane;
            const uint32_t magnitude = (i * 17u) % 63u;
            const bool low_exponent = block % 3 == 1 && lane % 5 == 1;
            const uint32_t value = ((i & 1u) << 7) | (low_exponent ? magnitude : magnitude | 64u);
            raw.data[i] = value;
            if (low_exponent) mask |= 1u << lane;
            const uint32_t code = (value & 63u) | ((value >> 1) & 64u);
            const int bit = 7 * i;
            packed.data[bit / 32] |= code << (bit % 32);
            if (bit % 32 > 25) packed.data[bit / 32 + 1] |= code >> (32 - bit % 32);
        }
        if (mask) {
            tile[0] |= 1u << (block % 32);
            exceptions.data[next_exception++] = mask;
        }
    }
    for (int i = 0; i < scales.size; ++i) scales.data[i] = 120 + i % 3;
    for (bool round : {false, true}) {
        const auto stream = cudaStreamPerThread;
        cuda_check(mollm_cuda::launch_fp8_block32_projection(x.data, {raw.data, scales.data},
            plain.data, rows, inner, scratch.data, stream, tokens, groups, round));
        cuda_check(mollm_cuda::launch_packed_fp8_block32_projection(x.data,
            {packed.data, directory.data, exceptions.data, scales.data}, packed_out.data, rows, inner,
            scratch.data, stream, tokens, groups, round));
        cuda_check(cudaStreamSynchronize(stream));
        check(std::memcmp(plain.data, packed_out.data, plain.size * sizeof(float)) == 0,
              "lossless packed FP8 GEMV matches regular GEMV");
    }
}

void check_raw_fp8_weight_reuse(int rows, int inner) {
    constexpr int max_tokens = 6;
    Array<float> x(max_tokens * inner), scratch(x.size), scalar(max_tokens * rows), reused(max_tokens * rows);
    Array<uint8_t> codes(rows * inner), scales(rows * inner / 1024);
    for (int i = 0; i < x.size; ++i)
        x.data[i] = std::ldexp(float((i * 17 % 257) - 128) / 128.f, ((i / 32) % 11 - 5) * 8);
    for (int i = 0; i < codes.size; ++i) codes.data[i] = (i & 128) | (i * 17 % 127);
    for (int i = 0; i < scales.size; ++i) scales.data[i] = 120 + i % 3;
    const mollm_cuda::Fp8Block32Matrix weight{codes.data, scales.data};
    const auto stream = cudaStreamPerThread;
    for (bool round : {false, true}) {
        for (int tokens : {2, 3, 4, 5, 6}) {
            cuda_check(mollm_cuda::launch_fp8_block32_projection(x.data, weight, scalar.data,
                rows, inner, scratch.data, stream, tokens, 1, round));
            cuda_check(mollm_cuda::launch_fp8_block32_projection(x.data, weight, reused.data,
                rows, inner, scratch.data, stream, tokens, 1, round, false, true));
            cuda_check(cudaStreamSynchronize(stream));
            check(std::memcmp(scalar.data, reused.data, size_t(tokens) * rows * sizeof(float)) == 0,
                  "raw FP8 verification reuses weights without changing per-token results");
        }
    }
}

void check_grouped_fp8_exponent_planes(int inner, int groups, int tokens) {
    constexpr int rows = 64;
    const int blocks = rows * inner / 32;
    Array<float> x(tokens * groups * inner), scratch(x.size), scalar(tokens * rows), paired(tokens * rows);
    Array<uint32_t> codes(blocks * 6), offsets(rows * ((inner / 32 + 31) / 32)), corrections(2);
    Array<uint8_t> tags(blocks), scales(rows * inner / 1024);
    fill(x);
    for (int i = 0; i < x.size; ++i)
        x.data[i] = std::ldexp(x.data[i], ((i / 32) % 11 - 5) * 8);
    for (int i = 0; i < codes.size; ++i) codes.data[i] = uint32_t(i) * 2654435761u;
    for (int i = 0; i < scales.size; ++i) scales.data[i] = 120 + i % 3;
    const mollm_cuda::Fp8ExponentPlaneMatrix weight{codes.data, tags.data, offsets.data,
                                                  corrections.data, scales.data};
    const auto stream = cudaStreamPerThread;
    for (bool round : {false, true}) {
        cuda_check(mollm_cuda::launch_fp8_exponent_plane_projection(x.data, weight, scalar.data,
            rows, inner, scratch.data, stream, tokens, groups, round));
        cuda_check(mollm_cuda::launch_fp8_exponent_plane_projection(x.data, weight, paired.data,
            rows, inner, scratch.data, stream, tokens, groups, round, 2));
        cuda_check(cudaStreamSynchronize(stream));
        check(std::memcmp(scalar.data, paired.data, scalar.size * sizeof(float)) == 0,
              "paired FP8 verification preserves scalar results and the odd tail");
        cuda_check(mollm_cuda::launch_fp8_exponent_plane_projection(x.data, weight, paired.data,
            rows, inner, scratch.data, stream, tokens, groups, round, 6));
        cuda_check(cudaStreamSynchronize(stream));
        check(std::memcmp(scalar.data, paired.data, scalar.size * sizeof(float)) == 0,
              "grouped FP8 verification preserves scalar results");
    }
}

#ifdef MOLLM_CUTLASS_MXFP8
void check_mxfp8_raw_and_shared() {
    using namespace mollm_cuda;
    constexpr int m = 137, h = 512, i = 256;
    const size_t raw = mxfp8_raw_scratch(m, i, h);
    const size_t shared = mxfp8_shared_scratch(m, h, i);
    check(raw && shared && !mxfp8_raw_scratch(127, i, h) && !mxfp8_shared_scratch(6, h, i),
          "MXFP8 raw projection and shared FFN admission");
    Array<float> x(m * h), ref(m * h), out(m * h);
    Array<uint8_t> codes(3 * h * i), scales(codes.size / 1024);
    Array<uint8_t> tmp(std::max({raw, shared, fp8_block32_shared_scratch(h, i, m)}));
    for (int j = 0; j < x.size; ++j)
        x.data[j] = std::ldexp(j / h % 2 ? -1.f : 1.f, j / h % 4 - 2);
    // Three distinct, exactly representable matrices and nonuniform scale tiles.
    for (int j = 0; j < codes.size; ++j) codes.data[j] = 0x38 - 8 * (j / (h * i));
    for (int j = 0; j < scales.size; ++j) scales.data[j] = 117 + (j / 5) % 4;
    const auto weight = [&](int index) {
        return Fp8Block32Matrix{codes.data + index * h * i, scales.data + index * h * i / 1024};
    };
    const auto stream = cudaStreamPerThread;
    for (bool round : {false, true}) {
        cuda_check(launch_fp8_block32_projection(x.data, weight(0), ref.data, i, h,
            tmp.data, stream, m, 1, round));
        cuda_check(launch_mxfp8_raw(x.data, weight(0), out.data, m, i, h, round, tmp.data, raw, stream));
        cuda_check(cudaStreamSynchronize(stream));
        check(ref.data[0] != 0 && std::memcmp(ref.data, out.data, m * i * sizeof(float)) == 0,
              "MXFP8 raw projection and tail rows");
    }
    for (float limit : {0.f, 0.75f}) {
        cuda_check(launch_fp8_block32_shared_ffn(x.data, weight(0), weight(1), weight(2),
            ref.data, h, i, limit, tmp.data, stream, m));
        check(launch_mxfp8_shared(x.data, weight(0), weight(1), weight(2), out.data,
            m, h, i, limit, tmp.data, shared - 1, stream) == cudaErrorNotSupported,
            "reject short MXFP8 shared scratch");
        cuda_check(launch_mxfp8_shared(x.data, weight(0), weight(1), weight(2), out.data,
            m, h, i, limit, tmp.data, shared, stream));
        cuda_check(cudaStreamSynchronize(stream));
        check(ref.data[0] != 0 && std::memcmp(ref.data, out.data, out.size * sizeof(float)) == 0,
              "MXFP8 shared gate, up, clipped SwiGLU and down");
    }
}

void check_mxfp8_prefill(int inner, int groups) {
    using namespace mollm_cuda;
    constexpr int rows = 256, tokens = 131;
    const int blocks = rows * inner / 32;
    const size_t bytes = mxfp8_prefill_scratch(tokens, rows, inner, groups);
    check(bytes && !mxfp8_prefill_scratch(6, rows, inner, groups), "MXFP8 prefill admission");
    Array<float> x(tokens * groups * inner), ref(tokens * rows), out(tokens * rows);
    Array<uint8_t> scratch(std::max(bytes, fp8_block32_scratch(inner, tokens, groups)));
    Array<uint32_t> codes(blocks * 6), offsets(rows * ((inner / 32 + 31) / 32)), corrections(2);
    Array<uint8_t> tags(blocks), scales(blocks / 32);
    // Exact power-of-two operands isolate the padded last tile and grouped
    // output stride from the change in Tensor Core accumulation order.
    for (int i = 0; i < x.size; ++i)
        x.data[i] = std::ldexp(i / inner % 2 ? -1.f : 1.f, i / inner % 5 - 3);
    for (int i = 0; i < scales.size; ++i) scales.data[i] = 120 + i % 4;
    const Fp8ExponentPlaneMatrix w{codes.data, tags.data, offsets.data, corrections.data, scales.data};
    const auto stream = cudaStreamPerThread;
    cuda_check(launch_fp8_exponent_plane_projection(x.data, w, ref.data, rows, inner,
        scratch.data, stream, tokens, groups, true, 6));
    check(launch_mxfp8_prefill(x.data, w, out.data, tokens, rows, inner, groups,
        scratch.data, bytes - 1, stream) == cudaErrorNotSupported, "reject short MXFP8 scratch");
    cuda_check(launch_mxfp8_prefill(x.data, w, out.data, tokens, rows, inner, groups,
        scratch.data, bytes, stream));
    cuda_check(cudaStreamSynchronize(stream));
    check(ref.data[0] != 0 && std::memcmp(ref.data, out.data, out.size * sizeof(float)) == 0,
          "MXFP8 prefill exact inputs");
}
#endif

void check_q8() {
    constexpr int n = 17, k = 160, g = k / 32, tokens = 3;
    Array<float> x(tokens * k), scales(n * g), y(tokens * n);
    Array<int8_t> codes(((n + 7) / 8) * g * 8 * 32);
    Array<uint8_t> scratch(tokens * mollm_cuda::fp8_q8_decode_scratch(k));
    fill(x);
    std::fill_n(x.data, 32, 0.f);
    for (int j = 0; j < codes.size; ++j)
        codes.data[j] = int(rng() % 255) - 127;
    for (int j = 0; j < scales.size; ++j)
        scales.data[j] = (1 + rng() % 97) * 0.001f;
    std::vector<int8_t> q;
    std::vector<float> as, expected(tokens * n);
    for (int token = 0; token < tokens; ++token) {
        quantize_a_fp8_q8_blocks(x.data + token * k, 1, k, k, k, q, as);
        for (int row = 0; row < n; ++row)
            for (int b = 0; b < g; ++b) {
                int dot = 0;
                auto* w = codes.data + ((row / 8 * g + b) * 8 + row % 8) * 32;
                for (int j = 0; j < 32; ++j)
                    dot += q[b * 32 + j] * w[j];
                expected[token * n + row] = std::fma(float(dot), as[b] * scales.data[row * g + b], expected[token * n + row]);
            }
    }
    cuda_check(mollm_cuda::launch_fp8_q8_decode(x.data, codes.data, scales.data, y.data, n, k,
                                                scratch.data, nullptr, tokens));
    cuda_check(cudaDeviceSynchronize());
    close("FP8 Q8 projection", y.data, expected.data(), tokens * n, 0);
}

void check_shared_router_stage() {
    int can_map = 0;
    cuda_check(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0));
    if (!can_map) return;
    constexpr int hidden = 96, intermediate = 64, max_tokens = 5;
    constexpr int matrix_size = hidden * intermediate;
    Array<float> input(max_tokens * hidden), baseline(max_tokens * hidden), staged(max_tokens * hidden);
    Array<uint8_t> codes(3 * matrix_size), scales(3 * matrix_size / 1024);
    Array<uint8_t> scratch(mollm_cuda::fp8_block32_shared_scratch(hidden, intermediate, max_tokens));
    for (int i = 0; i < hidden; ++i)
        input.data[i] = (static_cast<int>(rng() % 1025) - 512) / 512.f;
    for (int i = hidden; i < input.size; ++i)
        input.data[i] = float((i * 17 % 257) - 128) / 128.f;
    input.data[1] = -0.f;
    for (int i = 0; i < codes.size; ++i) codes.data[i] = (i & 128) | (i * 17 % 127);
    for (int i = 0; i < scales.size; ++i) scales.data[i] = 120 + i % 3;
    const auto matrix = [&](int index) {
        return mollm_cuda::Fp8Block32Matrix{codes.data + index * matrix_size,
                                           scales.data + index * (matrix_size / 1024)};
    };
    void* host = nullptr;
    void* mapped = nullptr;
    cudaEvent_t ready = nullptr;
    cuda_check(cudaHostAlloc(&host, max_tokens * hidden * sizeof(float), cudaHostAllocMapped));
    cuda_check(cudaHostGetDevicePointer(&mapped, host, 0));
    cuda_check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    const auto stream = cudaStreamPerThread;
    for (int tokens : {1, max_tokens}) {
        cuda_check(mollm_cuda::launch_fp8_block32_shared_ffn(input.data, matrix(0), matrix(1), matrix(2),
            baseline.data, hidden, intermediate, 8.f, scratch.data, stream, tokens));
        cuda_check(mollm_cuda::launch_fp8_block32_shared_ffn(input.data, matrix(0), matrix(1), matrix(2),
            staged.data, hidden, intermediate, 8.f, scratch.data, stream, tokens, {static_cast<float*>(mapped), ready}));
        cuda_check(cudaEventSynchronize(ready));
        const size_t bytes = size_t(tokens) * hidden * sizeof(float);
        check(std::memcmp(input.data, host, bytes) == 0, "mapped router input is exact");
        cuda_check(cudaStreamSynchronize(stream));
        check(std::memcmp(baseline.data, staged.data, bytes) == 0, "shared FFN output is exact");
    }
    cuda_check(cudaEventDestroy(ready));
    cuda_check(cudaFreeHost(host));
}

void check_shared_fp8_weight_reuse() {
    constexpr int hidden = 5120, intermediate = 2304, max_tokens = 6;
    constexpr int matrix_size = hidden * intermediate;
    Array<float> input(max_tokens * hidden), baseline(max_tokens * hidden), reused(max_tokens * hidden);
    Array<uint8_t> codes(3 * matrix_size), scales(3 * matrix_size / 1024);
    Array<uint8_t> scratch(mollm_cuda::fp8_block32_shared_scratch(hidden, intermediate, max_tokens));
    fill(input, .125f);
    for (int i = 0; i < codes.size; ++i) codes.data[i] = (i & 128) | (i * 17 % 127);
    for (int i = 0; i < scales.size; ++i) scales.data[i] = 111 + i % 3;
    const auto matrix = [&](int index) {
        return mollm_cuda::Fp8Block32Matrix{codes.data + index * matrix_size,
                                           scales.data + index * (matrix_size / 1024)};
    };
    const auto stream = cudaStreamPerThread;
    for (int tokens : {2, 3, 4, 5, 6}) {
        cuda_check(mollm_cuda::launch_fp8_block32_shared_ffn(input.data, matrix(0), matrix(1), matrix(2),
            baseline.data, hidden, intermediate, 8.f, scratch.data, stream, tokens));
        cuda_check(mollm_cuda::launch_fp8_block32_shared_ffn(input.data, matrix(0), matrix(1), matrix(2),
            reused.data, hidden, intermediate, 8.f, scratch.data, stream, tokens, {}, true));
        cuda_check(cudaStreamSynchronize(stream));
        check(std::memcmp(baseline.data, reused.data, size_t(tokens) * hidden * sizeof(float)) == 0,
              "shared FP8 weight reuse preserves per-token FFN results");
    }
}

void check_grouped() {
    constexpr int groups = 3, rank = 72, k = 260, n = groups * rank, tiles = (k + 127) / 128;
    Array<float> x(groups * k), y(n);
    Array<uint8_t> w(n * k), scales(((n + 127) / 128) * tiles);
    fill(x);
    for (int i = 0; i < w.size; ++i) {
        uint8_t code = uint8_t(rng());
        w.data[i] = (code & 127) == 127 ? 0 : code;
    }
    const uint8_t exponents[] = {0, 110, 116, 120, 127, 132};
    std::copy_n(exponents, scales.size, scales.data);
    // The host fallback stages this layout. Exercise both the partial row
    // tile and the partial 128-column scale tile.
    const int odd_rows = n - 3, padded = (odd_rows + 7) / 8 * 8;
    Array<__half> packed(padded * k);
    cuda_check(mollm_cuda::unpack_grouped_fp8_half(w.data, scales.data, odd_rows, k, packed.data, nullptr));
    cuda_check(cudaDeviceSynchronize());
    for (int row = 0; row < padded; ++row) for (int col = 0; col < k; ++col) {
        float v = row < odd_rows ? mollm_round_to_bf16(decode_fp8_e4m3fn(w.data[row * k + col]) *
                          decode_e8m0(scales.data[(row / 128) * tiles + col / 128])) : 0.f;
        auto got = packed.data[(row / 8 * k + col) * 8 + row % 8];
        check(__half_as_ushort(got) == __half_as_ushort(__float2half_rn(v)), "grouped FP8 host view");
    }
    for (bool half : {false, true}) {
        std::vector<float> ref(n);
        for (int row = 0; row < n; ++row)
            for (int j = 0; j < k; ++j) {
                float weight =
                    mollm_round_to_bf16(decode_fp8_e4m3fn(w.data[row * k + j]) *
                                        decode_e8m0(scales.data[(row / 128) * tiles + j / 128]));
                if (half) weight = __half2float(__float2half_rn(weight));
                ref[row] = std::fma(x.data[(row / rank) * k + j], weight, ref[row]);
            }
        cuda_check(mollm_cuda::launch_grouped_fp8_decode(x.data, w.data, scales.data, y.data, groups,
                                                         rank, k, half, nullptr));
        cuda_check(cudaDeviceSynchronize());
        close("grouped FP8", y.data, ref.data(), n, 0.012f, 3e-6f);
    }
}

#if HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
void check_shared_ffn() {
    constexpr int h = 160, intermediate = 96, tokens = 3;
    struct Weight {
        Array<uint8_t> raw, exponents;
        Array<int8_t> codes;
        Array<float> scales;
        Tensor tensor;
        Weight(int rows, int inner)
            : raw(rows * inner), exponents(((rows + 127) / 128) * ((inner + 127) / 128)),
              codes(pack_fp8_e4m3_q8dot_bytes(rows, inner)), scales(rows * inner / 32),
              tensor(Tensor::create(Precision::FP8_E4M3, MemoryType::EXTERNAL, rows, inner, 1, 1,
                                    raw.data)) {
            for (int i = 0; i < raw.size; ++i)
                raw.data[i] = (rng() % 112) | ((rng() % 2) * 128);
            std::fill_n(exponents.data, exponents.size, 119);
            check(pack_fp8_e4m3_q8dot(raw.data, exponents.data, rows, inner, codes.data, scales.data),
                  "pack FP8 FFN");
            tensor.e8m0_scales = exponents.data;
            tensor.is_fp8_block128 = true;
            tensor.q8_repack_data = codes.data;
            tensor.fp8_q8_scales = scales.data;
        }
        mollm_cuda::Q8DecodeMatrix matrix() const { return {codes.data, scales.data}; }
    };
    Array<float> x(tokens * h), out(tokens * h);
    Array<uint8_t> workspace(tokens * mollm_cuda::fp8_shared_scratch_bytes(h, intermediate));
    Weight gate(intermediate, h), up(intermediate, h), down(h, intermediate);
    std::vector<float> expected(tokens * h);
    auto cpu_output = mat(expected.data(), h, tokens);
    ThreadPool pool(2);
    fill(x);
    for (float limit : {0.f, 2.5f}) {
        check(kernel_moe_shared_expert(mat(x.data, h, tokens), gate.tensor, up.tensor, down.tensor, nullptr,
                                       cpu_output, &pool, intermediate, true, limit),
              "CPU shared FFN");
        cuda_check(mollm_cuda::launch_fp8_shared_ffn(x.data, gate.matrix(), up.matrix(), down.matrix(),
                                                     out.data, h, intermediate, limit, workspace.data,
                                                     nullptr, tokens));
        cuda_check(cudaDeviceSynchronize());
        close("shared FP8 FFN", out.data, expected.data(), tokens * h, 1e-6f, .008f);
    }
}
#endif
void check_engram_injection(int tokens, int seed, int copy, int column, float expected) {
    constexpr int width = 5120;
    constexpr int copies = 4;
    constexpr int residual_width = width * copies;
    constexpr int projection_width = width * (copies + 1);
    Array<float> residual(tokens * residual_width), projection(tokens * projection_width);
    Array<float> q(residual_width), k(residual_width), out(tokens * residual_width);
    for (int i = 0; i < residual_width; ++i) {
        q.data[i] = float((i * 47 + seed * 3) % 53 - 26) * (1.f / 33);
        k.data[i] = float((i * 29 + seed * 7) % 59 - 29) * (1.f / 71);
    }
    for (int token = 0; token < tokens; ++token) {
        float* h = residual.data + token * residual_width;
        float* p = projection.data + token * projection_width;
        for (int i = 0; i < residual_width; ++i) {
            h[i] = mollm_round_to_bf16(float((i * 17 + seed * 31) % 251 - 125) * (1.f / 69));
            p[i] = mollm_round_to_bf16(float((i * 53 + seed * 11) % 251 - 125) * (1.f / 45));
        }
        for (int i = 0; i < width; ++i)
            p[residual_width + i] = mollm_round_to_bf16(float((i * 193 + seed * 37) % 257 - 128) * (1.f / 15));
    }
    cuda_check(mollm_cuda::launch_engram_inject(
        residual.data, projection.data, q.data, k.data, out.data, tokens, 1e-20f, nullptr));
    cuda_check(cudaDeviceSynchronize());
    // These reference values round differently with an FP64 reduction.
    for (int token = 0; token < tokens; ++token) {
        const float* value = out.data + token * residual_width + copy * width + column;
        close("V4.1 Engram FP32 injection", value, &expected, 1, 0.f);
    }
    if (tokens > 1) {
        Array<float> serial(tokens * residual_width);
        for (int token = 0; token < tokens; ++token)
            cuda_check(mollm_cuda::launch_engram_inject(
                residual.data + token * residual_width, projection.data + token * projection_width,
                q.data, k.data, serial.data + token * residual_width, 1, 1e-20f, nullptr));
        cuda_check(mollm_cuda::launch_engram_inject(
            residual.data, projection.data, q.data, k.data, out.data, tokens, 1e-20f, nullptr, true));
        cuda_check(cudaDeviceSynchronize());
        close("V4.1 Engram verification matches decode", out.data, serial.data,
              tokens * residual_width, 0.f);
    }
}

void check_hc(int h, int tokens = 1) {
    Array<float> x(tokens * h * 4), w(24 * h * 4), s(3), bias(24), branch(tokens * h), y(tokens * (h + 20)), out(tokens * h * 4),
        scratch(tokens * mollm_cuda::hc_pre_scratch_floats);
    fill(x);
    fill(w, .07f);
    fill(s);
    fill(bias);
    fill(branch);
    std::vector<float> pre(tokens * (h + 20)), post(tokens * h * 4);
    auto p = mat(pre.data(), h + 20, tokens), o = mat(post.data(), h * 4, tokens);
    check(kernel_hc_pre(mat(x.data, 4 * h, tokens), mat(w.data, 24, 4 * h), mat(s.data, 3), mat(bias.data, 24),
                        p, h, 4, 20, 1e-6f, 1e-6f, nullptr),
          "CPU HC pre");
    check(kernel_hc_post(mat(branch.data, h, tokens), mat(x.data, 4 * h, tokens), p, o, h, 4, nullptr), "CPU HC post");
    cuda_check(mollm_cuda::launch_hc_pre4(x.data, w.data, s.data, bias.data, h, 20, 1e-6f, 1e-6f,
                                          scratch.data, y.data, nullptr, tokens));
    cuda_check(mollm_cuda::launch_hc_post4(branch.data, x.data, y.data, h, out.data, nullptr, tokens));
    cuda_check(cudaDeviceSynchronize());
    for (int row = 0; row < tokens; ++row) {
        int base = row * (h + 20);
        close("HC pre", y.data + base, pre.data() + base, h, 1e-5f, .008f);
        close("HC coefficients", y.data + base + h, pre.data() + base + h, 20, 1e-5f);
    }
    close("HC post", out.data, post.data(), tokens * 4 * h, 1e-5f, .008f);
    std::vector<float> head(tokens * h);
    auto ref = mat(head.data(), h, tokens);
    check(kernel_hc_head(mat(x.data, 4*h, tokens), mat(w.data, 4, 4*h), mat(s.data, 1),
                         mat(bias.data, 4), ref, h, 4, 1e-6f, 1e-6f, nullptr), "CPU HC head");
    cuda_check(mollm_cuda::launch_hc_head4(x.data, w.data, s.data, bias.data, h,
                                          1e-6f, 1e-6f, scratch.data, y.data, nullptr, tokens));
    cuda_check(cudaDeviceSynchronize());
    close("HC head", y.data, head.data(), tokens * h, 1e-5f, .008f);

    Array<float> first(tokens * (h + 24)), next(tokens * (h + 24)), collapsed(tokens * h);
    std::vector<float> first_ref(tokens * (h + 24)), next_ref(tokens * (h + 24));
    auto first_cpu = mat(first_ref.data(), h + 24, tokens);
    auto next_cpu = mat(next_ref.data(), h + 24, tokens);
    const auto input = mat(x.data, 4 * h, tokens);
    const auto weight = mat(w.data, 24, 4 * h);
    const auto scale = mat(s.data, 3);
    const auto bias_tensor = mat(bias.data, 24);
    check(kernel_hc_pre(input, weight, scale, bias_tensor, first_cpu,
                       h, 4, 20, 1e-6f, 1e-6f, nullptr, true), "CPU HC first carry");
    check(kernel_hc_pre(input, weight, scale, bias_tensor, next_cpu,
                       h, 4, 20, 1e-6f, 1e-6f, nullptr, true, &first_cpu), "CPU HC previous carry");
    check(kernel_hc_post(mat(branch.data, h, tokens), input, next_cpu, o, h, 4, nullptr, true),
          "CPU HC carried post");
    check(kernel_hc_collapse(input, next_cpu, ref, h, 4, nullptr), "CPU HC carried collapse");
    cuda_check(mollm_cuda::launch_hc_pre4(x.data, w.data, s.data, bias.data, h, 20, 1e-6f, 1e-6f,
                                          scratch.data, first.data, nullptr, tokens, true));
    cuda_check(mollm_cuda::launch_hc_pre4(x.data, w.data, s.data, bias.data, h, 20, 1e-6f, 1e-6f,
                                          scratch.data, next.data, nullptr, tokens, true, first.data));
    cuda_check(mollm_cuda::launch_hc_post4(branch.data, x.data, next.data, h, out.data, nullptr, tokens, true));
    cuda_check(mollm_cuda::launch_hc_collapse4(x.data, next.data, h, collapsed.data, nullptr, tokens));
    cuda_check(cudaDeviceSynchronize());
    for (int row = 0; row < tokens; ++row) {
        int base = row * (h + 24);
        close("HC first carry uses identity", first.data + base, first_ref.data() + base, h, 0.f);
        close("HC first carried coefficients", first.data + base + h, first_ref.data() + base + h, 24, 1e-5f);
        close("HC uses previous carry", next.data + base, next_ref.data() + base, h, 1e-5f, .008f);
        close("HC publishes next carry", next.data + base + h, next_ref.data() + base + h, 24, 1e-5f);
    }
    close("HC post with carry", out.data, post.data(), tokens * 4 * h, 1e-5f, .008f);
    close("HC collapse with carry", collapsed.data, head.data(), tokens * h, 1e-5f, .008f);
}

void check_carried_hc_rounding() {
    Array<float> x(4), branch(1), packed(25), out(4);
    const float residual[] = {-0x1.50p-1f, -0x1.aep-2f, 0x1.4ep-2f, 0x1.62p+0f};
    const float coefficients[] = {0x1.6a28bcp-2f, 0x1.4cba88p-1f, 0x1.317424p-2f, 0x1.3afbdcp-2f};
    std::copy_n(residual, 4, x.data);
    std::fill_n(packed.data, 25, 0.0f);
    branch.data[0] = -0x1.54p-3f;
    packed.data[1] = 0x1.af2a90p-4f;
    for (int row = 0; row < 4; ++row)
        packed.data[5 + 4 * row] = coefficients[row];
    cuda_check(mollm_cuda::launch_hc_post4(branch.data, x.data, packed.data, 1, out.data, nullptr, 1, true));
    cuda_check(cudaDeviceSynchronize());
    // These independently rounded products put the sum on the opposite
    // side of a BF16 midpoint from a chain of fused multiply-adds.
    check(out.data[0] == 0x1.88p-13f, "V4.1 HC post rounds each FP32 product before summation");
}

void check_sparse(bool indexed, int ratio, int rotary) {
    constexpr int heads = 3, dim = 512, window = 4, cap = 5, selected = 5;
    Array<float> q(heads * dim), kv(dim), sink(heads), ring(window * dim), cache(cap * dim),
        out(heads * dim);
    Array<int> ids(selected), keys(1 + window + cap);
    std::vector<float> ring_ref(window * dim), out_ref(heads * dim);
    fill(cache);
    fill(sink);
    int picks[] = {3, -1, 0, 3, cap};
    std::copy_n(picks, selected, ids.data);
    auto ci = Tensor::create(Precision::INT32, MemoryType::EXTERNAL, selected, 1, 1, 1, ids.data);
    auto c = mat(cache.data, dim, cap), r = mat(ring_ref.data(), dim, window),
         o = mat(out_ref.data(), dim * heads);
    Dsv4SparseAttentionConfig config;
    config.num_heads = heads;
    config.window_size = window;
    config.compress_ratio = ratio;
    config.rope.rope_dim = rotary;
    Array<float> score_workspace(heads * (window + cap));
    for (int pos = 0; pos < 12; ++pos) {
        fill(q);
        fill(kv);
        check(kernel_dsv4_sparse_attention(mat(q.data, heads * dim), mat(kv.data, dim),
                                           mat(sink.data, heads), r, ratio ? &c : nullptr,
                                           indexed ? &ci : nullptr, pos, o, config),
              "CPU sparse");
        mollm_cuda::SparseDecode512 params{heads,
                                           window,
                                           ratio,
                                           cap,
                                           indexed ? selected : 0,
                                           pos,
                                           rotary,
                                           window + cap,
                                           1 / std::sqrt(float(dim)),
                                           config.query_norm_eps};
        dsv4_rope_angles(pos, config.rope, params.cosine, params.sine);
        cuda_check(mollm_cuda::launch_dsv4_sparse512(
            params, q.data, kv.data, sink.data, ring.data, ratio ? cache.data : nullptr,
            indexed ? ids.data : nullptr, keys.data, out.data, nullptr, pos % 2 ? score_workspace.data : nullptr));
        cuda_check(cudaDeviceSynchronize());
        close("sparse ring", ring.data, ring_ref.data(), ring.size, 0);
        close("sparse output", out.data, out_ref.data(), out.size, 2e-5f, .008f);
    }
}

void check_v41_sparse_prefill(int start, int tokens, bool indexed, int heads = 2, int slots = 73) {
    using namespace mollm_cuda;
    constexpr int dim = 512, window = 128, capacity = 64;
    const int selected = indexed ? slots : 0, stride = window + selected + 1;
    Array<float> q(tokens * heads * dim), kv(tokens * dim), sink(heads), cache(capacity * dim),
        ring(window * dim), reference_ring(window * dim), out(q.size), ref(q.size);
    Array<int> keys(stride), indices(tokens * slots);
    fill(q);
    fill(kv);
    fill(sink);
    fill(cache);
    fill(ring);
    std::copy_n(ring.data, ring.size, reference_ring.data);
    std::fill_n(indices.data, indices.size, -1);
    std::vector<SparseDecode512> params;
    for (int i = 0; i < tokens; ++i) {
        SparseDecode512 p{heads, window, indexed ? 2 : 0, capacity, selected, start + i,
                          64, stride - 1, 1.f / std::sqrt(float(dim)), 1.e-6f};
        p.full_kv = true;
        p.window_slots = start ? 0 : std::min(window, tokens);
        p.leading_slots = start ? std::max(0, window - p.position - 1) : 0;
        dsv4_rope_angles(p.position, Dsv4RopeConfig{}, p.cosine, p.sine);
        params.push_back(p);
        if (indexed && i % 3) {
            indices.data[i * selected + 2] = i % capacity;
            indices.data[i * selected + selected - 7] = i % 2 ? capacity : 3;
        }
    }
    const size_t bytes = sparse_prefill_bytes(params[0], tokens);
    check(bytes && !sparse_prefill_bytes(params[0], 1), "sparse prefill admission");
    Array<uint8_t> scratch(bytes);
    const auto stream = cudaStreamPerThread;
    for (int i = 0; i < tokens; ++i)
        cuda_check(launch_dsv4_sparse512(params[i], q.data + i * heads * dim, kv.data + i * dim,
            sink.data, reference_ring.data, indexed ? cache.data : nullptr,
            indexed ? indices.data + i * selected : nullptr, keys.data, ref.data + i * heads * dim, stream));
    cuda_check(launch_dsv4_sparse_prefill(params.data(), tokens, q.data, kv.data, sink.data,
        ring.data, indexed ? cache.data : nullptr, indexed ? indices.data : nullptr,
        out.data, scratch.data, bytes, stream));
    cuda_check(cudaStreamSynchronize(stream));
    check(std::memcmp(ref.data, out.data, sizeof(float) * out.size) == 0, "batched sparse output");
    check(std::memcmp(reference_ring.data, ring.data, sizeof(float) * ring.size) == 0, "batched sparse KV state");
}

void check_v41_sparse_tail() {
    constexpr int heads = 2, width = 512, window = 128, capacity = 512;
    Array<float> query(heads * width), kv(width), sink(heads), ring(window * width),
        cache(capacity * width), padded(heads * width), trimmed(heads * width);
    Array<int> indices(capacity), rows(1 + window + capacity);
    fill(query);
    fill(kv);
    fill(sink);
    fill(ring);
    fill(cache);
    for (int prefix : {0, 25, 65, 512}) {
        std::fill_n(indices.data, capacity, -1);
        if (prefix > 0) indices.data[prefix - 1] = 3;
        if (prefix > 1) indices.data[1] = 1;
        mollm_cuda::SparseDecode512 p{heads, window, 2, capacity, capacity, 129, 64,
                                      window + capacity, 1.f / std::sqrt(float(width)), 1e-6f};
        p.full_kv = true;
        dsv4_rope_angles(p.position, Dsv4RopeConfig{}, p.cosine, p.sine);
        cuda_check(mollm_cuda::launch_dsv4_sparse512(p, query.data, kv.data, sink.data, ring.data,
                    cache.data, indices.data, rows.data, padded.data, nullptr));
        cuda_check(cudaDeviceSynchronize());
        check(rows.data[0] == window + prefix, "V4.1 sparse tail length");
        if (prefix > 1)
            check(rows.data[window + 1] == -1 && rows.data[window + 2] == window + 1,
                  "V4.1 sparse keeps internal slots");
        p.selected = prefix;
        // No selected slots, or the same slots with their original offsets.
        if (!prefix) p.ratio = 0;
        cuda_check(mollm_cuda::launch_dsv4_sparse512(p, query.data, kv.data, sink.data, ring.data,
                    cache.data, indices.data, rows.data, trimmed.data, nullptr));
        cuda_check(cudaDeviceSynchronize());
        close("V4.1 sparse tail preserves output", padded.data, trimmed.data, padded.size, 0);
    }

    for (int position : {17, 63, 74, 127}) {
        mollm_cuda::SparseDecode512 p{heads, window, 2, capacity, capacity, position, 64,
                                      window + capacity, 1.f / std::sqrt(float(width)), 1e-6f};
        p.full_kv = true;
        p.leading_slots = window - position - 1;
        dsv4_rope_angles(position, Dsv4RopeConfig{}, p.cosine, p.sine);
        std::fill_n(indices.data, capacity, -1);
        indices.data[1] = 3;
        indices.data[64] = 1;
        for (const int ratio : {0, 2}) {
            p.ratio = ratio;
            const auto* compressed = ratio ? cache.data : nullptr;
            const auto* selected = ratio ? indices.data : nullptr;
            p.window_slots = 0;
            cuda_check(mollm_cuda::launch_dsv4_sparse512(p, query.data, kv.data, sink.data, ring.data,
                        compressed, selected, rows.data, trimmed.data, nullptr));
            // Explicit padding to the existing slot count selects the generic path with identical keys.
            p.window_slots = window;
            cuda_check(mollm_cuda::launch_dsv4_sparse512(p, query.data, kv.data, sink.data, ring.data,
                        compressed, selected, rows.data, padded.data, nullptr));
            cuda_check(cudaDeviceSynchronize());
            check(std::memcmp(padded.data, trimmed.data, size_t(padded.size) * sizeof(float)) == 0,
                  "V4.1 short window preserves output bits");
        }
    }

    Array<uint16_t> packed((window + capacity) * width + 1);
    Array<unsigned> inexact(1);
    mollm_round_to_bf16(ring.data, ring.size);
    mollm_round_to_bf16(cache.data, cache.size);
    std::fill_n(indices.data, capacity, -1);
    indices.data[1] = 3;
    mollm_cuda::SparseDecode512 p{heads, window, 2, capacity, capacity, 129, 64,
                                  window + capacity, 1.f / std::sqrt(float(width)), 1e-6f};
    p.full_kv = true;
    dsv4_rope_angles(p.position, Dsv4RopeConfig{}, p.cosine, p.sine);
    for (bool compressed : {false, true}) {
        p.ratio = compressed ? 2 : 0;
        const auto* compressed_cache = compressed ? cache.data : nullptr;
        const auto* selection = compressed ? indices.data : nullptr;
        for (bool needs_fallback : {true, false}) {
            // Change one visible value without changing the new token's ring slot.
            auto& value = compressed ? cache.data[3 * width] : ring.data[5 * width];
            value = needs_fallback ? 1.00001f : 1.f;
            cuda_check(mollm_cuda::launch_dsv4_sparse512(p, query.data, kv.data, sink.data, ring.data,
                        compressed_cache, selection, rows.data, padded.data, nullptr));
            for (int offset : {0, 1}) {
                cuda_check(mollm_cuda::launch_dsv4_sparse512(p, query.data, kv.data, sink.data, ring.data,
                            compressed_cache, selection, rows.data, trimmed.data, nullptr, nullptr,
                            {packed.data + offset, inexact.data}));
                cuda_check(cudaDeviceSynchronize());
                check(*inexact.data == unsigned(needs_fallback), "V4.1 sparse packed KV precision check");
                check(std::memcmp(padded.data, trimmed.data, size_t(padded.size) * sizeof(float)) == 0,
                      "V4.1 sparse packed KV preserves output bits");
            }
        }
    }
}

void check_v41_index(int visible, int top_k, int mode, bool append, bool ties = false) {
    constexpr int heads = 32, width = mollm_cuda::v41_index_width, capacity = 1024;
    const int ratio = 2;
    const int position = visible * ratio - int(append);
    Dsv4RopeConfig rope;
    rope.rope_dim = 64;
    Array<float> q(heads * width), weights(heads), next(width), cache(width * capacity),
        scratch(heads * width + visible);
    Array<uint8_t> mask(capacity);
    Array<int32_t> output(top_k);
    fill(q);
    fill(weights);
    fill(next);
    fill(cache);
    if (ties) std::fill_n(weights.data, heads, 0.f);
    for (int i = 0; i < capacity; ++i) mask.data[i] = i % 3 != 0;
    std::vector<float> cache_ref(cache.data, cache.data + cache.size);
    std::vector<uint8_t> mask_ref(mask.data, mask.data + mask.size);
    std::vector<int32_t> output_ref(top_k);
    auto ref_cache = mat(cache_ref.data(), width, capacity);
    auto ref_mask = Tensor::create(Precision::RAW_U8, MemoryType::EXTERNAL, capacity, 1, 1, 1, mask_ref.data());
    auto ref_ids = Tensor::create(Precision::INT32, MemoryType::EXTERNAL, top_k, 1, 1, 1, output_ref.data());
    const auto next_key = mat(next.data, width);
    constexpr int block_size = 8, keep_blocks = 23;
    check(mollm::v41_index(mat(q.data, q.size), mat(weights.data, heads), append ? &next_key : nullptr,
              ref_cache, mode ? &ref_mask : nullptr, ref_ids, position, 1, ratio, heads, width,
              mode, block_size, keep_blocks, rope), "CPU V4.1 index");
    mollm_cuda::V41IndexDecode p{};
    p.heads = heads;
    p.visible = visible;
    p.rotary = rope.rope_dim;
    p.top_k = top_k;
    p.candidate_mode = mode;
    p.candidate_width = capacity;
    p.block_size = block_size;
    p.keep_blocks = keep_blocks;
    p.head_scale = (1.f / std::sqrt(float(heads))) * (1.f / std::sqrt(float(width)));
    dsv4_rope_angles(position, rope, p.query_cos, p.query_sin);
    if (append) dsv4_rope_angles(position + 1 - ratio, rope, p.key_cos, p.key_sin);
    cuda_check(mollm_cuda::launch_v41_index_decode(p, q.data, weights.data, append ? next.data : nullptr,
        cache.data, mode ? mask.data : nullptr, output.data, scratch.data, nullptr));
    cuda_check(cudaDeviceSynchronize());
    check(std::equal(output_ref.begin(), output_ref.end(), output.data), "V4.1 index ordering and padding");
    if (mode) check(std::equal(mask_ref.begin(), mask_ref.end(), mask.data), "V4.1 index candidate mask");
    close("V4.1 index key cache", cache.data, cache_ref.data(), cache.size, 0);
    if (visible) {
        std::vector<float> rotated(q.data, q.data + q.size), scores(visible);
        for (int h = 0; h < heads; ++h) {
            auto* head = rotated.data() + h * width;
            mollm_round_to_bf16(head, width);
            dsv4_apply_rope(head, width, position, rope);
            mollm_round_to_bf16(head, width);
            dsv4_fp4_simulate_inplace(head, width);
            mollm_round_to_bf16(head, width);
        }
        check(mollm::v41_index_scores(rotated.data(), cache_ref.data(), weights.data,
                  heads, width, visible, scores.data()), "CPU V4.1 index scores");
        close("V4.1 index scores", scratch.data + heads * width, scores.data(), visible, 0);
    }
    if (mode == 1 && visible < capacity) {
        // A prefill row may end partway through a selected candidate block.
        // Its mask extends to the end of that block or the end of this call.
        p.mask_extent = std::min(visible + 4, capacity);
        if (visible)
            std::fill(mask_ref.begin() + visible,
                      mask_ref.begin() + std::min(p.mask_extent, ((visible - 1) / block_size + 1) * block_size), 1);
        cuda_check(mollm_cuda::launch_v41_index_decode(p, q.data, weights.data, nullptr,
            cache.data, mask.data, output.data, scratch.data, nullptr));
        cuda_check(cudaDeviceSynchronize());
        check(std::equal(mask_ref.begin(), mask_ref.end(), mask.data), "V4.1 prefill partial candidate block");
        check(std::equal(output_ref.begin(), output_ref.end(), output.data), "V4.1 prefill causal indices");
    }
}

void check_v41_compressor(int ratio) {
    constexpr int width = 512, capacity = 16;
    constexpr float epsilon = 1e-6f;
    Dsv4RopeConfig rope;
    Array<float> projected(width), gate(width), norm(width), partial(2 * width),
        cache(width * capacity), latent(width);
    fill(norm);
    fill(partial);
    fill(cache);
    std::vector<float> partial_ref(partial.data, partial.data + partial.size);
    std::vector<float> cache_ref(cache.data, cache.data + cache.size), latent_ref(width);
    auto p_ref = mat(partial_ref.data(), width, 2);
    auto c_ref = mat(cache_ref.data(), width, capacity);
    auto y_ref = mat(latent_ref.data(), width);
    for (int position = 0; position < capacity; ++position) {
        fill(projected);
        fill(gate);
        check(mollm::v41_compress_kv(mat(projected.data, width), mat(gate.data, width),
                  mat(norm.data, width), p_ref, c_ref, y_ref, position, 1, ratio, epsilon, rope),
              "CPU V4.1 compressor");
        mollm_cuda::V41CompressorDecode p{width, position, ratio, rope.rope_dim, epsilon, {}, {}};
        if ((position + 1) % ratio == 0)
            dsv4_rope_angles(position + 1 - ratio, rope, p.cosine, p.sine);
        cuda_check(mollm_cuda::launch_v41_compressor_decode(p, projected.data, gate.data, norm.data,
                    partial.data, cache.data, latent.data, nullptr));
        cuda_check(cudaDeviceSynchronize());
        close("V4.1 KV partial state", partial.data, partial_ref.data(), partial.size, 0);
        close("V4.1 KV entries", cache.data, cache_ref.data(), cache.size, 0);
        close("V4.1 KV latent", latent.data, latent_ref.data(), latent.size, 0);
    }
}

void check_compressor(int dim, bool overlap, bool rotate) {
    constexpr int h = 40, ratio = 4, cap = 4;
    const int copies = overlap ? 2 : 1, n = dim * copies, rows = copies * ratio;
    Array<float> x(h), w(n * h), gate(n * h), ape(n * ratio), norm(dim), kv(n * rows), score(n * rows),
        cache(dim * cap), emit(1);
    fill(w, .25f);
    fill(gate, .125f);
    fill(ape);
    fill(norm);
    fill(score);
    fill(kv);
    fill(cache);
    cuda_check(mollm_cuda::reset_compressor(kv.data, score.data, kv.size, cache.data, cache.size, nullptr));
    cuda_check(cudaDeviceSynchronize());
    std::vector<float> kv_ref(n * rows), score_ref(n * rows), cache_ref(dim * cap);
    auto k = mat(kv_ref.data(), n, rows), s = mat(score_ref.data(), n, rows),
         c = mat(cache_ref.data(), dim, cap);
    Dsv4CompressorConfig cfg;
    cfg.hidden_size = h;
    cfg.head_dim = dim;
    cfg.overlap = overlap;
    cfg.rotate = rotate;
    cfg.ratio = ratio;
    for (int pos = 0; pos < 12; ++pos) {
        fill(x);
        int emitted =
            kernel_dsv4_compressor(mat(x.data, h), mat(w.data, n, h), mat(gate.data, n, h),
                                   mat(ape.data, n, ratio), mat(norm.data, dim), k, s, c, pos, cfg);
        check(emitted >= 0, "CPU compressor");
        mollm_cuda::CompressorDecode p{h,     dim, ratio, copies, pos, cfg.rope.rope_dim, cfg.norm_eps,
                                       rotate};
        if (emitted) dsv4_rope_angles(pos - (ratio - 1), cfg.rope, p.cosine, p.sine);
        cuda_check(mollm_cuda::launch_compressor_decode(p, x.data, w.data, gate.data, ape.data,
                                                        norm.data, kv.data, score.data, cache.data,
                                                        emit.data, nullptr, pos / ratio));
        cuda_check(cudaDeviceSynchronize());
        check(emit.data[0] == float(pos / ratio + emitted), "compressor emission");
        close("compressor KV state", kv.data, kv_ref.data(), kv.size, 1e-5f);
        close("compressor score state", score.data, score_ref.data(), score.size, 1e-5f);
        close("compressor cache", cache.data, cache_ref.data(), cache.size, 1e-5f, .008f);
    }
}

void check_indexer(int count, bool cutoff_tie = false) {
    constexpr int heads = 64, h = 16, dim = 128, top_k = 64, pos = 23;
    Array<float> q(heads * dim), x(h), keys(std::max(top_k, count) * dim), hw(heads), scores(std::max(top_k, count));
    Array<uint16_t> w(heads * h);
    Array<int> ids(top_k);
    fill(q);
    fill(keys);
    if (cutoff_tie) std::fill_n(keys.data, keys.size, 0.f);
    std::fill_n(x.data, h, .5f);
    std::fill_n(w.data, w.size, uint16_t(0x3800)); // IEEE FP16 0.5
    // Force ties at distinct indices as well as arbitrary non-tied values.
    std::copy_n(keys.data, dim, keys.data + 3 * dim);
    Dsv4RopeConfig rope;
    mollm_cuda::CompressorDecode p{h, dim, 4, 2, pos, rope.rope_dim, 1e-6f, true};
    dsv4_rope_angles(pos, rope, p.cosine, p.sine);
    std::vector<float> projected(q.data, q.data + q.size), expected(count);
    for (int i = 0; i < heads; ++i) {
        auto* v = projected.data() + i * dim;
        mollm_round_to_bf16(v, dim);
        dsv4_apply_rope(v, dim, pos, rope);
        mollm_round_to_bf16(v, dim);
        dsv4_hadamard_rotate(v, dim);
        mollm_round_to_bf16(v, dim);
        dsv4_fp4_simulate_inplace(v, dim);
    }
    const float gain = mollm_round_to_bf16(4.f / std::sqrt(float(heads * dim)));
    std::vector<int> order(count);
    for (int key = 0; key < count; ++key) {
        order[key] = key;
        float s = 0;
        for (int head = 0; head < heads; ++head) {
            float acc[8]{};
            for (int d = 0; d < dim; ++d)
                acc[d % 8] = std::fma(projected[head * dim + d], keys.data[key * dim + d], acc[d % 8]);
            for (int i = 0; i < 4; ++i)
                acc[i] += acc[i + 4];
            float dot = mollm_round_to_bf16((acc[0] + acc[1]) + (acc[2] + acc[3]));
            s += mollm_round_to_bf16(std::max(0.f, dot) * gain);
        }
        expected[key] = mollm_round_to_bf16(s);
    }
    std::vector<int32_t> selected(top_k, -1);
    dsv4_select_scored_indices(expected.data(), count, top_k, order, selected.data());
    size_t ordering_bytes = 0;
    if (count > top_k) cuda_check(mollm_cuda::pruned_index_scratch(count, ordering_bytes));
    Array<uint8_t> ordering(std::max<size_t>(1, ordering_bytes));
    cuda_check(mollm_cuda::launch_indexer128(p, q.data, x.data, w.data, keys.data, heads, count, top_k,
                                             hw.data, scores.data, ids.data, nullptr,
                                             ordering.data, ordering_bytes));
    cuda_check(cudaDeviceSynchronize());
    if (count) close("indexer projected query", q.data, projected.data(), q.size, 0);
    close("indexer scores", scores.data, expected.data(), count, 0);
    for (int j = 0; j < top_k; ++j)
        check(ids.data[j] == selected[j], "indexer order/padding");
}
} // namespace
int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    check_packed_bf16_gemv();
    check_lossless_fp8_gemv();
    check_grouped_fp8_exponent_planes(1280, 2, 5);
    check_raw_fp8_weight_reuse(1280, 5120);
    check_raw_fp8_weight_reuse(25600, 6144);
    check_grouped_fp8_exponent_planes(4096, 2, 6);
    check_grouped_fp8_exponent_planes(8192, 1, 5);
    check_grouped_fp8_exponent_planes(8192, 1, 6);
    check_shared_router_stage();
    check_shared_fp8_weight_reuse();
#if HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
    check_shared_ffn();
#endif
    check_q8();
    check_grouped();
    check_engram_injection(1, 19, 3, 2667, -0.0004673004150390625f);
    check_engram_injection(15, 12, 2, 3941, 0.08984375f);
    check_hc(192);
    check_hc(4096);
    check_hc_means();
    check_carried_hc_rounding();
    check_sparse(false, 0, 0);
    check_sparse(false, 4, 64);
    check_sparse(true, 4, 64);
    check_v41_sparse_tail();
    check_v41_index(0, 512, 1, false);
    check_v41_index(25, 512, 0, true);
    check_v41_index(537, 512, 1, true);
    check_v41_index(537, 32, -1, false, true);
    check_v41_index(1024, 512, 1, true, true);
    check_v41_compressor(1);
    check_v41_compressor(2);
    check_compressor(128, true, true);
    check_compressor(512, false, false);
    check_hc(128, 5);
    check_indexer(0);
    check_indexer(537);
    check_indexer(537, true);
    check_indexer(39);
    // Multiple six-row groups followed by scalar, paired and wider tails.
    check_grouped_fp8_exponent_planes(1280, 1, 13);
    check_grouped_fp8_exponent_planes(4096, 2, 472);
    check_grouped_fp8_exponent_planes(8192, 1, 16);
#ifdef MOLLM_CUTLASS_MXFP8
    check_mxfp8_raw_and_shared();
    check_mxfp8_prefill(1280, 1);
    check_mxfp8_prefill(4096, 2);
    check_mxfp8_prefill(8192, 1);
#endif
    check_v41_sparse_prefill(0, 7, false);
    check_v41_sparse_prefill(0, 273, true);
    check_v41_sparse_prefill(23, 111, true);
    check_v41_sparse_prefill(472, 137, false);
    check_v41_sparse_prefill(472, 472, true);
    check_grouped_fp8_exponent_planes(1280, 1, 3);
    check_grouped_fp8_exponent_planes(1280, 1, 4);
    check_grouped_fp8_exponent_planes(1280, 1, 6);
    check_v41_index(542, 512, 1, true);
    check_v41_sparse_prefill(0, 273, true, 8);
    check_v41_sparse_prefill(23, 111, true, 4);
    check_v41_sparse_prefill(472, 137, false, 16);
    // Cross the grouped launch limits, including a late key after empty tiles.
    check_v41_sparse_prefill(0, 64, true, 8, 768 - 128);
    check_v41_sparse_prefill(0, 64, true, 8, 2048 - 128);
    check_v41_sparse_prefill(0, 64, true, 8, 2049 - 128);
    return 0;
}
