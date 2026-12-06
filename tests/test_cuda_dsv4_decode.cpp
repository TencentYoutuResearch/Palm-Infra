#include "core/bf16.h"
#include <cuda_fp16.h>
#include "kernels/cpu/moe/moe.h"
#include "runtime/threading.h"
#include "kernels/cpu/hyper_connection.h"
#include "kernels/cpu/matmul/matmul.h"
#include "kernels/cpu/matmul/matmul_internal.h"
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include "kernels/cuda/dsv4_mix.h"
#include "kernels/cuda/dsv4_sparse.h"
#include "kernels/cuda/fp8_decode.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
#if HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
    check_shared_ffn();
#endif
    check_q8();
    check_grouped();
    check_engram_injection(1, 19, 3, 2667, -0.0004673004150390625f);
    check_engram_injection(15, 12, 2, 3941, 0.08984375f);
    check_hc(192);
    check_hc(4096);
    check_carried_hc_rounding();
    check_sparse(false, 0, 0);
    check_sparse(false, 4, 64);
    check_sparse(true, 4, 64);
    check_compressor(128, true, true);
    check_compressor(512, false, false);
    check_hc(128, 5);
    check_indexer(0);
    check_indexer(537);
    check_indexer(537, true);
    check_indexer(39);
    return 0;
}
