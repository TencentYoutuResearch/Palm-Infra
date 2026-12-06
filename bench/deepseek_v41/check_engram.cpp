#include "backends/cpu/backend.h"
#include "graph/graph.h"
#include "kernels/cpu/matmul/matmul.h"
#include "runtime/threading.h"
#include "kernels/cpu/models/deepseek_v41.h"
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include "storage/range_transport.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
struct Mapping {
    void* data = MAP_FAILED;
    size_t size = 0;
    explicit Mapping(const char* path) {
        const int fd = open(path, O_RDONLY);
        if (fd < 0) return;
        struct stat status{};
        if (fstat(fd, &status) == 0 && status.st_size > 0) {
            size = static_cast<size_t>(status.st_size);
            data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);
    }
    ~Mapping() { if (data != MAP_FAILED) munmap(data, size); }
    uint8_t* slice(size_t offset, size_t bytes) const {
        if (data == MAP_FAILED || offset > size || bytes > size - offset) return nullptr;
        return static_cast<uint8_t*>(data) + offset;
    }
};
}  // namespace

static bool test_attention_chunks() {
    constexpr int width = 32, tokens = 7, window = 4, topk = 3;
    auto tensor = [](auto* data, int cols, int rows, Precision prec = Precision::FP32) {
        return Tensor::create(prec, MemoryType::EXTERNAL, cols, rows, 1, 1, data);
    };
    std::vector<float> query(width * tokens), keys(width * tokens), gates(width * tokens),
                       norm(width, 1.f), weights(tokens, 1.f);
    for (int i = 0; i < width * tokens; ++i) {
        query[i] = float(i % 13 - 6) / 8.f;
        keys[i] = float(i % 19 - 8) / 8.f;
        gates[i] = float(i % 7 - 3) / 8.f;
    }
    const auto norm_t = tensor(norm.data(), width, 1);
    float sink = .125f;
    const auto sink_t = tensor(&sink, 1, 1);
    auto run = [&](int split, int ratio, std::vector<float>& output) {
        std::vector<float> local(window * width), compressed(width * tokens),
                           index_cache(width * tokens), partial(2 * width), latent(width * tokens);
        std::vector<uint8_t> candidates(tokens * tokens);
        std::vector<int32_t> selected(topk * tokens), refined(topk * tokens);
        auto ring = tensor(local.data(), width, window);
        auto compact = tensor(compressed.data(), width, tokens);
        auto indexes = tensor(index_cache.data(), width, tokens);
        auto tail = tensor(partial.data(), width, 2);
        auto mask = tensor(candidates.data(), tokens, tokens, Precision::RAW_U8);
        Dsv4SparseAttentionConfig cfg;
        cfg.num_heads = 1;
        cfg.head_dim = width;
        cfg.window_size = window;
        cfg.compress_ratio = ratio;
        cfg.rope.rope_dim = 16;
        cfg.normalize_query = false;
        cfg.quantize_full_kv = true;
        for (int start = 0; start < tokens;) {
            const int n = start == 0 ? split : 1;
            auto q = tensor(query.data() + start * width, width, n);
            auto k = tensor(keys.data() + start * width, width, n);
            auto gate = tensor(gates.data() + start * width, width, n);
            auto latent_t = tensor(latent.data(), width, n);
            auto iw = tensor(weights.data() + start, 1, n);
            auto ids = tensor(selected.data(), topk, n, Precision::INT32);
            auto next = tensor(refined.data(), topk, n, Precision::INT32);
            auto y = tensor(output.data() + start * width, width, n);
            if (!mollm::v41_compress_kv(k, gate, norm_t, tail, compact, latent_t,
                                       start, n, ratio, 1e-20f, cfg.rope) ||
                !mollm::v41_index(q, iw, &latent_t, indexes, &mask, ids,
                                  start, n, ratio, 1, width, 1, 2, 1, cfg.rope) ||
                !mollm::v41_index(q, iw, nullptr, indexes, &mask, next,
                                  start, n, ratio, 1, width, -1, 2, 1, cfg.rope) ||
                !kernel_dsv4_sparse_attention(q, k, sink_t, ring, &compact, &next, start, y, cfg))
                return false;
            start += n;
        }
        return true;
    };
    for (int ratio : {1, 2}) {
        std::vector<float> full(tokens * width), split(tokens * width);
        if (!run(tokens, ratio, full) || !run(3, ratio, split) || full != split) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: check_engram FIXTURE CODES_SHARD SCALES_SHARD\n";
        return 1;
    }
    std::ifstream fixture(argv[1], std::ios::binary);
    auto read = [&fixture](auto* dst, size_t count) {
        return bool(fixture.read(reinterpret_cast<char*>(dst), count * sizeof(*dst)));
    };
    std::array<uint64_t, 11> header{};
    if (!read(header.data(), header.size())) return 1;
    const auto [tokens, vocab, ngram, heads, width, copies, hidden, table_rows,
                codes_offset, scales_offset, pad] = header;
    if (ngram != 4 || heads != 8 || width != 256 || copies != 4 || hidden != 5120 ||
        !tokens || tokens > 128 || vocab != 129280) return 1;
    const size_t buckets = (ngram - 1) * heads;
    mollm::EngramHashLayout hash{static_cast<int32_t>(pad), std::vector<int32_t>(vocab),
                                std::vector<uint64_t>(ngram), std::vector<uint32_t>(buckets), heads};
    std::vector<int32_t> ids(tokens);
    std::vector<uint32_t> expected_ids(tokens * buckets), actual_ids(buckets);
    std::vector<float> expected_rows(tokens * buckets * width), row(width);
    if (!read(ids.data(), ids.size()) || !read(hash.token_map.data(), vocab) ||
        !read(hash.multipliers.data(), ngram) || !read(hash.moduli.data(), buckets) ||
        !read(expected_ids.data(), expected_ids.size()) || !read(expected_rows.data(), expected_rows.size()))
        return 1;
    auto codes = mollm::FileRangeTransport::open(argv[2]);
    auto scales = mollm::FileRangeTransport::open(argv[3]);
    if (!codes || !scales) return 1;
    for (size_t t = 0; t < tokens; ++t) {
        const size_t start = t >= ngram - 1 ? t - ngram + 1 : 0;
        if (!mollm::engram_hash(hash, ids.data() + start, t - start + 1, actual_ids.data()) ||
            !std::equal(actual_ids.begin(), actual_ids.end(), expected_ids.begin() + t * buckets))
            return 1;
        for (size_t b = 0; b < buckets; ++b) {
            if (!mollm::read_engram_row(*codes, codes_offset, *scales, scales_offset,
                                       table_rows, width, actual_ids[b], row.data()) ||
                !std::equal(row.begin(), row.end(), expected_rows.begin() + (t * buckets + b) * width))
                return 1;
        }
    }
    const size_t wide = copies * hidden;
    std::vector<float> x(tokens * wide), projection(tokens * (wide + hidden)),
        q(wide), k(wide), expected(tokens * wide), actual(wide);
    if (!read(x.data(), x.size()) || !read(projection.data(), projection.size()) ||
        !read(q.data(), wide) || !read(k.data(), wide) || !read(expected.data(), expected.size()))
        return 1;
    auto matrix = [](auto* data, size_t cols, size_t rows, Precision precision = Precision::FP32) {
        return Tensor::create(precision, MemoryType::EXTERNAL, cols, rows, 1, 1, data);
    };
    Mapping code_mapping(argv[2]), scale_mapping(argv[3]);
    constexpr size_t group_width = 32;
    const size_t row_width = width * buckets;
    auto code_tensor = matrix(code_mapping.slice(codes_offset, table_rows * width),
                              width, table_rows, Precision::RAW_U8);
    auto scale_tensor = matrix(scale_mapping.slice(scales_offset, table_rows * width / group_width),
                               width / group_width, table_rows, Precision::RAW_U8);
    int32_t saved[3] = {-1, -1, -1};
    int32_t position = 0, count = 0;
    std::vector<int32_t> metadata(2 * ngram + buckets);
    for (size_t i = 0; i < ngram; ++i) {
        metadata[2 * i] = static_cast<int32_t>(hash.multipliers[i]);
        metadata[2 * i + 1] = static_cast<int32_t>(hash.multipliers[i] >> 32);
    }
    std::copy(hash.moduli.begin(), hash.moduli.end(), metadata.begin() + 2 * ngram);
    auto history_tensor = matrix(saved, ngram - 1, 1, Precision::INT32);
    auto position_tensor = matrix(&position, 1, 1, Precision::INT32);
    auto count_tensor = matrix(&count, 1, 1, Precision::INT32);
    auto map_tensor = matrix(hash.token_map.data(), vocab, 1, Precision::INT32);
    auto metadata_tensor = matrix(metadata.data(), metadata.size(), 1, Precision::INT32);
    CPUBackend backend;
    GraphNode lookup;
    lookup.op_type = OpType::ENGRAM_LOOKUP;
    lookup.params.i32 = {int(width), int(heads), int(ngram), int(pad)};
    std::vector<float> decoded(row_width * (tokens + 1));
    auto run_lookup = [&](size_t start, size_t steps, bool padded) {
        position = static_cast<int32_t>(start);
        count = static_cast<int32_t>(steps);
        std::vector<int32_t> input_ids(ids.begin() + start, ids.begin() + start + steps);
        if (padded) input_ids.push_back(-1);
        auto input_tensor = matrix(input_ids.data(), input_ids.size(), 1, Precision::INT32);
        auto output_tensor = matrix(decoded.data(), row_width, input_ids.size());
        backend.dispatch(lookup, {&input_tensor, &history_tensor, &position_tensor, &count_tensor,
                                  &code_tensor, &scale_tensor, &map_tensor, &metadata_tensor},
                         &output_tensor, nullptr);
        return !backend.dispatch_failed() &&
               std::equal(decoded.begin(), decoded.begin() + steps * row_width,
                          expected_rows.begin() + start * row_width) &&
               (!padded || std::all_of(decoded.begin() + steps * row_width,
                                       decoded.begin() + (steps + 1) * row_width,
                                       [](float value) { return value == 0.f; }));
    };
    if (!run_lookup(0, tokens, false) || !run_lookup(0, 5, true)) return 1;
    for (size_t t = 5; t < tokens; ++t)
        if (!run_lookup(t, 1, false)) return 1;
    std::cout << "Graph Engram prefill, padded prefill, decode continuation and reset match\n";
    const size_t projected = wide + hidden, input_width = buckets * width;
    std::vector<uint8_t> weight(projected * input_width), weight_scales(projected / 32 * input_width / 32);
    if (!read(weight.data(), weight.size()) || !read(weight_scales.data(), weight_scales.size())) return 1;
    auto fp8 = matrix(weight.data(), projected, input_width, Precision::FP8_E4M3);
    fp8.e8m0_scales = weight_scales.data();
    fp8.group_size = 32;
    auto input = matrix(expected_rows.data(), input_width, 1);
    std::vector<float> computed(projected);
    auto result = matrix(computed.data(), projected, 1);
    ThreadPool pool(8);
    kernel_matmul_fp32(input, fp8, result, &pool);
    double projection_error = 0, projection_magnitude = 0;
    for (size_t i = 0; i < projected; ++i) {
        const double reference = projection[i], diff = computed[i] - reference;
        projection_error += diff * diff;
        projection_magnitude += reference * reference;
    }
    std::cout << "Native FP8 projection rel_l2=" << std::sqrt(projection_error / projection_magnitude) << '\n';
    if (!(projection_error / projection_magnitude < 1e-5)) return 1;

    actual.resize(x.size());
    auto tx = matrix(x.data(), wide, tokens), tp = matrix(projection.data(), projected, tokens);
    auto tq = matrix(q.data(), wide, 1), tk = matrix(k.data(), wide, 1);
    auto ty = matrix(actual.data(), wide, tokens);
    GraphNode node;
    node.op_type = OpType::ENGRAM_RESIDUAL;
    node.params.i32 = {int(hidden), int(copies)};
    node.params.f32 = {1e-20f};
    backend.dispatch(node, {&tx, &tp, &tq, &tk}, &ty, &pool);
    if (backend.dispatch_failed()) return 1;
    double error = 0, magnitude = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double reference = expected[i], diff = actual[i] - reference;
        error += diff * diff;
        magnitude += reference * reference;
    }
    std::cout << tokens * buckets << " exact hash IDs and decoded rows; residual rel_l2="
              << std::sqrt(error / magnitude) << '\n';
    if (!(error / magnitude < 1e-8)) return 1;

    std::vector<int> ratios(40);
    std::fill(ratios.begin() + 2, ratios.begin() + 20, 2);
    std::fill(ratios.begin() + 20, ratios.begin() + 37, 1);
    std::vector<mollm::V41AttentionSources> plan;
    if (!mollm::plan_v41_attention(ratios, {2, 8, 14, 20},
                                  {2, 8, 14, 20, 24, 28, 32, 36}, 20, plan) ||
        plan[1].kv != -1 || plan[19].kv != 14 || plan[20].candidate != 20 ||
        plan[37].index != -1 || plan[35].kv != 20 || plan[35].index != 32 ||
        plan[35].candidate != 20) return 1;
    const float scores[] = {1, 2, 9, 8, 0, 99};
    const auto mask = mollm::v41_candidate_mask(scores, 6, 5, 2, 2);
    if (mask != std::vector<uint8_t>({0, 0, 1, 1, 1, 1}) ||
        mollm::v41_select_index_positions(scores, 5, 8, mask.data(), 128) !=
            std::vector<int32_t>({130, 131, 132}) ||
        mollm::v41_select_index_positions(scores, 5, 2, nullptr, 128) !=
            std::vector<int32_t>({130, 131})) return 1;
    const float query[] = {1, 0, 0, -1}, keys[] = {2, 1, -3, -4}, weights[] = {2, -1};
    float index_scores[2] = {};
    if (!mollm::v41_index_scores(query, keys, weights, 2, 2, 2, index_scores) ||
        index_scores[0] != 2.f || index_scores[1] != -2.f) return 1;
    for (size_t ratio : {1, 2}) {
        mollm::V41CompressorState whole, incremental;
        const float kv[] = {3, 4, 0, 2, 1, 2, 6, 8};
        const float gates[] = {0, 1, 2, 0, -1, 3, 0, 0};
        const float norm[] = {1, 1};
        std::vector<float> full, split, tail;
        if (!whole.configure(2, ratio) || !incremental.configure(2, ratio) ||
            !whole.append(0, 4, kv, gates, norm, 1e-20f, full) ||
            !incremental.append(0, 3, kv, gates, norm, 1e-20f, split) ||
            incremental.append(4, 1, kv + 6, gates + 6, norm, 1e-20f, tail) ||
            !incremental.append(3, 1, kv + 6, gates + 6, norm, 1e-20f, tail)) return 1;
        split.insert(split.end(), tail.begin(), tail.end());
        if (split != full || full.size() != 8 / ratio) return 1;
    }
    if (!test_attention_chunks()) return 1;
    std::cout << "Source plan, candidate selection and split attention across ring wrap passed\n";
}
