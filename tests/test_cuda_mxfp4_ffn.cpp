#include "core/bf16.h"
#include "kernels/cpu/matmul/matmul.h"
#include "kernels/cuda/mxfp4.h"
#include "runtime/threading.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <fstream>
#include <vector>

namespace {
void check_cuda(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

template<class T> struct Managed {
    T* data = nullptr;
    explicit Managed(size_t size) {
        check_cuda(cudaMallocManaged(reinterpret_cast<void**>(&data), size * sizeof(T)));
    }
    ~Managed() { cudaFree(data); }
    Managed(const Managed&) = delete;
    Managed& operator=(const Managed&) = delete;
};

Tensor row(float* data, int width) {
    return Tensor::create(Precision::FP32, MemoryType::EXTERNAL, width, 1, 1, 1, data);
}

Tensor matrix(const mollm_cuda::Mxfp4Matrix& matrix, int rows, int inner) {
    auto t = Tensor::create(Precision::MXFP4, MemoryType::EXTERNAL, rows, inner, 1, 1,
                            const_cast<uint8_t*>(matrix.codes));
    t.e8m0_scales = matrix.scales;
    t.group_size = 32;
    return t;
}

bool check(int hidden, int intermediate, int count, float limit, bool zeros, bool separate = false) {
    using namespace mollm_cuda;
    const size_t elements = size_t(3) * hidden * intermediate;
    const size_t gate_elements = size_t(2) * hidden * intermediate;
    Managed<uint8_t> codes(count * elements / 2), scales(count * elements / 32);
    const int input_rows = separate ? count : 1;
    Managed<float> input(size_t(input_rows) * hidden), output(size_t(count) * hidden + 1);
    Managed<uint8_t> scratch(mxfp4_ffn_scratch_bytes(hidden, intermediate, count, separate));
    std::mt19937 rng(9271);
    for (size_t i = 0; i < count * elements / 2; ++i) codes.data[i] = uint8_t(rng());
    for (size_t i = 0; i < count * elements / 32; ++i) scales.data[i] = 117 + rng() % 8;
    for (int i = 0; i < hidden * input_rows; ++i) {
        input.data[i] = zeros ? 0.0f : float(int(rng() % 4097) - 2048) / 128.f;
        if (i < 32) input.data[i] = 0;
    }
    output.data[size_t(count) * hidden] = -9271;
    ThreadPool pool(2);
    Mxfp4Jobs jobs{};
    std::vector<Tensor> xs(count, row(input.data, hidden)), gates, gate_rows, downs, mids, outs;
    std::vector<float> gu(size_t(count) * 2 * intermediate), mid(size_t(count) * intermediate);
    std::vector<float> expected(size_t(count) * hidden);
    for (int e = 0; e < count; ++e) {
        if (separate) xs[e] = row(input.data + size_t(e) * hidden, hidden);
        uint8_t* w = codes.data + e * elements / 2;
        uint8_t* s = scales.data + e * elements / 32;
        jobs.experts[e] = {{w, s}, {w + gate_elements / 2, s + gate_elements / 32},
                           e == 1 ? 0.f : .31f + e * .07f};
        gates.push_back(matrix(jobs.experts[e].gate_up, 2 * intermediate, hidden));
        downs.push_back(matrix(jobs.experts[e].down, hidden, intermediate));
        gate_rows.push_back(row(gu.data() + size_t(e) * 2 * intermediate, 2 * intermediate));
        mids.push_back(row(mid.data() + size_t(e) * intermediate, intermediate));
        outs.push_back(row(expected.data() + size_t(e) * hidden, hidden));
    }
    if (!kernel_matmul_mxfp4_gemv_batch(xs, gates, gate_rows, &pool)) return false;
    for (int e = 0; e < count; ++e) {
        for (int i = 0; i < intermediate; ++i) {
            float g = mollm_round_to_bf16(gate_rows[e].ptr<float>()[i]);
            float u = mollm_round_to_bf16(gate_rows[e].ptr<float>()[i + intermediate]);
            if (limit > 0) {
                g = std::min(g, limit);
                u = std::clamp(u, -limit, limit);
            }
            mids[e].ptr<float>()[i] = mollm_round_to_bf16(
                (g * (1.f / (1.f + std::exp(-g)))) * u * jobs.experts[e].down_input_weight);
        }
    }
    if (!kernel_matmul_mxfp4_gemv_batch(mids, downs, outs, &pool)) return false;
    check_cuda(launch_mxfp4_ffn(jobs, count, input.data, hidden, intermediate,
                                 limit, scratch.data, output.data, cudaStreamPerThread, separate));
    check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
    for (size_t i = 0; i < expected.size(); ++i) {
        const float reference = mollm_round_to_bf16(expected[i]);
        if (output.data[i] != reference) {
            std::fprintf(stderr, "H=%d I=%d batch=%d output[%zu] %.9g, CPU %.9g\n",
                         hidden, intermediate, count, i, output.data[i], reference);
            return false;
        }
    }
    return output.data[expected.size()] == -9271;
}
bool check_v41_compact() {
    using namespace mollm_cuda;
    constexpr int hidden = 5120, intermediate = 2304;
    constexpr size_t elements = size_t(hidden) * intermediate;
    constexpr size_t gate_scale_count = 2 * elements / 32;
    constexpr size_t scale_count = 3 * elements / 32;
    constexpr auto scale = Mxfp4ActivationScale::Group32;
    const auto stream = cudaStreamPerThread;
    Managed<uint8_t> codes(3 * elements / 2), scales(scale_count), unaligned_scales(scale_count + 1);
    Managed<uint32_t> compact(mxfp4_v41_gate_scale_words + mxfp4_v41_down_scale_words);
    Managed<uint32_t> compact_from_unaligned(mxfp4_v41_gate_scale_words + mxfp4_v41_down_scale_words);
    Managed<uint8_t> scratch(mxfp4_ffn_scratch_bytes(hidden, intermediate, 1, false, scale));
    Managed<float> input(hidden), raw_output(hidden), compact_output(hidden);
    std::mt19937 rng(9271);
    for (size_t i = 0; i < 3 * elements / 2; ++i) codes.data[i] = uint8_t(rng());
    for (size_t i = 0; i < scale_count; ++i) scales.data[i] = 120 + (rng() & 1u);
    for (int i = 0; i < hidden; ++i) input.data[i] = float(int(rng() % 1025) - 512) / 1024.f;
    // Force raw scale fallback in both matrices, including the last down group's partial warp.
    scales.data[hidden / 32 - 1] = 119;
    scales.data[scale_count - 1] = 122;
    std::memcpy(unaligned_scales.data + 1, scales.data, scale_count);
    Mxfp4Jobs jobs{{{{codes.data, scales.data}, {codes.data + elements, scales.data + gate_scale_count}, .31f}}};
    check_cuda(launch_mxfp4_ffn(jobs, 1, input.data, hidden, intermediate, 10.f,
                                scratch.data, raw_output.data, stream, false, scale));
    Mxfp4ScalePackJobs pack{{{jobs.experts[0].gate_up.scales, jobs.experts[0].down.scales, compact.data}}};
    check_cuda(pack_mxfp4_v41_scales(pack, 1, stream));
    pack.experts[0] = {unaligned_scales.data + 1, unaligned_scales.data + 1 + gate_scale_count,
                       compact_from_unaligned.data};
    check_cuda(pack_mxfp4_v41_scales(pack, 1, stream));
    jobs.experts[0].gate_up.compact_scales = compact.data;
    jobs.experts[0].down.compact_scales = compact.data + mxfp4_v41_gate_scale_words;
    check_cuda(launch_mxfp4_ffn(jobs, 1, input.data, hidden, intermediate, 10.f,
                                scratch.data, compact_output.data, stream, false, scale));
    check_cuda(cudaStreamSynchronize(stream));
    constexpr size_t compact_bytes = (mxfp4_v41_gate_scale_words + mxfp4_v41_down_scale_words) * sizeof(uint32_t);
    if (std::memcmp(compact.data, compact_from_unaligned.data, compact_bytes) != 0) {
        std::fprintf(stderr, "V4.1 compact scales differ between aligned and unaligned inputs\n");
        return false;
    }
    if (std::memcmp(raw_output.data, compact_output.data, hidden * sizeof(float)) != 0) {
        std::fprintf(stderr, "V4.1 compact scales changed the Group32 FFN result\n");
        return false;
    }
    constexpr int tokens = Mxfp4V41Batch::max_tokens;
    Managed<float> inputs(tokens * hidden), serial(tokens * hidden), grouped(tokens * hidden);
    Managed<uint8_t> batch_scratch(mxfp4_v41_batch_scratch(tokens, 1));
    Mxfp4Jobs rows[tokens];
    for (int token = 0; token < tokens; ++token) {
        rows[token] = jobs;
        auto* x = inputs.data + token * hidden;
        for (int i = 0; i < hidden; ++i)
            x[i] = float((i * (5 + 2 * token) + token * 107) % 1021 - 510) / 1024.f;
        rows[token].experts[0].down_input_weight = token == 0 ? 0.f : .2f * token;
    }
    for (int token = 0; token < tokens; ++token)
        check_cuda(launch_mxfp4_ffn(rows[token], 1, inputs.data + token * hidden, hidden, intermediate, 10.f,
                                    scratch.data, serial.data + token * hidden, stream, false, scale));
    Mxfp4V41Batch batch;
    if (!plan_mxfp4_v41_batch(rows, 3, 1, batch) || batch.counts[1] != 1 || batch.counts[0] != 1)
        return false;
    check_cuda(launch_mxfp4_v41_batch(batch, inputs.data, 10.f, batch_scratch.data, grouped.data, stream));
    check_cuda(cudaStreamSynchronize(stream));
    if (std::memcmp(serial.data, grouped.data, 3 * hidden * sizeof(float)) != 0) {
        std::fprintf(stderr, "V4.1 paired expert batch changed the routed FFN result\n");
        return false;
    }
    int device = 0, shared_limit = 0;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    constexpr int gate_shared_per_token = 160 * 112;
    for (int width = 3; width <= tokens; ++width) {
        const int max_group = std::min(width, Mxfp4RouteGroup::max_slots);
        if (!plan_mxfp4_v41_batch(rows, width, 1, batch, max_group)) return false;
        if (width <= max_group && shared_limit >= width * gate_shared_per_token &&
            batch.counts[width - 1] != 1) return false;
        if (width == 6 && shared_limit >= 3 * gate_shared_per_token && batch.counts[2] != 2)
            return false;
        check_cuda(launch_mxfp4_v41_batch(batch, inputs.data, 10.f, batch_scratch.data, grouped.data, stream));
        check_cuda(cudaStreamSynchronize(stream));
        if (std::memcmp(serial.data, grouped.data, width * hidden * sizeof(float)) != 0) {
            std::fprintf(stderr, "V4.1 grouped expert batch changed the routed FFN result at width %d\n", width);
            return false;
        }
    }

    // A late expert can fill non-adjacent routes in several rows. Inactive
    // slots must survive every launch, including a single unshared tail.
    constexpr int routes = 2 * tokens;
    Managed<float> partial(routes * hidden);
    Managed<uint8_t> subset_scratch(mxfp4_v41_batch_scratch(tokens, 2));
    std::fill_n(partial.data, routes * hidden, -123.f);
    if (plan_mxfp4_v41_subset(rows, tokens, 2, 0, batch) ||
        plan_mxfp4_v41_subset(rows, tokens, 2, 1ULL << routes, batch)) return false;
    uint64_t filled = 0;
    for (uint64_t mask : {0x999ULL, 0x266ULL, 0x400ULL}) {
        Mxfp4Jobs sparse[tokens]{};
        for (int slot = 0; slot < routes; ++slot)
            if (mask & (1ULL << slot))
                sparse[slot / 2].experts[slot % 2] = rows[slot / 2].experts[0];
        if (!plan_mxfp4_v41_subset(sparse, tokens, 2, mask, batch)) return false;
        check_cuda(launch_mxfp4_v41_batch(batch, inputs.data, 10.f, subset_scratch.data, partial.data, stream));
        check_cuda(cudaStreamSynchronize(stream));
        filled |= mask;
        for (int slot = 0; slot < routes; ++slot) {
            const float* result = partial.data + slot * hidden;
            if (filled & (1ULL << slot)) {
                if (std::memcmp(result, serial.data + (slot / 2) * hidden, hidden * sizeof(float))) return false;
            } else if (!std::all_of(result, result + hidden, [](float v) { return v == -123.f; })) {
                return false;
            }
        }
    }

    // Prefill reads the package scales directly. Test full groups, both
    // kinds of short tail, and a nonzero output offset inside each launch.
    constexpr int prefill_rows = mxfp4_v41_expert_rows_capacity;
    Managed<float> prefill_input(prefill_rows * hidden), expected(prefill_rows * hidden);
    Managed<float> prefill_output(prefill_rows * hidden + 1);
    Managed<uint8_t> prefill_scratch(mxfp4_v41_expert_rows_scratch(prefill_rows));
    float weights[prefill_rows];
    auto raw_expert = jobs.experts[0];
    raw_expert.gate_up.compact_scales = raw_expert.down.compact_scales = nullptr;
    for (int token = 0; token < prefill_rows; ++token) {
        weights[token] = token % 4 ? .05f * token : 0.f;
        auto* x = prefill_input.data + token * hidden;
        for (int i = 0; i < hidden; ++i)
            x[i] = float((i * (5 + 2 * token) + token * 107) % 1021 - 510) / 1024.f;
    }
    for (int base = 0; base < prefill_rows; base += Mxfp4Jobs::capacity) {
        const int count = std::min(Mxfp4Jobs::capacity, prefill_rows - base);
        Mxfp4Jobs independent{};
        for (int i = 0; i < count; ++i) {
            independent.experts[i] = raw_expert;
            independent.experts[i].down_input_weight = weights[base + i];
        }
        check_cuda(launch_mxfp4_ffn(independent, count, prefill_input.data + base * hidden,
            hidden, intermediate, 10.f, prefill_scratch.data, expected.data + base * hidden,
            stream, true, scale));
    }
    check_cuda(cudaStreamSynchronize(stream));
    for (int width : {1, 2, 3, 5, 6, 7, prefill_rows}) {
        const size_t end = size_t(width) * hidden;
        for (const auto* expert : {&raw_expert, &jobs.experts[0]}) {
            prefill_output.data[end] = -9271;
            check_cuda(launch_mxfp4_v41_expert_rows(*expert, width, weights, prefill_input.data,
                10.f, prefill_scratch.data, prefill_output.data, stream));
            check_cuda(cudaStreamSynchronize(stream));
            if (std::memcmp(expected.data, prefill_output.data, end * sizeof(float)) != 0 ||
                prefill_output.data[end] != -9271) {
                std::fprintf(stderr, "V4.1 grouped prefill differs at width %d\n", width);
                return false;
            }
        }
    }
    // Noncontiguous routes share one quantized input across all launches.
    // An expert may arrive in any order and must leave other routes untouched.
    Managed<uint8_t> packed_input(mxfp4_v41_prefill_input_bytes(prefill_rows));
    Managed<float> routed(2 * prefill_rows * hidden);
    std::fill_n(routed.data, 2 * prefill_rows * hidden, -9271.f);
    int slots[prefill_rows];
    float permuted[prefill_rows];
    for (int i = 0; i < prefill_rows; ++i) {
        const int token = (7 * i + 3) % prefill_rows;
        slots[i] = 2 * token + token % 2;
        permuted[i] = weights[token];
    }
    check_cuda(prepare_mxfp4_v41_prefill(prefill_input.data, prefill_rows, packed_input.data, stream));
    for (int base = 0; base < prefill_rows; base += 7)
        check_cuda(launch_mxfp4_v41_prefill_rows(raw_expert, std::min(7, prefill_rows - base),
            permuted + base, slots + base, 2, packed_input.data, 10.f, prefill_scratch.data,
            routed.data, stream));
    check_cuda(cudaStreamSynchronize(stream));
    for (int t = 0; t < prefill_rows; ++t) {
        const float* row = routed.data + (2 * t + t % 2) * hidden;
        const float* untouched = routed.data + (2 * t + 1 - t % 2) * hidden;
        if (std::memcmp(expected.data + t * hidden, row, hidden * sizeof(float)) ||
            !std::all_of(untouched, untouched + hidden, [](float x) { return x == -9271.f; }))
            return false;
    }
    return true;
}

// Optional real-weight fixture produced by bench/deepseek_v41/reference.py.
bool check_v41(const char* path) {
    using namespace mollm_cuda;
    constexpr int hidden = 5120, intermediate = 2304;
    constexpr size_t elements = size_t(hidden) * intermediate;
    Managed<uint8_t> gate_up(elements), gate_scales(2 * elements / 32);
    Managed<uint8_t> down(elements / 2), down_scales(elements / 32);
    Managed<float> input(hidden), output(hidden), expected(hidden);
    Managed<uint8_t> scratch(mxfp4_ffn_scratch_bytes(hidden, intermediate, 1, false,
                                                   Mxfp4ActivationScale::Group32));
    std::ifstream file(path, std::ios::binary);
    auto read = [&file](auto* dst, size_t count) {
        return bool(file.read(reinterpret_cast<char*>(dst), count * sizeof(*dst)));
    };
    if (!read(gate_up.data, elements) || !read(gate_scales.data, 2 * elements / 32) ||
        !read(down.data, elements / 2) || !read(down_scales.data, elements / 32) ||
        !read(input.data, hidden) || !read(expected.data, hidden) || file.peek() != EOF) {
        std::fprintf(stderr, "invalid V4.1 expert fixture: %s\n", path);
        return false;
    }
    Mxfp4Jobs jobs{};
    jobs.experts[0] = {{gate_up.data, gate_scales.data}, {down.data, down_scales.data}, .31f};
    for (auto scale : {Mxfp4ActivationScale::Block128, Mxfp4ActivationScale::Group32}) {
        check_cuda(launch_mxfp4_ffn(jobs, 1, input.data, hidden, intermediate, 10.f,
                                    scratch.data, output.data, cudaStreamPerThread, false, scale));
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
        double squared_error = 0, squared_reference = 0, max_error = 0;
        for (int i = 0; i < hidden; ++i) {
            double error = double(output.data[i]) - expected.data[i];
            squared_error += error * error;
            squared_reference += double(expected.data[i]) * expected.data[i];
            max_error = std::max(max_error, std::abs(error));
        }
        const double relative_l2 = std::sqrt(squared_error / squared_reference);
        std::printf("V4.1 expert act block %d: rel_l2=%.6g max_abs=%.6g\n",
                    scale == Mxfp4ActivationScale::Group32 ? 32 : 128, relative_l2, max_error);
        if (scale == Mxfp4ActivationScale::Group32 && !(relative_l2 < 1e-4)) return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    if (argc == 2) return check_v41(argv[1]) ? 0 : 1;
    if (argc != 1) return 1;
    using mollm_cuda::mxfp4_ffn_scratch_bytes;
    if (mxfp4_ffn_scratch_bytes(33, 32, 1) || mxfp4_ffn_scratch_bytes(32, 32, 9))
        return 1;
    return check(96, 160, 5, 3.0f, false, true) && check(96, 160, 3, 0, false) && check(128, 32, 8, 10, true) &&
           check(4224, 96, 1, 2.5f, false) && check(4096, 2048, 2, 10, false) &&
           check_v41_compact() ? 0 : 1;
}
