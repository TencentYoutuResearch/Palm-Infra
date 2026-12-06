#include "kernels/cpu/hyper_connection.h"

#include "core/bf16.h"
#include "runtime/threading.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline float sigmoid(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

bool validate_common(const Tensor& x, const Tensor& fn,
                     const Tensor& scale, const Tensor& base,
                     int hidden_size, int hc_mult, int mix_size) {
    return x.prec == Precision::FP32 && fn.prec == Precision::FP32 &&
           scale.prec == Precision::FP32 && base.prec == Precision::FP32 &&
           x.data && fn.data && scale.data && base.data &&
           hidden_size > 0 && hc_mult > 0 &&
           x.shape[0] == static_cast<int64_t>(hidden_size) * hc_mult &&
           fn.shape[0] == mix_size && fn.shape[1] == x.shape[0] &&
           scale.shape[0] >= (mix_size == hc_mult ? 1 : 3) &&
           base.shape[0] == mix_size;
}

float mean_square(const float* values, int count) {
    float sum = 0.0f;
    for (int index = 0; index < count; ++index)
        sum += values[index] * values[index];
    return sum / static_cast<float>(count);
}

float precise_mean_square(const float* values, int count) {
    double sum = 0.0;
    for (int index = 0; index < count; ++index)
        sum += double(values[index]) * values[index];
    return static_cast<float>(sum / count);
}

void reduce_hidden(const float* wide, const float* coefficients,
                   float* output, int hidden_size, int hc_mult) {
    for (int dim = 0; dim < hidden_size; ++dim) {
        float sum = 0.0f;
        for (int h = 0; h < hc_mult; ++h) {
            sum += coefficients[h] *
                   wide[static_cast<size_t>(h) * hidden_size + dim];
        }
        output[dim] = mollm_round_to_bf16(sum);
    }
}

void project_hc(const Tensor& x, const Tensor& fn, float* output,
                int rows, ThreadPool* pool, bool vector_decode = false,
                bool precise_reduction = false) {
    const int tokens = static_cast<int>(x.shape[1]);
    const int width = static_cast<int>(x.shape[0]);
    const int x_stride = static_cast<int>(x.stride[1] / sizeof(float));
    const float* x_data = x.ptr<float>();
    const float* weight_data = fn.ptr<float>();
    auto project_rows = [&](int token, int row_begin, int row_end) {
        const float* token_x =
            x_data + static_cast<size_t>(token) * x_stride;
        float* token_output =
            output + static_cast<size_t>(token) * rows;
        for (int row = row_begin; row < row_end; ++row) {
            const float* weight =
                weight_data + static_cast<size_t>(row) * width;
            if (precise_reduction) {
                double sum = 0.0;
                for (int index = 0; index < width; ++index)
                    sum += double(token_x[index]) * weight[index];
                token_output[row] = static_cast<float>(sum);
                continue;
            }
            float sum = 0.0f;
#if defined(__aarch64__)
            if (vector_decode && tokens == 1) {
                // FP32 iHC decode: eight independent FMA lanes shorten the
                // reduction chain. This intentionally changes rounding order.
                float32x4_t sum0 = vdupq_n_f32(0.0f);
                float32x4_t sum1 = vdupq_n_f32(0.0f);
                int index = 0;
                for (; index + 8 <= width; index += 8) {
                    sum0 = vfmaq_f32(sum0, vld1q_f32(token_x + index),
                                    vld1q_f32(weight + index));
                    sum1 = vfmaq_f32(sum1, vld1q_f32(token_x + index + 4),
                                    vld1q_f32(weight + index + 4));
                }
                sum = vaddvq_f32(vaddq_f32(sum0, sum1));
                for (; index < width; ++index)
                    sum += token_x[index] * weight[index];
            } else
#endif
            {
                // Other HC paths retain their original scalar reduction.
                for (int index = 0; index < width; ++index)
                    sum += token_x[index] * weight[index];
            }
            token_output[row] = sum;
        }
    };
    if (tokens == 1 && pool && pool->num_threads() > 1 && rows > 1) {
        const int grain =
            std::max(1, (rows + pool->num_threads() - 1) /
                            pool->num_threads());
        pool->parallel_for(
            0, rows, grain,
            [&](int, int begin, int end) {
                project_rows(0, begin, end);
            });
    } else if (tokens > 1 && pool && pool->num_threads() > 1) {
        pool->parallel_for(
            0, tokens, 1,
            [&](int, int begin, int end) {
                for (int token = begin; token < end; ++token)
                    project_rows(token, 0, rows);
            });
    } else {
        for (int token = 0; token < tokens; ++token)
            project_rows(token, 0, rows);
    }
}

void parallel_tokens(int tokens, ThreadPool* pool,
                     const std::function<void(int, int)>& run) {
    if (pool && pool->num_threads() > 1 && tokens > 1) {
        pool->parallel_for(
            0, tokens, 1,
            [&](int, int begin, int end) { run(begin, end); });
    } else {
        run(0, tokens);
    }
}

} // namespace

bool kernel_hc_pre(const Tensor& x, const Tensor& fn, const Tensor& scale,
                   const Tensor& base, Tensor& packed, int hidden_size,
                   int hc_mult, int sinkhorn_iters, float norm_eps,
                   float sinkhorn_eps, ThreadPool* thread_pool,
                   bool carry_pre_mix, const Tensor* previous) {
    const int mix_size = (2 + hc_mult) * hc_mult;
    const int packed_size = hidden_size + hc_mult + hc_mult * hc_mult;
    if (!validate_common(
            x, fn, scale, base, hidden_size, hc_mult, mix_size) ||
        packed.prec != Precision::FP32 || !packed.data ||
        packed.shape[0] != packed_size + (carry_pre_mix ? hc_mult : 0) ||
        packed.shape[1] != x.shape[1] || sinkhorn_iters <= 0) {
        std::fprintf(stderr, "HC_PRE: invalid tensor shape or precision\n");
        return false;
    }
    if (previous && (!carry_pre_mix || previous->prec != Precision::FP32 ||
                     !previous->data || previous->shape[0] != packed_size + hc_mult ||
                     previous->shape[1] != x.shape[1])) return false;
    const int tokens = static_cast<int>(x.shape[1]);
    const int wide = hidden_size * hc_mult;
    const float* x_data = x.ptr<float>();
    const float* scale_data = scale.ptr<float>();
    const float* base_data = base.ptr<float>();
    float* output = packed.ptr<float>();
    const int x_stride = static_cast<int>(x.stride[1] / sizeof(float));
    const int out_stride =
        static_cast<int>(packed.stride[1] / sizeof(float));

    // Decode has one token but 24 independent projection rows. Parallelize
    // those rows while retaining each row's original scalar reduction order.
    static thread_local std::vector<float> projected;
    projected.resize(static_cast<size_t>(mix_size) * tokens);
    // V4.1 carries these coefficients into the next sublayer. Avoid a
    // serial FP32 error across the full hc_mult * hidden_size reduction.
    project_hc(x, fn, projected.data(), mix_size, thread_pool, false, carry_pre_mix);
    // Resolve TLS on the caller. Worker lambdas must not look up their own
    // empty thread-local vector.
    float* projected_data = projected.data();

    parallel_tokens(tokens, thread_pool, [&](int begin, int end) {
        std::vector<float> pre(static_cast<size_t>(hc_mult));
        std::vector<float> combination(
            static_cast<size_t>(hc_mult) * hc_mult);
        std::vector<float> row_sums(static_cast<size_t>(hc_mult));
        std::vector<float> col_sums(static_cast<size_t>(hc_mult));
        for (int token = begin; token < end; ++token) {
            const float* token_x =
                x_data + static_cast<size_t>(token) * x_stride;
            const float variance = carry_pre_mix ? precise_mean_square(token_x, wide)
                                                 : mean_square(token_x, wide);
            const float rsqrt = 1.0f / std::sqrt(variance + norm_eps);
            float* mixes =
                projected_data + static_cast<size_t>(token) * mix_size;
            for (int row = 0; row < mix_size; ++row)
                mixes[row] *= rsqrt;

            float* token_out =
                output + static_cast<size_t>(token) * out_stride;
            float* post_out = token_out + hidden_size;
            float* comb_out = post_out + hc_mult;
            for (int h = 0; h < hc_mult; ++h) {
                pre[h] = sigmoid(
                    mixes[h] * scale_data[0] + base_data[h]) +
                    sinkhorn_eps;
                post_out[h] = 2.0f * sigmoid(
                    mixes[hc_mult + h] * scale_data[1] +
                    base_data[hc_mult + h]);
            }
            for (int row = 0; row < hc_mult; ++row) {
                float maximum = -INFINITY;
                for (int col = 0; col < hc_mult; ++col) {
                    const int index =
                        2 * hc_mult + row * hc_mult + col;
                    const float value =
                        mixes[index] * scale_data[2] + base_data[index];
                    combination[row * hc_mult + col] = value;
                    maximum = std::max(maximum, value);
                }
                float sum = 0.0f;
                for (int col = 0; col < hc_mult; ++col) {
                    float& value = combination[row * hc_mult + col];
                    value = std::exp(value - maximum);
                    sum += value;
                }
                for (int col = 0; col < hc_mult; ++col)
                    combination[row * hc_mult + col] =
                        combination[row * hc_mult + col] / sum +
                        sinkhorn_eps;
            }
            for (int iteration = 0; iteration < sinkhorn_iters; ++iteration) {
                if (iteration != 0) {
                    std::fill(row_sums.begin(), row_sums.end(), 0.0f);
                    for (int row = 0; row < hc_mult; ++row) {
                        for (int col = 0; col < hc_mult; ++col)
                            row_sums[row] +=
                                combination[row * hc_mult + col];
                    }
                    for (int row = 0; row < hc_mult; ++row) {
                        for (int col = 0; col < hc_mult; ++col)
                            combination[row * hc_mult + col] /=
                                row_sums[row] + sinkhorn_eps;
                    }
                }
                std::fill(col_sums.begin(), col_sums.end(), 0.0f);
                for (int row = 0; row < hc_mult; ++row) {
                    for (int col = 0; col < hc_mult; ++col)
                        col_sums[col] +=
                            combination[row * hc_mult + col];
                }
                for (int row = 0; row < hc_mult; ++row) {
                    for (int col = 0; col < hc_mult; ++col)
                        combination[row * hc_mult + col] /=
                            col_sums[col] + sinkhorn_eps;
                }
            }
            // Official DeepSeek-V4 returns HC-pre's reduced state in the
            // original BF16 activation dtype.
            if (carry_pre_mix) {
                std::copy(pre.begin(), pre.end(), token_out + packed_size);
                if (previous) {
                    const auto* coefficients = previous->ptr<float>() +
                        size_t(token) * (previous->stride[1] / sizeof(float)) + packed_size;
                    reduce_hidden(token_x, coefficients, token_out, hidden_size, hc_mult);
                } else {
                    std::copy_n(token_x, hidden_size, token_out);
                    mollm_round_to_bf16(token_out, hidden_size);
                }
            } else {
                reduce_hidden(token_x, pre.data(), token_out, hidden_size, hc_mult);
            }
            std::copy(combination.begin(), combination.end(), comb_out);
        }
    });
    return true;
}

bool kernel_hc_post(const Tensor& branch, const Tensor& residual,
                    const Tensor& packed, Tensor& output, int hidden_size,
                    int hc_mult, ThreadPool* thread_pool, bool carry_pre_mix) {
    const int packed_size = hidden_size + hc_mult + hc_mult * hc_mult;
    if (branch.prec != Precision::FP32 ||
        residual.prec != Precision::FP32 ||
        packed.prec != Precision::FP32 ||
        output.prec != Precision::FP32 || !branch.data || !residual.data ||
        !packed.data || !output.data || hidden_size <= 0 || hc_mult <= 0 ||
        branch.shape[0] != hidden_size ||
        residual.shape[0] != static_cast<int64_t>(hidden_size) * hc_mult ||
        packed.shape[0] != packed_size + (carry_pre_mix ? hc_mult : 0) ||
        output.shape[0] != residual.shape[0] ||
        branch.shape[1] != residual.shape[1] ||
        packed.shape[1] != residual.shape[1] ||
        output.shape[1] != residual.shape[1]) {
        std::fprintf(stderr, "HC_POST: invalid tensor shape or precision\n");
        return false;
    }
    const int tokens = static_cast<int>(output.shape[1]);
    const int branch_stride =
        static_cast<int>(branch.stride[1] / sizeof(float));
    const int residual_stride =
        static_cast<int>(residual.stride[1] / sizeof(float));
    const int packed_stride =
        static_cast<int>(packed.stride[1] / sizeof(float));
    const int output_stride =
        static_cast<int>(output.stride[1] / sizeof(float));
    parallel_tokens(tokens, thread_pool, [&](int begin, int end) {
        for (int token = begin; token < end; ++token) {
            const float* branch_row =
                branch.ptr<float>() + static_cast<size_t>(token) *
                                          branch_stride;
            const float* residual_row =
                residual.ptr<float>() + static_cast<size_t>(token) *
                                            residual_stride;
            const float* post =
                packed.ptr<float>() + static_cast<size_t>(token) *
                                          packed_stride +
                hidden_size;
            const float* combination = post + hc_mult;
            float* output_row =
                output.ptr<float>() + static_cast<size_t>(token) *
                                          output_stride;
            for (int out_h = 0; out_h < hc_mult; ++out_h) {
                for (int dim = 0; dim < hidden_size; ++dim) {
                    float residual_sum = 0.0f;
                    for (int in_h = 0; in_h < hc_mult; ++in_h) {
                        residual_sum +=
                            combination[in_h * hc_mult + out_h] *
                            residual_row[in_h * hidden_size + dim];
                    }
                    const float value =
                        post[out_h] * branch_row[dim] + residual_sum;
                    // HC-post also casts the wide residual state back to the
                    // branch activation dtype (BF16 in the official runtime).
                    output_row[out_h * hidden_size + dim] =
                        mollm_round_to_bf16(value);
                }
            }
        }
    });
    return true;
}

bool kernel_hc_collapse(const Tensor& x, const Tensor& packed, Tensor& output,
                        int hidden_size, int hc_mult, ThreadPool* pool) {
    if (hidden_size <= 0 || hc_mult <= 0 || x.prec != Precision::FP32 ||
        packed.prec != Precision::FP32 || output.prec != Precision::FP32 ||
        !x.data || !packed.data || !output.data ||
        x.shape[0] != int64_t(hidden_size) * hc_mult || output.shape[0] != hidden_size ||
        x.shape[1] != output.shape[1] || x.shape[1] != packed.shape[1]) return false;
    const int64_t offset = int64_t(hidden_size) + hc_mult + int64_t(hc_mult) * hc_mult;
    if (packed.shape[0] != offset + hc_mult) return false;
    parallel_tokens(static_cast<int>(x.shape[1]), pool, [&](int begin, int end) {
        for (int t = begin; t < end; ++t) {
            const size_t row = static_cast<size_t>(t);
            reduce_hidden(x.ptr<float>() + row * (x.stride[1] / sizeof(float)),
                          packed.ptr<float>() + row * (packed.stride[1] / sizeof(float)) + offset,
                          output.ptr<float>() + row * (output.stride[1] / sizeof(float)),
                          hidden_size, hc_mult);
        }
    });
    return true;
}

bool kernel_hc_head(const Tensor& x, const Tensor& fn, const Tensor& scale,
                    const Tensor& base, Tensor& output, int hidden_size,
                    int hc_mult, float norm_eps, float hc_eps,
                    ThreadPool* thread_pool) {
    if (!validate_common(
            x, fn, scale, base, hidden_size, hc_mult, hc_mult) ||
        output.prec != Precision::FP32 || !output.data ||
        output.shape[0] != hidden_size || output.shape[1] != x.shape[1]) {
        std::fprintf(stderr, "HC_HEAD: invalid tensor shape or precision\n");
        return false;
    }
    const int tokens = static_cast<int>(x.shape[1]);
    const int wide = hidden_size * hc_mult;
    const int x_stride = static_cast<int>(x.stride[1] / sizeof(float));
    const int output_stride =
        static_cast<int>(output.stride[1] / sizeof(float));
    static thread_local std::vector<float> projected;
    projected.resize(static_cast<size_t>(hc_mult) * tokens);
    project_hc(x, fn, projected.data(), hc_mult, thread_pool);
    const float* projected_data = projected.data();

    parallel_tokens(tokens, thread_pool, [&](int begin, int end) {
        std::vector<float> pre(static_cast<size_t>(hc_mult));
        for (int token = begin; token < end; ++token) {
            const float* token_x =
                x.ptr<float>() + static_cast<size_t>(token) * x_stride;
            const float rsqrt = 1.0f / std::sqrt(
                mean_square(token_x, wide) + norm_eps);
            const float* token_projected =
                projected_data + static_cast<size_t>(token) * hc_mult;
            for (int h = 0; h < hc_mult; ++h) {
                pre[h] = sigmoid(
                    token_projected[h] * rsqrt *
                        scale.ptr<float>()[0] +
                    base.ptr<float>()[h]) + hc_eps;
            }
            float* output_row =
                output.ptr<float>() + static_cast<size_t>(token) *
                                          output_stride;
            reduce_hidden(
                token_x, pre.data(), output_row, hidden_size, hc_mult);
        }
    });
    return true;
}

// ---------------------------------------------------------------------------
// Hy4 identity Hyper-Connections
// ---------------------------------------------------------------------------

namespace {

// Shared validation for the Hy4 pre/head projections. `mix_size` is 2*hc for
// HC_PRE_ID and hc for HC_HEAD_ID; `fn` maps the flattened hc*hidden input to
// that many mixing rows.
bool validate_id(const Tensor& x, const Tensor& fn, const Tensor& scale,
                 const Tensor& base, int hidden_size, int hc_mult,
                 int mix_size) {
    return x.prec == Precision::FP32 && fn.prec == Precision::FP32 &&
           scale.prec == Precision::FP32 && base.prec == Precision::FP32 &&
           x.data && fn.data && scale.data && base.data &&
           hidden_size > 0 && hc_mult > 0 &&
           x.shape[0] == static_cast<int64_t>(hidden_size) * hc_mult &&
           fn.shape[0] == mix_size && fn.shape[1] == x.shape[0] &&
           // scale holds one scalar per component: pre, and post (or head).
           scale.shape[0] >= (mix_size == hc_mult ? 1 : 2) &&
           base.shape[0] == mix_size;
}

// Hy4 reduces the hc streams with the same weighted sum as DeepSeek-V4, but
// the caller supplies the coefficients and no Sinkhorn normalisation applies.
void reduce_hidden_id(const float* wide, const float* coefficients,
                      float* output, int hidden_size, int hc_mult,
                      bool round_bf16) {
    for (int dim = 0; dim < hidden_size; ++dim) {
        float sum = 0.0f;
        for (int h = 0; h < hc_mult; ++h) {
            sum += coefficients[h] *
                   wide[static_cast<size_t>(h) * hidden_size + dim];
        }
        output[dim] = round_bf16 ? mollm_round_to_bf16(sum) : sum;
    }
}

} // namespace

bool kernel_hc_pre_id(const Tensor& x, const Tensor& fn, const Tensor& scale,
                      const Tensor& base, Tensor& packed, int hidden_size,
                      int hc_mult, float hc_magnitude, float norm_eps,
                      float hc_eps, ThreadPool* thread_pool, bool round_bf16) {
    const int mix_size = 2 * hc_mult;
    const int packed_size = hidden_size + hc_mult;
    if (!validate_id(x, fn, scale, base, hidden_size, hc_mult, mix_size) ||
        packed.prec != Precision::FP32 || !packed.data ||
        packed.shape[0] != packed_size ||
        packed.shape[1] != x.shape[1]) {
        std::fprintf(stderr, "HC_PRE_ID: invalid tensor shape or precision\n");
        return false;
    }
    const int tokens = static_cast<int>(x.shape[1]);
    const int wide = hidden_size * hc_mult;
    const float* x_data = x.ptr<float>();
    const float* scale_data = scale.ptr<float>();
    const float* base_data = base.ptr<float>();
    float* output = packed.ptr<float>();
    const int x_stride = static_cast<int>(x.stride[1] / sizeof(float));
    const int out_stride =
        static_cast<int>(packed.stride[1] / sizeof(float));

    static thread_local std::vector<float> projected;
    projected.resize(static_cast<size_t>(mix_size) * tokens);
    project_hc(x, fn, projected.data(), mix_size, thread_pool, !round_bf16);
    // Resolve TLS on the caller; worker lambdas would otherwise see an empty
    // thread-local vector.
    float* projected_data = projected.data();

    parallel_tokens(tokens, thread_pool, [&](int begin, int end) {
        std::vector<float> pre(static_cast<size_t>(hc_mult));
        for (int token = begin; token < end; ++token) {
            const float* token_x =
                x_data + static_cast<size_t>(token) * x_stride;
            const float rsqrt = 1.0f / std::sqrt(
                mean_square(token_x, wide) + norm_eps);
            float* mixes =
                projected_data + static_cast<size_t>(token) * mix_size;
            for (int row = 0; row < mix_size; ++row)
                mixes[row] *= rsqrt;

            float* token_out =
                output + static_cast<size_t>(token) * out_stride;
            float* post_out = token_out + hidden_size;
            for (int h = 0; h < hc_mult; ++h) {
                // pre gate selects the reduced stream.
                pre[h] = sigmoid(
                    mixes[h] * scale_data[0] + base_data[h]) + hc_eps;
                // post gate is scaled by hc_magnitude.
                post_out[h] = hc_magnitude * sigmoid(
                    mixes[hc_mult + h] * scale_data[1] +
                    base_data[hc_mult + h]) + hc_eps;
            }
            reduce_hidden_id(
                token_x, pre.data(), token_out, hidden_size, hc_mult, round_bf16);
        }
    });
    return true;
}

bool kernel_hc_post_id(const Tensor& branch, const Tensor& residual,
                       const Tensor& packed, Tensor& output, int hidden_size,
                       int hc_mult, ThreadPool* thread_pool, bool round_bf16) {
    const int packed_size = hidden_size + hc_mult;
    if (branch.prec != Precision::FP32 ||
        residual.prec != Precision::FP32 ||
        packed.prec != Precision::FP32 ||
        output.prec != Precision::FP32 || !branch.data || !residual.data ||
        !packed.data || !output.data || hidden_size <= 0 || hc_mult <= 0 ||
        branch.shape[0] != hidden_size ||
        residual.shape[0] != static_cast<int64_t>(hidden_size) * hc_mult ||
        packed.shape[0] != packed_size ||
        output.shape[0] != residual.shape[0] ||
        branch.shape[1] != residual.shape[1] ||
        packed.shape[1] != residual.shape[1] ||
        output.shape[1] != residual.shape[1]) {
        std::fprintf(stderr, "HC_POST_ID: invalid tensor shape or precision\n");
        return false;
    }
    const int tokens = static_cast<int>(output.shape[1]);
    const int branch_stride =
        static_cast<int>(branch.stride[1] / sizeof(float));
    const int residual_stride =
        static_cast<int>(residual.stride[1] / sizeof(float));
    const int packed_stride =
        static_cast<int>(packed.stride[1] / sizeof(float));
    const int output_stride =
        static_cast<int>(output.stride[1] / sizeof(float));
    parallel_tokens(tokens, thread_pool, [&](int begin, int end) {
        for (int token = begin; token < end; ++token) {
            const float* branch_row =
                branch.ptr<float>() + static_cast<size_t>(token) *
                                          branch_stride;
            const float* residual_row =
                residual.ptr<float>() + static_cast<size_t>(token) *
                                            residual_stride;
            const float* post =
                packed.ptr<float>() + static_cast<size_t>(token) *
                                          packed_stride +
                hidden_size;
            float* output_row =
                output.ptr<float>() + static_cast<size_t>(token) *
                                          output_stride;
            for (int h = 0; h < hc_mult; ++h) {
                const float gate = post[h];
                const float* residual_stream = residual_row + h * hidden_size;
                float* output_stream = output_row + h * hidden_size;
                for (int dim = 0; dim < hidden_size; ++dim) {
                    // No cross-stream mixing: each output stream is the gate
                    // applied to the branch update plus its own residual.
                    const float value =
                        gate * branch_row[dim] + residual_stream[dim];
                    output_stream[dim] =
                        round_bf16 ? mollm_round_to_bf16(value) : value;
                }
            }
        }
    });
    return true;
}

bool kernel_hc_head_id(const Tensor& x, const Tensor& fn, const Tensor& scale,
                       const Tensor& base, Tensor& output, int hidden_size,
                       int hc_mult, float norm_eps, float hc_eps,
                       ThreadPool* thread_pool, bool round_bf16) {
    if (!validate_id(x, fn, scale, base, hidden_size, hc_mult, hc_mult) ||
        output.prec != Precision::FP32 || !output.data ||
        output.shape[0] != hidden_size || output.shape[1] != x.shape[1]) {
        std::fprintf(stderr, "HC_HEAD_ID: invalid tensor shape or precision\n");
        return false;
    }
    const int tokens = static_cast<int>(x.shape[1]);
    const int wide = hidden_size * hc_mult;
    const int x_stride = static_cast<int>(x.stride[1] / sizeof(float));
    const int output_stride =
        static_cast<int>(output.stride[1] / sizeof(float));
    static thread_local std::vector<float> projected;
    projected.resize(static_cast<size_t>(hc_mult) * tokens);
    project_hc(x, fn, projected.data(), hc_mult, thread_pool);
    const float* projected_data = projected.data();

    parallel_tokens(tokens, thread_pool, [&](int begin, int end) {
        std::vector<float> pre(static_cast<size_t>(hc_mult));
        for (int token = begin; token < end; ++token) {
            const float* token_x =
                x.ptr<float>() + static_cast<size_t>(token) * x_stride;
            const float rsqrt = 1.0f / std::sqrt(
                mean_square(token_x, wide) + norm_eps);
            const float* token_projected =
                projected_data + static_cast<size_t>(token) * hc_mult;
            for (int h = 0; h < hc_mult; ++h) {
                pre[h] = sigmoid(
                    token_projected[h] * rsqrt * scale.ptr<float>()[0] +
                    base.ptr<float>()[h]) + hc_eps;
            }
            float* output_row =
                output.ptr<float>() + static_cast<size_t>(token) *
                                          output_stride;
            reduce_hidden_id(
                token_x, pre.data(), output_row, hidden_size, hc_mult, round_bf16);
        }
    });
    return true;
}
