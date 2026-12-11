#include "kernels/cpu/models/deepseek_v41.h"
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include "backends/cpu/backend.h"
#include "graph/stateful_lifetime.h"
#include "backends/cpu/attention_ops.h"
#include "backends/cpu/deepseek_v4_ops.h"
#include "backends/cpu/layout_ops.h"
#include "backends/cpu/matmul_ops.h"
#include "backends/cpu/moe_ops.h"
#include "backends/cpu/normalization_ops.h"
#include "backends/cpu/recurrent_ops.h"
#include "graph/graph.h"
#include "kernels/cpu/elementwise.h"
#include "kernels/cpu/gated_residual.h"
#include "kernels/cpu/hyper_connection.h"
#include "kernels/cpu/models/mla_absorbed_attention.h"
#include "kernels/cpu/matmul/matmul.h"
#include "kernels/cpu/ple.h"
#include "kernels/cpu/rope.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

void CPUBackend::begin_execution() {
    matmul_reset_activation_cache();
}

uint64_t CPUBackend::independent_stateful_mutable_inputs(const GraphNode& node) const {
    if (node.op_type == OpType::SDPA && node.inputs.size() >= 4) {
        if (graph_params::get_i32(node.params, 0, 2) != 2) return 0;
        if (node.inputs.size() >= 6) return (uint64_t(1) << 4) | (uint64_t(1) << 5);
    }
    const auto shared = mollm::detail::shared_stateful_inputs(node);
    return shared != UINT64_MAX ? shared : Backend::independent_stateful_mutable_inputs(node);
}

int CPUBackend::independent_stateful_mutable_input(const GraphNode& node) const {
    if (node.op_type == OpType::SHORTCONV && node.inputs.size() == 3) return 2;
    if (node.op_type == OpType::GATED_DELTANET_PREFILL && node.inputs.size() == 8) return 7;
    return -1;
}

// ---------------------------------------------------------------------------
// CPUBackend::dispatch — CPU graph dispatcher.
//
// Routes OpType to the appropriate kernel. This is the only dispatch
// entry point for CPU; future NPU backend will have its own dispatch().
// ---------------------------------------------------------------------------

void CPUBackend::dispatch(const GraphNode& node,
                          const std::vector<const Tensor*>& inputs,
                          Tensor* output, ThreadPool* thread_pool) {
    const OpType op = node.op_type;
    const OpParams& params = node.params;
    auto reject = [&] {
        dispatch_failed_ = true;
    };
    auto has_inputs = [&](size_t count) {
        return inputs.size() >= count &&
               std::all_of(
                   inputs.begin(), inputs.begin() + count,
                   [](const Tensor* input) { return input != nullptr; });
    };
    switch (op) {
    case OpType::INPUT:
    case OpType::CONSTANT:
    case OpType::RESHAPE:
    case OpType::CONCAT:
    case OpType::SLICE:
    case OpType::TILE:
    case OpType::PERMUTE:
    case OpType::CONTIGUOUS:
        dispatch_cpu_layout(node, inputs, output);
        break;

    case OpType::MATMUL:
    case OpType::MATMUL_BATCH:
    case OpType::GEMV_SPARSE_A:
        dispatch_cpu_matmul(node, inputs, output, thread_pool);
        break;

    case OpType::RMS_NORM_ROPE:
    case OpType::QK_RMS_NORM_ROPE:
    case OpType::GROUP_RMS_NORM:
        if (!dispatch_cpu_normalization(
                node, inputs, output, thread_pool))
            reject();
        break;

    case OpType::SDPA:
    case OpType::SDPA_MLA:
        if (!dispatch_cpu_attention(node, inputs, output, thread_pool))
            reject();
        break;
    case OpType::SDPA_MLA_ABSORB:
        if (!kernel_mla_absorbed_attention(node, inputs, output, thread_pool))
            reject();
        break;
    case OpType::GATED_DELTANET_PREFILL:
    case OpType::GATED_DELTANET_DECODE:
    case OpType::GATED_DELTANET_CONV_DECODE:
        dispatch_cpu_recurrent(node, inputs, output, thread_pool);
        break;
    case OpType::MOE:
        if (!dispatch_cpu_moe(node, inputs, output, thread_pool))
            reject();
        break;
    case OpType::HC_PRE:
        if (has_inputs(4) && output) {
            if (!kernel_hc_pre(
                *inputs[0], *inputs[1], *inputs[2], *inputs[3], *output,
                graph_params::get_i32(params, 0, 0),
                graph_params::get_i32(params, 1, 4),
                graph_params::get_i32(params, 2, 20),
                graph_params::get_f32(params, 0, 1e-6f),
                graph_params::get_f32(params, 1, 1e-6f), thread_pool,
                graph_params::get_i32(params, 3, 0) != 0,
                inputs.size() == 5 ? inputs[4] : nullptr))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::HC_POST:
        if (has_inputs(3) && output) {
            if (!kernel_hc_post(
                *inputs[0], *inputs[1], *inputs[2], *output,
                graph_params::get_i32(params, 0, 0),
                graph_params::get_i32(params, 1, 4), thread_pool,
                graph_params::get_i32(params, 2, 0) != 0))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::HC_HEAD:
        if (graph_params::get_i32(params, 2, 0) != 0) {
            if (!has_inputs(2) || !output || !kernel_hc_collapse(
                    *inputs[0], *inputs[1], *output, graph_params::get_i32(params, 0, 0),
                    graph_params::get_i32(params, 1, 4), thread_pool)) reject();
        } else if (has_inputs(4) && output) {
            if (!kernel_hc_head(
                *inputs[0], *inputs[1], *inputs[2], *inputs[3], *output,
                graph_params::get_i32(params, 0, 0),
                graph_params::get_i32(params, 1, 4),
                graph_params::get_f32(params, 0, 1e-6f),
                graph_params::get_f32(params, 1, 1e-6f), thread_pool))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::HC_HEAD_ID:
        if (has_inputs(4) && output) {
            if (!kernel_hc_head_id(
                *inputs[0], *inputs[1], *inputs[2], *inputs[3], *output,
                graph_params::get_i32(params, 0, 0),
                graph_params::get_i32(params, 1, 4),
                graph_params::get_f32(params, 0, 1e-6f),
                graph_params::get_f32(params, 1, 1e-6f), thread_pool,
                graph_params::get_i32(params, 2, 1) != 0))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::HC_PRE_ID:
        if (has_inputs(4) && output) {
            if (!kernel_hc_pre_id(
                *inputs[0], *inputs[1], *inputs[2], *inputs[3], *output,
                graph_params::get_i32(params, 0, 0),
                graph_params::get_i32(params, 1, 4),
                graph_params::get_f32(params, 0, 2.0f),
                graph_params::get_f32(params, 1, 1e-6f),
                graph_params::get_f32(params, 2, 1e-6f), thread_pool,
                graph_params::get_i32(params, 2, 1) != 0))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::HC_POST_ID:
        if (has_inputs(3) && output) {
            if (!kernel_hc_post_id(
                *inputs[0], *inputs[1], *inputs[2], *output,
                graph_params::get_i32(params, 0, 0),
                graph_params::get_i32(params, 1, 4), thread_pool,
                graph_params::get_i32(params, 2, 1) != 0))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::GR_REDUCE:
        if (has_inputs(2) && output) {
            if (!kernel_gr_reduce(
                    *inputs[0], *inputs[1], *output,
                    graph_params::get_i32(params, 0, 0),
                    graph_params::get_i32(params, 1, 4), thread_pool))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::GR_INJECT:
        if (has_inputs(3) && output) {
            if (!kernel_gr_inject(
                    *inputs[0], *inputs[1], *inputs[2], *output,
                    graph_params::get_i32(params, 0, 0),
                    graph_params::get_i32(params, 1, 4), thread_pool))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::DSV41_COMPRESS_KV:
    case OpType::DSV41_INDEX: {
        if (!has_inputs(7) || !output || inputs[5]->prec != Precision::INT32 ||
            inputs[6]->prec != Precision::INT32 || !inputs[5]->data || !inputs[6]->data ||
            inputs[5]->nelements() != 1 || inputs[6]->nelements() != 1) {
            reject();
            break;
        }
        const int position = inputs[5]->ptr<int32_t>()[0], count = inputs[6]->ptr<int32_t>()[0];
        Dsv4RopeConfig rope;
        rope.rope_dim = graph_params::get_i32(params, 1, 64);
        rope.original_context = graph_params::get_i32(params, 2, 65536);
        rope.theta = graph_params::get_f32(params, 0, 160000.f);
        rope.factor = graph_params::get_f32(params, 1, 16.f);
        rope.beta_fast = graph_params::get_f32(params, 2, 32.f);
        rope.beta_slow = graph_params::get_f32(params, 3, 1.f);
        const int ratio = graph_params::get_i32(params, 0, 0);
        if (rope.rope_dim < 0 || rope.rope_dim % 2 || !(rope.theta > 0) || !(rope.factor > 0)) {
            reject();
            break;
        }
        if (node.op_type == OpType::DSV41_COMPRESS_KV) {
            if (!mollm::v41_compress_kv(
                    *inputs[0], *inputs[1], *inputs[2], *const_cast<Tensor*>(inputs[3]),
                    *const_cast<Tensor*>(inputs[4]), *output, position, count, ratio,
                    graph_params::get_f32(params, 4, 1e-20f), rope)) reject();
        } else {
            const bool owns_keys = graph_params::get_i32(params, 3, 0) != 0;
            const int candidate_mode = graph_params::get_i32(params, 4, 0);
            if (!mollm::v41_index(
                    *inputs[0], *inputs[1], owns_keys ? inputs[2] : nullptr,
                    *const_cast<Tensor*>(inputs[3]), candidate_mode ? const_cast<Tensor*>(inputs[4]) : nullptr,
                    *output, position, count, ratio, graph_params::get_i32(params, 5, 0),
                    graph_params::get_i32(params, 6, 0), candidate_mode,
                    graph_params::get_i32(params, 7, 0), graph_params::get_i32(params, 8, 0),
                    rope, thread_pool)) reject();
        }
        break;
    }
    case OpType::ENGRAM_LOOKUP:
        if (!has_inputs(8) || !output || !mollm::kernel_engram_lookup(
                *inputs[0], const_cast<Tensor&>(*inputs[1]), *inputs[2], *inputs[3],
                *inputs[4], *inputs[5], *inputs[6], *inputs[7],
                graph_params::get_i32(params, 0, 0), graph_params::get_i32(params, 1, 0),
                graph_params::get_i32(params, 2, 0), graph_params::get_i32(params, 3, -1),
                *output)) reject();
        break;
    case OpType::ENGRAM_RESIDUAL: {
        const int hidden = graph_params::get_i32(params, 0, 0);
        const int copies = graph_params::get_i32(params, 1, 0);
        const float epsilon = graph_params::get_f32(params, 0, 0.f);
        if (!has_inputs(4) || !output || hidden <= 0 || copies <= 0 || !(epsilon > 0)) {
            reject();
            break;
        }
        const int64_t width = int64_t(hidden) * copies;
        const int64_t tokens = inputs[0]->shape[1];
        auto valid = [](const Tensor& tensor, int64_t cols, int64_t rows) {
            return tensor.prec == Precision::FP32 && tensor.data && tensor.shape[0] == cols &&
                   tensor.shape[1] == rows && tensor.shape[2] == 1 && tensor.shape[3] == 1 &&
                   tensor.stride[0] == sizeof(float);
        };
        if (!valid(*inputs[0], width, tokens) || !valid(*inputs[1], width + hidden, tokens) ||
            !valid(*inputs[2], width, 1) || !valid(*inputs[3], width, 1) ||
            !valid(*output, width, tokens)) {
            reject();
            break;
        }
        for (int64_t row = 0; row < tokens; ++row)
            mollm::engram_residual(inputs[0]->ptr<float>() + row * (inputs[0]->stride[1] / sizeof(float)),
                                   inputs[1]->ptr<float>() + row * (inputs[1]->stride[1] / sizeof(float)),
                                   inputs[2]->ptr<float>(), inputs[3]->ptr<float>(), copies, hidden, epsilon,
                                   output->ptr<float>() + row * (output->stride[1] / sizeof(float)));
        break;
    }
    case OpType::PLE_LOOKUP:
        if (has_inputs(6) && output) {
            const uint64_t seed =
                static_cast<uint32_t>(graph_params::get_i32(params, 5, 1234)) |
                (static_cast<uint64_t>(static_cast<uint32_t>(
                    graph_params::get_i32(params, 6, 0))) << 32);
            if (!kernel_ple_lookup(
                    *inputs[0], const_cast<Tensor&>(*inputs[1]),
                    *inputs[2], *inputs[3], *inputs[4], *inputs[5], *output,
                    graph_params::get_i32(params, 0, 3),
                    graph_params::get_i32(params, 1, 8),
                    graph_params::get_i32(params, 2, 0),
                    graph_params::get_i32(params, 3, 0),
                    graph_params::get_i32(params, 4, 0), seed,
                    graph_params::get_i32(
                        params, 7,
                        static_cast<int>(inputs[0]->nelements())),
                    thread_pool, graph_params::get_i32(params, 8, 0) != 0))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::PLE_GATE:
        if (has_inputs(3) && output) {
            if (!kernel_ple_gate(
                    *inputs[0], *inputs[1], *inputs[2], *output,
                    graph_params::get_i32(params, 0, 0),
                    graph_params::get_i32(params, 1, 4), thread_pool))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::PLE_DILATED_CONV:
        if (has_inputs(3) && output) {
            if (!kernel_ple_dilated_conv(
                    *inputs[0], *inputs[1],
                    const_cast<Tensor&>(*inputs[2]), *output,
                    graph_params::get_i32(params, 0, 4),
                    graph_params::get_i32(params, 1, 3),
                    graph_params::get_i32(
                        params, 2, static_cast<int>(inputs[0]->shape[1])),
                    thread_pool))
                reject();
        } else {
            reject();
        }
        break;
    case OpType::DSV4_COMPRESSOR:
    case OpType::DSV4_INDEXER:
    case OpType::DSV4_SPARSE_ATTN:
    case OpType::DSV4_GROUPED_LINEAR:
    // The Hy4 indexer shares this dispatcher and the DSV4 config types.
    case OpType::HY4_INDEXER:
        if (!dispatch_cpu_deepseek_v4(
                node, inputs, output, thread_pool))
            reject();
        break;
    case OpType::RWKV_TOKEN_SHIFT:
    case OpType::RWKV_MIX:
    case OpType::RWKV_L2_NORM:
    case OpType::RWKV_POST:
    case OpType::RWKV7:
    case OpType::SHORTCONV:
        dispatch_cpu_recurrent(node, inputs, output, thread_pool);
        break;
    case OpType::ROTARY_EMBED:
        if (inputs.size() >= 3 && inputs[0] && inputs[1] && inputs[2] && output) {
            int rope_dim = graph_params::get_i32(params, 0, 64);
            bool interleave = graph_params::get_i32(params, 1, 1) != 0;
            kernel_rope(*inputs[0], *inputs[1], *inputs[2], rope_dim, interleave, *output);
        }
        break;

    case OpType::RMS_NORM:
    case OpType::ADD_RMS_NORM:
    case OpType::LAYER_NORM:
        if (!dispatch_cpu_normalization(
                node, inputs, output, thread_pool))
            reject();
        break;

    case OpType::ADD:
        kernel_elementwise(ElementwiseOp::ADD, inputs, output, thread_pool);
        break;
    case OpType::MUL:
        kernel_elementwise(ElementwiseOp::MUL, inputs, output, thread_pool);
        break;
    case OpType::SIGMOID_MUL:
        kernel_elementwise(ElementwiseOp::SIGMOID_MUL, inputs, output, thread_pool);
        break;
    case OpType::SILU:
        kernel_elementwise(ElementwiseOp::SILU, inputs, output, thread_pool);
        break;
    case OpType::GELU:
        kernel_elementwise(ElementwiseOp::GELU, inputs, output, thread_pool);
        break;
    case OpType::TANH:
        kernel_elementwise(ElementwiseOp::TANH, inputs, output, thread_pool);
        break;
    case OpType::SWIGLU:
        kernel_elementwise(ElementwiseOp::SWIGLU, inputs, output, thread_pool);
        break;
    case OpType::SIGMOID:
        kernel_elementwise(ElementwiseOp::SIGMOID, inputs, output, thread_pool);
        break;
    case OpType::SIGMOID_EXACT:
        kernel_elementwise(ElementwiseOp::SIGMOID_EXACT, inputs, output, thread_pool);
        break;
    case OpType::EXP:
        kernel_elementwise(ElementwiseOp::EXP, inputs, output, thread_pool);
        break;
    case OpType::EXP_EXACT:
        kernel_elementwise(ElementwiseOp::EXP_EXACT, inputs, output, thread_pool);
        break;
    case OpType::SOFTPLUS:
        kernel_elementwise(ElementwiseOp::SOFTPLUS, inputs, output, thread_pool);
        break;

    default:
        fprintf(stderr, "execute: unhandled op_type %u\n", (uint32_t)op);
        break;
    }
}
