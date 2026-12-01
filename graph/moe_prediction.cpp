#include "graph/moe_prediction.h"

#include "graph/execute.h"
#include "runtime/backend.h"

#include <cmath>
#include <limits>

namespace {

// Links are tensor IDs. IDs need not equal the nodes' execution positions.
using Producers = std::vector<const GraphNode*>;

const GraphNode* operand(const Producers& producers, const GraphNode* node,
                         size_t input, OpType op, size_t arity) {
    if (!node || input >= node->inputs.size()) return nullptr;
    const auto* source = producers[node->inputs[input]];
    return source && source->op_type == op && source->inputs.size() == arity ? source : nullptr;
}

bool token_vector(const GraphNode& node, int64_t width) {
    return node.out_prec == Precision::FP32 && node.out_shape[0] == width &&
           node.dim_expr[0].is_static() && node.out_shape[2] == 1 && node.out_shape[3] == 1 &&
           node.dim_expr[2].is_static() && node.dim_expr[3].is_static();
}

// Both branches must read the same layout of independent residual streams.
// At decode time the first input to this norm is one complete residual token.
const GraphNode* branch_norm(const Producers& producers, const GraphNode& moe,
                             int hidden, int streams) {
    const auto* reduce = operand(producers, &moe, 0, OpType::GR_REDUCE, 2);
    const auto* norm = operand(producers, reduce, 0, OpType::GROUP_RMS_NORM, 2);
    if (!norm || graph_params::get_i32(reduce->params, 0) != hidden ||
        graph_params::get_i32(reduce->params, 1, 4) != streams ||
        graph_params::get_i32(norm->params, 0) != hidden ||
        !token_vector(*reduce, hidden) || !token_vector(*norm, int64_t(hidden) * streams))
        return nullptr;
    const auto* carry = producers[norm->inputs[0]];
    return carry && token_vector(*carry, norm->out_shape[0]) ? norm : nullptr;
}

const Tensor* constant(const Graph& graph, const Producers& producers, const GraphNode* node,
                       size_t operand_index, int64_t cols, int64_t rows) {
    const auto* value = operand(producers, node, operand_index, OpType::CONSTANT, 0);
    if (!value) return nullptr;
    const Tensor& tensor = graph.runtime.tensors[value->id];
    return tensor.data && tensor.shape[0] == cols && tensor.shape[1] == rows &&
           tensor.shape[2] == 1 && tensor.shape[3] == 1 && tensor.is_contiguous() ? &tensor : nullptr;
}

bool supported_gate_matrix(const Tensor* weight) {
    if (!weight) return false;
    if (weight->prec == Precision::FP16 || weight->prec == Precision::FP32) return true;
    if (weight->prec != Precision::INT4 || weight->shape[0] % 8 != 0) return false;
    // The graph describes the logical matmul. The package loader supplies
    // the actual precision and packed layouts with scales inside each block.
    const bool bg32 = weight->is_q4_g32_packed && weight->q4_g32_data && weight->group_size == 32;
    const bool bg128 = weight->is_q4_g128_packed && weight->q4_g128_data && weight->group_size == 128;
    return (bg32 || bg128) && weight->shape[1] % weight->group_size == 0 &&
           weight->groups_per_row == weight->shape[1] / weight->group_size;
}

// Replay exactly the target's normalization, down/scale/SiLU/up/sigmoid and
// gated reduction, substituting the preceding branch's residual as input.
// Shape checks also protect the worker's single-token scratch storage.
const GraphNode* bind_gated_residual(const Graph& graph, const Producers& producers,
                                     const GraphNode& previous, const GraphNode& moe,
                                     MoePredictionTarget& target) {
    const auto* reduce = operand(producers, &moe, 0, OpType::GR_REDUCE, 2);
    if (!reduce) return nullptr;
    const int hidden = target.hidden_size;
    const int streams = graph_params::get_i32(reduce->params, 1, 4);
    if (hidden <= 0 || streams <= 0 || hidden > std::numeric_limits<int>::max() / streams)
        return nullptr;
    const int wide = hidden * streams;
    const auto* source_norm = branch_norm(producers, previous, hidden, streams);
    const auto* norm = branch_norm(producers, moe, hidden, streams);
    if (!source_norm || !norm || source_norm == norm) return nullptr;

    const auto* sigmoid = operand(producers, reduce, 1, OpType::SIGMOID, 1);
    const auto* up = operand(producers, sigmoid, 0, OpType::MATMUL, 2);
    const auto* silu = operand(producers, up, 0, OpType::SILU, 1);
    const auto* scale = operand(producers, silu, 0, OpType::MUL, 2);
    const auto* down = operand(producers, scale, 0, OpType::MATMUL, 2);
    if (!down || down->inputs[0] != norm->id ||
        graph_params::get_i32(down->params, 0) != 0 || graph_params::get_i32(up->params, 0) != 0)
        return nullptr;
    const int64_t rank = down->out_shape[0];
    if (rank <= 0 || rank > std::numeric_limits<int>::max() ||
        !token_vector(*down, rank) || !token_vector(*scale, rank) || !token_vector(*silu, rank) ||
        !token_vector(*up, wide) || !token_vector(*sigmoid, wide)) return nullptr;
    const auto* gamma = constant(graph, producers, norm, 1, wide, 1);
    const auto* w_down = constant(graph, producers, down, 1, rank, wide);
    const auto* gain = constant(graph, producers, scale, 1, 1, 1);
    const auto* w_up = constant(graph, producers, up, 1, wide, rank);
    const float epsilon = graph_params::get_f32(norm->params, 0, 1e-6f);
    if (!gamma || gamma->prec != Precision::FP32 || !gain || gain->prec != Precision::FP32 ||
        !supported_gate_matrix(w_down) || !supported_gate_matrix(w_up) ||
        !std::isfinite(epsilon) || epsilon <= 0)
        return nullptr;
    target.gated_residual = std::make_shared<const MoeGatedResidualProjection>(
        MoeGatedResidualProjection{*gamma, *w_down, *gain, *w_up, hidden, streams, epsilon});
    return source_norm;
}

}  // namespace

void prepare_moe_predictions(ExecContext& ctx) {
    const auto& nodes = ctx.graph->nodes;
    ctx.next_moe_target.clear();
    ctx.moe_prediction_targets.clear();
    ctx.first_hash_target = -1;
    if (!ctx.moe_cross_layer_prefetch && !ctx.moe_hash_cross_layer_prefetch) return;

    ctx.next_moe_target.assign(nodes.size(), -1);
    Producers producers(ctx.graph->runtime.tensors.size(), nullptr);
    int prev_moe = -1, prior_moe = -1;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& node = nodes[i];
        producers[node.id] = &node;
        if (node.op_type != OpType::MOE) continue;
        const int previous = prev_moe;
        const int earliest = prior_moe + 1;
        prior_moe = previous;
        prev_moe = static_cast<int>(i);
        const auto& inputs = ctx.resolved_inputs[i];
        if (inputs.size() < 4) continue;

        // Asynchronous route evaluation may borrow only model-weight backing.
        // Runtime-generated router/bias tensors can change during this pass.
        auto input_at = [&](int index, OpType op) -> const Tensor* {
            if (index < 0 || size_t(index) >= inputs.size() ||
                !producers[node.inputs[index]] ||
                producers[node.inputs[index]]->op_type != op) return nullptr;
            return inputs[index];
        };
        MoePredictionTarget target;
        target.gate_up = inputs[2];
        target.down = inputs[3];
        target.router = input_at(1, OpType::CONSTANT);
        const int bias_index = graph_params::get_i32(node.params, 11, -1);
        target.bias = input_at(bias_index, OpType::CONSTANT);
        if (bias_index >= 0 && !target.bias) target.router = nullptr;
        // Hash lookahead reads the host-supplied decode token even on device
        // backends. Other graph-produced token tensors await normal routing.
        target.token_ids = input_at(graph_params::get_i32(node.params, 12, -1), OpType::INPUT);
        target.token_to_experts = input_at(graph_params::get_i32(node.params, 13, -1), OpType::CONSTANT);
        target.hidden_size = graph_params::get_i32(node.params, 0);
        target.num_experts = graph_params::get_i32(node.params, 1);
        target.top_k = graph_params::get_i32(node.params, 2);
        target.score_func = graph_params::get_i32(node.params, 5);
        target.num_groups = graph_params::get_i32(node.params, 8, 1);
        target.topk_groups = graph_params::get_i32(node.params, 9, 1);

        const int target_index = static_cast<int>(ctx.moe_prediction_targets.size());
        if (previous >= 0) {
            size_t trigger = static_cast<size_t>(previous);
            if (target.router && ctx.moe_cross_layer_prefetch && ctx.backend &&
                (!ctx.backend->is_device_resident() || ctx.backend->supports_residual_prediction_readback()) &&
                !(target.has_hash_route() && ctx.moe_hash_cross_layer_prefetch)) {
                const auto* norm = bind_gated_residual(*ctx.graph, producers, nodes[previous], node, target);
                if (norm) {
                    const size_t norm_index = static_cast<size_t>(norm - nodes.data());
                    if (norm_index >= static_cast<size_t>(earliest) && ctx.next_moe_target[norm_index] < 0)
                        trigger = norm_index;
                    else target.gated_residual.reset();
                }
            }
            ctx.next_moe_target[trigger] = target_index;
        }
        if (target.has_hash_route() && ctx.first_hash_target < 0) ctx.first_hash_target = target_index;
        ctx.moe_prediction_targets.push_back(target);
    }
}
