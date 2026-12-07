#pragma once

#include "graph/graph.h"

namespace mollm_cuda {

struct OffloadAttentionPlan {
    const Graph* owner = nullptr;
    const GraphNode* tile = nullptr;
    std::vector<uint8_t> eligible;
    bool v41 = false;

    bool contains(const GraphNode& node) const {
        return node.id < eligible.size() && eligible[node.id] && &owner->nodes[node.id] == &node;
    }
};

inline OffloadAttentionPlan v41_decode_plan(const Graph& graph) {
    // Replay only the position-independent math around the sparse keys and
    // the host-routed expert boundary.  Unknown ops split the range.
    OffloadAttentionPlan plan{&graph, nullptr, std::vector<uint8_t>(graph.nodes.size()), true};
    bool cross_layer_index = false;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto& n = graph.nodes[i];
        if (n.id != i) return {};
        switch (n.op_type) {
        case OpType::TILE:
            if (plan.tile) return {};
            plan.tile = &n;
            break;
        case OpType::DSV41_INDEX:
            cross_layer_index = true;
            break;
        case OpType::HC_PRE: case OpType::HC_POST: case OpType::HC_HEAD:
        case OpType::RMS_NORM: case OpType::MATMUL: case OpType::DSV4_GROUPED_LINEAR:
        case OpType::INPUT: case OpType::CONSTANT: case OpType::SLICE:
        case OpType::RESHAPE: case OpType::PERMUTE:
            plan.eligible[i] = 1;
            break;
        default:
            break;
        }
    }
    if (!cross_layer_index || !plan.tile) return {};
    return plan;
}

// Follow MoE <- GR_REDUCE <- GROUP_RMS_NORM <- attention residual write.
// Its residual input identifies the attention norm even when PLE precedes it.
inline OffloadAttentionPlan offload_attention_plan(const Graph& graph) {
    const auto model = graph.metadata.find("model_type");
    if (model == graph.metadata.end() || model->second != "qwen4_exp") return {};
    OffloadAttentionPlan plan{&graph, nullptr, std::vector<uint8_t>(graph.nodes.size())};
    const auto input = [&](const GraphNode& n, OpType type, size_t arity) -> const GraphNode* {
        if (n.inputs.empty() || n.inputs[0] >= n.id) return nullptr;
        const auto& src = graph.nodes[n.inputs[0]];
        return src.op_type == type && src.inputs.size() == arity ? &src : nullptr;
    };
    size_t layer_begin = 0;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto& moe = graph.nodes[i];
        if (moe.id != i) return {};
        if (moe.op_type == OpType::TILE) {
            if (plan.tile || layer_begin) return {};
            plan.tile = &moe;
        }
        if (moe.op_type != OpType::MOE) continue;
        const auto* reduce = input(moe, OpType::GR_REDUCE, 2);
        const auto* norm = reduce ? input(*reduce, OpType::GROUP_RMS_NORM, 2) : nullptr;
        const auto* carry = norm ? input(*norm, OpType::GR_INJECT, 3) : nullptr;
        if (!plan.tile || !carry || carry->id <= layer_begin || carry->inputs[1] >= carry->id)
            return {};
        size_t start = layer_begin;
        while (start < carry->id) {
            const auto& n = graph.nodes[start];
            if (n.op_type == OpType::GROUP_RMS_NORM && n.inputs.size() == 2 &&
                n.inputs[0] == carry->inputs[1]) break;
            ++start;
        }
        unsigned cores = 0;
        for (size_t j = start; j < carry->id; ++j) {
            switch (graph.nodes[j].op_type) {
            case OpType::SDPA: ++cores; continue; // Position and valid KV length change each step.
            case OpType::GATED_DELTANET_CONV_DECODE: ++cores; break;
            case OpType::GROUP_RMS_NORM: case OpType::GR_REDUCE: case OpType::MATMUL:
            case OpType::MUL: case OpType::SIGMOID: case OpType::SILU: case OpType::SIGMOID_MUL:
            case OpType::INPUT: case OpType::CONSTANT: case OpType::SLICE: case OpType::RESHAPE:
            case OpType::PERMUTE: case OpType::QK_RMS_NORM_ROPE: break;
            default: return {};
            }
            plan.eligible[j] = 1;
        }
        if (cores != 1) return {};
        plan.eligible[carry->id] = 1;
        layer_begin = i + 1;
    }
    if (!layer_begin) return {};
    return plan;
}

} // namespace mollm_cuda
