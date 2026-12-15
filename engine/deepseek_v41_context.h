#pragma once

#include "graph/graph.h"
#include <unordered_map>

namespace mollm {

// The converter serializes capacity, not weights, for these three buffers.
// Resize by operand role before planning either graph. Cross-layer readers
// can share the same cache or candidate mask. The sliding ring and compressor
// partial row have fixed sizes independent of the requested context.
inline bool grow_v41_context(Graph& graph, int packaged, int requested) {
    if (packaged <= 0 || requested <= 0) return false;
    if (requested <= packaged) return true;
    std::unordered_map<uint32_t, int> ratios;
    auto record = [&](uint32_t id, int ratio, bool mask) {
        if (id >= graph.nodes.size()) return false;
        const auto& n = graph.nodes[id];
        if (mask) {
            if (n.op_type != OpType::DSV41_CANDIDATE_BUFFER || n.out_prec != Precision::RAW_U8 ||
                n.dim_expr[1].kind != DIM_SEQ) return false;
        } else if (n.op_type != OpType::INPUT || n.out_prec != Precision::FP32 ||
                   n.params.str.empty() || n.params.str[0].find("aux_state") != 0) {
            return false;
        }
        const int axis = mask ? 0 : 1;
        if (n.out_shape[axis] != packaged / ratio || n.dim_expr[axis].kind != DIM_CONST)
            return false;
        return ratios.emplace(id, ratio).first->second == ratio;
    };
    for (const auto& n : graph.nodes) {
        const bool index = n.op_type == OpType::DSV41_INDEX;
        if (!index && n.op_type != OpType::DSV41_COMPRESS_KV) continue;
        if (n.inputs.size() < 7 || n.params.i32.size() < (index ? 5u : 1u)) return false;
        const int ratio = n.params.i32[0];
        if ((ratio != 1 && ratio != 2) || !record(n.inputs[index ? 3 : 4], ratio, false))
            return false;
        if (index && n.params.i32[4] && !record(n.inputs[4], ratio, true)) return false;
    }
    if (ratios.empty()) return false;
    for (const auto& [id, ratio] : ratios) {
        auto& n = graph.nodes[id];
        n.out_shape[n.op_type == OpType::DSV41_CANDIDATE_BUFFER ? 0 : 1] = requested / ratio;
    }
    return true;
}

} // namespace mollm
