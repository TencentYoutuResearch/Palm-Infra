#pragma once

#include "graph/graph.h"

namespace mollm::detail {

// These CPU and CUDA operators produce independent outputs. State buffers
// must keep their addresses; the other input buffers follow normal last-use
// rules after ordered dispatch. Unknown operators need a backend contract.
inline uint64_t shared_stateful_inputs(const GraphNode& node) {
    switch (node.op_type) {
    case OpType::DSV4_SPARSE_ATTN:
        if (node.out_prec == Precision::FP32 && node.inputs.size() >= 6)
            return uint64_t(1) << 3; // sliding KV window
        break;
    case OpType::DSV41_COMPRESS_KV:
        if (node.out_prec == Precision::FP32 && node.inputs.size() == 7)
            return (uint64_t(1) << 3) | (uint64_t(1) << 4); // partial and compressed KV
        break;
    case OpType::DSV41_INDEX:
        if (node.out_prec == Precision::INT32 && node.inputs.size() >= 7)
            return (uint64_t(1) << 3) | (uint64_t(1) << 4); // key cache and candidate state
        break;
    case OpType::ENGRAM_LOOKUP:
        if (node.out_prec == Precision::FP32 && node.inputs.size() == 8)
            return uint64_t(1) << 1; // n-gram history
        break;
    default:
        break;
    }
    return UINT64_MAX;
}

} // namespace mollm::detail
