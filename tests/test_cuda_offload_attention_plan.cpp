#include "backends/cuda/offload_attention_plan.h"

#include <cstdio>
#include <cstdlib>

namespace {
void require(bool ok, const char* label) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
}

int main() {
    Graph graph;
    graph.metadata["model_type"] = "qwen4_exp";
    const auto add = [&](OpType op, std::vector<uint32_t> inputs = {}) {
        const auto id = static_cast<uint32_t>(graph.nodes.size());
        graph.nodes.push_back({id, op, std::move(inputs)});
        return id;
    };
    const auto hidden = add(OpType::INPUT);
    const auto weight = add(OpType::CONSTANT);
    auto residual = add(OpType::TILE, {hidden});
    std::vector<uint32_t> included, excluded;
    uint32_t sdpa = 0, last_carry = 0;
    for (auto core : {OpType::GATED_DELTANET_CONV_DECODE, OpType::SDPA}) {
        const auto ple_norm = add(OpType::GROUP_RMS_NORM, {hidden, weight});
        residual = add(OpType::ADD, {residual, ple_norm});
        const auto start = add(OpType::GROUP_RMS_NORM, {residual, weight});
        const auto attention = add(core, {start});
        const auto proj = add(OpType::MATMUL, {attention, weight});
        const auto carry = add(OpType::GR_INJECT, {proj, residual, weight});
        const auto norm = add(OpType::GROUP_RMS_NORM, {carry, weight});
        const auto reduce = add(OpType::GR_REDUCE, {norm, weight});
        const auto moe = add(OpType::MOE, {reduce});
        included.insert(included.end(), {start, proj, carry});
        excluded.insert(excluded.end(), {ple_norm, residual, norm, reduce, moe});
        if (core == OpType::SDPA) {
            sdpa = attention;
            excluded.push_back(attention);
        } else {
            included.push_back(attention);
        }
        last_carry = carry;
        residual = add(OpType::GR_INJECT, {moe, carry, weight});
    }
    const auto plan = mollm_cuda::offload_attention_plan(graph);
    require(plan.tile == &graph.nodes[2], "decode TILE activates this graph");
    for (auto id : included) require(plan.contains(graph.nodes[id]), "attention member");
    for (auto id : excluded) require(!plan.contains(graph.nodes[id]), "outside capture");
    const GraphNode other = graph.nodes[included[0]];
    require(!plan.contains(other), "copied node with the same ID");
    graph.nodes[sdpa].op_type = OpType::QSA_SDPA;
    require(!mollm_cuda::offload_attention_plan(graph).tile, "unknown branch declines whole plan");
    graph.nodes[sdpa].op_type = OpType::SDPA;
    graph.nodes[last_carry].inputs.clear();
    require(!mollm_cuda::offload_attention_plan(graph).tile, "missing residual link");

    graph.nodes.clear();
    graph.metadata.clear();
    const auto input = add(OpType::INPUT);
    const auto tile = add(OpType::TILE, {input});
    const auto hc = add(OpType::HC_PRE, {tile});
    const auto q = add(OpType::MATMUL, {hc});
    const auto kv = add(OpType::DSV41_COMPRESS_KV, {hc});
    const auto candidate = add(OpType::DSV41_CANDIDATE_BUFFER);
    const auto index = add(OpType::DSV41_INDEX, {q, kv, candidate});
    const auto attention = add(OpType::DSV4_SPARSE_ATTN, {q, kv, index});
    const auto projection = add(OpType::DSV4_GROUPED_LINEAR, {attention});
    const auto ffn = add(OpType::MOE, {projection});
    const auto post = add(OpType::HC_POST, {ffn});
    const auto v41 = mollm_cuda::v41_decode_plan(graph);
    require(v41.v41 && v41.tile == &graph.nodes[tile], "recognize V4.1 decode");
    for (auto id : {hc, q, projection, post})
        require(v41.contains(graph.nodes[id]), "V4.1 static math can replay");
    for (auto id : {tile, kv, candidate, index, attention, ffn})
        require(!v41.contains(graph.nodes[id]), "V4.1 state or routing splits replay");
    graph.nodes[index].op_type = OpType::DSV4_INDEXER;
    require(!mollm_cuda::v41_decode_plan(graph).tile, "V4 indexer does not activate V4.1 replay");
}
