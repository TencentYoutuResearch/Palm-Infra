#pragma once

#include "core/tensor.h"

#include <memory>

class Backend;

// Immutable descriptors for the target branch's normalization and low-rank
// read gate. Package-owned backing outlives the provider's prediction queue.
struct MoeGatedResidualProjection {
    Tensor gamma, down, scale, up;
    int hidden_size = 0;
    int streams = 0;
    float epsilon = 0;
};

// The graph owns the tensors and binds token_ids for each decode step.
// Router, bias and token_to_experts are model weights with stable backing.
struct MoePredictionTarget {
    const Tensor* gate_up = nullptr;
    const Tensor* down = nullptr;
    const Tensor* router = nullptr;
    const Tensor* bias = nullptr;
    const Tensor* token_ids = nullptr;
    const Tensor* token_to_experts = nullptr;
    int hidden_size = 0;
    int num_experts = 0;
    int top_k = 0;
    int score_func = 0;
    int num_groups = 1;
    int topk_groups = 1;
    std::shared_ptr<const MoeGatedResidualProjection> gated_residual;

    bool has_hash_route() const { return token_ids && token_to_experts; }
};

// Snapshot the current layer's activation and evaluate the target router on
// the provider's prediction executor. Exact demand always reroutes normally.
void schedule_moe_cross_layer_prefetch(
    const Tensor& activation, const MoePredictionTarget& target, Backend& backend);

// DeepSeek hash routing can identify the exact experts from the decode token
// alone. The first such route can be issued as demand when the pass starts.
bool schedule_moe_hash_cross_layer_prefetch(
    const Tensor& token_ids, const Tensor& token_to_experts,
    const ExpertSource* gate_up, const ExpertSource* down,
    int num_experts, int top_k, bool demand_priority = false);
