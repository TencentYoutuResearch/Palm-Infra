#include "runtime/expert_prediction.h"

#include "kernels/cpu/elementwise.h"
#include "kernels/cpu/gated_residual.h"
#include "kernels/cpu/matmul/matmul.h"
#include "kernels/cpu/moe/moe_routing.h"
#include "runtime/backend.h"
#include "runtime/expert_provider.h"
#include "runtime/trace.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace {

ExpertProvider* common_provider(const ExpertSource* gate, const ExpertSource* down) {
    return gate && down && gate->provider == down->provider ? gate->provider : nullptr;
}

// The worker reuses its private scratch across layers. All operations consume
// one token, so the foreground compute pool remains available for inference.
bool project_residual(const MoeGatedResidualProjection& plan, const Tensor& input,
                      Tensor& reduced) {
    const size_t wide = input.shape[0];
    const size_t rank = plan.down.shape[0];
    thread_local std::vector<float> scratch;
    scratch.resize(wide * 2 + rank + plan.hidden_size);
    auto vector = [](size_t count, float* values) {
        return Tensor::create(Precision::FP32, MemoryType::EXTERNAL, count, 1, 1, 1, values);
    };
    Tensor normalized = vector(wide, scratch.data());
    Tensor gates = vector(wide, scratch.data() + wide);
    Tensor low = vector(rank, scratch.data() + wide * 2);
    reduced = vector(plan.hidden_size, scratch.data() + wide * 2 + rank);
    if (!kernel_group_rms_norm(input, plan.gamma, normalized, plan.hidden_size, plan.epsilon))
        return false;
    kernel_matmul_fp32(normalized, plan.down, low, nullptr);
    kernel_elementwise(ElementwiseOp::MUL, {&low, &plan.scale}, &low);
    kernel_elementwise(ElementwiseOp::SILU, {&low}, &low);
    kernel_matmul_fp32(low, plan.up, gates, nullptr);
    kernel_elementwise(ElementwiseOp::SIGMOID, {&gates}, &gates);
    return kernel_gr_reduce(normalized, gates, reduced, plan.hidden_size, plan.streams);
}

}  // namespace

void schedule_moe_cross_layer_prefetch(
    const Tensor& activation, const MoePredictionTarget& target, Backend& backend) {
    if (!target.gate_up || !target.down) return;
    const ExpertSource* gate = target.gate_up->moe_ssd_source;
    const ExpertSource* down = target.down->moe_ssd_source;
    ExpertProvider* provider = common_provider(gate, down);
    const int64_t input_width = target.gated_residual ? target.gated_residual->gamma.shape[0]
                                                      : target.hidden_size;
    if (!provider || !target.router || !target.router->data ||
        activation.prec != Precision::FP32 || !activation.is_contiguous() ||
        target.hidden_size <= 0 || activation.shape[0] != input_width ||
        activation.nelements() != input_width ||
        target.top_k <= 0 || target.top_k > target.num_experts ||
        target.router->shape[0] != target.num_experts ||
        target.router->shape[1] != target.hidden_size) return;

    const uint64_t epoch = provider->prefetch_epoch(gate, down, target.top_k);
    if (!epoch) return;

    // The activation workspace is reused during this pass. Transfer directly
    // into the worker-owned snapshot, even on a device-resident backend.
    std::vector<float> input;
    if (backend.is_device_resident()) {
        input.resize(input_width);
        if (!backend.copy_to_host(activation, input.data(), input.size() * sizeof(float)))
            return;
    } else {
        if (!activation.data) return;
        const float* values = activation.ptr<float>();
        input.assign(values, values + input_width);
    }
    mollm::detail::MoeRoutingParams routing;
    routing.num_experts = target.num_experts;
    routing.top_k = target.top_k;
    routing.score_func = target.score_func;
    routing.num_groups = target.num_groups;
    routing.topk_groups = target.topk_groups;
    const float* bias = target.bias ? target.bias->ptr<float>() : nullptr;

    // Only the weight backing is shared. Copy the descriptor because the
    // graph (and its Tensor objects) can be destroyed before the worker joins.
    provider->schedule_prediction(
        [input = std::move(input), router = *target.router, bias, projection = target.gated_residual,
         gate, down, routing, provider, epoch]() mutable {
            // A worker can reuse the same activation address across tokens.
            // FP8 matmul caches input quantization until its generation changes.
            matmul_reset_activation_cache();
            std::vector<float> logits(routing.num_experts);
            Tensor x = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                      input.size(), 1, 1, 1, input.data());
            if (projection) {
                mollm_trace::ScopedEvent event("ssd.predict", "next_layer_residual_projection");
                Tensor reduced;
                if (!project_residual(*projection, x, reduced)) return;
                x = reduced;
            }
            Tensor y = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                      logits.size(), 1, 1, 1, logits.data());
            {
                mollm_trace::ScopedEvent event("ssd.predict", "next_layer_router",
                    mollm_trace::enabled() ? "{\"layer\":" + std::to_string(gate->layer) + "}" : "");
                kernel_matmul_fp32(x, router, y, nullptr);
            }
            std::vector<int> experts;
            std::vector<float> weights;
            if (mollm::detail::select_moe_routes(
                    logits.data(), 1, bias, routing, experts, weights)) {
                if (!weights.empty()) {
                    const float best = std::max(weights.front(), 1e-12f);
                    for (float& w : weights) w /= best;
                }
                provider->hint_experts(gate, down, epoch, experts, weights);
            }
        });
}

bool schedule_moe_hash_cross_layer_prefetch(
    const Tensor& token_ids, const Tensor& token_to_experts,
    const ExpertSource* gate, const ExpertSource* down,
    int num_experts, int top_k, bool demand_priority) {
    ExpertProvider* provider = common_provider(gate, down);
    if (!provider || token_ids.prec != Precision::INT32 || !token_ids.data ||
        token_ids.nelements() != 1 ||
        token_to_experts.prec != Precision::INT32 || !token_to_experts.data ||
        token_to_experts.shape[0] != top_k || top_k <= 0 || top_k > num_experts)
        return false;
    const int32_t token = *token_ids.ptr<int32_t>();
    if (token < 0 || token >= token_to_experts.shape[1])
        return false;
    const uint64_t epoch = provider->prefetch_epoch(gate, down, top_k, true);
    if (!epoch) return false;

    const int32_t* row = token_to_experts.ptr<int32_t>() + size_t(token) * top_k;
    std::vector<int> experts(row, row + top_k);
    for (int id : experts)
        if (id < 0 || id >= num_experts) return false;

    if (demand_priority)
        return provider->request_many(gate, down, experts);
    return provider->schedule_prediction([experts = std::move(experts), gate, down, epoch, provider] {
        mollm_trace::ScopedEvent event("ssd.predict", "next_layer_hash_route",
            mollm_trace::enabled() ? "{\"layer\":" + std::to_string(gate->layer) + "}" : "");
        provider->hint_experts(gate, down, epoch, experts,
                               std::vector<float>(experts.size(), 1.0f), true);
    });
}
