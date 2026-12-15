#pragma once

#include "runtime/expert_provider.h"

#include <vector>

class ThreadPool;
class ExpertStream;

// Experts are indexed by offsets. Each [offsets[e], offsets[e+1]) span
// contains the token rows and routing weights for one expert in token order.
struct HostMoePrefill {
    const float* input;
    const float* shared;
    float* output;
    int tokens, hidden, intermediate, top_k;
    float limit;
    const std::vector<int>& offsets;
    const std::vector<int>& route_tokens;
    const std::vector<float>& weights;
};

// V4.1 uses the same 32-wide FP8 activation blocks for shared and routed experts.
inline bool uses_group32_expert_activations(const Tensor* shared_gate) {
    return shared_gate && shared_gate->prec == Precision::FP8_E4M3 &&
           shared_gate->group_size == 32 && !shared_gate->is_fp8_block128;
}

// Optional synchronous FFN for a batch of already-borrowed SSD experts.
// Declined permits CPU execution. Failed aborts the forward after device work drains.
enum class HostFfnResult { Declined, Complete, Failed };

// A non-null down_input_weights array scales each route before down projection.
// Kernels for this convention also round gate/up, weighted activation and down to BF16.
class HostMoeFfn {
public:
    virtual ~HostMoeFfn() = default;
    virtual bool prefers_native_experts() const { return false; }
    // Unscaled shared expert with BF16 boundaries, accumulated
    // by the caller after the routed experts. Weight tensors stay immutable.
    virtual HostFfnResult run_shared_bf16(const Tensor&, const Tensor&, const Tensor&,
                                          const Tensor&, float, Tensor&) {
        return HostFfnResult::Declined;
    }
    // A contiguous gather of token rows routed to one already-borrowed expert.
    virtual HostFfnResult run_expert_rows(const ExpertLease&, const float*, int, int, int,
                                         float, const float*, float*) {
        return HostFfnResult::Declined;
    }
    // Decline before consuming any leases to retain the ordered CPU path.
    virtual HostFfnResult run_ready_prefill(ExpertStream&, const HostMoePrefill&) {
        return HostFfnResult::Declined;
    }
    virtual HostFfnResult run_ready_batch(ExpertProvider& provider,
                                 const std::vector<ExpertLease>& leases,
                                 const float* input, int hidden, int intermediate,
                                 float swiglu_limit, const float* down_input_weights,
                         float* output,
                                 ThreadPool* pool) = 0;
};
