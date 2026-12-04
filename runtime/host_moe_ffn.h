#pragma once

#include "runtime/expert_provider.h"

#include <vector>

class ThreadPool;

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
    virtual HostFfnResult run_ready_batch(ExpertProvider& provider,
                                 const std::vector<ExpertLease>& leases,
                                 const float* input, int hidden, int intermediate,
                                 float swiglu_limit, const float* down_input_weights,
                         float* output,
                                 ThreadPool* pool) = 0;
};
