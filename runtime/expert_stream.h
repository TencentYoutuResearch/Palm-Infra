#pragma once

#include "runtime/expert_provider.h"

#include <memory>
#include <vector>

// One unit of work in a demand-cached MoE layer's acquisition pipeline.
//
// The pipeline is format agnostic: it decides *what* to compute next and
// *when* the weights may be released. How a unit is computed stays with the
// backend (MXFP4 CUDA, NVFP4 CUDA, or the CPU bridge).
enum class ExpertUnitKind {
    // Nothing is ready yet. The caller may do independent work and poll again.
    Empty,
    // The layer's shared expert. It is always resident and independent of
    // every routed read, so it is the pipeline's first ready unit and the
    // natural filler for the window in which the disk is still reading.
    Shared,
    // Routed experts whose weights are ready now.
    Routed,
    // Every requested expert has been delivered.
    Done,
    // The provider failed to deliver an expert.
    Failed,
};

struct ExpertUnit {
    ExpertUnitKind kind = ExpertUnitKind::Empty;
    // Routed only: the distinct experts in this unit, in delivery order.
    std::vector<int> experts;
    // Routed only: one lease per expert. The weights stay pinned until the
    // caller retires the unit, which must happen after its compute finished
    // reading them.
    std::vector<ExpertLease> leases;
    // Routed only: the route slots that use the experts above, in the order
    // the caller declared. A slot index is the layer's own route numbering,
    // so a consumer can write each result back to its fixed slot and keep the
    // final reduction order unchanged.
    std::vector<int> route_slot;
    std::vector<float> route_weight;
    std::vector<int> route_token;
    // Routed only: the expert of every route slot, and the index of its
    // lease, both parallel to route_slot.
    std::vector<int> route_expert;
    std::vector<int> route_lease;
};

// A demand-cached MoE layer's acquisition pipeline.
//
// One stream per MoE layer. It owns the ordering policy that the CPU bridge,
// the MXFP4 CUDA path and the NVFP4 CUDA path used to implement separately:
//
//   1. every miss of the layer is submitted to the provider at once, so the
//      workers start reading while the caller computes what is already there;
//   2. work is handed out as it becomes ready, never all-or-nothing;
//   3. the shared expert is the first unit of work, because it is always
//      resident and independent of every routed read;
//   4. the caller never blocks while independent work is still available.
//
// The provider and its I/O layer are untouched; this is pure policy on top of
// the existing ExpertProvider and ExpertReadyQueue interfaces.
class ExpertStream {
public:
    explicit ExpertStream(ExpertProvider& provider) : provider_(&provider) {}
    ExpertStream(const ExpertStream&) = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;

    // Submit the layer's whole demand and arm the shared unit.
    //
    // wanted        distinct expert ids of this layer, ascending.
    // route_expert  expert id of every route slot.
    // route_weight  router weight of every route slot.
    // route_token   token index of every route slot.
    // route_order   the order in which the caller wants its routes consumed.
    //               It selects what is computed first; the final reduction
    //               order stays with the caller's output layout.
    // native        borrow the provider's execution layout (CUDA device
    //               views) instead of a host-readable copy.
    // submit        submit the demand to the provider. A caller that already
    //               submitted it - because it spans more than this stream,
    //               like the 1017 layer that submits every row's experts at
    //               once - passes false, so the demand reaches the workers
    //               exactly once.
    //
    // Returns false when the provider refuses the demand.
    bool begin(const ExpertSource* gate_up, const ExpertSource* down,
               const std::vector<int>& wanted,
               const std::vector<int>& route_expert,
               const std::vector<float>& route_weight,
               const std::vector<int>& route_token,
               const std::vector<int>& route_order,
               bool with_shared, bool native, bool submit = true);

    // Non-blocking. Never waits.
    ExpertUnit poll();

    // Blocks until a Shared, Routed, Done or Failed unit is available.
    ExpertUnit next();

    // One expert at a time, in the caller's order.
    //
    // A consumer whose final reduction is ordered by expert id needs the
    // experts one at a time and in that order: the batch delivery would hold
    // a whole group of weights at once, and how long a weight is held decides
    // the cache's eviction order - which decides the output of models whose
    // result depends on the cache state.
    //
    // The lease belongs to the caller and is released when it goes out of
    // scope, exactly like a provider borrow. wait=false only takes an expert
    // that is already ready and never waits for I/O.
    bool take_expert(int expert, ExpertLease& lease, bool wait = true);

    // True while experts are still owed, so the disk still has work in flight
    // or queued. False means every requested expert was delivered.
    bool outstanding() const { return remaining_ > 0; }

    // Release the leases of a unit whose compute finished reading the
    // weights. A consumer whose compute is asynchronous must call this only
    // after its own device synchronization.
    void retire(ExpertUnit& unit);

private:
    ExpertUnit make_routed(ReadyExpertBatch& batch);
    ExpertUnit terminal(ExpertUnitKind kind);

    ExpertProvider* provider_ = nullptr;
    const ExpertSource* gate_up_ = nullptr;
    const ExpertSource* down_ = nullptr;
    std::shared_ptr<ExpertReadyQueue> queue_;
    // Distinct experts of this layer, ascending, and the routes that use them.
    std::vector<int> wanted_;
    std::vector<std::vector<int>> routes_of_wanted_;
    std::vector<float> route_weight_;
    std::vector<int> route_token_;
    size_t remaining_ = 0;
    size_t shared_pending_ = 0;
    bool native_ = false;
    bool failed_ = false;
    bool done_ = false;
};
