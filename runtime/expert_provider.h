#pragma once

#include "core/tensor.h"

#include <functional>
#include <utility>
#include <memory>
#include <vector>

class ExpertProvider;
class ExpertReadyQueue;
class MoeExpertCache;

enum class ExpertCacheMemory { Host, CudaDevice, CudaMappedHost };

// Stable source identity. The provider owns sources and outlives all leases.
// Storage-specific descriptors belong to the provider, not to compute code.
struct ExpertSource {
    virtual ~ExpertSource() = default;
    ExpertProvider* provider = nullptr;
    int layer = -1;
    // Native borrows may expose CUDA-device addresses. Ordinary
    // borrow() must still return CPU-accessible views for reference fallback.
    bool resident_device_views = false;
    bool resident_nvfp4_mma_layout = false;
    bool resident_nvfp4_gate_codes_kmajor = false;
    bool resident_nvfp4_gate_scales_kmajor = false;
    // Original calibrated activation globals, expert-major/projection-minor.
    // Empty means unavailable, never permission to substitute dynamic amax.
    std::vector<float> nvfp4_input_scales;
    uint32_t nvfp4_input_scales_per_expert = 0;
};

class ExpertLease {
public:
    Tensor gate_up;
    Tensor down;
    // Optional backing for temporary host-accessible copies of device views.
    std::shared_ptr<void> owned_payload;

    ExpertLease() = default;
    ExpertLease(ExpertProvider& owner, void* token, const Tensor& gate,
                const Tensor& down_weight, uint64_t use = 0)
        : gate_up(gate), down(down_weight), owner_(&owner), token_(token), use_(use) {}
    ~ExpertLease() { reset(); }
    ExpertLease(const ExpertLease&) = delete;
    ExpertLease& operator=(const ExpertLease&) = delete;
    ExpertLease(ExpertLease&& other) noexcept { *this = std::move(other); }
    ExpertLease& operator=(ExpertLease&& other) noexcept {
        if (this != &other) {
            reset();
            gate_up = other.gate_up;
            down = other.down;
            owned_payload = std::move(other.owned_payload);
            owner_ = std::exchange(other.owner_, nullptr);
            token_ = std::exchange(other.token_, nullptr);
            use_ = other.use_;
            other.gate_up = {};
            other.down = {};
        }
        return *this;
    }
    explicit operator bool() const { return owner_ != nullptr; }
    void reset() noexcept;
    // Release after the last successful weight use by this route.
    void finish_use() noexcept;

private:
    friend class MoeExpertCache;
    ExpertProvider* owner_ = nullptr;
    void* token_ = nullptr;
    uint64_t use_ = 0;
};

class ExpertProvider {
public:
    virtual ~ExpertProvider() = default;
    // Scopes may nest, e.g. an individual token step within a generation.
    virtual void begin_active_decode() {}
    virtual void end_active_decode() {}

    // Replaces any existing lease. A successful borrow pins both weight views.
    // wait=false only borrows an already-ready pair and never queues/waits for I/O.
    virtual bool borrow(const ExpertSource*, const ExpertSource*, int expert,
                        ExpertLease&, bool wait = true) = 0;
    // A native consumer can borrow the provider's execution layout directly.
    // Before CPU fallback, make that same pinned lease host-readable.
    virtual bool borrow_native(const ExpertSource* gate, const ExpertSource* down, int expert,
                               ExpertLease& lease, bool wait) {
        return borrow(gate, down, expert, lease, wait);
    }
    virtual bool materialize_host(ExpertLease&) { return true; }
    // Optional resident capability: pin the complete layer, in expert-ID
    // order, without I/O. Only providers configured for full residency should
    // opt in; a large demand cache must not accidentally become permanently
    // pinned. The provider must outlive these leases, as for borrow().
    virtual bool borrow_resident_layer(const ExpertSource*, const ExpertSource*,
                                       std::vector<ExpertLease>&) { return false; }
    virtual bool request_many(const ExpertSource*, const ExpertSource*,
                              const std::vector<int>&) = 0;
    // Only for the complete union of a multi-token block. A partial route
    // or a streaming refill cannot exclude other experts in this layer.
    virtual bool request_prefill_union(const ExpertSource* gate, const ExpertSource* down,
                                       const std::vector<int>& experts) {
        return request_many(gate, down, experts);
    }
    // Optional next-layer hints. Capture the current pass before copying a
    // prediction input. Zero indicates that this target cannot accept hints.
    virtual uint64_t prefetch_epoch(const ExpertSource*, const ExpertSource*,
                                    size_t /*route_width*/, bool /*exact*/ = false) const { return 0; }
    // Prediction callbacks may run concurrently with demand. The provider
    // drains running callbacks before releasing its sources and model weights.
    virtual bool schedule_prediction(std::function<void()>) { return false; }
    // rank is given by vector order. A hint from a past pass or for a target
    // whose demand has already arrived expires. Only demand marks weights used.
    virtual void hint_experts(const ExpertSource*, const ExpertSource*, uint64_t /*epoch*/,
                              const std::vector<int>&, const std::vector<float>&,
                              bool /*exact*/ = false) {}
    // Called after request_many for one layer's unique expert IDs.
    virtual std::shared_ptr<ExpertReadyQueue> ready_queue(
        const ExpertSource*, const ExpertSource*, const std::vector<int>&);
    virtual bool retain_for_next_forward(const ExpertSource*, const ExpertSource*,
                                         const std::vector<int>&, bool) = 0;
    virtual size_t resident_count(const ExpertSource*, const ExpertSource*,
                                  const std::vector<int>&) const = 0;
    virtual bool contains(const ExpertSource*, const ExpertSource*, int) const = 0;
    virtual bool is_ready(const ExpertSource*, const ExpertSource*, int) const = 0;
    // Eviction is distinct from ending a borrow: unborrowed weights may stay cached.
    virtual bool evict(const ExpertSource*, const ExpertSource*, int) = 0;

protected:
    friend class ExpertLease;
    virtual void release_lease(void* token) noexcept = 0;
    virtual void release_consumed_lease(void* token, uint64_t /*use*/) noexcept {
        release_lease(token);
    }
};

// The provider must outlive the scope, as for borrowed expert leases.
class ExpertDecodeScope {
public:
    explicit ExpertDecodeScope(ExpertProvider* provider = nullptr) : provider_(provider) {
        if (provider_) provider_->begin_active_decode();
    }
    ~ExpertDecodeScope() {
        if (provider_) provider_->end_active_decode();
    }
    ExpertDecodeScope(const ExpertDecodeScope&) = delete;
    ExpertDecodeScope& operator=(const ExpertDecodeScope&) = delete;

private:
    ExpertProvider* provider_;
};

inline void ExpertLease::finish_use() noexcept {
    if (owner_) std::exchange(owner_, nullptr)->release_consumed_lease(token_, use_);
    reset();
}

inline void ExpertLease::reset() noexcept {
    if (owner_) owner_->release_lease(token_);
    owner_ = nullptr;
    token_ = nullptr;
    gate_up = {};
    down = {};
    owned_payload.reset();
}

// One consumer per request. Delivered weights stay pinned until the caller
// releases the batch (after device completion for an asynchronous backend).
enum class ExpertBatchStatus { Ready, Pending, Done, Failed };

struct ReadyExpertBatch {
    ExpertBatchStatus status = ExpertBatchStatus::Pending;
    std::vector<int> experts;
    std::vector<ExpertLease> leases;
};

class ExpertReadyQueue {
public:
    virtual ~ExpertReadyQueue() = default;
    // Nonblocking takes may report Pending. A blocking take returns a batch
    // or a terminal status. Done means all requested leases were delivered.
    ReadyExpertBatch take(bool wait, bool native = false);
protected:
    ExpertReadyQueue(const ExpertSource* gate, const ExpertSource* down,
                     const std::vector<int>& experts)
        : gate_(gate), down_(down), pending_(experts) {}
    virtual std::vector<int> next_ids(bool wait);
    const ExpertSource* gate_;
    const ExpertSource* down_;
    std::vector<int> pending_;
    bool failed_ = false;  // Consumer-owned, sticky terminal failure.
    friend class ExpertProvider;
};
