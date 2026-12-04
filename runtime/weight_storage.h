#pragma once

#include <cstddef>
#include <functional>
#include <memory>

enum class WeightStorageLifetime {
    INDEPENDENT, // Eviction must be able to release individual allocations.
    MODEL,       // Resident weights may share backing until model teardown.
};

// Backend-owned weight allocation with a directly writable host view. Storage
// readers fill this view; operators bind the same allocation through its opaque
// device handle at device_offset. Multiple views may share one owner/buffer.
// The owner must outlive all transfers, leases and GPU consumers.
struct HostVisibleWeightStorage {
    std::shared_ptr<void> owner;
    void* data = nullptr;
    void* device_buffer = nullptr;
    size_t device_offset = 0;
    size_t bytes = 0;
    explicit operator bool() const {
        return owner && data && device_buffer && bytes;
    }
};
using HostVisibleWeightAllocator = std::function<HostVisibleWeightStorage(size_t)>;
