#include "backends/metal/state_snapshot.h"
#include "backends/metal/command_context.h"
#import <Metal/Metal.h>
#include <algorithm>
#include <limits>
#include <utility>

struct MetalStateSnapshotPool::Impl {
    struct Entry {
        Tensor* tensor;
        id<MTLBuffer> buffer;
        void* host;
        size_t offset, bytes, backup_offset;
    };
    id<MTLCommandQueue> queue;
    MetalCommandContext* commands;
    id<MTLBuffer> idle = nil;

    bool collect(const std::vector<Tensor*>& states, std::vector<Entry>& entries,
                 size_t& allocation, size_t& bytes) const {
        allocation = bytes = 0;
        for (Tensor* state : states) {
            if (!state || !state->view_span_bytes()) continue;
            if (std::any_of(entries.begin(), entries.end(),
                    [state](const Entry& e) { return e.tensor == state; })) continue;
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)state->device.buffer;
            const size_t size = state->view_span_bytes(), offset = state->device.offset;
            // macOS blit offsets and lengths require four-byte alignment.
            // Host mirrors and byte views use the explicit transfer fallback.
            if (!buffer || buffer.device != queue.device || offset % 4 || size % 4 ||
                offset > buffer.length || size > buffer.length - offset ||
                (buffer.storageMode != MTLStorageModeShared && buffer.storageMode != MTLStorageModePrivate) ||
                (state->data && (!buffer.contents ||
                    state->data != static_cast<uint8_t*>(buffer.contents) + offset)) ||
                size > std::numeric_limits<size_t>::max() - 255)
                return false;
            const size_t padded = (size + 255) & ~size_t(255);
            if (allocation > size_t(queue.device.maxBufferLength) ||
                padded > size_t(queue.device.maxBufferLength) - allocation)
                return false;
            entries.push_back({state, buffer, state->data, offset, size, allocation});
            allocation += padded;
            bytes += size;
        }
        return true;
    }

    bool synchronize() const {
        bool failed = false;
        if (commands) commands->synchronize_for_host_read(failed);
        return !failed;
    }

    struct Snapshot final : BackendStateSnapshot {
        std::shared_ptr<Impl> owner;
        std::vector<Entry> entries;
        id<MTLBuffer> storage = nil;
        size_t size = 0;
        mutable id<MTLCommandBuffer> backup_command = nil;
        explicit Snapshot(std::shared_ptr<Impl> pool) : owner(std::move(pool)) {}
        ~Snapshot() override {
            wait(); // Never recycle backing while an abandoned capture is still writing it.
            if (storage && (!owner->idle || storage.length > owner->idle.length)) owner->idle = storage;
        }
        size_t bytes() const override { return size; }
        bool wait() const override {
            if (!backup_command) return entries.empty();
            const auto status = backup_command.status;
            if (status == MTLCommandBufferStatusCommitted || status == MTLCommandBufferStatusScheduled)
                [backup_command waitUntilCompleted];
            return backup_command.status == MTLCommandBufferStatusCompleted;
        }
        bool copy(bool restore, bool synchronous = true) const {
            if (entries.empty()) return true;
            @autoreleasepool {
                auto command = [owner->queue commandBuffer];
                auto blit = [command blitCommandEncoder];
                if (!command || !blit) return false;
                for (const auto& e : entries) {
                    if (restore)
                        [blit copyFromBuffer:storage sourceOffset:e.backup_offset
                                   toBuffer:e.buffer destinationOffset:e.offset size:e.bytes];
                    else
                        [blit copyFromBuffer:e.buffer sourceOffset:e.offset
                                   toBuffer:storage destinationOffset:e.backup_offset size:e.bytes];
                }
                [blit endEncoding];
                if (!restore) backup_command = command;
                [command commit];
                if (!synchronous) return true;
                [command waitUntilCompleted];
                return command.status == MTLCommandBufferStatusCompleted;
            }
        }
        bool restore() const override {
            // Validate the complete collection before any restore writes.
            for (const auto& e : entries)
                if (e.tensor->device.buffer != (__bridge void*)e.buffer ||
                    e.tensor->device.offset != e.offset || e.tensor->data != e.host ||
                    e.tensor->view_span_bytes() != e.bytes)
                    return false;
            return entries.empty() || (wait() && owner->synchronize() && copy(true));
        }
    };
};

MetalStateSnapshotPool::MetalStateSnapshotPool(void* queue, MetalCommandContext* commands)
    : impl_(std::make_shared<Impl>()) {
    impl_->queue = (__bridge id<MTLCommandQueue>)queue;
    impl_->commands = commands;
}
MetalStateSnapshotPool::~MetalStateSnapshotPool() = default;
void MetalStateSnapshotPool::detach() { impl_->commands = nullptr; }

bool MetalStateSnapshotPool::supports(const std::vector<Tensor*>& states) const {
    std::vector<Impl::Entry> entries;
    size_t allocation, bytes;
    return impl_->collect(states, entries, allocation, bytes);
}

std::unique_ptr<BackendStateSnapshot> MetalStateSnapshotPool::capture(const std::vector<Tensor*>& states, bool device_ordered) {
    auto snapshot = std::make_unique<Impl::Snapshot>(impl_);
    size_t allocation;
    if (!impl_->collect(states, snapshot->entries, allocation, snapshot->size)) return {};
    if (snapshot->entries.empty()) return snapshot;
    if (!impl_->synchronize()) return {};
    if (allocation) {
        if (impl_->idle && impl_->idle.length >= allocation)
            snapshot->storage = std::exchange(impl_->idle, nil);
        else
            snapshot->storage = [impl_->queue.device newBufferWithLength:allocation options:MTLResourceStorageModeShared];
        if (!snapshot->storage) return {};
    }
    // Cross-buffer ordering relies on tracked resources on the decode queue.
    // Other callers/resources retain the synchronous contract.
    const bool queued = device_ordered && impl_->commands && impl_->commands->queue == impl_->queue &&
        std::all_of(snapshot->entries.begin(), snapshot->entries.end(), [](const Impl::Entry& entry) {
            return entry.buffer.hazardTrackingMode == MTLHazardTrackingModeTracked;
        });
    if (!snapshot->copy(false, !queued)) return {};
    return snapshot;
}
