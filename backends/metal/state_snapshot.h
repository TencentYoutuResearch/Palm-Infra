#pragma once

#include "runtime/backend.h"
#include <memory>

class MetalCommandContext;

// Native recurrent-state copies. Live snapshots own their backing storage;
// one idle buffer is retained for reuse. Tensor descriptors must outlive a
// snapshot used for restore. The pool and snapshots use the command thread.
class MetalStateSnapshotPool {
public:
    // queue must be the command context's queue when commands is non-null.
    MetalStateSnapshotPool(void* queue, MetalCommandContext* commands);
    ~MetalStateSnapshotPool();
    bool supports(const std::vector<Tensor*>& states) const;
    std::unique_ptr<BackendStateSnapshot> capture(const std::vector<Tensor*>& states);
    // Called after the backend drains its commands. Existing snapshots retain
    // the queue and buffers, without a dangling command-context pointer.
    void detach();
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
