#pragma once

#import <Metal/Metal.h>
#import <os/log.h>

#include <cstddef>
#include <cstdint>
#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class MetalBufferPool;

// Owns the active graph command stream and its profiling/deferred-release
// state. Dispatch code may access cmd/enc while encoding complex multi-stage
// operators; graph lifecycle and error handling stay centralized here.
class MetalCommandContext {
public:
    struct OpStat {
        double gpu_ms = 0.0;
        uint64_t calls = 0;
    };

    MetalCommandContext(void* queue, MetalBufferPool* pool);
    ~MetalCommandContext();

    MetalCommandContext(const MetalCommandContext&) = delete;
    MetalCommandContext& operator=(const MetalCommandContext&) = delete;

    void begin_graph();
    id<MTLComputeCommandEncoder> ensure_encoder();
    void synchronize_for_host_read(bool& dispatch_failed);
    void sync_point(bool& dispatch_failed);
    void end_graph(bool& dispatch_failed);
    void dump_profile();
    // Scheduling profile preserves normal command-buffer boundaries. Unlike
    // per-op GPU profiling it never inserts additional waits.
    class ScheduleScope {
    public:
        ScheduleScope(MetalCommandContext* owner, const char* name)
            : owner_(owner && owner->schedule_profile ? owner : nullptr), name_(name) {
            if(owner_)start_=std::chrono::steady_clock::now();
        }
        ~ScheduleScope() {
            if(owner_)owner_->record_schedule(name_,std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-start_).count());
        }
    private:
        MetalCommandContext* owner_;
        const char* name_;
        std::chrono::steady_clock::time_point start_;
    };
    void record_schedule(const char* name,double milliseconds);
    void record_completed_command(id<MTLCommandBuffer> command);
    // Native cache leases and indirect tables remain alive until their command
    // is complete, without forcing an operator-local wait.
    void retain_until_completed(std::shared_ptr<void> owner);
    void release_completed_owners();
    void release_or_defer(void* buffer, size_t bytes);
    // Scratch remains unavailable for reuse until end_graph() completes all
    // queue work, including any asynchronously submitted graph prefixes.
    void* acquire_graph_scratch(size_t bytes);

    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    int ops_in_cmd = 0;
    bool chunk_graph = false;
    bool profile = false;
    bool schedule_profile = false;
    std::map<std::string, OpStat> schedule_stats;
    std::map<std::string, OpStat> op_stats;
    std::vector<std::pair<void*, size_t>> pending_free;

private:
    std::vector<std::pair<id<MTLCommandBuffer>,std::shared_ptr<void>>> pending_owners_;
    MetalBufferPool* pool_ = nullptr;
    double gpu_time_ms_ = 0.0;
    uint64_t gpu_graphs_ = 0;
    os_log_t signpost_log_ = nullptr;
};
