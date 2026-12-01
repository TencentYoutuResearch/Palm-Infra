#pragma once

// Ranged reads of an immutable byte object, independent of where it lives.
//
// A model package addresses every offloaded payload (routed experts, PLE
// rows) by absolute byte offset and length. A transport serves exactly that
// address space: a local file, a block of host memory, or memory on another
// machine. Policy that sits above it (which ranges to keep resident, what to
// evict, what to fetch ahead of need) does not depend on the transport, and a
// reader that needs no cache can call it directly.

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace mollm {

// What a scheduler needs to know to predict how long a batch of reads takes.
// A read of `bytes` on one plane costs about
//     latency_seconds + bytes / plane_bytes_per_second
// and up to `planes` such reads proceed at once. Zero means not measured.
struct TransportProfile {
    int planes = 1;                     // Independent paths (devices, links, queues).
    double latency_seconds = 0;         // Fixed cost per read.
    double plane_bytes_per_second = 0;  // Sustained rate of one plane.
};

struct ReadSegment {
    void* data = nullptr;
    size_t bytes = 0;
};

// Successful sampled calls grouped by requested size (<=64 KiB, <=1 MiB,
// <=4 MiB, and larger). Service time includes submission through observed completion.
struct ReadLatency {
    uint64_t samples = 0;
    uint64_t total_ns = 0;
};

struct TransportStats {
    std::chrono::steady_clock::time_point at{};
    uint64_t completed = 0;          // Includes failed calls.
    uint64_t failures = 0;
    uint64_t transferred_bytes = 0; // Includes partial transfers on failure.
    uint64_t direct_file_bytes = 0; // Bytes returned by O_DIRECT reads.
    uint64_t buffered_file_bytes = 0; // Bytes returned by the ordinary file descriptor.
    uint64_t active_ns = 0; // Union of intervals with at least one transport read outstanding.
    uint64_t inflight = 0;
    uint64_t inflight_bytes = 0;    // Requested length of outstanding calls.
    std::array<ReadLatency, 4> latency{};

    // Counters since an earlier snapshot of this source. Gauges and timestamp
    // retain their current values. Calls are accounted for on completion.
    TransportStats since(const TransportStats& earlier) const;
};

// A pool holds this token until its last read completes, and destroys it
// before releasing the destination memory or its transport.
struct DestinationRegistration {
    virtual ~DestinationRegistration() = default;
};

// Single-owner queue. A successful submit borrows dst and its slot until wait()
// returns that slot. A rejected submission borrows neither. Drain before releasing
// destination memory. Only call wait() with at least one outstanding request.
class RangeReadQueue {
public:
    struct Completion { size_t slot; bool ok; };
    virtual ~RangeReadQueue() = default;
    // A backend may support fewer slots than requested when opening the queue.
    virtual size_t max_depth() const { return SIZE_MAX; }
    // Called by the single queue owner with a free logical slot. A queue
    // with an internal backlog may defer optional work until a completion
    // frees device capacity. Demand submissions bypass this check.
    virtual bool can_dispatch_hint() const { return true; }
    // Hint for latency-sensitive decode: keep the submitter and ready consumer
    // runnable between reads. Other traffic can use ordinary blocking waits.
    virtual bool prefers_active_decode() const { return false; }
    // Optional decode policy for a worker that can poll its device completions.
    virtual bool supports_worker_decode_poll() const { return false; }
    virtual bool submit(size_t slot, uint64_t offset, void* dst, size_t bytes) = 0;
    // index and count describe new misses in this layer batch. The cache owns
    // writable padding on both sides of the payload for aligned device reads.
    virtual bool submit_expert(size_t slot, uint64_t offset, void* dst, size_t bytes,
                               size_t /*index*/, size_t /*count*/,
                               size_t /*padding_before*/, size_t /*padding_after*/) {
        return submit(slot, offset, dst, bytes);
    }
    virtual Completion wait() = 0;
    // Multiplexing queues may reap whichever device finishes first. A false
    // return leaves every outstanding slot borrowed.
    virtual bool can_try_wait() const { return false; }
    virtual bool try_wait(Completion&) { return false; }
    // Reap an outstanding read. A polling worker returns to ordinary waits
    // when its scope ends, including while the device is still working.
    virtual Completion wait_for_completion(const std::atomic<bool>&) { return wait(); }
};

class RangeTransport {
public:
    virtual ~RangeTransport() = default;

    // Total bytes of the object.
    virtual uint64_t size() const = 0;

    // Fill dst with the bytes at [offset, offset + bytes). Blocks until all
    // of them arrived; false on any error, in which case dst is unspecified.
    // Safe to call from several threads at once.
    bool read(uint64_t offset, void* dst, size_t bytes);

    // One contiguous range starting at offset, delivered into consecutive
    // segments. The default issues one read per segment.
    bool read_segments(uint64_t offset, const std::vector<ReadSegment>& segments);

    // Optionally prepare a stable writable mapping for repeated reads into any
    // subrange. A backend that needs no preparation succeeds with an empty token.
    virtual bool register_destination(void*, size_t,
                                      std::unique_ptr<DestinationRegistration>& token) {
        token.reset();
        return true;
    }

    // Optional queued reads. Use slots below min(depth, max_depth()); submit may
    // decline unsupported alignment or destinations without borrowing the buffer.
    virtual std::unique_ptr<RangeReadQueue> open_read_queue(size_t) { return {}; }
    TransportStats stats() const;
    // One in N calls is timed on average (default 16). Zero disables timing.
    void set_latency_sample_period(uint32_t period);

    virtual TransportProfile profile() const { return {}; }

    // Nonzero when the transport has a faster path for aligned reads: a read
    // whose offset, length and destination are all multiples of this value
    // takes it. Such a read may also run past size() by less than one unit,
    // filling only the bytes that exist, so a caller can always round a range
    // out to whole units. Every other read still works.
    virtual size_t direct_alignment() const { return 0; }
    // For fixed registered slots, keep payload and file offset congruent modulo
    // this power of two, with room for a direct read rounded to full pages.
    virtual size_t slot_file_alignment() const { return 1; }

    // Short name for diagnostics, such as "file" or "memory".
    virtual const char* kind() const = 0;

protected:
    struct ReadResult {
        bool ok;
        uint64_t bytes;
        uint64_t direct_file_bytes = 0;
        uint64_t buffered_file_bytes = 0;
    };
    using Clock = std::chrono::steady_clock;
    Clock::time_point begin_read(uint64_t bytes);
    bool finish_read(uint64_t bytes, Clock::time_point sample_start, ReadResult result);
    virtual ReadResult do_read(uint64_t offset, void* dst, size_t bytes) = 0;
    virtual ReadResult do_read_segments(uint64_t offset, const std::vector<ReadSegment>& segments);

private:
    template<class F> bool measure(uint64_t bytes, F&& read);
    mutable std::mutex stats_mutex_;
    TransportStats stats_;
    Clock::time_point active_since_{};
    uint32_t sample_period_ = 16;
    std::minstd_rand sampler_;
};

// How a file transport treats the operating system's file cache.
enum class FileReadMode {
    // The platform default: the page cache on Linux; on macOS the descriptor
    // asks to bypass the unified buffer cache.
    Default,
    // Linux: aligned reads go to the device through a second O_DIRECT
    // descriptor and never touch the page cache; unaligned reads use the
    // ordinary descriptor. Elsewhere this is the same as Default.
    Direct,
};

// A local file read with pread.
class FileRangeTransport final : public RangeTransport, public std::enable_shared_from_this<FileRangeTransport> {
public:
    // Null when the file cannot be opened in the requested mode; the reason
    // is printed. Some filesystems (tmpfs, for one) refuse Direct.
    static std::shared_ptr<FileRangeTransport> open(const std::string& path,
                                                    FileReadMode mode = FileReadMode::Default);
    ~FileRangeTransport() override;
    std::unique_ptr<RangeReadQueue> open_read_queue(size_t depth) override;

    uint64_t size() const override { return size_; }
    size_t direct_alignment() const override { return direct_fd_ >= 0 ? kDirectAlignment : 0; }
    const char* kind() const override { return direct_fd_ >= 0 ? "file-direct" : "file"; }

    // How many reads took the device path and how many the page cache.
    uint64_t direct_reads() const { return direct_reads_.load(std::memory_order_relaxed); }
    uint64_t cached_reads() const { return cached_reads_.load(std::memory_order_relaxed); }

private:
    class DirectReadQueue;
    // Satisfies the logical block size of every device in use; also the page size.
    static constexpr size_t kDirectAlignment = 4096;
    FileRangeTransport(int fd, int direct_fd, uint64_t size)
        : fd_(fd), direct_fd_(direct_fd), size_(size) {}
    ReadResult do_read(uint64_t offset, void* dst, size_t bytes) override;
    ReadResult do_read_segments(uint64_t offset, const std::vector<ReadSegment>& segments) override;
    ReadResult read_direct(uint64_t offset, void* dst, size_t bytes);
    int fd_ = -1;
    int direct_fd_ = -1;
    uint64_t size_ = 0;
    std::atomic<uint64_t> direct_reads_{0};
    std::atomic<uint64_t> cached_reads_{0};
};

// Bytes already in this process's address space, copied on read. The memory
// must outlive the transport; pass an owner to tie the two together.
class MemoryRangeTransport final : public RangeTransport {
public:
    MemoryRangeTransport(const void* data, uint64_t size, std::shared_ptr<void> owner = nullptr)
        : data_(static_cast<const uint8_t*>(data)), size_(size), owner_(std::move(owner)) {}

    uint64_t size() const override { return size_; }
    const char* kind() const override { return "memory"; }

private:
    ReadResult do_read(uint64_t offset, void* dst, size_t bytes) override;
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
    std::shared_ptr<void> owner_;
};

}  // namespace mollm
