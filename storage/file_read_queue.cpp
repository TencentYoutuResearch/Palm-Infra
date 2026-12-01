#include "storage/range_transport.h"

#if defined(__linux__)
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace mollm {

#if defined(__linux__)
class FileRangeTransport::DirectReadQueue final : public RangeReadQueue {
    struct Slot {
        iocb op{};
        Clock::time_point sample_start{};
        bool busy = false;
    };
    std::shared_ptr<FileRangeTransport> file_;
    std::vector<Slot> slots_;
    struct FinishedRead { size_t slot; ReadResult result; };
    std::vector<FinishedRead> ready_;
    aio_context_t ctx_ = 0;
    size_t outstanding_ = 0;
    uint64_t native_full_reads_ = 0;

    void destroy_context() {
        if (!ctx_) return;
        // io_destroy waits until the kernel can no longer touch the buffers.
        long rc;
        do { rc = syscall(SYS_io_destroy, ctx_); } while (rc < 0 && errno == EINTR);
        if (rc < 0) {
            std::fprintf(stderr, "range transport: io_destroy: %s\n", std::strerror(errno));
            // With unreapable live requests we cannot safely return borrowed memory.
            if (outstanding_) std::terminate();
        }
        ctx_ = 0;
    }

public:
    DirectReadQueue(std::shared_ptr<FileRangeTransport> file, size_t depth)
        : file_(std::move(file)), slots_(depth) {
        ready_.reserve(depth);
    }
    bool open() { return syscall(SYS_io_setup, unsigned(slots_.size()), &ctx_) == 0; }
    size_t max_depth() const override { return slots_.size(); }
    bool supports_worker_decode_poll() const override { return true; }
    ~DirectReadQueue() override {
        while (outstanding_) wait();
        if (ctx_)
            std::fprintf(stderr, "range transport: native AIO full reads=%llu\n",
                         static_cast<unsigned long long>(native_full_reads_));
        destroy_context();
    }

    bool submit(size_t slot, uint64_t offset, void* dst, size_t bytes) override {
        if (!ctx_ || slot >= slots_.size() || slots_[slot].busy || !dst || !bytes ||
            offset >= file_->size_ || offset % kDirectAlignment || bytes % kDirectAlignment ||
            reinterpret_cast<uintptr_t>(dst) % kDirectAlignment) return false;
        auto& s = slots_[slot];
        s.op = {};
        s.op.aio_data = slot;
        s.op.aio_lio_opcode = IOCB_CMD_PREAD;
        s.op.aio_fildes = file_->direct_fd_;
        s.op.aio_buf = reinterpret_cast<uintptr_t>(dst);
        s.op.aio_offset = offset;
        s.op.aio_nbytes = bytes;
        s.busy = true;
        ++outstanding_;
        ++file_->direct_reads_;
        s.sample_start = file_->begin_read(bytes);
        iocb* op = &s.op;
        long rc;
        do { rc = syscall(SYS_io_submit, ctx_, 1, &op); } while (rc < 0 && errno == EINTR);
        if (rc != 1) {
            // No request was accepted. Keep the O_DIRECT and completion contracts
            // even on a filesystem that declines asynchronous submission.
            ready_.push_back({slot, file_->read_direct(offset, dst, bytes)});
        }
        return true;
    }

    Completion wait() override {
        static const std::atomic<bool> blocking{false};
        return wait_for_completion(blocking);
    }

    bool can_try_wait() const override { return true; }
    bool try_wait(Completion& done) override { return outstanding_ && reap(0, done); }

    Completion wait_for_completion(const std::atomic<bool>& poll) override {
        Completion done;
        while (!reap(poll.load(std::memory_order_relaxed) ? 0 : 1, done)) {}
        return done;
    }

private:
    bool reap(long minimum, Completion& done) {
        if (ready_.empty()) {
            io_event event{};
            long rc;
            do {
                // min_nr=0 reaps an available completion without sleeping.
                // Recheck the scope so pending reads can drain with a blocking
                // wait after generation ends or the cache begins shutting down.
                rc = syscall(SYS_io_getevents, ctx_, minimum, 1L, &event, nullptr);
            } while (rc < 0 && errno == EINTR);
            if (rc == 0) return false;
            if (rc == 1) {
                const size_t slot = event.data;
                const auto& op = slots_[slot].op;
                const size_t expected = std::min<uint64_t>(op.aio_nbytes, file_->size_ - op.aio_offset);
                const size_t got = event.res > 0 ? size_t(event.res) : 0;
                ReadResult result{event.res >= 0 && !event.res2 && got == expected, got, got};
                if (result.ok) ++native_full_reads_;
                if (!event.res2 && got && got < expected && got % kDirectAlignment == 0) {
                    auto rest = file_->read_direct(op.aio_offset + got,
                        reinterpret_cast<uint8_t*>(op.aio_buf) + got, op.aio_nbytes - got);
                    result = {rest.ok, got + rest.bytes, got + rest.bytes};
                }
                ready_.push_back({slot, result});
            } else {
                std::fprintf(stderr, "range transport: io_getevents: %s\n", std::strerror(errno));
                destroy_context();
                for (size_t i = 0; i < slots_.size(); ++i)
                    if (slots_[i].busy) ready_.push_back({i, {false, 0}});
            }
        }
        const auto completion = ready_.back();
        ready_.pop_back();
        auto& s = slots_[completion.slot];
        file_->finish_read(s.op.aio_nbytes, s.sample_start, completion.result);
        s.busy = false;
        --outstanding_;
        done = {completion.slot, completion.result.ok};
        return true;
    }
};
#endif

std::unique_ptr<RangeReadQueue> FileRangeTransport::open_read_queue(size_t depth) {
#if defined(__linux__)
    if (direct_fd_ >= 0 && depth && depth <= std::numeric_limits<int>::max()) {
        auto queue = std::make_unique<DirectReadQueue>(shared_from_this(), depth);
        if (queue->open()) return queue;
        std::fprintf(stderr, "range transport: io_setup unavailable (%s), using pread workers\n",
                     std::strerror(errno));
    }
#else
    (void)depth;
#endif
    return {};
}

}  // namespace mollm
