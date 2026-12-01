#include "storage/dual_source_transport.h"

#include <algorithm>
#include <deque>

namespace mollm {
namespace {
constexpr size_t remote_depth = 2;
constexpr size_t local_depth = 8;
} // namespace

DualSourceTransport::DualSourceTransport(std::shared_ptr<RangeTransport> remote,
        std::shared_ptr<RangeTransport> local, size_t bytes, std::vector<unsigned> table)
    : remote_(std::move(remote)), local_(std::move(local)), expert_bytes_(bytes),
      local_eighths_(std::move(table)) {}

std::shared_ptr<DualSourceTransport> DualSourceTransport::create(std::shared_ptr<RangeTransport> remote,
        std::shared_ptr<RangeTransport> local, size_t bytes, std::vector<unsigned> table) {
    if (!remote || !local || remote->size() != local->size() || !bytes || table.size() < 2 ||
        table.front() != 0 || table.size() > UINT32_MAX / 8 || bytes > SIZE_MAX / 8) return {};
    const size_t a = local->direct_alignment();
    if (!a || (a & (a - 1)) || bytes / 8 < a) return {};
    for (size_t i = 1; i < table.size(); ++i)
        if (table[i] > 8 * i) return {};
    return std::shared_ptr<DualSourceTransport>(
        new DualSourceTransport(std::move(remote), std::move(local), bytes, std::move(table)));
}

bool DualSourceTransport::register_destination(void* base, size_t len,
        std::unique_ptr<DestinationRegistration>& token) {
    return remote_->register_destination(base, len, token);
}

RangeTransport::ReadResult DualSourceTransport::do_read(uint64_t off, void* dst, size_t bytes) {
    const bool ok = remote_->read(off, dst, bytes);
    return {ok, ok ? bytes : 0};
}

class DualSourceTransport::Queue final : public RangeReadQueue {
    struct Part {
        size_t slot;
        uint64_t offset;
        uint8_t* dst;
        size_t bytes;
    };
    struct Plane {
        std::unique_ptr<RangeReadQueue> queue;
        std::vector<Part> inflight;
        std::vector<size_t> available;
        std::deque<Part> pending;

        Plane(std::unique_ptr<RangeReadQueue> q, size_t opened_depth)
            : queue(std::move(q)), inflight(std::min(opened_depth, queue->max_depth())) {
            for (size_t i = 0; i < inflight.size(); ++i) available.push_back(i);
        }
        bool active() const { return available.size() != inflight.size(); }
        bool can_dispatch_hint() const {
            return !available.empty() && pending.empty() && queue->can_dispatch_hint();
        }
    };
    struct Slot {
        size_t remaining = 0, bytes = 0, local = 0;
        ReadResult result{true, 0};
        Clock::time_point start{};
    };

    std::shared_ptr<DualSourceTransport> source_;
    std::vector<Slot> slots_;
    std::deque<Completion> done_;
    Plane net_, disk_;
    size_t outstanding_ = 0;

    void finish(const Plane& plane, const Part& part, bool ok) {
        Slot& s = slots_[part.slot];
        if (ok) {
            if (&plane == &disk_) {
                s.result.bytes += s.local;
                s.result.direct_file_bytes += std::min<uint64_t>(part.bytes, source_->size() - part.offset);
                source_->local_payload_ += s.local;
            } else {
                s.result.bytes += part.bytes;
            }
        } else {
            s.result.ok = false;
        }
        if (--s.remaining) return;
        source_->finish_read(s.bytes, s.start, s.result);
        if (s.result.ok && s.local && s.local < s.bytes) ++source_->splits_;
        done_.push_back({part.slot, s.result.ok});
    }

    void submit_pending(Plane& plane) {
        while (!plane.available.empty() && !plane.pending.empty()) {
            const auto part = plane.pending.front();
            plane.pending.pop_front();
            const size_t id = plane.available.back();
            if (plane.queue->submit(id, part.offset, part.dst, part.bytes)) {
                plane.available.pop_back();
                plane.inflight[id] = part;
            } else {
                finish(plane, part, false);
            }
        }
    }

    void retire(Plane& plane, Completion c) {
        finish(plane, plane.inflight[c.slot], c.ok);
        plane.available.push_back(c.slot);
        submit_pending(plane);
    }

    // Keep whole remote experts first. At the boundary, at most one expert
    // per calibrated window contributes a page-aligned suffix to the disk.
    size_t prefix_bytes(uint64_t off, size_t bytes, size_t index, size_t count) const {
        if (bytes != source_->expert_bytes_ || !count || index >= count) return bytes;
        const size_t window = source_->local_eighths_.size() - 1;
        const size_t base = index - index % window;
        const size_t n = std::min(window, count - base);
        const size_t local = source_->local_eighths_[n];
        const size_t relative = index - base;
        const size_t first_local_whole = n - local / 8;
        if (relative >= first_local_whole) return 0;
        if (local % 8 == 0 || relative + 1 != first_local_whole) return bytes;
        const size_t a = source_->slot_file_alignment();
        const size_t skip = off % a;
        const size_t target = skip + bytes * (8 - local % 8) / 8;
        return ((target + a / 2) & ~(a - 1)) - skip;
    }
public:
    Queue(std::shared_ptr<DualSourceTransport> source, size_t depth,
          std::unique_ptr<RangeReadQueue> net, std::unique_ptr<RangeReadQueue> disk)
        : source_(std::move(source)), slots_(depth),
          net_(std::move(net), std::min(depth, remote_depth)),
          disk_(std::move(disk), std::min(depth, local_depth)) {}
    ~Queue() override { while (outstanding_) wait(); }
    size_t max_depth() const override { return slots_.size(); }
    bool can_dispatch_hint() const override {
        return net_.can_dispatch_hint() && disk_.can_dispatch_hint();
    }
    bool prefers_active_decode() const override { return true; }
    bool submit(size_t id, uint64_t off, void* dst, size_t n) override {
        return submit_expert(id, off, dst, n, 0, 0, 0, 0);
    }
    bool submit_expert(size_t id, uint64_t off, void* dst, size_t bytes, size_t index,
                       size_t count, size_t before, size_t after) override {
        if (id >= slots_.size() || !dst || !bytes || off >= source_->size() || bytes > source_->size() - off)
            return false;
        const size_t prefix = prefix_bytes(off, bytes, index, count);
        const size_t local = bytes - prefix;
        auto* data = static_cast<uint8_t*>(dst);
        Part disk{};
        if (local) {
            const size_t a = source_->slot_file_alignment();
            const size_t lead = (off + prefix) % a;
            const size_t trail = (a - (off + bytes) % a) % a;
            if ((lead && prefix) || lead > before || trail > after ||
                reinterpret_cast<uintptr_t>(data + prefix) % a != lead) return false;
            disk = {id, off + prefix - lead, data + prefix - lead, lead + local + trail};
        }
        Slot& s = slots_[id];
        if (s.bytes) return false; // The logical slot remains borrowed until wait().
        s.bytes = bytes;
        s.local = local;
        s.remaining = size_t(prefix != 0) + size_t(local != 0);
        s.start = source_->begin_read(bytes);
        ++outstanding_;
        if (prefix) {
            net_.pending.push_back({id, off, data, prefix});
            submit_pending(net_);
        }
        if (local) {
            disk_.pending.push_back(disk);
            submit_pending(disk_);
        }
        return true;
    }
    Completion wait() override {
        static const std::atomic<bool> blocking{false};
        return wait_for_completion(blocking);
    }
    Completion wait_for_completion(const std::atomic<bool>& poll) override {
        // One owner drives both device queues. Check both before blocking,
        // and keep reaping either device while the decode poll scope is active.
        while (done_.empty()) {
            if (net_.active() && disk_.active()) {
                Completion c;
                if (net_.queue->try_wait(c)) retire(net_, c);
                if (disk_.queue->try_wait(c)) retire(disk_, c);
                if (!done_.empty() || !net_.active() || !disk_.active()) continue;
                if (poll.load(std::memory_order_relaxed) && net_.queue->can_try_wait()
                        && disk_.queue->can_try_wait()) continue;
            }
            auto& plane = net_.active() ? net_ : disk_;
            retire(plane, plane.queue->wait_for_completion(poll));
        }
        const auto c = done_.front();
        done_.pop_front();
        slots_[c.slot] = {};
        --outstanding_;
        return c;
    }
};

std::unique_ptr<RangeReadQueue> DualSourceTransport::open_read_queue(size_t depth) {
    if (!depth) return {};
    auto net = remote_->open_read_queue(std::min(depth, remote_depth));
    auto disk = local_->open_read_queue(std::min(depth, local_depth));
    if (!net || !disk || !net->max_depth() || !disk->max_depth()) return {};
    return std::make_unique<Queue>(shared_from_this(), depth, std::move(net), std::move(disk));
}

} // namespace mollm
