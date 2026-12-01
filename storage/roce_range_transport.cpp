#include "storage/roce_range_transport.h"

#include <infiniband/verbs.h>
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <iterator>
#include <map>
#include <shared_mutex>

namespace mollm {
namespace {

struct Deregister {
    void operator()(ibv_mr* mr) const { ibv_dereg_mr(mr); }
};
using Regions = std::array<std::unique_ptr<ibv_mr, Deregister>, 2>;

struct Path {
    std::shared_ptr<ibv_qp> qp;
    uint32_t max_message = 0;
    bool reset = false;
};

bool open_path(Path& path, std::shared_ptr<ibv_qp> qp, unsigned window) {
    ibv_qp_attr attr{};
    ibv_qp_init_attr init{};
    ibv_port_attr port{};
    if (!qp || qp->qp_type != IBV_QPT_RC ||
        ibv_query_qp(qp.get(), &attr, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_CAP | IBV_QP_MAX_QP_RD_ATOMIC, &init) ||
        attr.qp_state != IBV_QPS_RTS || attr.cap.max_send_wr < window || attr.max_rd_atomic < window ||
        ibv_query_port(qp->context, attr.port_num, &port) || !port.max_msg_sz) return false;
    path = {std::move(qp), port.max_msg_sz};
    return true;
}

class RoceTransport final : public RoceRangeTransport, public std::enable_shared_from_this<RoceTransport> {
    struct Pool final : DestinationRegistration {
        Pool(RoceTransport& owner, uintptr_t base) : owner(owner), base(base) {}
        ~Pool() override {
            std::unique_lock<std::shared_mutex> lock(owner.pool_mutex_);
            owner.pools_.erase(base);
        }
        RoceTransport& owner;
        uintptr_t base;
    };

public:
    RoceTransport(std::array<Path, 2> paths, unsigned count, uint64_t addr, uint32_t key, uint64_t size)
        : paths_(std::move(paths)), count_(count), addr_(addr), key_(key), size_(size) {}

    uint64_t size() const override { return size_; }
    const char* kind() const override { return count_ == 2 ? "roce-striped" : "roce"; }
    uint64_t path_bytes(unsigned path) const override {
        return path < count_ ? path_bytes_[path].load(std::memory_order_relaxed) : 0;
    }

    bool register_destination(void* data, size_t bytes, std::unique_ptr<DestinationRegistration>& token) override {
        token.reset();
        const auto base = reinterpret_cast<uintptr_t>(data);
        if (!data || !bytes || bytes > UINTPTR_MAX - base) return false;
        std::unique_lock<std::shared_mutex> lock(pool_mutex_);
        auto next = pools_.lower_bound(base);
        if (next != pools_.end() && next->first < base + bytes) return false;
        if (next != pools_.begin()) {
            auto prev = std::prev(next);
            if (base - prev->first < (*prev->second)[0]->length) return false;
        }
        auto regions = std::make_shared<Regions>();
        if (!register_regions(data, bytes, *regions)) return false;
        auto entry = pools_.emplace_hint(next, base, std::move(regions));
        try {
            token = std::make_unique<Pool>(*this, base);
        } catch (...) {
            pools_.erase(entry);
            throw;
        }
        return true;
    }

private:
    bool register_regions(void* data, size_t bytes, Regions& regions) {
        for (unsigned i = 0; i < count_; ++i) {
            regions[i].reset(ibv_reg_mr(paths_[i].qp->pd, data, bytes, IBV_ACCESS_LOCAL_WRITE));
            if (!regions[i]) { std::perror("RoCE: register destination"); return false; }
        }
        return true;
    }

    struct Part {
        size_t offset = 0;
        uint32_t bytes = 0;
    };

    struct Request {
        std::array<Part, 2> parts{};
        std::array<bool, 2> posted{};
        uint64_t offset = 0;
        ReadResult result{true, 0};
        bool done = false;
    };

    std::shared_ptr<Regions> find_regions(void* dst, size_t bytes) {
        const auto base = reinterpret_cast<uintptr_t>(dst);
        std::shared_lock<std::shared_mutex> lock(pool_mutex_);
        auto next = pools_.upper_bound(base);
        if (next == pools_.begin()) return {};
        auto prev = std::prev(next);
        const auto delta = base - prev->first;
        const auto length = (*prev->second)[0]->length;
        return delta < length && bytes <= length - delta ? prev->second : nullptr;
    }

    bool valid(uint64_t off, void* dst, size_t bytes) const {
        return off <= size_ && bytes <= size_ - off && (!bytes || dst) &&
            bytes <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(dst);
    }

    // The mutex orders the two send queues identically. Each accepted request
    // stays in the FIFO until every successfully posted half is reaped.
    void post(Request& req, uintptr_t base, const Regions& regions) {
        if (failed_) { req.result.ok = false; req.done = true; return; }
        fifo_[(head_ + pending_) % count_] = &req;
        ++pending_;
        for (unsigned i = 0; i < count_; ++i) {
            const auto part = req.parts[i];
            if (!part.bytes) continue;
            ibv_sge sge{base + part.offset, part.bytes, regions[i]->lkey};
            ibv_send_wr wr{}, *bad{};
            wr.wr_id = reinterpret_cast<uintptr_t>(&req);
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_READ;
            wr.send_flags = IBV_SEND_SIGNALED;
            wr.wr.rdma.remote_addr = addr_ + req.offset + part.offset;
            wr.wr.rdma.rkey = key_;
            if (ibv_post_send(paths_[i].qp.get(), &wr, &bad)) {
                req.result.ok = false;
                break;
            }
            req.posted[i] = true;
        }
    }

    // One poller consumes the head. Other callers can post while it polls.
    // Blocking fallback reads may also retire requests belonging to a queue.
    void progress(std::unique_lock<std::mutex>& lock, bool block = true) {
        if (polling_) {
            if (block) changed_.wait(lock);
            return;
        }
        polling_ = true;
        auto& req = *fifo_[head_];
        if (block) lock.unlock();
        bool complete = true;
        for (unsigned i = 0; i < count_; ++i) {
            if (!req.posted[i]) continue;
            Path& path = paths_[i];
            if (path.reset) { req.result.ok = false; continue; }
            ibv_wc wc{};
            int n;
            do { n = ibv_poll_cq(path.qp->send_cq, 1, &wc); } while (block && n == 0);
            if (n == 0) { complete = false; continue; }
            req.posted[i] = false;
            if (n < 0 || wc.wr_id != reinterpret_cast<uintptr_t>(&req) || wc.status != IBV_WC_SUCCESS) {
                if (block) lock.lock();
                failed_ = true;
                req.result.ok = false;
                std::fprintf(stderr, "RoCE: read failed on path %u at offset %llu (%s)\n", i,
                             static_cast<unsigned long long>(req.offset + req.parts[i].offset),
                             n < 0 ? "CQ polling failed" : ibv_wc_status_str(wc.status));
                if (n < 0 || wc.wr_id != reinterpret_cast<uintptr_t>(&req)) {
                    ibv_qp_attr reset{};
                    reset.qp_state = IBV_QPS_RESET;
                    if (ibv_modify_qp(path.qp.get(), &reset, IBV_QP_STATE)) std::terminate();
                    path.reset = true;
                }
                if (block) lock.unlock();
            } else {
                path_bytes_[i].fetch_add(req.parts[i].bytes, std::memory_order_relaxed);
                req.result.bytes += req.parts[i].bytes;
            }
        }
        if (block) lock.lock();
        if (complete) {
            req.done = true;
            head_ = (head_ + 1) % count_;
            --pending_;
        }
        polling_ = false;
        if (block || complete) changed_.notify_all();
    }

    size_t first_bytes(size_t bytes) const { return count_ == 2 ? bytes - bytes / 2 : bytes; }

    ReadResult do_read(uint64_t off, void* dst, size_t bytes) override {
        if (!valid(off, dst, bytes)) return {false, 0};
        if (!bytes) return {true, 0};
        auto pool = find_regions(dst, bytes);
        Regions temporary;
        if (!pool && !register_regions(dst, bytes, temporary)) return {false, 0};
        const size_t first = first_bytes(bytes);
        std::array<size_t, 2> pos{0, first}, end{first, bytes};
        ReadResult total{true, 0};
        std::unique_lock<std::mutex> lock(queue_mutex_);
        while (total.bytes < bytes) {
            Request req;
            req.offset = off;
            for (unsigned i = 0; i < count_; ++i) {
                req.parts[i] = {pos[i], static_cast<uint32_t>(std::min<size_t>(end[i] - pos[i], paths_[i].max_message))};
                pos[i] += req.parts[i].bytes;
            }
            while (pending_ == count_) progress(lock);
            post(req, reinterpret_cast<uintptr_t>(dst), pool ? *pool : temporary);
            while (!req.done) progress(lock);
            total.bytes += req.result.bytes;
            if (!req.result.ok) return {false, total.bytes};
        }
        return total;
    }

    class Queue final : public RangeReadQueue {
        struct Slot {
            Request request;
            std::shared_ptr<Regions> pool;
            size_t bytes = 0;
            Clock::time_point start;
        };
        std::shared_ptr<RoceTransport> wire_;
        std::array<Slot, 2> slots_{};
        std::array<size_t, 2> order_{};
        size_t depth_, head_ = 0, count_ = 0;
    public:
        Queue(std::shared_ptr<RoceTransport> wire, size_t depth)
            : wire_(std::move(wire)), depth_(std::min<size_t>(depth, 2)) {}
        size_t max_depth() const override { return depth_; }
        bool prefers_active_decode() const override { return true; }
        ~Queue() override { while (count_) wait(); }

        bool submit(size_t id, uint64_t off, void* dst, size_t bytes) override {
            if (id >= depth_ || count_ == depth_ || slots_[id].pool || !bytes || !wire_->valid(off,dst,bytes))
                return false;
            auto first = wire_->first_bytes(bytes);
            if (first > wire_->paths_[0].max_message || bytes-first > wire_->paths_[1].max_message) return false;
            auto pool = wire_->find_regions(dst, bytes);
            if (!pool) return false;  // Unregistered destinations use blocking read.
            std::lock_guard<std::mutex> lock(wire_->queue_mutex_);
            if (wire_->pending_ == wire_->count_) return false;
            auto& s = slots_[id];
            s.pool = std::move(pool);
            s.bytes = bytes;
            s.start = wire_->begin_read(bytes);
            s.request = {};
            s.request.offset = off;
            s.request.parts[0] = {0, static_cast<uint32_t>(first)};
            s.request.parts[1] = {first, static_cast<uint32_t>(bytes-first)};
            wire_->post(s.request, reinterpret_cast<uintptr_t>(dst), *s.pool);
            order_[(head_ + count_) % depth_] = id;
            ++count_;
            return true;
        }
        bool can_try_wait() const override { return true; }
        bool try_wait(Completion& done) override {
            if (!count_) return false;
            std::unique_lock<std::mutex> lock(wire_->queue_mutex_);
            auto& request = slots_[order_[head_]].request;
            if (!request.done) wire_->progress(lock, false);
            if (!request.done) return false;
            lock.unlock();
            done = retire();
            return true;
        }
        Completion wait() override {
            auto& request = slots_[order_[head_]].request;
            std::unique_lock<std::mutex> lock(wire_->queue_mutex_);
            while (!request.done) wire_->progress(lock);
            lock.unlock();
            return retire();
        }
    private:
        Completion retire() {
            const size_t id = order_[head_];
            auto& s = slots_[id];
            bool ok = wire_->finish_read(s.bytes, s.start, s.request.result);
            s.pool.reset();
            head_ = (head_ + 1) % depth_;
            --count_;
            return {id, ok};
        }
    };

    std::unique_ptr<RangeReadQueue> open_read_queue(size_t depth) override {
        if (count_ != 2 || !depth) return {};
        return std::make_unique<Queue>(shared_from_this(), depth);
    }

    std::array<Path, 2> paths_;
    unsigned count_;
    uint64_t addr_;
    uint32_t key_;
    uint64_t size_;
    std::shared_mutex pool_mutex_;
    std::map<uintptr_t, std::shared_ptr<Regions>> pools_;
    std::mutex queue_mutex_;
    std::condition_variable changed_;
    std::array<Request*, 2> fifo_{};
    unsigned head_ = 0, pending_ = 0;
    bool polling_ = false;
    bool failed_ = false;
    std::array<std::atomic<uint64_t>, 2> path_bytes_{{0, 0}};
};
}  // namespace

std::shared_ptr<RangeTransport> make_roce_transport(std::shared_ptr<ibv_qp> qp, uint64_t addr,
                                                    uint32_t key, uint64_t bytes) {
    std::array<Path, 2> paths{};
    if (bytes > UINT64_MAX - addr || !open_path(paths[0], std::move(qp), 1)) return {};
    return std::make_shared<RoceTransport>(std::move(paths), 1, addr, key, bytes);
}

std::shared_ptr<RoceRangeTransport> make_striped_roce_transport(std::shared_ptr<ibv_qp> first,
        std::shared_ptr<ibv_qp> second, uint64_t addr, uint32_t key, uint64_t bytes) {
    std::array<Path, 2> paths{};
    if (!first || !second || first->send_cq == second->send_cq || bytes > UINT64_MAX - addr ||
        !open_path(paths[0], std::move(first), 2) || !open_path(paths[1], std::move(second), 2)) return {};
    return std::make_shared<RoceTransport>(std::move(paths), 2, addr, key, bytes);
}
}  // namespace mollm
