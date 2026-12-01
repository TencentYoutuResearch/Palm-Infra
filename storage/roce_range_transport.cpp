#include "storage/roce_range_transport.h"

#include <infiniband/verbs.h>
#include <algorithm>
#include <iterator>
#include <cstdio>
#include <map>

namespace mollm {
namespace {

class RoceTransport final : public RangeTransport {
    struct Pool final : DestinationRegistration {
        Pool(RoceTransport& owner, ibv_mr* mr) : owner(owner), mr(mr) {}
        ~Pool() override {
            std::lock_guard<std::mutex> lock(owner.mutex_);
            owner.pools_.erase(reinterpret_cast<uintptr_t>(mr->addr));
            ibv_dereg_mr(mr);
        }
        RoceTransport& owner;
        ibv_mr* mr;
    };

public:
    RoceTransport(std::shared_ptr<ibv_qp> qp, uint64_t addr, uint32_t key,
                  uint64_t size, uint32_t max_message)
        : qp_(std::move(qp)), addr_(addr), key_(key), size_(size), max_message_(max_message) {}

    uint64_t size() const override { return size_; }
    const char* kind() const override { return "roce"; }

    bool register_destination(void* data, size_t bytes,
                              std::unique_ptr<DestinationRegistration>& token) override {
        token.reset();
        std::lock_guard<std::mutex> lock(mutex_);
        const auto base = reinterpret_cast<uintptr_t>(data);
        if (!data || !bytes || bytes > UINTPTR_MAX - base) return false;
        auto next = pools_.lower_bound(base);
        if (next != pools_.end() && next->first < base + bytes) return false;
        if (next != pools_.begin()) {
            auto prev = std::prev(next);
            if (base - prev->first < prev->second->length) return false;
        }
        auto entry = pools_.emplace_hint(next, base, nullptr);
        auto* mr = ibv_reg_mr(qp_->pd, data, bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!mr) {
            std::perror("RoCE: register destination pool");
            pools_.erase(entry);
            return false;
        }
        try {
            token = std::make_unique<Pool>(*this, mr);
        } catch (...) {
            pools_.erase(entry);
            ibv_dereg_mr(mr);
            throw;
        }
        entry->second = mr;
        return true;
    }

private:
    ReadResult do_read(uint64_t off, void* dst, size_t bytes) override {
        if (off > size_ || bytes > size_ - off) return {false, 0};
        if (!bytes) return {true, 0};
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) return {false, 0};
        const auto base = reinterpret_cast<uintptr_t>(dst);
        ibv_mr* mr = nullptr;
        auto next = pools_.upper_bound(base);
        if (next != pools_.begin()) {
            auto prev = std::prev(next);
            auto delta = base - prev->first;
            if (delta < prev->second->length && bytes <= prev->second->length - delta)
                mr = prev->second;
        }
        std::unique_ptr<ibv_mr, decltype(&ibv_dereg_mr)> temporary(nullptr, ibv_dereg_mr);
        if (!mr) {
            temporary.reset(ibv_reg_mr(qp_->pd, dst, bytes, IBV_ACCESS_LOCAL_WRITE));
            if (!temporary) { std::perror("RoCE: register read buffer"); return {false, 0}; }
            mr = temporary.get();
        }
        size_t done = 0;
        while (done < bytes) {
            auto count = static_cast<uint32_t>(std::min<size_t>(bytes - done, max_message_));
            ibv_sge sge{base + done, count, mr->lkey};
            ibv_send_wr wr{}, *bad{};
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_READ;
            wr.send_flags = IBV_SEND_SIGNALED;
            wr.wr.rdma.remote_addr = addr_ + off + done;
            wr.wr.rdma.rkey = key_;
            if (ibv_post_send(qp_.get(), &wr, &bad)) return {false, done};
            ibv_wc wc{};
            int n;
            do { n = ibv_poll_cq(qp_->send_cq, 1, &wc); } while (n == 0);
            if (n < 0 || wc.status != IBV_WC_SUCCESS) {
                // After a transport failure, the caller must replace the QP.
                // A poll error supplies no completion. Reset the exclusive QP
                // before returning its buffer to the caller for reuse.
                failed_ = true;
                if (n < 0) {
                    ibv_qp_attr reset{};
                    reset.qp_state = IBV_QPS_RESET;
                    if (ibv_modify_qp(qp_.get(), &reset, IBV_QP_STATE))
                        std::fprintf(stderr, "RoCE: failed to reset QP after CQ error\n");
                }
                std::fprintf(stderr, "RoCE: RDMA read failed at offset %llu (%s)\n",
                             static_cast<unsigned long long>(off + done),
                             n < 0 ? "CQ polling failed" : ibv_wc_status_str(wc.status));
                return {false, done};
            }
            done += count;
        }
        return {true, done};
    }

    std::shared_ptr<ibv_qp> qp_;
    uint64_t addr_;
    uint32_t key_;
    uint64_t size_;
    uint32_t max_message_;
    std::mutex mutex_;
    bool failed_ = false;
    std::map<uintptr_t, ibv_mr*> pools_;
};
}  // namespace

std::shared_ptr<RangeTransport> make_roce_transport(std::shared_ptr<ibv_qp> qp,
                                                    uint64_t addr, uint32_t key,
                                                    uint64_t bytes) {
    ibv_qp_attr attr{};
    ibv_qp_init_attr init{};
    ibv_port_attr port{};
    if (!qp || qp->qp_type != IBV_QPT_RC || bytes > UINT64_MAX - addr ||
        ibv_query_qp(qp.get(), &attr, IBV_QP_STATE | IBV_QP_PORT, &init) ||
        attr.qp_state != IBV_QPS_RTS || ibv_query_port(qp->context, attr.port_num, &port) ||
        !port.max_msg_sz) return {};
    return std::make_shared<RoceTransport>(std::move(qp), addr, key, bytes, port.max_msg_sz);
}
}  // namespace mollm
