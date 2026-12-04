#include "runtime/expert_provider.h"

#include <algorithm>

std::vector<int> ExpertReadyQueue::next_ids(bool) {
    std::vector<int> ids;
    for (int id : pending_) {
        if (gate_->provider->is_ready(gate_, down_, id)) ids.push_back(id);
    }
    return ids;
}

ReadyExpertBatch ExpertReadyQueue::take(bool wait, bool native) {
    ReadyExpertBatch batch;
    if (failed_ || pending_.empty()) {
        batch.status = failed_ ? ExpertBatchStatus::Failed : ExpertBatchStatus::Done;
        return batch;
    }

    auto deliver = [&](int id, bool block) {
        auto it = std::find(pending_.begin(), pending_.end(), id);
        if (it == pending_.end()) return false;
        ExpertLease lease;
        auto& provider = *gate_->provider;
        if (!(native ? provider.borrow_native(gate_, down_, id, lease, block)
                     : provider.borrow(gate_, down_, id, lease, block))) return false;
        batch.experts.push_back(id);
        batch.leases.push_back(std::move(lease));
        pending_.erase(it);
        return true;
    };

    // Completion notifications are hints. Eviction between notification and
    // borrow leaves that ID pending and cannot discard other successful borrows.
    for (int id : next_ids(wait)) deliver(id, false);
    if (!batch.experts.empty()) {
        batch.status = ExpertBatchStatus::Ready;
        return batch;
    }
    // Providers without completion notifications, or entries evicted since
    // notification, can make progress through their ordinary demand read.
    if (wait && !failed_) {
        failed_ = !deliver(pending_.front(), true);
        if (!failed_) batch.status = ExpertBatchStatus::Ready;
    }
    if (failed_) batch.status = ExpertBatchStatus::Failed;
    return batch;
}

std::shared_ptr<ExpertReadyQueue> ExpertProvider::ready_queue(
    const ExpertSource* gate, const ExpertSource* down, const std::vector<int>& experts) {
    return std::shared_ptr<ExpertReadyQueue>(new ExpertReadyQueue(gate, down, experts));
}
