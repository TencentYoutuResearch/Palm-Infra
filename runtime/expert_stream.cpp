#include "runtime/expert_stream.h"

#include <algorithm>
#include <iterator>
#include <utility>


bool ExpertStream::begin(const ExpertSource* gate_up, const ExpertSource* down,
                          const std::vector<int>& wanted,
                          const std::vector<int>& route_expert,
                          const std::vector<float>& route_weight,
                          const std::vector<int>& route_token,
                          const std::vector<int>& route_order,
                          bool with_shared, bool native, bool submit) {
    gate_up_ = gate_up;
    down_ = down;
    wanted_ = wanted;
    std::sort(wanted_.begin(), wanted_.end());
    wanted_.erase(std::unique(wanted_.begin(), wanted_.end()), wanted_.end());
    route_weight_ = route_weight;
    route_token_ = route_token;
    native_ = native;
    failed_ = false;
    done_ = false;
    remaining_ = wanted_.size();
    shared_pending_ = with_shared ? 1 : 0;
    routes_of_wanted_.assign(wanted_.size(), {});
    if (!provider_) return false;

    // Group the caller's routes by expert, keeping the caller's relative
    // order inside each expert.
    const size_t routes = route_order.empty() ? route_expert.size() : route_order.size();
    for (size_t i = 0; i < routes; ++i) {
        const int route = route_order.empty() ? static_cast<int>(i) : route_order[i];
        if (route < 0 || static_cast<size_t>(route) >= route_expert.size()) continue;
        const auto found = std::lower_bound(wanted_.begin(), wanted_.end(), route_expert[route]);
        if (found == wanted_.end() || *found != route_expert[route]) continue;
        routes_of_wanted_[static_cast<size_t>(found - wanted_.begin())].push_back(route);
    }

    // Submit the whole demand before anything is computed, so the workers
    // start reading while the caller works on what is already resident.
    if (submit && !provider_->request_many(gate_up_, down_, wanted_)) {
        failed_ = true;
        return false;
    }
    queue_ = provider_->ready_queue(gate_up_, down_, wanted_);
    if (!queue_) {
        failed_ = true;
        return false;
    }
    return true;
}

ExpertUnit ExpertStream::terminal(ExpertUnitKind kind) {
    ExpertUnit unit;
    unit.kind = kind;
    return unit;
}

ExpertUnit ExpertStream::make_routed(ReadyExpertBatch& batch) {
    ExpertUnit unit;
    unit.kind = ExpertUnitKind::Routed;
    unit.experts = batch.experts;
    unit.leases = std::move(batch.leases);
    for (size_t i = 0; i < unit.experts.size(); ++i) {
        const int expert = unit.experts[i];
        const auto found = std::lower_bound(wanted_.begin(), wanted_.end(), expert);
        if (found == wanted_.end() || *found != expert) continue;
        for (const int route : routes_of_wanted_[static_cast<size_t>(found - wanted_.begin())]) {
            unit.route_slot.push_back(route);
            unit.route_weight.push_back(route < static_cast<int>(route_weight_.size())
                                            ? route_weight_[route] : 0.f);
            unit.route_token.push_back(route < static_cast<int>(route_token_.size())
                                           ? route_token_[route] : -1);
            unit.route_expert.push_back(expert);
            unit.route_lease.push_back(static_cast<int>(i));
        }
    }
    if (remaining_ >= unit.experts.size()) remaining_ -= unit.experts.size();
    else remaining_ = 0;
    return unit;
}

ExpertUnit ExpertStream::poll() {
    if (failed_) return terminal(ExpertUnitKind::Failed);
    if (done_) return terminal(ExpertUnitKind::Done);
    if (shared_pending_ > 0) {
        --shared_pending_;
        return terminal(ExpertUnitKind::Shared);
    }
    if (!queue_) return terminal(ExpertUnitKind::Done);
    auto batch = queue_->take(false, native_);
    switch (batch.status) {
        case ExpertBatchStatus::Ready:
            if (batch.experts.empty()) return terminal(ExpertUnitKind::Empty);
            return make_routed(batch);
        case ExpertBatchStatus::Done:
            done_ = true;
            remaining_ = 0;
            return terminal(ExpertUnitKind::Done);
        case ExpertBatchStatus::Failed:
            failed_ = true;
            return terminal(ExpertUnitKind::Failed);
        case ExpertBatchStatus::Pending:
        default:
            return terminal(ExpertUnitKind::Empty);
    }
}

ExpertUnit ExpertStream::next() {
    ExpertUnit unit = poll();
    if (unit.kind != ExpertUnitKind::Empty) return unit;
    if (failed_ || done_ || !queue_) return terminal(ExpertUnitKind::Done);
    auto batch = queue_->take(true, native_);
    switch (batch.status) {
        case ExpertBatchStatus::Ready:
            if (batch.experts.empty()) break;
            return make_routed(batch);
        case ExpertBatchStatus::Done:
            done_ = true;
            remaining_ = 0;
            return terminal(ExpertUnitKind::Done);
        case ExpertBatchStatus::Failed:
            failed_ = true;
            return terminal(ExpertUnitKind::Failed);
        case ExpertBatchStatus::Pending:
        default:
            break;
    }
    return terminal(ExpertUnitKind::Empty);
}

bool ExpertStream::take_expert(int expert, ExpertLease& lease, bool wait) {
    if (failed_ || !provider_) return false;
    const bool borrowed = native_
        ? provider_->borrow_native(gate_up_, down_, expert, lease, wait)
        : provider_->borrow(gate_up_, down_, expert, lease, wait);
    if (!borrowed) return false;
    const auto found = std::lower_bound(wanted_.begin(), wanted_.end(), expert);
    if (found != wanted_.end() && *found == expert && remaining_ > 0) --remaining_;
    return true;
}

void ExpertStream::retire(ExpertUnit& unit) {
    for (auto& lease : unit.leases) lease.finish_use();
    unit.leases.clear();
    unit.experts.clear();
    unit.route_slot.clear();
    unit.route_weight.clear();
    unit.route_token.clear();
    unit.route_expert.clear();
    unit.route_lease.clear();
}

