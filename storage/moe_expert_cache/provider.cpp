#include "storage/moe_expert_cache/cache.h"
#include "storage/moe_expert_cache/internal.h"
#include "storage/mapped_file.h"
#include "runtime/trace.h"

#include <algorithm>
#include <cassert>
#include <chrono>

namespace {
const MoeExpertTensorSource* expert_source(const ExpertSource* source) {
    return dynamic_cast<const MoeExpertTensorSource*>(source);
}
}  // namespace

uint64_t MoeExpertCache::prefetch_epoch(const ExpertSource* gate, const ExpertSource* down,
                                     size_t route_width, bool exact) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_io_ || fully_resident_ || ready_transaction_ ||
        !can_prefetch_pairs_locked(expert_source(gate), expert_source(down), route_width))
        return 0;
    const auto layout = layer_layouts_.find(gate->layer);
    if (layout == layer_layouts_.end() || layout->second.routed_epoch == forward_epoch_) return 0;
    if (!exact && layout->second.routed_epoch + 1 == forward_epoch_ &&
        layout->second.hot_passes >= LayerLayout::kHotPasses) return 0;
    return forward_epoch_;
}

void MoeExpertCache::hint_experts(const ExpertSource* gate, const ExpertSource* down, uint64_t epoch,
                               const std::vector<int>& ranked, const std::vector<float>& confidence,
                               bool exact) {
    const auto start = mollm_trace::now_ns();
    bool accepted;
    size_t count;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        count = exact ? ranked.size() : recommended_prefetch_count_locked(ranked.size());
        accepted = offer_prediction_locked(expert_source(gate), expert_source(down), epoch, ranked, confidence, count, !exact);
    }
    if (start) {
        std::string args = "{\"layer\":" + std::to_string(gate ? gate->layer : -1) +
            ",\"epoch\":" + std::to_string(epoch) + ",\"selected\":" + std::to_string(count) +
            ",\"accepted\":" + (accepted ? "true" : "false") + ",\"experts\":[";
        for (size_t i = 0; i < ranked.size(); ++i) {
            if (i) args += ',';
            args += std::to_string(ranked[i]);
        }
        args += "]}";
        mollm_trace::record_duration("ssd.predict", "hint_experts", start, mollm_trace::now_ns(), args);
    }
}

bool MoeExpertCache::borrow(const ExpertSource* gate, const ExpertSource* down,
                         int expert, ExpertLease& lease, bool wait) {
    if (!borrow_native(gate, down, expert, lease, wait)) return false;
    if (materialize_host(lease)) return true;
    lease.reset();
    return false;
}

bool MoeExpertCache::borrow_native(const ExpertSource* gate, const ExpertSource* down,
                                 int expert, ExpertLease& lease, bool wait) {
    lease.reset();
    Tensor gate_weight, down_weight;
    Entry* entry = nullptr;
    uint64_t use = 0;
    if (!acquire_impl(expert_source(gate), expert_source(down), expert,
                      gate_weight, down_weight, &entry, wait, &use))
        return false;
    lease = ExpertLease(*this, entry, gate_weight, down_weight, use);
    return true;
}

bool MoeExpertCache::materialize_host(ExpertLease& lease) {
    if (lease.owner_ != this || !lease.token_) return false;
#if defined(MOLLM_CUDA)
    const auto* entry = static_cast<const Entry*>(lease.token_);
    const auto& arena = entry->gate_up_data.arena;
    const int device = arena && arena->device_only ? arena->device_id : -1;
    if (device >= 0 && !lease.owned_payload) {
        MoeCudaDeviceScope scope(device);
        if (!scope.ok) { lease.reset(); return false; }
        struct HostCopy { std::unique_ptr<uint8_t[]> buffers[4]; };
        auto copy = std::make_shared<HostCopy>();
        for (int component = 0; component < 4; ++component) {
            const auto& buffer = component_buffer(*entry, component);
            if (buffer.empty()) continue;
            copy->buffers[component].reset(new uint8_t[buffer.size()]);
            if (cudaMemcpy(copy->buffers[component].get(), buffer.data(), buffer.size(),
                    cudaMemcpyDeviceToHost) != cudaSuccess) {
                lease.reset(); return false;
            }
        }
        for (int projection = 0; projection < 2; ++projection) {
            const auto* source = projection == 0 ? entry->gate_up : entry->down;
            if (source->resident_nvfp4_gate_codes_kmajor) {
                const auto& spec = source->spec;
                auto* weights = copy->buffers[projection * 2].get();
                const bool pair = (spec.flags & MappedFile::FLAG_NVFP4_Q8_PAIR) != 0;
                const size_t blocks = pair ? 320 : 1280, tile_bytes = pair ? 128 : 32;
                std::vector<uint8_t> original_weights(spec.data_bytes);
                for (size_t q = 0; q < 40; ++q)
                    for (size_t row = 0; row < blocks; ++row)
                        std::memcpy(original_weights.data() + (row * 40 + q) * tile_bytes,
                            weights + (q * blocks + row) * tile_bytes, tile_bytes);
                std::memcpy(weights, original_weights.data(), original_weights.size());
                if(source->resident_nvfp4_gate_scales_kmajor) {
                    auto* scales=copy->buffers[projection*2+1].get();
                    std::vector<uint8_t> original_scales(size_t(spec.rows)*spec.groups_per_row);
                    for(int row=0;row<1280;++row)for(int group=0;group<160;++group)
                        original_scales[size_t(row)*160+group]=
                            scales[(size_t(group/4)*1280+row)*4+group%4];
                    std::memcpy(scales,original_scales.data(),original_scales.size());
                }
                continue; // Row-global scales remain canonical.
            }
            if (!source->resident_nvfp4_mma_layout) continue;
            const auto& spec = source->spec;
            auto* weights = copy->buffers[projection * 2].get();
            auto* scales = copy->buffers[projection * 2 + 1].get();
            std::vector<uint8_t> original_weights(spec.data_bytes);
            const size_t block_bytes = static_cast<size_t>(spec.rows) * spec.groups_per_row;
            std::vector<uint8_t> original_scales(block_bytes);
            const bool pair = (spec.flags & MappedFile::FLAG_NVFP4_Q8_PAIR) != 0;
            for (int row = 0; row < spec.rows; ++row) {
                for (int col = 0; col < spec.cols; col += 8) {
                    const size_t tile = static_cast<size_t>(row / 16) * (spec.cols / 64) + col / 64;
                    const size_t native = (tile * 128 + ((col % 64 / 32) * 2 + row % 16 / 8) * 32
                        + (row % 8) * 4 + col % 32 / 8) * 4;
                    const size_t target = pair
                        ? (static_cast<size_t>(row / 4) * spec.groups_per_row + col / 16) * 32
                            + (row % 4) * 8 + (col % 16) / 2
                        : static_cast<size_t>(row) * (spec.cols / 2) + col / 2;
                    std::memcpy(original_weights.data() + target, weights + native, 4);
                }
                for (unsigned group = 0; group < spec.groups_per_row; ++group) {
                    const size_t tile = static_cast<size_t>(row / 16) * (spec.cols / 64) + group / 4;
                    original_scales[static_cast<size_t>(row) * spec.groups_per_row + group] =
                        scales[tile * 64 + (row % 8) * 8 + (row % 16 / 8) * 4 + group % 4];
                }
            }
            std::memcpy(weights, original_weights.data(), original_weights.size());
            std::memcpy(scales, original_scales.data(), original_scales.size());
        }
        lease.gate_up = make_tensor(*entry->gate_up, copy->buffers[0].get(), copy->buffers[1].get());
        lease.down = make_tensor(*entry->down, copy->buffers[2].get(), copy->buffers[3].get());
        lease.gate_up.nvfp4_mma_layout = false;
        lease.down.nvfp4_mma_layout = false;
        lease.gate_up.nvfp4_gate_codes_kmajor = false;
        lease.down.nvfp4_gate_codes_kmajor = false;
        lease.gate_up.nvfp4_gate_scales_kmajor = false;
        lease.down.nvfp4_gate_scales_kmajor = false;
        lease.owned_payload = std::move(copy);
    }
#endif
    return true;
}

#if defined(__APPLE__)
bool MoeExpertCache::get_or_register_borrowed_buffers(
    const ExpertLease& lease,
    const std::function<std::unique_ptr<MoeExpertBufferRegistration>(void*, size_t)>& factory,
    MoeExpertRegisteredPair& out) {
    out = {};
    if (lease.owner_ != this || !lease.token_ || !factory) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    auto* entry = static_cast<Entry*>(lease.token_);
    if (!entry->is_ready() || entry->pins == 0 ||
        lease.gate_up.data != entry->gate_up_data.data() ||
        lease.down.data != entry->down_data.data())
        return false;

    auto register_buffer = [&](ByteBuffer& buffer, MoeExpertRegisteredBuffer& view) {
        if (!buffer.storage || !buffer.active_bytes ||
            buffer.payload_offset >= buffer.active_bytes)
            return false;
        if (!buffer.registration)
            buffer.registration = factory(buffer.storage, buffer.active_bytes);
        if (!buffer.registration) return false;
        view = {buffer.registration.get(), buffer.payload_offset, buffer.active_bytes};
        return true;
    };
    MoeExpertRegisteredPair pair;
    if (!register_buffer(entry->gate_up_data, pair.gate_up) ||
        !register_buffer(entry->down_data, pair.down))
        return false;
    out = pair;
    return true;
}
#endif

void MoeExpertCache::release_lease(void* token) noexcept {
    release_consumed_lease(token, 0);
}

void MoeExpertCache::release_consumed_lease(void* token, uint64_t use) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto* entry = static_cast<Entry*>(token);
        assert(entry && entry->pins > 0);
        --entry->pins;
        if (use && !entry->pins && !entry->raw_view && entry->used_at == use &&
            entry->forward_epoch == forward_epoch_)
            entry->consumed_at = use;
    }
    ready_cv_.notify_all();
}

bool MoeExpertCache::borrow_resident_layer(
    const ExpertSource* gate_source, const ExpertSource* down_source,
    std::vector<ExpertLease>& leases) {
    leases.clear();
    const auto* gate = expert_source(gate_source);
    const auto* down = expert_source(down_source);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!fully_resident_ || !valid_pair(gate, down, 0)) return false;
    std::vector<Entry*> entries;
    entries.reserve(gate->spec.num_experts);
    for (int expert = 0; expert < gate->spec.num_experts; ++expert) {
        Entry* entry = find_entry_locked(gate, down, expert);
        if (!entry || entry->is_loading() || entry->is_failed()) return false;
        entries.push_back(entry);
    }
    leases.reserve(entries.size());
    for (Entry* entry : entries) {
        ++entry->pins;
        leases.emplace_back(*this, entry,
            make_tensor(*gate, entry->gate_up_data.data(), entry->gate_up_scales.data()),
            make_tensor(*down, entry->down_data.data(), entry->down_scales.data()));
#if defined(__APPLE__)
        auto& lease=leases.back();
        entry->gate_up_data.bind_data(lease.gate_up);
        entry->gate_up_scales.bind_scales(lease.gate_up);
        entry->down_data.bind_data(lease.down);
        entry->down_scales.bind_scales(lease.down);
#endif
    }
    return true;
}

std::shared_ptr<ExpertReadyQueue> MoeExpertCache::ready_queue(
    const ExpertSource* gate, const ExpertSource* down, const std::vector<int>& experts) {
    auto queue = std::make_shared<ReadyQueue>(*this, gate, down, experts);
    auto* g = expert_source(gate);
    auto* d = expert_source(down);
    std::lock_guard<std::mutex> lock(mutex_);
    for (int id : experts) {
        if (!valid_pair(g, d, id)) {
            queue->read_failed = true;
            break;
        }
        Entry* entry = find_entry_locked(g, d, id);
        if (!entry) continue;  // Not admitted; caller handles the streaming window.
        if (entry->is_ready()) queue->ready.push_back(id);
        else if (entry->is_loading()) {
            entry->waiters.push_back(queue);
            ++queue->loading;
        } else queue->read_failed = true;
    }
    return queue;
}

std::vector<int> MoeExpertCache::ReadyQueue::next_ids(bool wait) {
    std::unique_lock<std::mutex> lock(cache.mutex_);
    if (wait && ready.empty() && loading && !read_failed) {
        const auto start = std::chrono::steady_clock::now();
        mollm_trace::ScopedEvent event("ssd", "wait_ready_batch");
        cache.wait_for_queue(lock, cache.ready_cv_, cache.poll_decode_ready_, generation, [&] {
            return !ready.empty() || !loading || read_failed;
        });
        cache.layer_stats_[gate_->layer].acquire_wait_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
    }
    std::vector<int> batch;
    if (read_failed) failed_ = true;
    else batch.swap(ready);
    return batch;
}

bool MoeExpertCache::request_many(const ExpertSource* gate, const ExpertSource* down,
                              const std::vector<int>& experts) {
    return request_many(expert_source(gate), expert_source(down), experts);
}

bool MoeExpertCache::retain_for_next_forward(
    const ExpertSource* gate, const ExpertSource* down,
    const std::vector<int>& experts, bool keep) {
    return retain_for_next_forward(expert_source(gate), expert_source(down), experts, keep);
}

size_t MoeExpertCache::resident_count(const ExpertSource* gate, const ExpertSource* down,
                                  const std::vector<int>& experts) const {
    return resident_count(expert_source(gate), expert_source(down), experts);
}

bool MoeExpertCache::contains(const ExpertSource* gate, const ExpertSource* down,
                          int expert) const {
    return contains(expert_source(gate), expert_source(down), expert);
}

bool MoeExpertCache::is_ready(const ExpertSource* gate, const ExpertSource* down,
                          int expert) const {
    return is_ready(expert_source(gate), expert_source(down), expert);
}

bool MoeExpertCache::evict(const ExpertSource* gate, const ExpertSource* down,
                       int expert) {
    return release(expert_source(gate), expert_source(down), expert);
}

// Immutable, non-owning views of one ready layout. Publication/removal/clear
// discard this metadata. Only each live Snapshot pins the referenced entries.
struct MoeExpertCache::ReadyLayout {
    const MoeExpertTensorSource* gate;
    const MoeExpertTensorSource* down_source;
    std::shared_ptr<const void> token;
    std::vector<int> ids, positions;
    std::vector<Entry*> entries;
    std::vector<Tensor> gate_weights, down_weights;
};

struct MoeExpertCache::ReadyTransaction final : ExpertReadyTransaction {
    struct Snapshot final : ExpertReadySnapshot {
        MoeExpertCache* owner = nullptr;
        const MoeExpertTensorSource* gate;
        const MoeExpertTensorSource* down_source;
        std::shared_ptr<const ReadyLayout> metadata;
        std::vector<uint64_t> uses;
        ~Snapshot() override {
            if (owner) for (size_t i=0;i<metadata->entries.size();++i)
                owner->release_consumed_lease(metadata->entries[i], uses[i]);
        }
        const std::vector<int>& expert_ids() const override { return metadata->ids; }
        const Tensor& gate_up(size_t i) const override { return metadata->gate_weights[i]; }
        const Tensor& down(size_t i) const override { return metadata->down_weights[i]; }
        std::shared_ptr<const void> layout_token() const override { return metadata->token; }
    };

    MoeExpertCache& cache;
    const uint64_t epoch;
    bool closed = false;
    std::vector<std::shared_ptr<Snapshot>> snapshots;

    ReadyTransaction(MoeExpertCache& owner, uint64_t forward)
        : cache(owner), epoch(forward) {}
    ~ReadyTransaction() override { abort(); }

    std::shared_ptr<const ExpertReadySnapshot> snapshot(
            const ExpertSource* gate_source, const ExpertSource* down_source) override {
        auto view = std::make_shared<Snapshot>();
        const auto* gate = expert_source(gate_source);
        const auto* down = expert_source(down_source);
        std::lock_guard<std::mutex> lock(cache.mutex_);
        if (closed || cache.ready_transaction_ != this || epoch != cache.forward_epoch_ ||
            !cache.valid_pair(gate, down, 0)) return {};
        for (const auto& previous : snapshots)
            if (previous->gate == gate || previous->gate->layer == gate->layer) return {};
        view->gate = gate;
        view->down_source = down;
        auto& layout=cache.layer_layouts_.at(gate->spec.layer);
        auto metadata=layout.ready_views;
        if (!metadata || metadata->token!=layout.ready_layout || metadata->gate!=gate || metadata->down_source!=down) {
            auto fresh=std::make_shared<ReadyLayout>();
            fresh->gate=gate;fresh->down_source=down;fresh->token=layout.ready_layout;
            fresh->positions.assign(gate->spec.num_experts,-1);
            const auto layer=cache.layer_entries_.find(gate->layer);
            if (layer!=cache.layer_entries_.end())
                for (Entry* entry:layer->second)
                    if (entry->gate_up==gate && entry->down==down && entry->is_ready())
                        fresh->entries.push_back(entry);
            std::sort(fresh->entries.begin(),fresh->entries.end(),
                [](const Entry* a,const Entry* b){return a->expert<b->expert;});
            if (fresh->entries.empty()) return {};
            fresh->ids.reserve(fresh->entries.size());
            fresh->gate_weights.reserve(fresh->entries.size());fresh->down_weights.reserve(fresh->entries.size());
            for (Entry* entry:fresh->entries) {
                Tensor gu=cache.make_tensor(*gate,entry->gate_up_data.data(),entry->gate_up_scales.data());
                Tensor dw=cache.make_tensor(*down,entry->down_data.data(),entry->down_scales.data());
#if defined(__APPLE__)
                entry->gate_up_data.bind_data(gu);entry->gate_up_scales.bind_scales(gu);
                entry->down_data.bind_data(dw);entry->down_scales.bind_scales(dw);
#endif
                fresh->positions[entry->expert]=static_cast<int>(fresh->ids.size());
                fresh->ids.push_back(entry->expert);
                fresh->gate_weights.push_back(gu);fresh->down_weights.push_back(dw);
            }
            layout.ready_views=metadata=std::move(fresh);
        }
        view->uses.assign(metadata->entries.size(),0);
        for (Entry* entry:metadata->entries) ++entry->pins;
        view->metadata=std::move(metadata);view->owner=&cache;
        snapshots.push_back(view);
        return view;
    }

    bool commit(const std::vector<ExpertSnapshotRoute>& routes) override {
        {
            std::lock_guard<std::mutex> lock(cache.mutex_);
            if (closed || cache.ready_transaction_ != this || epoch != cache.forward_epoch_ ||
                routes.size() != snapshots.size() || routes.empty()) return false;
            // Validate every layer and permutation before changing any usage,
            // score, prediction feedback or counter, including an earlier hit.
            for (size_t layer = 0; layer < routes.size(); ++layer) {
                const auto& route = routes[layer];
                const auto& view = snapshots[layer];
                if (route.snapshot.get() != view.get() || route.experts.empty()) return false;
                auto selected = route.experts;
                auto ranked = route.ranked_experts;
                std::sort(selected.begin(), selected.end());
                std::sort(ranked.begin(), ranked.end());
                if (selected != ranked || std::adjacent_find(selected.begin(), selected.end()) != selected.end())
                    return false;
                for (int id : selected) {
                    if (id < 0 || size_t(id) >= view->metadata->positions.size() || view->metadata->positions[id] < 0)
                        return false;
                    Entry* entry = view->metadata->entries[view->metadata->positions[id]];
                    if (!entry->is_ready() || entry->pins == 0) return false;
                }
                const auto layout = cache.layer_layouts_.find(view->gate->layer);
                if (layout == cache.layer_layouts_.end() || !layout->second.pair_bytes) return false;
            }
            for (size_t layer = 0; layer < routes.size(); ++layer) {
                const auto& route = routes[layer];
                auto& view = snapshots[layer];
                const bool retained = cache.retain_for_next_forward_locked(
                    view->gate, view->down_source, route.ranked_experts, true);
                assert(retained);
                (void)retained;
                std::vector<int> missing;
                std::vector<Entry*> loading;
                cache.prepare_route_locked(view->gate, view->down_source, route.experts, missing, loading);
                assert(missing.empty() && loading.empty());
                for (int id : route.experts) {
                    const int position = view->metadata->positions[id];
                    Entry* entry = view->metadata->entries[position];
                    cache.record_acquire_locked(entry, true, false);
                    // Record the actual use on this snapshot pin, preserving
                    // the ordinary final-pin consumed_at update.
                    view->uses[position] = entry->used_at;
                }
            }
            close_locked();
        }
        snapshots.clear(); // lease destruction must run outside mutex_
        cache.io_cv_.notify_all();
        return true;
    }

    void abort() override {
        {
            std::lock_guard<std::mutex> lock(cache.mutex_);
            if (!closed) close_locked();
        }
        snapshots.clear();
        cache.io_cv_.notify_all();
    }

    void close_locked() {
        if (cache.ready_transaction_ == this) cache.ready_transaction_ = nullptr;
        closed = true;
        cache.io_generation_.fetch_add(1, std::memory_order_relaxed);
    }
};

std::unique_ptr<ExpertReadyTransaction> MoeExpertCache::begin_ready_transaction() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_io_ || fully_resident_ || ready_transaction_) return {};
    auto transaction = std::make_unique<ReadyTransaction>(*this, forward_epoch_);
    ready_transaction_ = transaction.get();
    return transaction;
}

bool MoeExpertCache::ready_transaction_allowed(
        const std::vector<std::pair<const ExpertSource*, const ExpertSource*>>& pairs) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pairs.empty() || stop_io_ || fully_resident_ || ready_transaction_ ||
        !io_jobs_.empty() || !low_priority_io_jobs_.empty() || prefetch_in_flight_) return false;
    for (const auto& pair : pairs) {
        const auto* gate = expert_source(pair.first);
        const auto* down = expert_source(pair.second);
        if (!valid_pair(gate, down, 0)) return false;
        const auto layer = layer_layouts_.find(gate->layer);
        if (layer == layer_layouts_.end() || layer->second.routed_epoch != forward_epoch_ ||
            layer->second.hot_passes < LayerLayout::kHotPasses) return false;
    }
    for (const auto& entry : entries_) if (entry->is_loading()) return false;
    return true;
}
