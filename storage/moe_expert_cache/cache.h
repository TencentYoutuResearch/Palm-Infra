#pragma once

#include "core/tensor.h"
#include "runtime/expert_provider.h"
#include "runtime/weight_storage.h"
#include "storage/range_transport.h"

#include <atomic>
#include <cstddef>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// CPU-side, demand-paged storage for the two matrices belonging to a routed
// MoE expert. The package converter emits byte-accurate slices in
// `moe_expert_storage`; the loader can derive them for older native-GGUF Hy4
// packages. This class reads selected slices through RangeTransport and manages
// shared capacity, demand priority, expiring prefetch hints, and expert leases.
// load_resident() also supports eagerly loading and locking the complete
// expert set, with the same tensor layouts and no capacity-driven evictions.
struct MoeExpertTensorSpec {
    std::string weight_ref;
    int layer = -1;
    int num_experts = 0;
    int rows = 0;
    int cols = 0;
    Precision precision = Precision::FP16;
    uint32_t flags = 0;
    uint32_t group_size = 0;
    uint32_t groups_per_row = 0;
    uint64_t data_offset = 0;       // absolute package-file offset
    uint64_t data_bytes = 0;        // per-expert bytes
    uint64_t scales_offset = 0;     // absolute package-file offset
    // Per-expert sidecar bytes. Zero for canonical BG32/BG128 data, whose
    // blocks already embed their scales.
    uint64_t scales_bytes = 0;
    // Distance between consecutive experts in an interleaved storage tensor.
    // Zero retains the legacy component-major layout, where each component's
    // own byte count is its stride.
    uint64_t expert_stride = 0;
    std::vector<float> input_scales;
    uint32_t input_scales_per_expert = 0;

    uint64_t data_file_offset(int expert) const {
        const uint64_t stride = expert_stride != 0
            ? expert_stride : data_bytes;
        return data_offset + static_cast<uint64_t>(expert) * stride;
    }
    uint64_t scales_file_offset(int expert) const {
        const uint64_t stride = expert_stride != 0
            ? expert_stride : scales_bytes;
        return scales_offset + static_cast<uint64_t>(expert) * stride;
    }
};

class MoeExpertCache;

// Attached to an otherwise data-less aggregate expert Tensor.  It is owned by
// MoeExpertCache and remains valid for the Engine lifetime.
struct MoeExpertTensorSource : ExpertSource {
    MoeExpertTensorSpec spec;
    MoeExpertCache* cache = nullptr;
};

#if defined(__APPLE__)
// Device registrations contain backend-specific resources but are owned by
// the cache allocation. The cache destroys them before changing its mapping.
struct MoeExpertBufferRegistration {
    virtual ~MoeExpertBufferRegistration() = default;
};

struct MoeExpertRegisteredBuffer {
    MoeExpertBufferRegistration* registration = nullptr;
    size_t payload_offset = 0;
    size_t active_bytes = 0;
};

struct MoeExpertRegisteredPair {
    MoeExpertRegisteredBuffer gate_up;
    MoeExpertRegisteredBuffer down;
};
#endif

class MoeExpertCache : public ExpertProvider {
public:
    void begin_active_decode() override;
    void end_active_decode() override;
    bool borrow(const ExpertSource*, const ExpertSource*, int, ExpertLease&,
                bool wait = true) override;
    bool borrow_native(const ExpertSource*, const ExpertSource*, int, ExpertLease&, bool wait) override;
    bool materialize_host(ExpertLease&) override;
#if defined(__APPLE__)
    // Only a live lease may expose a mapped pair to a device. The factory
    // receives the readable active prefix, excluding the reserved PROT_NONE
    // tail. Returned registration pointers stay valid through this lease;
    // the caller must finish GPU work before releasing it.
    bool get_or_register_borrowed_buffers(
        const ExpertLease& lease,
        const std::function<std::unique_ptr<MoeExpertBufferRegistration>(void*, size_t)>& factory,
        MoeExpertRegisteredPair& out);
#endif
    std::shared_ptr<ExpertReadyQueue> ready_queue(
        const ExpertSource*, const ExpertSource*, const std::vector<int>&) override;
    bool borrow_resident_layer(const ExpertSource*, const ExpertSource*,
                               std::vector<ExpertLease>&) override;
    bool request_many(const ExpertSource*, const ExpertSource*,
                      const std::vector<int>&) override;
    bool request_prefill_union(const ExpertSource*, const ExpertSource*,
                               const std::vector<int>&) override;
    uint64_t prefetch_epoch(const ExpertSource*, const ExpertSource*, size_t route_width,
                            bool exact = false) const override;
    bool schedule_prediction(std::function<void()> task) override;
    void hint_experts(const ExpertSource*, const ExpertSource*, uint64_t epoch,
                      const std::vector<int>& ranked, const std::vector<float>& confidence,
                      bool exact = false) override;
    bool retain_for_next_forward(const ExpertSource*, const ExpertSource*,
                                 const std::vector<int>&, bool) override;
    size_t resident_count(const ExpertSource*, const ExpertSource*,
                          const std::vector<int>&) const override;
    bool contains(const ExpertSource*, const ExpertSource*, int) const override;
    bool is_ready(const ExpertSource*, const ExpertSource*, int) const override;
    bool evict(const ExpertSource*, const ExpertSource*, int) override;
    struct LayerStats {
        int layer = -1;
        uint64_t demand_acquires = 0;
        uint64_t demand_hits = 0;
        uint64_t demand_misses = 0;
        uint64_t acquire_wait_ns = 0;
        uint64_t prediction_attempts = 0;
        uint64_t prediction_matches = 0;
        uint64_t prefetch_selected = 0;
        uint64_t prefetch_admitted = 0;
        uint64_t unused_prefetch_evictions = 0;
        uint64_t short_term_reloads = 0;
        // Successful acquires whose first lookup under mutex_ was ready.
        uint64_t acquires_ready_at_lookup = 0;
        // Successful acquires that entered the slot/load wait path. This
        // excludes mutex contention and can overlap I/O completion races.
        uint64_t acquires_waited = 0;
    };

    struct Stats {
        mollm::TransportStats transport;
        double transport_window_s = 0;
        // Reuse acquires after the first consumption of a loaded entry.
        uint64_t hits = 0;
        // Demand-triggered load admissions; excludes speculative loads.
        // hits + misses is not a complete acquire denominator. Use layer
        // demand_acquires and acquires_ready_at_lookup for readiness ratios.
        uint64_t misses = 0;
        uint64_t evictions = 0;
        // Logical cache-entry bytes whose asynchronous load completed during
        // the statistics interval. This is not physical device traffic.
        uint64_t bytes_read = 0;
        uint64_t demand_load_bytes = 0;
        uint64_t prefetch_load_bytes = 0;
        // Prefetched entry bytes first consumed or evicted unused during the
        // interval. Loads and consumption may fall in different intervals.
        uint64_t useful_prefetch_bytes = 0;
        uint64_t unused_prefetch_bytes = 0;
        // Logical routed-expert bytes returned by acquire(), including hits.
        // For decode this is a closer weight-traffic numerator than misses.
        uint64_t expert_bytes_acquired = 0;
        // Time spent unable to reserve a demand entry because every
        // eviction candidate was still loading.
        uint64_t slot_waits = 0;
        uint64_t slot_wait_ns = 0;
        uint64_t cross_layer_tasks = 0;
        uint64_t cross_layer_dropped = 0;
        uint64_t cross_layer_experts = 0;
        uint64_t cross_layer_used = 0;
        uint64_t cross_layer_rejected = 0;
        size_t slot_pool_bytes = 0;
        size_t occupied_slots = 0;
        size_t resident_bytes = 0;
        size_t reusable_buffer_bytes = 0;
        size_t buffer_reserve_bytes = 0;
        uint64_t buffer_reuses = 0;
        std::vector<uint64_t> cross_layer_rank_attempts;
        std::vector<uint64_t> cross_layer_rank_hits;
        std::vector<double> cross_layer_rank_confidence_sum;
        std::vector<LayerStats> layers;
    };

    explicit MoeExpertCache(bool poll_file_worker = false);
    ~MoeExpertCache();
    MoeExpertCache(const MoeExpertCache&) = delete;
    MoeExpertCache& operator=(const MoeExpertCache&) = delete;

    // For paired demand reads, a capable transport uses io_workers as the queue depth.
    // Other layouts use the blocking worker pool.
    bool open(const std::string& package_path, size_t capacity_bytes,
              int io_workers = 8, bool enable_cross_layer_worker = false,
              bool lock_expert_pages = false, bool paired_demand = false);
    // Serve them from any transport that exposes the package's byte range;
    // the offsets in each MoeExpertTensorSpec address that range.
    bool open(std::shared_ptr<mollm::RangeTransport> transport, size_t capacity_bytes,
              int io_workers = 8, bool enable_cross_layer_worker = false,
              bool lock_expert_pages = false, bool paired_demand = false);
    bool add_source(const MoeExpertTensorSpec& spec);
    // Configure after open(), before any expert I/O. Allocator owns native
    // storage; the cache writes directly through its host-visible view.
    bool set_weight_storage_allocator(HostVisibleWeightAllocator allocator);
    // Startup-only resident mode. Size the pool for every registered expert,
    // eagerly read and lock all pairs, and fail if any page cannot be locked.
    // Reuses the same per-expert layouts/scales as demand-paged execution.
    bool load_resident(const std::vector<std::pair<
                       const MoeExpertTensorSource*, const MoeExpertTensorSource*>>& pairs, bool prefer_device = false);
    // After registering all pairs and configuring budgets, prepare uniform
    // Linux host or CUDA slots. CUDA slabs grow on demand. Mapped host
    // slabs are directly writable by the transport; device slabs use staging.
    bool prepare_demand_slots(const std::vector<std::pair<
                              const MoeExpertTensorSource*, const MoeExpertTensorSource*>>& pairs,
                              ExpertCacheMemory memory = ExpertCacheMemory::Host);
    // Switch from isolated per-layer quotas to one shared capacity pool.
    // Call before any expert I/O.
    bool set_global_capacity_pool(bool enabled);
    // macOS: aligned read windows for page-multiple component lengths.
    // Configure after registration and before I/O or buffer reuse. Padding is
    // charged to resident capacity; logical byte counters still exclude it.
    // Zero disables alignment. open() resets this optional policy.
    bool set_read_alignment(size_t alignment);
    // macOS: reserve capacity for recycling page-aligned component mappings.
    // Configure after source registration, before I/O, with global pooling.
    // The reservation includes an additional largest-pair replacement margin.
    // Zero disables reuse. open() resets this optional policy.
    bool set_buffer_reuse_capacity(size_t bytes);
    // Favor the first N MoE layers, while retaining one streaming slot for
    // every layer. Call after registering all expert sources and before I/O.
    bool configure_shallow_favoring(int shallow_layers);
    // Mark the start of a graph forward pass. The global cache uses this
    // boundary to distinguish stale entries from current/future entries.
    // Pass true for a decode that can predict. Only consecutive such passes
    // contribute to the transport occupancy estimate.
    void begin_forward_pass(bool sample_prefetch = false);
    const MoeExpertTensorSource* find_source(const std::string& weight_ref) const;

    // Fetch a single expert pair. The output Tensors borrow cache-owned
    // storage and are valid until the next acquire() which evicts that entry.
    bool acquire(const MoeExpertTensorSource* gate_up,
                 const MoeExpertTensorSource* down,
                 int expert,
                 Tensor& gate_up_out,
                 Tensor& down_out);

    // Schedule missing expert pairs on independent I/O workers. It returns as
    // soon as jobs are queued; acquire() waits only for the specific pair it
    // needs. Call this immediately after router top-k to overlap disk reads
    // with shared-expert work and cache-hit routed work.
    bool request_many(const MoeExpertTensorSource* gate_up,
                      const MoeExpertTensorSource* down,
                      const std::vector<int>& experts);

    // Keep as many of the previous token's highest-confidence routes as this
    // layer's fair share of the global pool can hold. Entries remain evictable
    // when capacity is genuinely exhausted, but ordinary streaming misses
    // recycle unprotected/finished-layer entries first. A 1 GiB V4 cache
    // protects roughly top-1 per layer, while larger caches can retain the
    // complete route without hard-partitioning the shared pool.
    bool retain_for_next_forward(const MoeExpertTensorSource* gate_up,
                                 const MoeExpertTensorSource* down,
                                 const std::vector<int>& experts,
                                 bool keep_cross_token = true);

    // Speculative reads are only serviced after real router requests.
    bool prefetch_many(const MoeExpertTensorSource* gate_up,
                       const MoeExpertTensorSource* down,
                       const std::vector<int>& experts,
                       const std::vector<float>& confidence = {},
                       size_t prefetch_count = static_cast<size_t>(-1));

    // Drop consistently low-value tail ranks once enough real-route feedback
    // has accumulated. The full prediction is still recorded for adaptation.
    size_t recommended_prefetch_count(size_t predicted_count) const;

    // A cross-layer prediction must not displace the next layer's real route
    // when its per-layer RAM window is too small for both candidate sets.
    bool can_prefetch_pairs(const MoeExpertTensorSource* gate_up,
                            const MoeExpertTensorSource* down,
                            size_t pairs) const;

    // Number of requested pairs currently resident or loading. Used by the
    // MoE kernel to detect when its route set exceeds the per-layer window.
    size_t resident_count(const MoeExpertTensorSource* gate_up,
                          const MoeExpertTensorSource* down,
                          const std::vector<int>& experts) const;

    bool contains(const MoeExpertTensorSource* gate_up,
                  const MoeExpertTensorSource* down,
                  int expert) const;

    // Unlike contains(), this is false while an asynchronous read is still
    // in flight. It lets compute choose an optimization that must borrow
    // several already-materialized expert pairs without introducing I/O wait.
    bool is_ready(const MoeExpertTensorSource* gate_up,
                  const MoeExpertTensorSource* down,
                  int expert) const;

    // Drop a pair once its borrowed Tensor views are no longer in use. This
    // lets a small cache slide its async prefetch window forward.
    bool release(const MoeExpertTensorSource* gate_up,
                 const MoeExpertTensorSource* down,
                 int expert);

    size_t capacity_bytes() const { return capacity_bytes_; }
    size_t layer_capacity_bytes(int layer) const;
    // Release completed expert payloads while keeping source metadata, worker
    // threads, and statistics alive. Used when decode switches to a separate
    // Metal-resident expert cache after CPU prefill.
    bool clear_resident();
    Stats stats() const;
    void reset_stats();

private:
    // Slot registrations may refer to their transport during teardown.
    std::shared_ptr<mollm::RangeTransport> transport_;
    struct DemandSlots;
    std::unique_ptr<DemandSlots> demand_slots_;
    struct Entry;
    struct ReadyQueue;
    void release_lease(void*) noexcept override;
    void release_consumed_lease(void*, uint64_t use) noexcept override;
    bool acquire_impl(const MoeExpertTensorSource*, const MoeExpertTensorSource*, int,
                      Tensor&, Tensor&, Entry** pinned_entry, bool wait, uint64_t* use = nullptr);
    struct ByteBuffer;
    struct BufferPool;
    struct ResidentArena;
    std::shared_ptr<ResidentArena> resident_arena_;
    HostVisibleWeightAllocator weight_storage_allocator_;
    struct LayerLayout {
        int num_experts = 0;
        size_t pair_bytes = 0;
        uint64_t routed_epoch = 0;
        unsigned hot_passes = 0;
        static constexpr unsigned kHotPasses = 2;
    };
    // Unissued candidates carry no cache slot. They share the target's
    // lifetime with the ranking used for feedback at its real route.
    struct PredictionRecord {
        const MoeExpertTensorSource* gate = nullptr;
        const MoeExpertTensorSource* down = nullptr;
        std::vector<int> experts;
        std::vector<float> confidence;
        // Only cold positions in the ranked prefix can initiate a read.
        std::vector<bool> cold_at_offer;
        bool learn = true;
        size_t next = 0;
        size_t selected = 0;
    };
    struct LayerCounters {
        uint64_t demand_acquires = 0;
        uint64_t demand_hits = 0;
        uint64_t demand_misses = 0;
        uint64_t acquire_wait_ns = 0;
        uint64_t prediction_attempts = 0;
        uint64_t prediction_matches = 0;
        uint64_t prefetch_selected = 0;
        uint64_t prefetch_admitted = 0;
        uint64_t unused_prefetch_evictions = 0;
        uint64_t short_term_reloads = 0;
        // Successful acquires whose first lookup under mutex_ was ready.
        uint64_t acquires_ready_at_lookup = 0;
        // Successful acquires that entered the slot/load wait path. This
        // excludes mutex contention and can overlap I/O completion races.
        uint64_t acquires_waited = 0;
    };
    // Components 0..3 read individual buffers, 4..5 read one projection
    // with its scales, and ExpertPair loads all four from one package range.
    struct IoJob {
        std::vector<Entry*> entries;
        static constexpr uint8_t ExpertPair = 6;
        size_t batch_index = 0, batch_size = 1;
        uint8_t component = 0;
        uint64_t trace_id = 0;
        uint64_t read_start_ns = 0;
        bool speculative = false;
    };

    bool valid_pair(const MoeExpertTensorSource* gate_up,
                    const MoeExpertTensorSource* down,
                    int expert) const;
    bool offer_prediction_locked(const MoeExpertTensorSource* gate, const MoeExpertTensorSource* down,
                                 uint64_t epoch, const std::vector<int>& ranked,
                                 const std::vector<float>& confidence, size_t count,
                                 bool learn = true);
    void score_prediction_locked(int layer, const std::vector<int>& actual);
    size_t recommended_prefetch_count_locked(size_t count) const;
    bool can_prefetch_pairs_locked(const MoeExpertTensorSource*, const MoeExpertTensorSource*,
                                   size_t pairs) const;
    void advance_epoch_locked();
    void admit_next_hint_locked();
    Entry* find_entry_locked(const MoeExpertTensorSource* gate_up,
                             const MoeExpertTensorSource* down, int expert);
    const Entry* find_entry_locked(const MoeExpertTensorSource* gate_up,
                                   const MoeExpertTensorSource* down,
                                   int expert) const;
    bool request_many_impl(const MoeExpertTensorSource* gate_up,
                           const MoeExpertTensorSource* down,
                           const std::vector<int>& experts, bool complete_union);
    Entry* reserve_entry_locked(const MoeExpertTensorSource* gate_up,
                                const MoeExpertTensorSource* down, int expert,
                                bool speculative = false,
                                float prediction_confidence = 0.0f,
                                bool complete_union = false);
    std::unique_ptr<Entry> remove_entry_locked(Entry* entry,
                                               bool count_eviction);
    size_t layer_capacity_bytes_locked(int layer) const;
    bool prefer_left_layer_eviction_locked() const;
    // Valid only during a victim scan while mutex_ is held.
    struct VictimKey {
        int rank;
        int layer;
        bool future;
    };
    VictimKey victim_key_locked(const Entry* entry, bool prefer_left) const;
    bool global_victim_before_locked(const Entry* candidate, VictimKey candidate_key,
                                     const Entry* current, VictimKey current_key) const;
    static ByteBuffer& component_buffer(Entry& entry, uint8_t component);
    static const ByteBuffer& component_buffer(const Entry& entry, uint8_t component);
    static unsigned read_group_size(const MoeExpertTensorSpec& gate, const MoeExpertTensorSpec& down,
                                    int expert, bool mapped_host = false);
    static uint64_t component_offset(const Entry& entry, uint8_t component);
    void enqueue_entry_reads_locked(const std::vector<Entry*>& entries,
                                    bool low_priority = false);
    bool read_job(const IoJob& job, size_t staging_slot);
    bool read_exact(uint64_t offset, void* dst, size_t bytes) const;
    bool read_buffer(ByteBuffer& dst, uint64_t offset);
    void lock_read_buffer(ByteBuffer& buffer);
#if !defined(__APPLE__)
    static void bind_pair_views(Entry& entry);
#endif
    bool take_io_job(IoJob& job, bool wait);
    template<typename Predicate>
    void wait_for_queue(std::unique_lock<std::mutex>& lock, std::condition_variable& cv,
                        const std::atomic<bool>& poll, const std::atomic<uint64_t>& generation,
                        Predicate ready);
    void complete_io_job(const IoJob& job, bool ok, int slot = -1);
    void io_worker_main(int worker_index);
    void cross_layer_worker_main();
    void stop_io_workers();
    Tensor make_tensor(const MoeExpertTensorSource& source,
                       const uint8_t* data,
                       const uint8_t* scales) const;

    mollm::TransportStats transport_baseline_;
    uint64_t transport_size() const { return transport_ ? transport_->size() : 0; }
    std::unique_ptr<mollm::RangeReadQueue> read_queue_;
    int io_workers_count_ = 0;
    uint64_t next_trace_id_ = 1;
    // Declared before entries so their buffers return before pool destruction.
    std::unique_ptr<BufferPool> buffer_pool_;
    size_t buffer_reserve_bytes_ = 0;
    size_t read_alignment_ = 0;
    size_t expert_capacity_bytes() const { return capacity_bytes_ - buffer_reserve_bytes_; }
    size_t capacity_bytes_ = 0;
    size_t resident_bytes_ = 0;
    uint64_t clock_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t bytes_read_ = 0;
    uint64_t demand_load_bytes_ = 0;
    uint64_t prefetch_load_bytes_ = 0;
    uint64_t useful_prefetch_bytes_ = 0;
    uint64_t unused_prefetch_bytes_ = 0;
    uint64_t expert_bytes_acquired_ = 0;
    uint64_t slot_waits_ = 0;
    uint64_t slot_wait_ns_ = 0;
    uint64_t cross_layer_tasks_count_ = 0;
    uint64_t cross_layer_dropped_ = 0;
    uint64_t cross_layer_experts_ = 0;
    uint64_t cross_layer_used_ = 0;
    uint64_t cross_layer_rejected_ = 0;
    std::vector<uint64_t> cross_layer_rank_attempts_;
    std::vector<uint64_t> cross_layer_rank_hits_;
    std::vector<double> cross_layer_rank_confidence_sum_;
    std::vector<uint64_t> cold_rank_attempts_;
    std::vector<uint64_t> cold_rank_hits_;
    std::chrono::steady_clock::time_point last_prefetch_sample_;
    uint64_t last_active_ns_ = 0;
    double read_busy_fraction_ = 0.5;
    mutable std::mutex mutex_;
    std::condition_variable io_cv_;
    std::condition_variable cross_layer_cv_;
    std::condition_variable ready_cv_;
    size_t active_decodes_ = 0; // Protected by mutex_.
    const bool poll_file_worker_;
    std::atomic<bool> poll_decode_io_{false};
    std::atomic<bool> poll_decode_ready_{false};
    std::atomic<uint64_t> io_generation_{0};
    bool stop_io_ = false;
    bool lock_expert_pages_ = false;
    bool fully_resident_ = false;
    std::deque<IoJob> io_jobs_;
    std::deque<IoJob> low_priority_io_jobs_;
    std::deque<std::function<void()>> cross_layer_tasks_;
    std::vector<std::thread> io_workers_;
    std::thread cross_layer_worker_;
    std::unordered_map<std::string, MoeExpertTensorSource> sources_;
    std::unordered_set<int> layers_;
    std::unordered_map<int, LayerLayout> layer_layouts_;
    // Empty means the legacy equal-per-layer layout. Otherwise each value is
    // a fixed per-layer quota computed by configure_shallow_favoring().
    std::unordered_map<int, size_t> layer_capacity_bytes_;
    bool global_capacity_pool_ = false;
    int shallow_favoring_layers_ = 0;
    uint64_t forward_epoch_ = 1;
    int active_layer_ = -1;
    using EntryList = std::list<std::unique_ptr<Entry>>;
    EntryList entries_;
    // Non-owning pointers in entries_ order, for contiguous victim scans.
    // Insert, erase and clear alongside entries_ while holding mutex_.
    std::vector<Entry*> eviction_entries_;
    std::unordered_map<Entry*, EntryList::iterator> entry_locations_;
    // Expert residency is partitioned by model layer. Keep that partition in
    // the cache too: a 16+ GiB cache can have thousands of global entries,
    // while one MoE layer only needs to inspect its own small route window.
    std::unordered_map<int, std::vector<Entry*>> layer_entries_;
    std::unordered_map<int, size_t> layer_resident_bytes_;
    // Number of unique experts in the latest demand route for each layer.
    // The shared cache uses this to distinguish a streaming-sized cache from
    // one roomy enough to preserve routes across forward passes.
    std::unordered_map<int, size_t> layer_route_widths_;
    std::unordered_map<int, std::vector<int>> retained_experts_;
    // Exponentially decayed per-layer route frequency. This only chooses
    // which resident entries receive soft eviction protection; capacity
    // remains a shared global pool and the current route always wins.
    std::unordered_map<int, std::vector<float>> retained_scores_;
    // Ascending target layer: nearer hints are considered first.
    std::map<int, PredictionRecord> pending_predictions_;
    size_t prefetch_in_flight_ = 0;  // Logical experts, including all component reads.
    static constexpr size_t kPrefetchWindow = 2;
    std::unordered_map<int, LayerCounters> layer_stats_;
    std::unordered_map<uint64_t, uint64_t> last_evicted_epoch_;
    // How often each expert was asked for, kept across evictions: an expert
    // the router keeps choosing is worth keeping resident, and a count that
    // dies with the entry forgets that.
    std::unordered_map<uint64_t, uint32_t> popularity_;
};

// Source compatibility for clients built against the original local-SSD API.
using MoeSsdCache = MoeExpertCache;
