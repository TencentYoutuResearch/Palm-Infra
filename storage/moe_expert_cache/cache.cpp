#include "storage/moe_expert_cache/cache.h"
#include "storage/moe_expert_cache/internal.h"

#include "storage/mapped_file.h"
#include "kernels/cpu/matmul/gguf_k.h"
#include "runtime/trace.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

bool component_range_fits(uint64_t offset, uint64_t bytes_per_expert,
                          uint64_t expert_stride, int num_experts,
                          uint64_t file_size) {
    if (bytes_per_expert == 0)
        return true;
    const uint64_t count = static_cast<uint64_t>(num_experts);
    const uint64_t stride = expert_stride != 0
                                ? expert_stride : bytes_per_expert;
    if (count == 0 || (count - 1) >
                          std::numeric_limits<uint64_t>::max() / stride)
        return false;
    const uint64_t last = (count - 1) * stride;
    return offset <= file_size && last <= file_size - offset &&
           bytes_per_expert <= file_size - offset - last;
}

bool source_bytes(const MoeExpertTensorSpec& spec, size_t& bytes) {
    if (spec.data_bytes > std::numeric_limits<size_t>::max() ||
        spec.scales_bytes > std::numeric_limits<size_t>::max()) {
        return false;
    }
    const size_t data = static_cast<size_t>(spec.data_bytes);
    const size_t scales = static_cast<size_t>(spec.scales_bytes);
    if (scales > std::numeric_limits<size_t>::max() - data)
        return false;
    bytes = data + scales;
    return true;
}

bool components_fit_expert_stride(const MoeExpertTensorSpec& spec) {
    if (spec.expert_stride == 0)
        return true;
    if (spec.data_bytes > spec.expert_stride ||
        spec.scales_bytes > spec.expert_stride)
        return false;
    if (spec.scales_bytes == 0)
        return true;
    if (spec.scales_offset >= spec.data_offset) {
        const uint64_t relative = spec.scales_offset - spec.data_offset;
        return relative >= spec.data_bytes &&
               relative <= spec.expert_stride - spec.scales_bytes;
    }
    const uint64_t relative = spec.data_offset - spec.scales_offset;
    return relative >= spec.scales_bytes &&
           relative <= spec.expert_stride - spec.data_bytes;
}

bool source_capacity_bytes(const MoeExpertTensorSpec& spec, size_t alignment,
                           size_t& bytes) {
    if (!source_bytes(spec, bytes)) return false;
    if (alignment == 0) return true;
    // Alignment is at most one page and each registered component is a page
    // multiple. Reserve one extra active page for each nonempty read window.
    const size_t padding = static_cast<size_t>(getpagesize()) *
        (size_t(spec.data_bytes != 0) + size_t(spec.scales_bytes != 0));
    if (bytes > std::numeric_limits<size_t>::max() - padding) return false;
    bytes += padding;
    return true;
}

bool expert_pair_bytes(const MoeExpertTensorSource* gate_up,
                       const MoeExpertTensorSource* down, size_t& bytes, size_t alignment) {
    size_t gate_up_bytes = 0;
    size_t down_bytes = 0;
    if (!source_capacity_bytes(gate_up->spec, alignment, gate_up_bytes) ||
        !source_capacity_bytes(down->spec, alignment, down_bytes) ||
        down_bytes > std::numeric_limits<size_t>::max() - gate_up_bytes) {
        return false;
    }
    bytes = gate_up_bytes + down_bytes;
    return true;
}

size_t saturating_multiply(size_t value, size_t count) {
    if (value != 0 && count > std::numeric_limits<size_t>::max() / value)
        return std::numeric_limits<size_t>::max();
    return value * count;
}

}  // namespace

MoeExpertCache::MoeExpertCache(bool poll_file_worker) : poll_file_worker_(poll_file_worker) {}

MoeExpertCache::~MoeExpertCache() {
    stop_io_workers();
}

void MoeExpertCache::begin_active_decode() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (++active_decodes_ != 1 || fully_resident_ || !read_queue_) return;
        const bool poll_ready = read_queue_->prefers_active_decode();
        if (!poll_ready && !(poll_file_worker_ && read_queue_->supports_worker_decode_poll())) return;
        poll_decode_io_.store(true, std::memory_order_relaxed);
        poll_decode_ready_.store(poll_ready, std::memory_order_relaxed);
    }
    io_cv_.notify_one();
    if (poll_decode_ready_.load(std::memory_order_relaxed)) ready_cv_.notify_all();
}

void MoeExpertCache::end_active_decode() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (--active_decodes_ == 0) {
        poll_decode_io_.store(false, std::memory_order_relaxed);
        poll_decode_ready_.store(false, std::memory_order_relaxed);
    }
}

bool MoeExpertCache::clear_resident() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!io_jobs_.empty() || !low_priority_io_jobs_.empty()) return false;
    for (const auto& entry : entries_) {
        if (entry->is_loading() || entry->pins != 0) return false;
    }
    eviction_entries_.clear();
    entries_.clear();
    if (buffer_pool_) buffer_pool_->clear();
    resident_arena_.reset();
    demand_slots_.reset();
    for (auto& source : sources_) {
        source.second.resident_device_views = false;
        source.second.resident_nvfp4_mma_layout = false;
        source.second.resident_nvfp4_gate_codes_kmajor = false;
        source.second.resident_nvfp4_gate_scales_kmajor = false;
    }
    fully_resident_ = false;
    entry_locations_.clear();
    layer_entries_.clear();
    layer_resident_bytes_.clear();
    layer_route_widths_.clear();
    retained_experts_.clear();
    retained_scores_.clear();
    advance_epoch_locked();
    for (auto& layer : layer_layouts_) layer.second.hot_passes = 0;
    resident_bytes_ = 0;
    active_layer_ = -1;
    return true;
}

void MoeExpertCache::stop_io_workers() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_io_ = true;
        pending_predictions_.clear();
        poll_decode_io_.store(false, std::memory_order_relaxed);
        poll_decode_ready_.store(false, std::memory_order_relaxed);
    }
    io_cv_.notify_all();
    cross_layer_cv_.notify_all();
    for (std::thread& worker : io_workers_) {
        if (worker.joinable()) worker.join();
    }
    io_workers_.clear();
    read_queue_.reset();
    if (cross_layer_worker_.joinable()) cross_layer_worker_.join();
    std::lock_guard<std::mutex> lock(mutex_);
    io_jobs_.clear();
    low_priority_io_jobs_.clear();
    cross_layer_tasks_.clear();
    stop_io_ = false;
}

bool MoeExpertCache::open(const std::string& package_path, size_t capacity_bytes,
                       int io_workers, bool enable_cross_layer_worker,
                       bool lock_expert_pages, bool paired_demand) {
    if (capacity_bytes == 0 || io_workers < 1) {
        std::fprintf(stderr, "Expert cache: cache capacity and I/O worker count must be non-zero\n");
        return false;
    }
    // MOLLM_SSD_DIRECT_IO=1 reads demand-cached experts from the device and
    // not the page cache, which is what a package larger than free memory
    // sees. Resident arenas keep using ordinary reads.
    const char* direct = std::getenv("MOLLM_SSD_DIRECT_IO");
    const auto mode = direct && std::strcmp(direct, "1") == 0 ? mollm::FileReadMode::Direct
                                                              : mollm::FileReadMode::Default;
    return open(mollm::FileRangeTransport::open(package_path, mode), capacity_bytes, io_workers,
                enable_cross_layer_worker, lock_expert_pages, paired_demand);
}

bool MoeExpertCache::open(std::shared_ptr<mollm::RangeTransport> transport, size_t capacity_bytes,
                       int io_workers, bool enable_cross_layer_worker,
                       bool lock_expert_pages, bool paired_demand) {
    // Like initial registration, reopening requires the caller to stop new
    // requests. Do not invalidate any already-issued expert leases.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_decodes_) return false;
        for (const auto& entry : entries_)
            if (entry->pins != 0) return false;
    }
    if (capacity_bytes == 0 || io_workers < 1) {
        std::fprintf(stderr, "Expert cache: cache capacity and I/O worker count must be non-zero\n");
        return false;
    }
    if (!transport) return false;
    stop_io_workers();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        io_workers_count_ = io_workers;
        next_trace_id_ = 1;
        capacity_bytes_ = capacity_bytes;
        lock_expert_pages_ = lock_expert_pages;
        fully_resident_ = false;
        resident_bytes_ = 0;
        clock_ = hits_ = misses_ = evictions_ = bytes_read_ = 0;
        demand_load_bytes_ = prefetch_load_bytes_ = 0;
        useful_prefetch_bytes_ = unused_prefetch_bytes_ = 0;
        expert_bytes_acquired_ = 0;
        slot_waits_ = slot_wait_ns_ = 0;
        cross_layer_tasks_count_ = cross_layer_dropped_ = 0;
        cross_layer_experts_ = cross_layer_used_ = cross_layer_rejected_ = 0;
        cross_layer_rank_attempts_.clear();
        cross_layer_rank_hits_.clear();
        cross_layer_rank_confidence_sum_.clear();
        cold_rank_attempts_.clear();
        cold_rank_hits_.clear();
        last_prefetch_sample_ = {};
        last_active_ns_ = 0;
        read_busy_fraction_ = 0.5;
        sources_.clear();
        layers_.clear();
        layer_layouts_.clear();
        layer_capacity_bytes_.clear();
        eviction_entries_.clear();
        entries_.clear();
        demand_slots_.reset();
        transport_ = std::move(transport);
        transport_baseline_ = transport_->stats();
        buffer_pool_.reset();
        buffer_reserve_bytes_ = 0;
        read_alignment_ = 0;
        resident_arena_.reset();
        weight_storage_allocator_={};
        entry_locations_.clear();
        layer_entries_.clear();
        layer_resident_bytes_.clear();
        layer_route_widths_.clear();
        retained_experts_.clear();
        retained_scores_.clear();
        advance_epoch_locked();
        prefetch_in_flight_ = 0;
        layer_stats_.clear();
        last_evicted_epoch_.clear();
        popularity_.clear();
    }
    // The in-flight depth belongs to the storage backend: each one has its own
    // sweet spot. A local NVMe saturates after a couple of reads, a network
    // path needs more to cover its latency, and a multiplexed queue splits it
    // between its sources. The transports cap what they get; this override
    // exists for a measurement on one deployment.
    size_t queue_depth = static_cast<size_t>(io_workers);
    if (const char* depth_option = std::getenv("MOLLM_SSD_IO_DEPTH")) {
        const int value = std::atoi(depth_option);
        if (value > 0) queue_depth = size_t(value);
    }
    if (paired_demand)
        read_queue_ = transport_->open_read_queue(queue_depth);
    const int worker_threads = read_queue_ ? 1 : int(std::min(size_t(io_workers), queue_depth));
    if (read_queue_)
        std::fprintf(stderr, "Expert cache: %s read queue, one submitter, depth=%zu (requested %zu)\n",
                     transport_->direct_alignment() ? "direct" : "range",
                     std::min(queue_depth, read_queue_->max_depth()), queue_depth);
    if (read_queue_ && read_queue_->supports_worker_decode_poll())
        std::fprintf(stderr, "Expert cache: decode polling: %s\n", poll_file_worker_ ? "I/O worker only" : "disabled");
    io_workers_.reserve(static_cast<size_t>(worker_threads));
    for (int i = 0; i < worker_threads; i++) {
        io_workers_.emplace_back(&MoeExpertCache::io_worker_main, this, i);
    }
    if (enable_cross_layer_worker) {
        cross_layer_worker_ = std::thread(&MoeExpertCache::cross_layer_worker_main, this);
    }
    return true;
}

bool MoeExpertCache::add_source(const MoeExpertTensorSpec& spec) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (demand_slots_ || buffer_pool_ || read_alignment_) return false;  // Layout is frozen.
    if ((!spec.input_scales.empty() || spec.input_scales_per_expert != 0) &&
        (spec.precision != Precision::NVFP4 || spec.num_experts <= 0 ||
         (spec.input_scales_per_expert != 1 && spec.input_scales_per_expert != 2) ||
         spec.input_scales.size() != static_cast<size_t>(spec.num_experts) * spec.input_scales_per_expert ||
         std::any_of(spec.input_scales.begin(), spec.input_scales.end(),
            [](float value) { return !std::isfinite(value) || value <= 0; }))) {
        std::fprintf(stderr, "Expert cache: invalid NVFP4 activation calibration\n"); return false;
    }
    if (!transport_ || spec.weight_ref.empty() || spec.layer < 0 ||
        spec.num_experts <= 0 || spec.rows <= 0 || spec.cols <= 0 ||
        spec.data_bytes == 0) {
        std::fprintf(stderr, "Expert cache: invalid expert storage metadata for %s\n",
                     spec.weight_ref.c_str());
        return false;
    }
    size_t bytes = 0;
    if (!source_bytes(spec, bytes) || !components_fit_expert_stride(spec) ||
        !component_range_fits(spec.data_offset, spec.data_bytes,
                              spec.expert_stride, spec.num_experts,
                              transport_size()) ||
        !component_range_fits(spec.scales_offset, spec.scales_bytes,
                              spec.expert_stride, spec.num_experts,
                              transport_size())) {
        std::fprintf(stderr,
                     "Expert cache: expert storage range is invalid for %s\n",
                     spec.weight_ref.c_str());
        return false;
    }
    if (spec.precision != Precision::FP16 && spec.precision != Precision::FP32 &&
        spec.precision != Precision::INT8 &&
        spec.precision != Precision::INT4 &&
        spec.precision != Precision::MXFP4 &&
        spec.precision != Precision::NVFP4 &&
        !gguf_k_block_bytes(spec.precision)) {
        std::fprintf(stderr, "Expert cache: unsupported precision for %s\n",
                     spec.weight_ref.c_str());
        return false;
    }
    if (spec.flags & MappedFile::FLAG_MXFP4_COMPACT_SCALES) {
        const uint64_t groups = spec.cols / 32;
        if (spec.precision != Precision::MXFP4 || spec.group_size != 32 ||
            !((spec.rows == 4608 && spec.cols == 5120) || (spec.rows == 5120 && spec.cols == 2304)) ||
            spec.groups_per_row != groups || spec.data_bytes != uint64_t(spec.rows) * spec.cols / 2 ||
            spec.scales_bytes != spec.rows * (groups + 4 * (1 + (groups + 31) / 32)))
            return false;
    }
    bool has_embedded_scales = false;
    const size_t gguf_bytes = gguf_k_block_bytes(spec.precision);
    if (gguf_bytes) {
        const size_t block_values = gguf_k_block_values(spec.precision);
        const uint64_t blocks_per_row =
            static_cast<uint64_t>(spec.cols) / block_values;
        uint64_t expected_bytes = 0;
        if (spec.flags != 0 || spec.scales_bytes != 0 ||
            spec.group_size != 0 || spec.groups_per_row != 0 ||
            spec.cols % block_values != 0 ||
            blocks_per_row > std::numeric_limits<uint64_t>::max() /
                                 static_cast<uint64_t>(spec.rows) ||
            (expected_bytes = blocks_per_row * spec.rows) >
                std::numeric_limits<uint64_t>::max() / gguf_bytes ||
            (expected_bytes *= gguf_bytes) != spec.data_bytes) {
            std::fprintf(stderr,
                         "Expert cache: GGUF expert %s has invalid block metadata\n",
                         spec.weight_ref.c_str());
            return false;
        }
    }
    if (spec.precision == Precision::NVFP4) {
        const uint64_t rows = static_cast<uint64_t>(spec.rows);
        const uint64_t cols = static_cast<uint64_t>(spec.cols);
        const uint64_t groups = cols / 16;
        const uint64_t expected_data = rows * cols / 2;
        const uint64_t expected_scales = rows * groups + rows * sizeof(float);
        constexpr uint32_t nvfp4_flags =
            MappedFile::FLAG_EXPERT_INTERLEAVED |
            MappedFile::FLAG_NVFP4_Q8_PAIR;
        const bool pair_packed =
            (spec.flags & MappedFile::FLAG_NVFP4_Q8_PAIR) != 0;
        if ((spec.flags & ~nvfp4_flags) != 0 ||
            spec.group_size != 16 || cols % 16 != 0 ||
            (pair_packed && rows % 4 != 0) ||
            spec.groups_per_row != groups ||
            spec.data_bytes != expected_data ||
            spec.scales_bytes != expected_scales) {
            std::fprintf(stderr,
                         "Expert cache: NVFP4 expert %s has invalid packed "
                         "data or scale metadata\n",
                         spec.weight_ref.c_str());
            return false;
        }
    }
    if (spec.precision == Precision::INT4) {
        constexpr uint32_t layout_flags =
            MappedFile::FLAG_INT4_BG32 | MappedFile::FLAG_INT4_BG128;
        const uint32_t layout = spec.flags & layout_flags;
        const bool bg32 = layout == MappedFile::FLAG_INT4_BG32;
        const bool bg128 = layout == MappedFile::FLAG_INT4_BG128;
        const uint32_t group = bg32 ? 32u : 128u;
        const uint64_t block_bytes = bg32 ? 160u : 544u;
        const uint64_t groups_per_row =
            group != 0 ? static_cast<uint64_t>(spec.cols) / group : 0;
        const uint64_t row_blocks =
            (static_cast<uint64_t>(spec.rows) + 7) / 8;
        const bool size_fits =
            groups_per_row == 0 ||
            row_blocks <= std::numeric_limits<uint64_t>::max() /
                              groups_per_row;
        const uint64_t blocks = size_fits
            ? row_blocks * groups_per_row : 0;
        const bool bytes_fit =
            blocks <= std::numeric_limits<uint64_t>::max() / block_bytes;
        const uint64_t expected_bytes =
            bytes_fit ? blocks * block_bytes : 0;
        if ((!bg32 && !bg128) || (spec.flags & ~layout_flags) != 0 ||
            spec.group_size != group || spec.cols % group != 0 ||
            spec.rows % 8 != 0 || spec.groups_per_row != groups_per_row ||
            !size_fits || !bytes_fit || spec.data_bytes != expected_bytes ||
            spec.scales_bytes != 0) {
            std::fprintf(
                stderr,
                "Expert cache: INT4 expert %s is not canonical BG32/BG128; "
                "reconvert the model\n",
                spec.weight_ref.c_str());
            return false;
        }
        has_embedded_scales = true;
    }
    if ((spec.precision == Precision::INT8 ||
         spec.precision == Precision::INT4 ||
         spec.precision == Precision::MXFP4 ||
         spec.precision == Precision::NVFP4) &&
        (spec.group_size == 0 || spec.groups_per_row == 0 ||
         (spec.scales_bytes == 0 && !has_embedded_scales))) {
        std::fprintf(stderr, "Expert cache: quantized expert %s lacks scale metadata\n",
                     spec.weight_ref.c_str());
        return false;
    }
    LayerLayout& layout = layer_layouts_[spec.layer];
    if (layout.num_experts != 0 && layout.num_experts != spec.num_experts) {
        std::fprintf(stderr, "Expert cache: inconsistent expert count in layer %d\n", spec.layer);
        return false;
    }
    if (bytes > std::numeric_limits<size_t>::max() - layout.pair_bytes) {
        std::fprintf(stderr, "Expert cache: expert pair size overflows for layer %d\n",
                     spec.layer);
        return false;
    }
    MoeExpertTensorSource source;
    source.spec = spec;
    source.cache = this;
    source.provider = this;
    source.layer = spec.layer;
    source.nvfp4_input_scales = std::move(source.spec.input_scales);
    source.nvfp4_input_scales_per_expert = spec.input_scales_per_expert;
    auto inserted = sources_.emplace(spec.weight_ref, std::move(source));
    if (!inserted.second) {
        std::fprintf(stderr, "Expert cache: duplicate expert storage metadata for %s\n",
                     spec.weight_ref.c_str());
        return false;
    }
    layers_.insert(spec.layer);
    layout.num_experts = spec.num_experts;
    layout.pair_bytes += bytes;
    return true;
}

bool MoeExpertCache::configure_shallow_favoring(int shallow_layers) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (demand_slots_ || !entries_.empty()) {
        std::fprintf(stderr, "Expert cache: cache layout must be configured before expert I/O\n");
        return false;
    }
    if (global_capacity_pool_) {
        // In a shared pool, shallow preference is an eviction tie-break rather
        // than a hard quota. This keeps deep layers able to borrow all idle
        // space while retaining the Fate motivation for protecting shallow
        // layers, whose cross-layer predictions are less reliable.
        shallow_favoring_layers_ = std::max(0, shallow_layers);
        return true;
    }
    layer_capacity_bytes_.clear();
    if (shallow_layers <= 0 || layers_.empty()) return true;

    std::vector<int> ordered_layers(layers_.begin(), layers_.end());
    std::sort(ordered_layers.begin(), ordered_layers.end());
    size_t minimum_bytes = 0;
    for (int layer : ordered_layers) {
        const auto it = layer_layouts_.find(layer);
        if (it == layer_layouts_.end() || it->second.pair_bytes == 0 ||
            it->second.num_experts <= 0 ||
            it->second.pair_bytes > capacity_bytes_ - minimum_bytes) {
            std::fprintf(stderr, "Expert cache: cache is too small for one expert in every MoE layer\n");
            layer_capacity_bytes_.clear();
            return false;
        }
        layer_capacity_bytes_[layer] = it->second.pair_bytes;
        minimum_bytes += it->second.pair_bytes;
    }

    size_t remaining = capacity_bytes_ - minimum_bytes;
    const size_t shallow_count = std::min<size_t>(
        static_cast<size_t>(shallow_layers), ordered_layers.size());
    // Fate-style shallow priority: fill each early layer completely before
    // allocating the remainder to deeper layers. The one-pair baseline above
    // keeps every deep layer streamable in our per-layer cache design.
    for (size_t i = 0; i < shallow_count && remaining != 0; ++i) {
        const int layer = ordered_layers[i];
        const LayerLayout& layout = layer_layouts_.at(layer);
        const size_t full_layer_bytes = saturating_multiply(
            layout.pair_bytes, static_cast<size_t>(layout.num_experts));
        const size_t already = layer_capacity_bytes_[layer];
        const size_t additional = full_layer_bytes > already ? full_layer_bytes - already : 0;
        const size_t granted = std::min(remaining, additional);
        layer_capacity_bytes_[layer] += granted;
        remaining -= granted;
    }
    const size_t deep_count = ordered_layers.size() - shallow_count;
    if (deep_count != 0 && remaining != 0) {
        const size_t per_layer = remaining / deep_count;
        size_t extra = remaining % deep_count;
        for (size_t i = shallow_count; i < ordered_layers.size(); ++i) {
            layer_capacity_bytes_[ordered_layers[i]] += per_layer;
            if (extra != 0) {
                ++layer_capacity_bytes_[ordered_layers[i]];
                --extra;
            }
        }
    }
    return true;
}

bool MoeExpertCache::set_weight_storage_allocator(HostVisibleWeightAllocator allocator) {
    std::lock_guard<std::mutex> lock(mutex_);
#if !defined(__APPLE__)
    if(allocator)return false;
#endif
    if(!entries_.empty() || resident_arena_ || demand_slots_ || buffer_pool_ || read_alignment_)return false;
    weight_storage_allocator_=std::move(allocator);
    return true;
}

bool MoeExpertCache::set_global_capacity_pool(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (demand_slots_ || !entries_.empty()) {
        std::fprintf(stderr, "Expert cache: cache policy must be configured before expert I/O\n");
        return false;
    }
    if (!enabled && (buffer_pool_ || read_alignment_)) return false;
    global_capacity_pool_ = enabled;
    if (enabled) {
        layer_capacity_bytes_.clear();
    } else {
        shallow_favoring_layers_ = 0;
    }
    return true;
}

bool MoeExpertCache::set_read_alignment(size_t alignment) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(weight_storage_allocator_)return false;
    if (!entries_.empty() || !io_jobs_.empty() || !low_priority_io_jobs_.empty() ||
        buffer_pool_) return false;
#if defined(__APPLE__)
    if (!transport_ || !global_capacity_pool_ || sources_.empty()) return false;
    const size_t page = static_cast<size_t>(getpagesize());
    if (alignment > page || (alignment && (alignment & (alignment - 1))))
        return false;
    auto layouts = layer_layouts_;
    for (auto& layout : layouts) layout.second.pair_bytes = 0;
    for (const auto& source : sources_) {
        const auto& spec = source.second.spec;
        if (alignment && (spec.data_bytes % page || spec.scales_bytes % page))
            return false;
        size_t bytes = 0;
        size_t& pair = layouts.at(spec.layer).pair_bytes;
        if (!source_capacity_bytes(spec, alignment, bytes) ||
            bytes > std::numeric_limits<size_t>::max() - pair) return false;
        pair += bytes;
    }
    layer_layouts_ = std::move(layouts);
    read_alignment_ = alignment;
    return true;
#else
    return alignment == 0;
#endif
}

bool MoeExpertCache::set_buffer_reuse_capacity(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(weight_storage_allocator_)return false;
    if (!entries_.empty() || !io_jobs_.empty() || !low_priority_io_jobs_.empty())
        return false;
    if (bytes == 0) {
        buffer_pool_.reset();
        buffer_reserve_bytes_ = 0;
        return true;
    }
#if defined(__APPLE__)
    if (!transport_ || !global_capacity_pool_ || sources_.empty()) return false;
    const size_t page = static_cast<size_t>(getpagesize());
    if (bytes % page != 0) return false;
    // Page-multiple payloads have exact capacity charges, including any
    // read-window padding. Reject layouts with unaccounted rounding overhead.
    for (const auto& source : sources_) {
        if (source.second.spec.data_bytes % page != 0 ||
            source.second.spec.scales_bytes % page != 0) return false;
    }
    size_t largest_pair = 0;
    for (const auto& layout : layer_layouts_)
        largest_pair = std::max(largest_pair, layout.second.pair_bytes);
    if (largest_pair == 0 || bytes >= capacity_bytes_ ||
        largest_pair > (capacity_bytes_ - bytes) / 2) return false;
    auto pool = std::make_unique<BufferPool>(bytes);
    buffer_pool_ = std::move(pool);
    buffer_reserve_bytes_ = bytes + largest_pair;
    return true;
#else
    return false;
#endif
}

void MoeExpertCache::begin_forward_pass(bool sample_prefetch) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (sample_prefetch && cross_layer_worker_.joinable()) {
        const auto sample = transport_->stats();
        if (last_prefetch_sample_ != std::chrono::steady_clock::time_point{}) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                sample.at - last_prefetch_sample_).count();
            if (elapsed > 0) {
                const double busy = std::min(1.0, double(sample.active_ns - last_active_ns_) / elapsed);
                // Smooth one step's routing/I/O variation over several token steps.
                read_busy_fraction_ += (busy - read_busy_fraction_) / 8;
            }
        }
        last_prefetch_sample_ = sample.at;
        last_active_ns_ = sample.active_ns;
    } else {
        last_prefetch_sample_ = {};
    }
    advance_epoch_locked();
}

void MoeExpertCache::advance_epoch_locked() {
    if (++forward_epoch_ == 0) {
        forward_epoch_ = 1;
        for (const auto& entry : entries_) entry->forward_epoch = 0;
        for (auto& [id, layout] : layer_layouts_) {
            layout.routed_epoch = 0;
            layout.hot_passes = 0;
        }
    }
    active_layer_ = -1;
    pending_predictions_.clear();
}

const MoeExpertTensorSource* MoeExpertCache::find_source(const std::string& weight_ref) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sources_.find(weight_ref);
    if (it != sources_.end()) return &it->second;
    if (weight_ref.rfind("./", 0) == 0) {
        it = sources_.find(weight_ref.substr(2));
    } else {
        it = sources_.find("./" + weight_ref);
    }
    return it == sources_.end() ? nullptr : &it->second;
}

bool MoeExpertCache::prepare_demand_slots(const std::vector<std::pair<
    const MoeExpertTensorSource*, const MoeExpertTensorSource*>>& pairs, ExpertCacheMemory memory) {
#if defined(__linux__)
    std::lock_guard<std::mutex> lock(mutex_);
    if (!transport_ || !entries_.empty() || demand_slots_ || resident_arena_) return false;
    const bool cuda = memory != ExpertCacheMemory::Host;
    const bool mapped = memory == ExpertCacheMemory::CudaMappedHost;
    if (pairs.empty() || (!cuda && (transport_->direct_alignment() || lock_expert_pages_))) return true;
    auto pool = std::make_unique<DemandSlots>();
    size_t experts = 0;
    unsigned group_width = mapped ? 4 : 1;
    pool->mapped_host = mapped;
    std::unordered_set<const MoeExpertTensorSource*> seen;
    for (const auto& [gate, down] : pairs) {
        if (!valid_pair(gate, down, 0) || !seen.insert(gate).second || !seen.insert(down).second)
            return false;
        const std::array<uint64_t, 4> sizes{gate->spec.data_bytes, gate->spec.scales_bytes,
                                           down->spec.data_bytes, down->spec.scales_bytes};
        if (experts && pool->sizes != sizes) return true;
        pool->sizes = sizes;
        if (group_width > 1) {
            // Component offsets are affine in expert ID. Adjacency at both
            // endpoints guarantees it for every expert of this layer.
            for (int id : {0, gate->spec.num_experts - 1})
                group_width = std::min(group_width, read_group_size(gate->spec, down->spec, id, mapped));
        }
        if (size_t(gate->spec.num_experts) > SIZE_MAX - experts) return false;
        experts += gate->spec.num_experts;
    }
    if (seen.size() != sources_.size()) return false;
    const size_t alignment = mapped ? std::max(transport_->direct_alignment(), transport_->slot_file_alignment())
                                    : cuda ? 1 : transport_->slot_file_alignment();
    if (!alignment || (alignment & (alignment - 1)) || alignment > size_t(getpagesize())) return false;
    pool->file_alignment = alignment;
    const size_t rounding = mapped ? std::max(size_t(64), alignment) : 64;
    for (size_t first = 0; first < pool->sizes.size(); first += group_width) {
        const size_t start = pool->stride;
        for (size_t j = first; j < first + group_width; ++j) {
            pool->offsets[j] = pool->stride;
            if (pool->sizes[j] > SIZE_MAX - pool->stride) return false;
            pool->stride += size_t(pool->sizes[j]);
        }
        if (pool->stride == start) continue;
        // Independently submitted reads need disjoint aligned windows, even
        // when the first payload byte is in the middle of a disk sector.
        const size_t headroom = mapped ? alignment - 1 : 0;
        if (pool->stride > SIZE_MAX - headroom - (rounding - 1)) return false;
        pool->stride = (pool->stride + headroom + rounding - 1) & ~(rounding - 1);
    }
    pool->component_span = pool->stride;
    if (!mapped && alignment > 1) {
        if (pool->stride > SIZE_MAX - 2 * (alignment - 1)) return false;
        pool->stride = (pool->stride + 2 * (alignment - 1)) & ~(alignment - 1);
    }
    // Rounding must not make a previously usable per-layer quota unusable.
    for (int layer : layers_)
        if (!global_capacity_pool_ && layer_capacity_bytes_locked(layer) < pool->stride) return true;
    const size_t count = std::min(experts, expert_capacity_bytes() / pool->stride);
    if (!count) return true;
    const size_t bytes = count * pool->stride;
    pool->returned.reserve(count);
    size_t host_bytes = bytes;
    auto* host_arena = &pool->mapping;
    if (cuda) {
#if defined(MOLLM_CUDA)
        if (cudaGetDevice(&pool->device_id) != cudaSuccess) return false;
        pool->mapping.capacity = bytes;
        if (mapped) {
            // Prefill and decode borrow the same fixed slots. Commit their
            // backing while loading the model, before any expert is requested.
            if (!pool->mapping.create_mapped(bytes, alignment, *transport_)) {
                std::fprintf(stderr, "MoE: could not prepare the %zu-byte mapped expert pool\n", bytes);
                return false;
            }
            host_bytes = 0;
        } else {
            host_arena = &pool->staging;
            const size_t align = std::max({size_t(getpagesize()), transport_->direct_alignment(),
                                           transport_->slot_file_alignment()});
            if ((align & (align - 1)) || align > size_t(getpagesize()) ||
                pool->stride > SIZE_MAX - 2 * (align - 1)) return false;
            pool->staging_alignment = align;
            pool->staging_stride = (pool->stride + 2 * (align - 1)) & ~(align - 1);
            if (size_t(io_workers_count_) > SIZE_MAX / pool->staging_stride) return false;
            host_bytes = size_t(io_workers_count_) * pool->staging_stride;
        }
#else
        return false;
#endif
    }
    if (host_bytes) {
        void* base = mmap(nullptr, host_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) return false;
        host_arena->base = static_cast<uint8_t*>(base);
        host_arena->capacity = host_bytes;
        volatile uint8_t* pages = host_arena->base;
        const size_t page = static_cast<size_t>(getpagesize());
        for (size_t offset = 0; offset < host_bytes; offset += page) pages[offset] = 0;
        if (!transport_->register_destination(base, host_bytes, pool->registration)) return false;
    }
    if (cuda) {
        for (auto& source : sources_) source.second.resident_device_views = !mapped;
        std::fprintf(stderr, "MoE: CUDA demand slots=%zu stride=%zu budget=%zu host_io_staging=%zu bytes placement=%s\n",
                     count, pool->stride, bytes, host_bytes, mapped ? "mapped-host" : "device");
    }
    demand_slots_ = std::move(pool);
#endif
    return true;
}

bool MoeExpertCache::load_resident(const std::vector<std::pair<
                              const MoeExpertTensorSource*,
                              const MoeExpertTensorSource*>>& pairs, bool prefer_device) {
    size_t total = 0;
    size_t arena_bytes = 0;
    std::unordered_set<const MoeExpertTensorSource*> seen;
    for (const auto& [gate, down] : pairs) {
        size_t bytes = 0;
        if (!valid_pair(gate, down, 0) ||
            !seen.insert(gate).second || !seen.insert(down).second ||
            !expert_pair_bytes(gate, down, bytes, 0) ||
            bytes > (std::numeric_limits<size_t>::max() - total) /
                        static_cast<size_t>(gate->spec.num_experts))
            return false;
        total += bytes * static_cast<size_t>(gate->spec.num_experts);
        size_t padded = 0;
        for (uint64_t component : {gate->spec.data_bytes, gate->spec.scales_bytes,
                                  down->spec.data_bytes, down->spec.scales_bytes}) {
            if (component > std::numeric_limits<size_t>::max() - 63) return false;
            const size_t aligned = (static_cast<size_t>(component) + 63) & ~size_t(63);
            if (aligned > std::numeric_limits<size_t>::max() - padded) return false;
            padded += aligned;
        }
        if (padded > (std::numeric_limits<size_t>::max() - arena_bytes) /
                          static_cast<size_t>(gate->spec.num_experts)) return false;
        arena_bytes += padded * static_cast<size_t>(gate->spec.num_experts);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (demand_slots_ || total == 0 || !entries_.empty() || seen.size() != sources_.size() ||
            buffer_pool_ || read_alignment_)
            return false;
        capacity_bytes_ = total;
        global_capacity_pool_ = true;
        lock_expert_pages_ = true;
    }
    const char* arena_option = std::getenv("MOLLM_RESIDENT_EXPERT_ARENA");
    const bool device_arena = arena_option ? std::strcmp(arena_option, "cuda-device") == 0 : prefer_device;
    const char* native_option = std::getenv("MOLLM_RESIDENT_NVFP4_MMA_LAYOUT");
    const bool native_layout = native_option && std::strcmp(native_option, "1") == 0;
    // Gate-code K-major views are enabled automatically for the CUDA-device
    // arena when the package geometry and activation calibration match.
    bool gate_codes_kmajor = device_arena && !native_layout;
    if (gate_codes_kmajor) {
        for (const auto& [gate, down] : pairs)
            if (gate->spec.precision != Precision::NVFP4 || gate->spec.rows != 1280 ||
                gate->spec.cols != 2560 || down->spec.precision != Precision::NVFP4 ||
                down->spec.rows != 2560 || down->spec.cols != 640 ||
                gate->nvfp4_input_scales_per_expert != 2 ||
                down->nvfp4_input_scales_per_expert != 1 ||
                gate->nvfp4_input_scales.size() != static_cast<size_t>(gate->spec.num_experts) * 2 ||
                down->nvfp4_input_scales.size() != static_cast<size_t>(down->spec.num_experts)) {
                gate_codes_kmajor = false;
                break;
            }
    }
    if (native_layout) {
        for (const auto& [gate, down] : pairs)
            if (gate->nvfp4_input_scales_per_expert != 2 ||
                down->nvfp4_input_scales_per_expert != 1 ||
                gate->nvfp4_input_scales.size() != static_cast<size_t>(gate->spec.num_experts) * 2 ||
                down->nvfp4_input_scales.size() != static_cast<size_t>(down->spec.num_experts)) {
                std::fprintf(stderr, "MoE: native NVFP4 MMA requires checkpoint activation calibration; reconvert the package\n");
                return false;
            }
    }
    if (native_layout || gate_codes_kmajor) {
        if (!device_arena) {
            if (native_layout) return false;
            gate_codes_kmajor = false;
        } else {
#if defined(MOLLM_CUDA)
            int device = 0, pageable = 0, tables = 0, major = 0, minor = 0;
            if (cudaGetDevice(&device) != cudaSuccess ||
                cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device) != cudaSuccess ||
                cudaDeviceGetAttribute(&tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device) != cudaSuccess ||
                !pageable || !tables) {
                if (native_layout) return false;
                gate_codes_kmajor = false;
            } else if (gate_codes_kmajor &&
                (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
                 cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
                 major != 12 || minor > 1)) {
                gate_codes_kmajor = false;
            }
#else
            if (native_layout) return false;
            gate_codes_kmajor = false;
#endif
        }
        if (gate_codes_kmajor || native_layout)
            for (const auto& pair : pairs) for (const auto* source : {pair.first, pair.second})
                if (source->spec.precision != Precision::NVFP4 ||
                    source->spec.rows % 16 || source->spec.cols % 64) return false;
    }
    // Gate-code resident preparation also owns the sole gate SF payload.
    const bool gate_scales_kmajor=gate_codes_kmajor;
    if (!weight_storage_allocator_ && (device_arena || (arena_option && std::strcmp(arena_option, "1") == 0))) {
        auto arena = std::make_shared<ResidentArena>();
        if (!arena->create(arena_bytes, device_arena)) {
            std::fprintf(stderr, "MoE: could not allocate %s resident arena\n",
                device_arena ? "CUDA-device" : "locked large-page");
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        resident_arena_ = std::move(arena);
        for (auto& source : sources_) {
            source.second.resident_device_views = device_arena;
            source.second.resident_nvfp4_mma_layout = native_layout;
            source.second.resident_nvfp4_gate_codes_kmajor = gate_codes_kmajor &&
                std::any_of(pairs.begin(), pairs.end(), [&](const auto& pair) {
                    return pair.first == &source.second;
                });
            source.second.resident_nvfp4_gate_scales_kmajor = gate_scales_kmajor &&
                source.second.resident_nvfp4_gate_codes_kmajor;
        }
        std::fprintf(stderr, "MoE: resident arena %.1f MB (%s, 64-byte slices)\n",
            resident_arena_->capacity / 1e6,
            device_arena ? "single CUDA-device allocation" : "large-page advice");
        if (gate_codes_kmajor)
            std::fprintf(stderr, "MoE: resident gate codes K64-major (gate-only, single payload, bounded host staging)\n");
        if(gate_scales_kmajor)
            std::fprintf(stderr,"MoE: resident gate scales K64-major (single payload, no prefill scale copy)\n");
    }
    std::fprintf(stderr, "MoE: loading %.1f MB of resident experts...\n", total / 1e6);
    for (const auto& [gate, down] : pairs) {
        std::vector<int> ids(gate->spec.num_experts);
        for (size_t i = 0; i < ids.size(); ++i)
            ids[i] = static_cast<int>(i);
        if (!request_many(gate, down, ids))
            return false;
        for (int expert : ids) {
            Tensor gate_tensor, down_tensor;
            if (!acquire_impl(gate, down, expert, gate_tensor, down_tensor, nullptr, true))
                return false;
            std::lock_guard<std::mutex> lock(mutex_);
            const Entry* entry = find_entry_locked(gate, down, expert);
            const auto locked = [](const ByteBuffer& buffer) {
                return buffer.empty() || buffer.is_locked();
            };
            if (!entry || !locked(entry->gate_up_data) ||
                !locked(entry->gate_up_scales) || !locked(entry->down_data) ||
                !locked(entry->down_scales)) {
                std::fprintf(stderr, "MoE: could not lock all resident expert pages\n");
                return false;
            }
        }
    }
    std::fprintf(stderr, "MoE: all experts %s (%.1f MB)\n",
        device_arena ? "resident in CUDA memory" : "resident and locked", total / 1e6);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        fully_resident_ = true;
    }
    reset_stats();
    return true;
}

bool MoeExpertCache::valid_pair(const MoeExpertTensorSource* gate_up,
                             const MoeExpertTensorSource* down,
                             int expert) const {
    return gate_up && down && (!demand_slots_ || demand_slots_->sizes ==
           std::array<uint64_t, 4>{gate_up->spec.data_bytes, gate_up->spec.scales_bytes,
                                   down->spec.data_bytes, down->spec.scales_bytes}) && (!buffer_pool_ || gate_up != down) &&
           gate_up->cache == this && down->cache == this &&
           gate_up->spec.layer == down->spec.layer &&
           gate_up->spec.num_experts == down->spec.num_experts &&
           expert >= 0 && expert < gate_up->spec.num_experts;
}

MoeExpertCache::Entry* MoeExpertCache::find_entry_locked(
    const MoeExpertTensorSource* gate_up, const MoeExpertTensorSource* down, int expert) {
    return const_cast<Entry*>(
        static_cast<const MoeExpertCache*>(this)->find_entry_locked(
            gate_up, down, expert));
}

const MoeExpertCache::Entry* MoeExpertCache::find_entry_locked(
    const MoeExpertTensorSource* gate_up,
    const MoeExpertTensorSource* down,
    int expert) const {
    auto layer = layer_entries_.find(gate_up->spec.layer);
    if (layer == layer_entries_.end()) return nullptr;
    for (const Entry* entry : layer->second) {
        if (entry->gate_up == gate_up && entry->down == down &&
            entry->expert == expert) {
            return entry;
        }
    }
    return nullptr;
}

std::unique_ptr<MoeExpertCache::Entry> MoeExpertCache::remove_entry_locked(
    Entry* entry, bool count_eviction) {
    if (!entry || entry->is_loading() || entry->pins != 0)
        return nullptr;

    const auto location = entry_locations_.find(entry);
    if (location == entry_locations_.end())
        return nullptr;

    const int layer = entry->gate_up->spec.layer;
    const auto layer_entries = layer_entries_.find(layer);
    const auto layer_resident = layer_resident_bytes_.find(layer);
    if (layer_entries == layer_entries_.end() ||
        layer_resident == layer_resident_bytes_.end()) {
        return nullptr;
    }
    const auto in_layer =
        std::find(layer_entries->second.begin(), layer_entries->second.end(),
                  entry);
    const auto in_eviction_order =
        std::find(eviction_entries_.begin(), eviction_entries_.end(), entry);
    const size_t bytes = entry->capacity_bytes();
    if (in_layer == layer_entries->second.end() ||
        in_eviction_order == eviction_entries_.end() ||
        layer_resident->second < bytes || resident_bytes_ < bytes) {
        return nullptr;
    }

    std::unique_ptr<Entry> removed = std::move(*location->second);
    eviction_entries_.erase(in_eviction_order);
    entries_.erase(location->second);
    entry_locations_.erase(location);
    layer_entries->second.erase(in_layer);
    layer_resident->second -= bytes;
    resident_bytes_ -= bytes;
    if (count_eviction) {
        ++evictions_;
        LayerCounters& counters = layer_stats_[layer];
        if (entry->speculative) {
            ++counters.unused_prefetch_evictions;
            unused_prefetch_bytes_ += entry->bytes();
        }
        const uint64_t key =
            (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
            static_cast<uint32_t>(entry->expert);
        last_evicted_epoch_[key] = forward_epoch_;
        // Reloading seeds access_count from popularity_, so it already
        // includes all previous residencies of this expert.
        popularity_[key] = entry->access_count;
    }
    return removed;
}

MoeExpertCache::Entry* MoeExpertCache::reserve_entry_locked(
    const MoeExpertTensorSource* gate_up, const MoeExpertTensorSource* down, int expert,
    bool speculative, float prediction_confidence, bool complete_union) {
    size_t required = 0;
    if (!expert_pair_bytes(gate_up, down, required, read_alignment_))
        return nullptr;
    if (demand_slots_) required = demand_slots_->stride;
    const size_t layer_capacity = layer_capacity_bytes_locked(gate_up->spec.layer);
    const size_t capacity = global_capacity_pool_ ? expert_capacity_bytes() : layer_capacity;
    if (required > capacity) {
        std::fprintf(stderr,
                     "Expert cache: one expert pair needs %.1f MB but cache holds %.1f MB\n",
                     required / 1e6, capacity / 1e6);
        return nullptr;
    }

    const int layer = gate_up->spec.layer;
    const uint64_t eviction_key =
        (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
        static_cast<uint32_t>(expert);
    const auto last_evicted = last_evicted_epoch_.find(eviction_key);
    if (last_evicted != last_evicted_epoch_.end() &&
        forward_epoch_ >= last_evicted->second &&
        forward_epoch_ - last_evicted->second <= 1) {
        ++layer_stats_[layer].short_term_reloads;
        last_evicted_epoch_.erase(last_evicted);
    }
    size_t& layer_resident = layer_resident_bytes_[layer];
    std::vector<Entry*>& layer_entries = layer_entries_[layer];
    if (demand_slots_) demand_slots_->allocation_failed = false;
    std::unique_ptr<Entry> recycled;
    while (true) {
        const size_t used = global_capacity_pool_ ? resident_bytes_ : layer_resident;
        if (used <= capacity && required <= capacity - used)
            break;
        Entry* victim_entry = nullptr;
        if (global_capacity_pool_) {
            // The cache mutex keeps the route and capacity policy stable
            // throughout this scan; compute its preference once per victim.
            const bool prefer_left = prefer_left_layer_eviction_locked();
            VictimKey best_key{};
            for (auto* entry : eviction_entries_) {
                if (entry->is_loading() || entry->pins != 0) continue;
                auto key = victim_key_locked(entry, prefer_left);
                // All hits in this union were marked before reserving misses.
                // Old entries of this pair cannot serve the current block,
                // even if the previous decode retained them for another token.
                if (complete_union && entry->gate_up == gate_up && entry->down == down &&
                    entry->forward_epoch != forward_epoch_)
                    key.rank = -1;
                if (!victim_entry || global_victim_before_locked(
                        entry, key, victim_entry, best_key)) {
                    victim_entry = entry;
                    best_key = key;
                }
            }
        } else {
            auto victim = std::min_element(layer_entries.begin(), layer_entries.end(),
                [](const Entry* a, const Entry* b) {
                    const bool a_busy = a->is_loading() || a->pins != 0;
                    const bool b_busy = b->is_loading() || b->pins != 0;
                    if (a_busy != b_busy) return !a_busy;
                    if (a->access_count != b->access_count)
                        return a->access_count < b->access_count;
                    return a->used_at < b->used_at;
                });
            if (victim != layer_entries.end()) victim_entry = *victim;
        }
        if (!victim_entry || victim_entry->is_loading() || victim_entry->pins != 0) {
            // The asynchronous request window for this layer is full. The
            // caller can let workers finish and retry later.
            return nullptr;
        }
        if (speculative) {
            const int victim_layer = victim_entry->gate_up->spec.layer;
            const bool stale = victim_entry->forward_epoch != forward_epoch_;
            const bool left = active_layer_ >= 0 && victim_layer < active_layer_;
            const bool weaker_prediction =
                victim_entry->speculative &&
                victim_entry->prediction_epoch == forward_epoch_ &&
                victim_entry->prediction_confidence < prediction_confidence;
            // Keep the global victim order. A completed CPU batch may yield
            // its active, nonretained victim until a new demand touches it.
            const bool consumed_active = global_capacity_pool_ && victim_layer == active_layer_ &&
                victim_entry->is_ready() && !victim_entry->retained && victim_entry->consumed_at &&
                victim_entry->consumed_at == victim_entry->used_at;
            if (!stale && !left && !weaker_prediction && !consumed_active)
                return nullptr;
        }
        auto removed = remove_entry_locked(victim_entry, true);
        if (!removed)
            return nullptr;
        if (!recycled)
            recycled = std::move(removed);
    }

    auto entry = recycled ? std::move(recycled) : std::make_unique<Entry>();
#if defined(__APPLE__)
    entry->gate_up_data.pool = buffer_pool_.get();
    entry->gate_up_scales.pool = buffer_pool_.get();
    entry->down_data.pool = buffer_pool_.get();
    entry->down_scales.pool = buffer_pool_.get();
    for (ByteBuffer* buffer : {&entry->gate_up_data, &entry->gate_up_scales,
                               &entry->down_data, &entry->down_scales})
        buffer->read_alignment = read_alignment_;
#else
    for (ByteBuffer* buffer : {&entry->gate_up_data, &entry->gate_up_scales,
                               &entry->down_data, &entry->down_scales}) {
        const size_t alignment = transport_->direct_alignment();
        if (buffer->direct_alignment != alignment) {
            buffer->release();  // A recycled buffer keeps the layout it was allocated with.
            buffer->direct_alignment = alignment;
        }
    }
#endif
    entry->gate_up = gate_up;
    entry->down = down;
    entry->expert = expert;
    entry->used_at = ++clock_;
    const auto popular = popularity_.find(eviction_key);
    entry->access_count = popular == popularity_.end() ? 1 : popular->second + 1;
    entry->state = Entry::State::Loading;
    entry->consumed_at = 0;
    entry->raw_view = false;
    entry->pending_reads = 0;
    entry->fresh_miss = true;
    entry->speculative = speculative;
    entry->load_origin_speculative = speculative;
    const auto retained = retained_experts_.find(layer);
    entry->retained =
        retained != retained_experts_.end() &&
        std::find(retained->second.begin(), retained->second.end(), expert) !=
            retained->second.end();
    entry->forward_epoch = forward_epoch_;
    entry->prediction_epoch = speculative ? forward_epoch_ : 0;
    entry->prediction_confidence = speculative ? prediction_confidence : 0.0f;
    if (demand_slots_) {
#if defined(__linux__)
        if (!entry->slot) {
            entry->slot = demand_slots_->acquire();
            if (!entry->slot) return nullptr;
            entry->pool = demand_slots_.get();
        }
        const bool mapped = demand_slots_->mapped_host;
        const unsigned width = mapped ? read_group_size(gate_up->spec, down->spec, expert, mapped) : 1;
        const size_t alignment = demand_slots_->file_alignment;
        for (unsigned first = 0; first < 4; first += width) {
            const size_t prefix = demand_slots_->sizes[first]
                ? component_offset(*entry, mapped ? first : 0) % alignment : 0;
            auto* payload = entry->slot + demand_slots_->offsets[first] + prefix;
            for (unsigned j = first; j < first + width; ++j) {
                auto& buffer = component_buffer(*entry, j);
                buffer.length = demand_slots_->sizes[j];
                buffer.slice = buffer.length ? payload : nullptr;
                buffer.locked = mapped;
                payload += buffer.length;
            }
        }
#endif
    }
#if defined(__APPLE__)
    else if(weight_storage_allocator_) {
        if(!entry->gate_up_data.resize_native(gate_up->spec.data_bytes,weight_storage_allocator_) ||
           !entry->gate_up_scales.resize_native(gate_up->spec.scales_bytes,weight_storage_allocator_) ||
           !entry->down_data.resize_native(down->spec.data_bytes,weight_storage_allocator_) ||
           !entry->down_scales.resize_native(down->spec.scales_bytes,weight_storage_allocator_))return nullptr;
    }
#endif
    else if (resident_arena_) {
        if (!entry->gate_up_data.resize_in_arena(gate_up->spec.data_bytes, resident_arena_) ||
            !entry->gate_up_scales.resize_in_arena(gate_up->spec.scales_bytes, resident_arena_) ||
            !entry->down_data.resize_in_arena(down->spec.data_bytes, resident_arena_) ||
            !entry->down_scales.resize_in_arena(down->spec.scales_bytes, resident_arena_)) return nullptr;
#if !defined(__APPLE__)
    } else if (read_group_size(gate_up->spec, down->spec, expert) == 4) {
        const size_t tail = required - gate_up->spec.data_bytes;
        entry->gate_up_data.resize(gate_up->spec.data_bytes, tail);
        entry->gate_up_scales.resize_as_view(gate_up->spec.scales_bytes);
        entry->down_data.resize_as_view(down->spec.data_bytes);
        entry->down_scales.resize_as_view(down->spec.scales_bytes);
#endif
    } else {
        const auto scales_follow_data = [&](const MoeExpertTensorSpec& spec) {
            return spec.precision == Precision::NVFP4 && spec.data_bytes && spec.scales_bytes &&
                spec.scales_file_offset(expert) == spec.data_file_offset(expert) + spec.data_bytes;
        };
        // The same condition under which the I/O queue reads a tensor's data
        // and scales as one job.
        const bool one_read_per_tensor = scales_follow_data(gate_up->spec) && scales_follow_data(down->spec);
        const auto size_tensor = [&](ByteBuffer& data, ByteBuffer& scales, const MoeExpertTensorSpec& spec) {
            const size_t data_bytes = static_cast<size_t>(spec.data_bytes);
            const size_t scales_bytes = static_cast<size_t>(spec.scales_bytes);
#if !defined(__APPLE__)
            // Direct reads fill whole blocks, so such a tensor is read once
            // into one allocation and its scales are a view of the tail.
            if (data.direct_alignment && one_read_per_tensor) {
                data.resize(data_bytes, scales_bytes);
                scales.resize_as_view(scales_bytes);
                return;
            }
#endif
            data.resize(data_bytes);
            scales.resize(scales_bytes);
        };
        size_tensor(entry->gate_up_data, entry->gate_up_scales, gate_up->spec);
        size_tensor(entry->down_data, entry->down_scales, down->spec);
    }
    resident_bytes_ += entry->capacity_bytes();
    layer_resident += entry->capacity_bytes();
    Entry* raw = entry.get();
    entries_.push_back(std::move(entry));
    eviction_entries_.push_back(raw);
    auto location = std::prev(entries_.end());
    entry_locations_.emplace(raw, location);
    layer_entries.push_back(raw);
    return raw;
}

bool MoeExpertCache::prefer_left_layer_eviction_locked() const {
    if (active_layer_ < 0 || layers_.empty())
        return false;
    const auto layout = layer_layouts_.find(active_layer_);
    const auto route = layer_route_widths_.find(active_layer_);
    if (layout == layer_layouts_.end() || layout->second.pair_bytes == 0 ||
        route == layer_route_widths_.end() || route->second == 0) {
        return false;
    }
    const size_t fair_share = expert_capacity_bytes() / layers_.size();
    const size_t fair_share_pairs = fair_share / layout->second.pair_bytes;
    return fair_share_pairs < route->second;
}

MoeExpertCache::VictimKey MoeExpertCache::victim_key_locked(
    const Entry* entry, bool prefer_left) const {
    const bool stale = entry->forward_epoch != forward_epoch_;
    const int layer = entry->gate_up->spec.layer;
    const bool shallow = shallow_favoring_layers_ > 0 && layer < shallow_favoring_layers_;
    const bool left = active_layer_ >= 0 && layer < active_layer_;
    int rank;
    // A streaming-sized cache recycles finished layers first. Once each
    // layer's fair share can hold its route, stale entries take precedence
    // to preserve stronger cross-token locality.
    if ((prefer_left && left) || (!prefer_left && stale))
        rank = shallow ? 1 : 0;
    else if ((prefer_left && stale) || (!prefer_left && left))
        rank = shallow ? 3 : 2;
    else
        rank = shallow ? 5 : 4;
    return {rank + (entry->retained ? 6 : 0), layer,
            stale && active_layer_ >= 0 && layer >= active_layer_};
}

bool MoeExpertCache::global_victim_before_locked(
    const Entry* candidate, VictimKey candidate_key,
    const Entry* current, VictimKey current_key) const {
    if (candidate_key.rank != current_key.rank)
        return candidate_key.rank < current_key.rank;
    if (candidate_key.future && current_key.future &&
        candidate_key.layer != current_key.layer) {
        // If future residency must be sacrificed, evict the entry whose next
        // possible use is farthest away.
        return candidate_key.layer > current_key.layer;
    }
    const bool candidate_predicted = candidate->prediction_epoch == forward_epoch_;
    const bool current_predicted = current->prediction_epoch == forward_epoch_;
    if (candidate_predicted != current_predicted) return !candidate_predicted;
    if (candidate_predicted &&
        candidate->prediction_confidence != current->prediction_confidence) {
        return candidate->prediction_confidence < current->prediction_confidence;
    }
    // Within one rank the less popular entry goes first. The layer rules
    // already keep the entries this pass needs; among the rest, popularity is
    // a better signal than recency, because the router picks the same experts
    // of a layer on every token.
    if (candidate->access_count != current->access_count)
        return candidate->access_count < current->access_count;
    return candidate->used_at < current->used_at;
}

bool MoeExpertCache::retain_for_next_forward(
    const MoeExpertTensorSource* gate_up,
    const MoeExpertTensorSource* down,
    const std::vector<int>& experts,
    bool keep_cross_token) {
    if (!gate_up || !down || !valid_pair(gate_up, down, 0))
        return false;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!global_capacity_pool_)
        return true;
    const int layer = gate_up->spec.layer;
    const auto layout = layer_layouts_.find(layer);
    if (layout == layer_layouts_.end() || layout->second.pair_bytes == 0)
        return false;
    const size_t layer_share =
        layers_.empty() ? expert_capacity_bytes() : expert_capacity_bytes() / layers_.size();
    size_t retain_limit =
        std::max<size_t>(1, layer_share / layout->second.pair_bytes);
    // Do not let a large per-layer fair share pin a long tail of nearly cold
    // history. Current-route experts remain first, followed by decayed
    // frequency candidates up to this soft multiple. Smaller fair shares are
    // unchanged.
    constexpr size_t route_multiplier = 12;
    if (route_multiplier != 0 && !experts.empty()) {
        const size_t route_cap = experts.size() >
                std::numeric_limits<size_t>::max() / route_multiplier
            ? std::numeric_limits<size_t>::max()
            : experts.size() * route_multiplier;
        retain_limit = std::min(retain_limit, route_cap);
    }
    std::vector<int>& retained = retained_experts_[layer];
    std::vector<float>& scores = retained_scores_[layer];
    scores.resize(static_cast<size_t>(gate_up->spec.num_experts), 0.0f);
    constexpr float kFrequencyDecay = 0.96875f;
    for (float& score : scores)
        score *= kFrequencyDecay;
    for (int expert : experts) {
        if (expert >= 0 && expert < gate_up->spec.num_experts)
            scores[static_cast<size_t>(expert)] += 1.0f;
    }

    // An exactly known next route can be loaded on demand before this layer
    // starts, so keeping its high-entropy previous route would only turn the
    // shared pool into a hard per-layer reservation.
    if (!keep_cross_token) {
        retained.clear();
        const auto entries = layer_entries_.find(layer);
        if (entries != layer_entries_.end()) {
            for (Entry* entry : entries->second)
                entry->retained = false;
        }
        return true;
    }

    std::vector<int> next;
    next.reserve(retain_limit);
    // Never let historical frequency displace an expert needed by the
    // current route.
    for (int expert : experts) {
        if (expert < 0 || expert >= gate_up->spec.num_experts ||
            std::find(next.begin(), next.end(), expert) != next.end()) {
            continue;
        }
        next.push_back(expert);
        if (next.size() == retain_limit)
            break;
    }

    struct Candidate {
        int expert = -1;
        float score = 0.0f;
        uint64_t used_at = 0;
    };
    std::vector<Candidate> candidates;
    const auto entries = layer_entries_.find(layer);
    if (entries != layer_entries_.end()) {
        candidates.reserve(entries->second.size());
        for (const Entry* entry : entries->second) {
            if (entry->gate_up != gate_up || entry->down != down ||
                std::find(next.begin(), next.end(), entry->expert) !=
                    next.end()) {
                continue;
            }
            candidates.push_back({
                entry->expert,
                scores[static_cast<size_t>(entry->expert)],
                entry->used_at,
            });
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& lhs, const Candidate& rhs) {
                  if (lhs.score != rhs.score)
                      return lhs.score > rhs.score;
                  return lhs.used_at > rhs.used_at;
              });
    for (const Candidate& candidate : candidates) {
        if (next.size() == retain_limit)
            break;
        next.push_back(candidate.expert);
    }
    retained = std::move(next);
    if (entries != layer_entries_.end()) {
        for (Entry* entry : entries->second) {
            entry->retained =
                entry->gate_up == gate_up && entry->down == down &&
                std::find(retained.begin(), retained.end(), entry->expert) !=
                    retained.end();
        }
    }
    return true;
}

Tensor MoeExpertCache::make_tensor(const MoeExpertTensorSource& source,
                                const uint8_t* data,
                                const uint8_t* scales) const {
    const MoeExpertTensorSpec& s = source.spec;
    Tensor t = Tensor::create(s.precision, MemoryType::EXTERNAL,
                              s.rows, s.cols, 1, 1,
                              const_cast<uint8_t*>(data));
    if (s.precision == Precision::INT8 || s.precision == Precision::INT4) {
        t.scales = reinterpret_cast<const float*>(scales);
        t.group_size = s.group_size;
        t.groups_per_row = s.groups_per_row;
        t.num_groups = static_cast<uint32_t>(s.rows) * s.groups_per_row;
        t.is_q4_repacked = false;
        t.is_q4_g32_packed = (s.flags & MappedFile::FLAG_INT4_BG32) != 0;
        t.is_q4_g128_packed = (s.flags & MappedFile::FLAG_INT4_BG128) != 0;
        if (t.is_q4_g32_packed) t.q4_g32_data = t.data;
        if (t.is_q4_g128_packed) t.q4_g128_data = t.data;
    } else if (s.precision == Precision::MXFP4) {
        t.e8m0_scales = scales;
        if (s.flags & MappedFile::FLAG_MXFP4_COMPACT_SCALES) {
            const auto* compact = scales + size_t(s.rows) * s.groups_per_row;
            if ((reinterpret_cast<uintptr_t>(compact) & 3u) == 0)
                t.mxfp4_compact_scales = reinterpret_cast<const uint32_t*>(compact);
        }
        t.group_size = s.group_size;
        t.groups_per_row = s.groups_per_row;
        t.num_groups = static_cast<uint32_t>(s.rows) * s.groups_per_row;
    } else if (s.precision == Precision::NVFP4) {
        t.nvfp4_mma_layout = source.resident_nvfp4_mma_layout;
        t.nvfp4_gate_codes_kmajor = source.resident_nvfp4_gate_codes_kmajor;
        t.nvfp4_gate_scales_kmajor = source.resident_nvfp4_gate_scales_kmajor;
        const size_t block_scale_bytes =
            static_cast<size_t>(s.rows) * s.groups_per_row;
        const size_t row_scale_bytes =
            static_cast<size_t>(s.rows) * sizeof(float);
        if (!scales ||
            s.scales_bytes != block_scale_bytes + row_scale_bytes)
            return Tensor{};
        t.nvfp4_scales = scales;
        t.nvfp4_row_scales = reinterpret_cast<const float*>(
            scales + block_scale_bytes);
        if ((s.flags & MappedFile::FLAG_NVFP4_Q8_PAIR) != 0)
            t.nvfp4_q8_pair_data = data;
        t.group_size = s.group_size;
        t.groups_per_row = s.groups_per_row;
        t.num_groups = static_cast<uint32_t>(s.rows) * s.groups_per_row;
    }
    return t;
}

bool MoeExpertCache::offer_prediction_locked(const MoeExpertTensorSource* gate, const MoeExpertTensorSource* down,
                                           uint64_t epoch, const std::vector<int>& ranked,
                                           const std::vector<float>& confidence, size_t count, bool learn) {
    if (!valid_pair(gate, down, 0) || stop_io_ || fully_resident_ || epoch != forward_epoch_ ||
        layer_layouts_.at(gate->layer).routed_epoch == epoch)
        return false;

    count = std::min(count, ranked.size());
    auto& prediction = pending_predictions_[gate->layer];
    prediction = {gate, down, ranked, confidence, {}, learn, 0, count};
    prediction.cold_at_offer.reserve(ranked.size());
    for (int id : ranked) {
        const Entry* entry = find_entry_locked(gate, down, id);
        prediction.cold_at_offer.push_back(!entry || entry->state == Entry::State::Failed);
    }
    while (prediction.next < count && !prediction.cold_at_offer[prediction.next])
        ++prediction.next;
    layer_stats_[gate->layer].prefetch_selected += count;
    if (prediction.next < count) {
        io_generation_.fetch_add(1, std::memory_order_relaxed);
        io_cv_.notify_all();
    }
    return true;
}

bool MoeExpertCache::prefetch_many(const MoeExpertTensorSource* gate, const MoeExpertTensorSource* down,
                                const std::vector<int>& experts, const std::vector<float>& confidence,
                                size_t prefetch_count) {
    std::lock_guard<std::mutex> lock(mutex_);
    return offer_prediction_locked(gate, down, forward_epoch_, experts, confidence, prefetch_count);
}

void MoeExpertCache::score_prediction_locked(int layer, const std::vector<int>& actual) {
    const auto it = pending_predictions_.find(layer);
    if (it == pending_predictions_.end()) return;
    const auto& prediction = it->second;
    const size_t size = prediction.experts.size();
    if (cross_layer_rank_attempts_.size() < size) {
        cross_layer_rank_attempts_.resize(size);
        cross_layer_rank_hits_.resize(size);
        cross_layer_rank_confidence_sum_.resize(size);
    }
    if (cold_rank_attempts_.size() < size) {
        cold_rank_attempts_.resize(size);
        cold_rank_hits_.resize(size);
    }
    auto& counters = layer_stats_[layer];
    for (size_t i = 0; i < size; ++i) {
        ++cross_layer_rank_attempts_[i];
        const bool cold = prediction.learn && prediction.cold_at_offer[i];
        if (cold) ++cold_rank_attempts_[i];
        ++counters.prediction_attempts;
        if (i < prediction.confidence.size())
            cross_layer_rank_confidence_sum_[i] += prediction.confidence[i];
        if (std::find(actual.begin(), actual.end(), prediction.experts[i]) != actual.end()) {
            ++cross_layer_rank_hits_[i];
            if (cold) ++cold_rank_hits_[i];
            ++counters.prediction_matches;
        }
    }
    // Erasing the ranking also cancels every candidate that has not started.
    pending_predictions_.erase(it);
}

bool MoeExpertCache::request_many(const MoeExpertTensorSource* gate_up, const MoeExpertTensorSource* down,
                               const std::vector<int>& experts) {
    return request_many_impl(gate_up, down, experts, false);
}

bool MoeExpertCache::request_many_impl(const MoeExpertTensorSource* gate_up,
                                       const MoeExpertTensorSource* down,
                                       const std::vector<int>& experts, bool complete_union) {
    if (!valid_pair(gate_up, down, 0)) {
        std::fprintf(stderr, "Expert cache: invalid expert pair request\n");
        return false;
    }
    const uint64_t trace_start = mollm_trace::now_ns();
    std::vector<uint8_t> seen(static_cast<size_t>(gate_up->spec.num_experts), 0);
    std::vector<int> missing;
    std::vector<Entry*> queued_entries;
    bool promoted_reads = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const int layer = gate_up->layer;
        active_layer_ = layer;
        auto& layout = layer_layouts_.at(layer);
        const uint64_t previous_route = layout.routed_epoch;
        layout.routed_epoch = forward_epoch_;
        score_prediction_locked(layer, experts);
        size_t requested_width = 0;
        bool all_hot = !experts.empty();
        std::vector<Entry*> demanded_loading_entries;

        // Protect the complete resident part of the route before allocating
        // misses; a cold member must not evict a later hit in the same route.
        for (int expert : experts) {
            if (expert < 0 || expert >= gate_up->spec.num_experts || seen[expert]) continue;
            seen[expert] = 1;
            ++requested_width;
            auto* entry = find_entry_locked(gate_up, down, expert);
            if (entry && entry->state == Entry::State::Failed && remove_entry_locked(entry, false))
                entry = nullptr;
            if (!entry) {
                all_hot = false;
                missing.push_back(expert);
                continue;
            }
            // A ready entry that nobody has used since its speculative read
            // still represents real demand for I/O in this pass.
            if (!entry->is_ready() || entry->speculative) all_hot = false;
            entry->used_at = ++clock_;
            ++entry->access_count;
            entry->forward_epoch = forward_epoch_;
            if (entry->is_loading() && !low_priority_io_jobs_.empty()) demanded_loading_entries.push_back(entry);
        }
        if (!all_hot) {
            layout.hot_passes = 0;
        } else if (previous_route != forward_epoch_) {
            layout.hot_passes = previous_route + 1 == forward_epoch_
                ? std::min(layout.hot_passes + 1, LayerLayout::kHotPasses) : 1;
        }
        // A legacy layout may still have components outstanding from an
        // admitted hint. Give its remaining components demand priority.
        for (auto job = low_priority_io_jobs_.begin(); job != low_priority_io_jobs_.end();) {
            if (std::find(demanded_loading_entries.begin(), demanded_loading_entries.end(),
                          job->entries.front()) != demanded_loading_entries.end()) {
                job->speculative = false;
                io_jobs_.push_back(std::move(*job));
                job = low_priority_io_jobs_.erase(job);
                promoted_reads = true;
            } else {
                ++job;
            }
        }
        // A streaming refill submits one missing member of the already-routed layer.
        auto& route_width = layer_route_widths_[layer];
        route_width = previous_route == forward_epoch_ ? std::max(route_width, requested_width) : requested_width;
        queued_entries.reserve(missing.size());
        for (int expert : missing) {
            auto* entry = reserve_entry_locked(gate_up, down, expert, false, 0.0f,
                                               complete_union);
            if (!entry) continue;  // acquire() refills a streaming window.
            ++misses_;
            queued_entries.push_back(entry);
        }
        enqueue_entry_reads_locked(queued_entries);
        if (promoted_reads) io_generation_.fetch_add(1, std::memory_order_relaxed);
    }
    if (!queued_entries.empty() || promoted_reads) io_cv_.notify_all();
    if (trace_start != 0) {
        std::string trace_args =
            "{\"layer\":" + std::to_string(gate_up->layer) +
            ",\"requested\":" + std::to_string(experts.size()) +
            ",\"queued\":" + std::to_string(queued_entries.size()) +
            ",\"promoted\":" + (promoted_reads ? "true" : "false") +
            ",\"experts\":[";
        for (size_t i = 0; i < experts.size(); ++i) {
            if (i != 0) trace_args += ',';
            trace_args += std::to_string(experts[i]);
        }
        trace_args += "]}";
        mollm_trace::record_duration("ssd", "request_many", trace_start, mollm_trace::now_ns(), trace_args);
    }
    return true;
}

size_t MoeExpertCache::recommended_prefetch_count(size_t predicted_count) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return recommended_prefetch_count_locked(predicted_count);
}

size_t MoeExpertCache::recommended_prefetch_count_locked(size_t predicted_count) const {
    // One correctly predicted cold read displaces a future demand read.
    // Price a wrong read by the observed fraction of the step during which
    // the transport is occupied. Admit while p >= busy * (1 - p).
    const double threshold = read_busy_fraction_ / (1 + read_busy_fraction_);
    size_t count = predicted_count;
    while (count) {
        const size_t rank = count - 1;
        if (rank >= cold_rank_attempts_.size()) break;
        // A Beta(1,1) prior gives a previously unobserved rank a fair trial.
        const double useful = double(cold_rank_hits_[rank] + 1) / (cold_rank_attempts_[rank] + 2);
        if (useful >= threshold) break;
        --count;
    }
    return count;
}

bool MoeExpertCache::schedule_prediction(std::function<void()> task) {
    if (!task) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    constexpr size_t kMaxQueuedTasks = 2;
    if (stop_io_ || !cross_layer_worker_.joinable() ||
        cross_layer_tasks_.size() >= kMaxQueuedTasks) {
        ++cross_layer_dropped_;
        return false;
    }
    cross_layer_tasks_.push_back(std::move(task));
    ++cross_layer_tasks_count_;
    cross_layer_cv_.notify_one();
    return true;
}

bool MoeExpertCache::can_prefetch_pairs(const MoeExpertTensorSource* gate_up,
                                     const MoeExpertTensorSource* down,
                                     size_t pairs) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return can_prefetch_pairs_locked(gate_up, down, pairs);
}

bool MoeExpertCache::can_prefetch_pairs_locked(const MoeExpertTensorSource* gate_up,
                                            const MoeExpertTensorSource* down, size_t pairs) const {
    if (!valid_pair(gate_up, down, 0) || pairs == 0) return false;
    size_t pair_bytes = 0;
    if (!expert_pair_bytes(gate_up, down, pair_bytes, read_alignment_))
        return false;
    const size_t capacity = global_capacity_pool_ ? expert_capacity_bytes()
                                                   : layer_capacity_bytes_locked(gate_up->spec.layer);
    if (demand_slots_) pair_bytes = demand_slots_->stride;
    return pair_bytes <= capacity / pairs;
}

size_t MoeExpertCache::layer_capacity_bytes(int layer) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return layer_capacity_bytes_locked(layer);
}

size_t MoeExpertCache::layer_capacity_bytes_locked(int layer) const {
    const auto configured = layer_capacity_bytes_.find(layer);
    if (configured != layer_capacity_bytes_.end()) return configured->second;
    return layers_.empty() ? expert_capacity_bytes() : expert_capacity_bytes() / layers_.size();
}

size_t MoeExpertCache::resident_count(const MoeExpertTensorSource* gate_up,
                                   const MoeExpertTensorSource* down,
                                   const std::vector<int>& experts) const {
    if (!valid_pair(gate_up, down, 0)) return 0;
    std::vector<uint8_t> seen((size_t)gate_up->spec.num_experts, 0);
    size_t count = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    for (int expert : experts) {
        if (expert < 0 || expert >= gate_up->spec.num_experts || seen[(size_t)expert]) continue;
        seen[(size_t)expert] = 1;
        const Entry* entry = find_entry_locked(gate_up, down, expert);
        if (entry && !entry->is_failed())
            ++count;
    }
    return count;
}

bool MoeExpertCache::contains(const MoeExpertTensorSource* gate_up,
                           const MoeExpertTensorSource* down,
                           int expert) const {
    if (!valid_pair(gate_up, down, expert)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    const Entry* entry = find_entry_locked(gate_up, down, expert);
    return entry && !entry->is_failed();
}

bool MoeExpertCache::is_ready(const MoeExpertTensorSource* gate_up,
                           const MoeExpertTensorSource* down,
                           int expert) const {
    if (!valid_pair(gate_up, down, expert)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    const Entry* entry = find_entry_locked(gate_up, down, expert);
    return entry && entry->is_ready();
}

bool MoeExpertCache::release(const MoeExpertTensorSource* gate_up,
                          const MoeExpertTensorSource* down,
                          int expert) {
    if (!valid_pair(gate_up, down, expert)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    Entry* entry = find_entry_locked(gate_up, down, expert);
    // release() is called only after routed compute has finished. Do not
    // invalidate an in-flight asynchronous read if a caller violates that
    // lifetime contract.
    if (!entry || entry->is_loading()) return false;
    return remove_entry_locked(entry, true) != nullptr;
}

bool MoeExpertCache::acquire(const MoeExpertTensorSource* gate_up,
                          const MoeExpertTensorSource* down,
                          int expert,
                          Tensor& gate_up_out,
                          Tensor& down_out) {
    if ((gate_up && gate_up->resident_device_views) ||
        (down && down->resident_device_views)) {
        gate_up_out = {}; down_out = {};
        return false; // CPU views require a lease owning their host copy.
    }
    return acquire_impl(gate_up, down, expert, gate_up_out, down_out, nullptr, true);
}

bool MoeExpertCache::acquire_impl(const MoeExpertTensorSource* gate_up,
                              const MoeExpertTensorSource* down, int expert,
                              Tensor& gate_up_out, Tensor& down_out,
                              Entry** pinned_entry, bool wait, uint64_t* use) {
    if (!valid_pair(gate_up, down, expert)) {
        std::fprintf(stderr, "Expert cache: invalid expert pair request\n");
        return false;
    }
    const uint64_t trace_start = mollm_trace::now_ns();
    using SteadyClock = std::chrono::steady_clock;
    SteadyClock::time_point wait_start;
    bool waited = false;
    auto begin_wait = [&] {
        if (!waited) {
            wait_start = SteadyClock::now();
            waited = true;
        }
    };
    std::unique_lock<std::mutex> lock(mutex_);
    size_t required = 0;
    if (!expert_pair_bytes(gate_up, down, required, read_alignment_))
        return false;
    if (demand_slots_) required = demand_slots_->stride;
    const size_t capacity = global_capacity_pool_ ? expert_capacity_bytes()
                                                   : layer_capacity_bytes_locked(gate_up->spec.layer);
    if (required > capacity) {
        std::fprintf(stderr,
                     "Expert cache: one expert pair needs %.1f MB but cache holds %.1f MB\n",
                     required / 1e6, capacity / 1e6);
        return false;
    }
    if (global_capacity_pool_) active_layer_ = gate_up->spec.layer;
    Entry* entry = find_entry_locked(gate_up, down, expert);
    const bool ready_at_lookup = entry && entry->is_ready();
    if (!wait && !ready_at_lookup) return false;
    if (entry && entry->state == Entry::State::Failed) {
        if (remove_entry_locked(entry, false))
            entry = nullptr;
    }
    // Protect the entry before releasing the mutex to wait for I/O. Otherwise
    // another requester could evict a just-completed read before we wake up.
    struct PendingPin {
        Entry* entry = nullptr;
        std::condition_variable& ready;
        void hold(Entry* value) {
            if (value && !entry) {
                entry = value;
                ++entry->pins;
            }
        }
        ~PendingPin() {
            if (entry) {
                --entry->pins;
                ready.notify_all();
            }
        }
    } pin{nullptr, ready_cv_};
    pin.hold(entry);
    while (!entry) {
        entry = reserve_entry_locked(gate_up, down, expert);
        if (entry) {
            pin.hold(entry);
            ++misses_;
            enqueue_entry_reads_locked({entry});
            lock.unlock();
            io_cv_.notify_all();
            lock.lock();
            break;
        }
        if (demand_slots_ && demand_slots_->allocation_failed) return false;
        // All slots are loading. Let one complete, then evict it if needed
        // and submit this deferred expert.
        begin_wait();
        const auto slot_wait_start = SteadyClock::now();
        ready_cv_.wait(lock);
        slot_wait_ns_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                SteadyClock::now() - slot_wait_start).count());
        ++slot_waits_;
        entry = find_entry_locked(gate_up, down, expert);
        pin.hold(entry);
    }
    if (entry && entry->is_loading()) begin_wait();
    ready_cv_.wait(lock, [&] { return entry && !entry->is_loading(); });
    if (!entry || !entry->is_ready()) {
        std::fprintf(stderr, "Expert cache: failed to load expert %d\n", expert);
        return false;
    }
    const bool fresh_miss = entry->fresh_miss;
    expert_bytes_acquired_ += entry->bytes();
    entry->used_at = ++clock_;
    ++entry->access_count;
    entry->forward_epoch = forward_epoch_;
    if (entry->speculative) {
        ++cross_layer_used_;
        useful_prefetch_bytes_ += entry->bytes();
        entry->speculative = false;
    }
    entry->prediction_epoch = 0;
    entry->prediction_confidence = 0.0f;
    if (fresh_miss) {
        entry->fresh_miss = false;
    } else {
        ++hits_;
    }
    gate_up_out = make_tensor(
        *gate_up, entry->gate_up_data.data(), entry->gate_up_scales.data());
    down_out = make_tensor(
        *down, entry->down_data.data(), entry->down_scales.data());
#if defined(__APPLE__)
    auto bind_native=[](Tensor& tensor,const ByteBuffer& data,const ByteBuffer& scales) {
        data.bind_data(tensor);scales.bind_scales(tensor);
    };
    bind_native(gate_up_out,entry->gate_up_data,entry->gate_up_scales);
    bind_native(down_out,entry->down_data,entry->down_scales);
#endif
    LayerCounters& layer_counters = layer_stats_[gate_up->spec.layer];
    ++layer_counters.demand_acquires;
    if (ready_at_lookup) ++layer_counters.acquires_ready_at_lookup;
    if (waited) ++layer_counters.acquires_waited;
    if (fresh_miss) ++layer_counters.demand_misses;
    else ++layer_counters.demand_hits;
    if (waited) {
        layer_counters.acquire_wait_ns +=
            static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    SteadyClock::now() - wait_start).count());
    }
    if (trace_start != 0) {
        mollm_trace::record_duration(
            "ssd", "acquire", trace_start, mollm_trace::now_ns(),
            "{\"layer\":" + std::to_string(gate_up->spec.layer) +
            ",\"expert\":" + std::to_string(expert) + "}");
    }
    if (use) *use = entry->used_at;
    if (pinned_entry) {
        *pinned_entry = entry;
        pin.entry = nullptr;  // Transfer the pin to the returned ExpertLease.
    } else {
        entry->raw_view = true;
    }
    return true;
}

MoeExpertCache::Stats MoeExpertCache::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Stats result;
    if (transport_) {
        result.transport = transport_->stats().since(transport_baseline_);
        result.transport_window_s = std::chrono::duration<double>(
            result.transport.at - transport_baseline_.at).count();
    }
    result.buffer_reserve_bytes = buffer_reserve_bytes_;
#if defined(__APPLE__)
    if (buffer_pool_) {
        result.reusable_buffer_bytes = buffer_pool_->bytes;
        result.buffer_reuses = buffer_pool_->reuses;
    }
#endif
    result.hits = hits_;
    result.misses = misses_;
    result.evictions = evictions_;
    result.bytes_read = bytes_read_;
    result.demand_load_bytes = demand_load_bytes_;
    result.prefetch_load_bytes = prefetch_load_bytes_;
    result.useful_prefetch_bytes = useful_prefetch_bytes_;
    result.unused_prefetch_bytes = unused_prefetch_bytes_;
    result.expert_bytes_acquired = expert_bytes_acquired_;
    result.slot_waits = slot_waits_;
    result.slot_wait_ns = slot_wait_ns_;
    result.cross_layer_tasks = cross_layer_tasks_count_;
    result.cross_layer_dropped = cross_layer_dropped_;
    result.cross_layer_experts = cross_layer_experts_;
    result.cross_layer_used = cross_layer_used_;
    result.cross_layer_rejected = cross_layer_rejected_;
    result.resident_bytes = resident_bytes_;
    if (demand_slots_) {
        result.slot_pool_bytes = demand_slots_->mapping.base
            ? demand_slots_->mapping.capacity : demand_slots_->mapping.used;
        result.occupied_slots = entries_.size();
    }
    result.cross_layer_rank_attempts = cross_layer_rank_attempts_;
    result.cross_layer_rank_hits = cross_layer_rank_hits_;
    result.cross_layer_rank_confidence_sum =
        cross_layer_rank_confidence_sum_;
    result.layers.reserve(layer_stats_.size());
    for (const auto& [layer, counters] : layer_stats_) {
        result.layers.push_back({
            layer,
            counters.demand_acquires,
            counters.demand_hits,
            counters.demand_misses,
            counters.acquire_wait_ns,
            counters.prediction_attempts,
            counters.prediction_matches,
            counters.prefetch_selected,
            counters.prefetch_admitted,
            counters.unused_prefetch_evictions,
            counters.short_term_reloads,
            counters.acquires_ready_at_lookup,
            counters.acquires_waited,
        });
    }
    std::sort(result.layers.begin(), result.layers.end(),
              [](const LayerStats& lhs, const LayerStats& rhs) {
                  return lhs.layer < rhs.layer;
              });
    return result;
}

void MoeExpertCache::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (transport_) transport_baseline_ = transport_->stats();
#if defined(__APPLE__)
    if (buffer_pool_) buffer_pool_->reuses = 0;
#endif
    hits_ = 0;
    misses_ = 0;
    evictions_ = 0;
    bytes_read_ = 0;
    demand_load_bytes_ = 0;
    prefetch_load_bytes_ = 0;
    useful_prefetch_bytes_ = 0;
    unused_prefetch_bytes_ = 0;
    expert_bytes_acquired_ = 0;
    slot_waits_ = slot_wait_ns_ = 0;
    cross_layer_tasks_count_ = 0;
    cross_layer_dropped_ = 0;
    cross_layer_experts_ = 0;
    cross_layer_used_ = 0;
    cross_layer_rejected_ = 0;
    cross_layer_rank_attempts_.clear();
    cross_layer_rank_hits_.clear();
    cross_layer_rank_confidence_sum_.clear();
    // Do not clear pending_predictions_: benchmarks reset counters at the
    // prefill/decode boundary, and prediction records are live cache-policy
    // state that may be consumed by the following decode layer.
    layer_stats_.clear();
    last_evicted_epoch_.clear();
}
