#include "storage/moe_expert_cache/internal.h"

#include "runtime/trace.h"
#include "storage/mapped_file.h"
#if defined(MOLLM_CUDA)
#include "kernels/cuda/moe.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

bool MoeExpertCache::read_exact(uint64_t offset, void* dst, size_t bytes) const {
    return transport_ && transport_->read(offset, dst, bytes);
}

const MoeExpertCache::ByteBuffer& MoeExpertCache::component_buffer(const Entry& entry,
                                                              uint8_t component) {
    switch (component) {
    case 0: return entry.gate_up_data;
    case 1: return entry.gate_up_scales;
    case 2: return entry.down_data;
    default: return entry.down_scales;
    }
}

MoeExpertCache::ByteBuffer& MoeExpertCache::component_buffer(Entry& entry, uint8_t component) {
    return const_cast<MoeExpertCache::ByteBuffer&>(component_buffer(
        static_cast<const Entry&>(entry), component));
}

uint64_t MoeExpertCache::component_offset(const Entry& entry, uint8_t component) {
    switch (component) {
    case 0:
        return entry.gate_up->spec.data_file_offset(entry.expert);
    case 1:
        return entry.gate_up->spec.scales_file_offset(entry.expert);
    case 2:
        return entry.down->spec.data_file_offset(entry.expert);
    default:
        return entry.down->spec.scales_file_offset(entry.expert);
    }
}

unsigned MoeExpertCache::read_group_size(const MoeExpertTensorSpec& gate, const MoeExpertTensorSpec& down,
                                        int e, bool mapped_host) {
    const bool nvfp4 = gate.precision == Precision::NVFP4 && down.precision == Precision::NVFP4;
    const bool mapped_mxfp4 = mapped_host &&
        gate.precision == Precision::MXFP4 && down.precision == Precision::MXFP4;
    if ((!nvfp4 && !mapped_mxfp4) ||
        gate.data_file_offset(e) + gate.data_bytes != gate.scales_file_offset(e) ||
        down.data_file_offset(e) + down.data_bytes != down.scales_file_offset(e)) return 1;
    return nvfp4 && gate.scales_file_offset(e) + gate.scales_bytes == down.data_file_offset(e) ? 4 : 2;
}

void MoeExpertCache::enqueue_entry_reads_locked(const std::vector<Entry*>& entries,
                                              bool low_priority) {
    if (entries.empty()) return;
    std::vector<Entry*> sorted = entries;
    // Exact route computation consumes experts in id order. Speculative
    // entries arrive in router-confidence order instead; preserve that order
    // so the most likely next-layer experts finish first.
    if (!low_priority) {
        std::sort(sorted.begin(), sorted.end(),
                  [](const Entry* a, const Entry* b) {
                      return a->expert < b->expert;
                  });
    }

    // Fill a small expert window completely before moving to the next one.
    // This makes the first routed pairs consumable while later reads continue
    // instead of maximizing the number of half-loaded entries.
    constexpr size_t kWindow = 1;
    for (size_t begin = 0; begin < sorted.size(); begin += kWindow) {
        const size_t end = std::min(sorted.size(), begin + kWindow);
        for (size_t index = begin; index < end; ++index) {
            Entry* entry = sorted[index];
            const unsigned width = read_group_size(entry->gate_up->spec, entry->down->spec, entry->expert,
                                                   entry->pool && entry->pool->mapped_host);
            const uint8_t first_component = width == 4 ? IoJob::ExpertPair : width == 2 ? 4 : 0;
            const uint8_t component_count = 4 / width;
            for (uint8_t component_index = 0;
                 component_index < component_count; ++component_index) {
                const uint8_t component = first_component + component_index;
                // Block formats such as native GGUF embed scales in the data.
                // An absent sidecar needs neither an I/O job nor a completion
                // dependency; keep data jobs so every entry still completes.
                if ((component == 1 || component == 3) &&
                    component_buffer(*entry, component).empty())
                    continue;
                IoJob job;
                job.component = component;
                job.batch_index = index;
                job.batch_size = sorted.size();
                job.trace_id = next_trace_id_++;
                job.speculative = low_priority;
                job.entries.push_back(entry);
                ++entry->pending_reads;
                if (mollm_trace::enabled()) {
                    mollm_trace::record_flow(
                        "ssd.io", "queued_read", mollm_trace::now_ns(), job.trace_id, true,
                        "{\"layer\":" + std::to_string(entry->gate_up->spec.layer) +
                        ",\"first_expert\":" + std::to_string(entry->expert) +
                        ",\"experts\":1}");
                }
                if (low_priority)
                    low_priority_io_jobs_.push_back(std::move(job));
                else
                    io_jobs_.push_back(std::move(job));
            }
        }
    }
    io_generation_.fetch_add(1, std::memory_order_relaxed);
}

// Fill one cache buffer with the payload at offset. A direct-capable buffer
// receives the whole blocks that cover the payload, with no intermediate copy.
bool MoeExpertCache::read_buffer(ByteBuffer& dst, uint64_t offset) {
    if (dst.empty()) return true;
#if !defined(__APPLE__)
    if (dst.is_view) return dst.data() != nullptr;  // Filled with the buffer it points into.
    if (dst.direct()) {
        const auto range = dst.direct_range(offset);
        return range.bytes <= dst.allocated && transport_ &&
               transport_->read(range.offset, dst.storage.get(), range.bytes);
    }
    if (dst.trailing) return read_exact(offset, dst.storage.get(), dst.size() + dst.trailing);
#endif
    return read_exact(offset, dst.data(), dst.size());
}

void MoeExpertCache::lock_read_buffer(ByteBuffer& buffer) {
    if (!lock_expert_pages_ || buffer.lock()) return;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        std::fprintf(stderr,
                     "Expert cache: warning: could not lock expert cache pages: %s\n",
                     std::strerror(errno));
    }
}

#if !defined(__APPLE__)
void MoeExpertCache::bind_pair_views(Entry& entry) {
    auto& gate = entry.gate_up_data;
    size_t position = gate.size();
    for (uint8_t i = 1; i < 4; ++i) {
        auto& part = component_buffer(entry, i);
        part.point(gate.data() + position);
        position += part.size();
    }
}
#endif

bool MoeExpertCache::read_job(const IoJob& job, size_t staging_slot) {
    if (job.entries.empty()) return false;
#if defined(MOLLM_CUDA)
    const auto& first_entry = *job.entries.front();
    if (first_entry.pool && first_entry.pool->mapped_host) {
        const uint8_t first = job.component == 5 ? 2 : job.component >= 4 ? 0 : job.component;
        const unsigned count = job.component == IoJob::ExpertPair ? 4 : job.component >= 4 ? 2 : 1;
        for (Entry* entry : job.entries) {
            size_t bytes = 0;
            for (unsigned j = first; j < first + count; ++j) bytes += component_buffer(*entry, j).size();
            const uint64_t offset = component_offset(*entry, first);
            const auto window = DemandSlots::read_window(offset, component_buffer(*entry, first).data(),
                                                          bytes, transport_->direct_alignment());
            if (!read_exact(window.offset, window.data, window.bytes)) return false;
        }
        return true;
    }
    const int device = first_entry.device_only_id();
    if (device >= 0) {
        MoeCudaDeviceScope scope(device);
        if (!scope.ok) return false;
        // Reuse one small uninitialized staging allocation per I/O worker.
        // No model-sized host expert copy is ever materialized.
        static thread_local std::unique_ptr<uint8_t[]> staging;
        static thread_local size_t staging_capacity = 0;
        auto read_staging = [&](uint64_t offset, size_t bytes) -> uint8_t* {
            if (auto* pool = first_entry.pool) {
                auto* base = pool->staging_slot(staging_slot);
                auto* payload = pool->payload(staging_slot, offset);
                const size_t alignment = transport_->direct_alignment();
                if (alignment) {
                    const size_t prefix = offset % alignment;
                    const size_t length = (prefix + bytes + alignment - 1) & ~(alignment - 1);
                    auto* target = payload - prefix;
                    if (length > pool->staging_stride - size_t(target - base) ||
                        !read_exact(offset - prefix, target, length)) return nullptr;
                } else if (!read_exact(offset, payload, bytes)) return nullptr;
                return payload;
            }
            if (bytes > staging_capacity) {
                staging.reset(new uint8_t[bytes]);
                staging_capacity = bytes;
            }
            return read_exact(offset, staging.get(), bytes) ? staging.get() : nullptr;
        };
        auto upload = [&](Entry& entry, uint8_t first, int count, uint8_t* payload) {
            ByteBuffer& data = component_buffer(entry, first);
            ByteBuffer* scales = count == 2 ? &component_buffer(entry, first + 1) : nullptr;
            const size_t extra = scales ? scales->size() : 0;
            cudaError_t status = cudaSuccess;
            const auto* tensor_source = first == 0 ? entry.gate_up : entry.down;
            if (tensor_source->resident_nvfp4_mma_layout) {
                if (count != 2 || !scales) return false;
                const auto& spec = tensor_source->spec;
                const size_t block_bytes = static_cast<size_t>(spec.rows) * spec.groups_per_row;
                mollm_cuda::Nvfp4Projection input{payload, payload + data.size(),
                    nullptr, nullptr, nullptr,
                    (spec.flags & MappedFile::FLAG_NVFP4_Q8_PAIR) != 0};
                status = mollm_cuda::launch_repack_nvfp4_mma(input, data.data(), scales->data(),
                    spec.rows, spec.cols, cudaStreamPerThread);
                if (status == cudaSuccess)
                    status = cudaMemcpyAsync(scales->data() + block_bytes,
                        payload + data.size() + block_bytes,
                        static_cast<size_t>(spec.rows) * sizeof(float),
                        cudaMemcpyHostToDevice, cudaStreamPerThread);
            } else if (first == 0 && tensor_source->resident_nvfp4_gate_codes_kmajor) {
                const auto& spec = tensor_source->spec;
                mollm_cuda::Nvfp4Projection input{};
                input.weight = payload;
                input.pair_layout = (spec.flags & MappedFile::FLAG_NVFP4_Q8_PAIR) != 0;
                status = mollm_cuda::launch_repack_nvfp4_gate_codes(input, data.data(),
                    spec.rows, spec.cols, cudaStreamPerThread);
                if(status==cudaSuccess&&tensor_source->resident_nvfp4_gate_scales_kmajor) {
                    const size_t block_bytes=size_t(spec.rows)*spec.groups_per_row;
                    if(count!=2||!scales||extra!=block_bytes+size_t(spec.rows)*sizeof(float))return false;
                    input.block_scales=payload+data.size();
                    status=mollm_cuda::launch_repack_nvfp4_gate_scales(input,scales->data(),
                        spec.rows,spec.cols,cudaStreamPerThread);
                    if(status==cudaSuccess)status=cudaMemcpyAsync(scales->data()+block_bytes,
                        payload+data.size()+block_bytes,size_t(spec.rows)*sizeof(float),
                        cudaMemcpyHostToDevice,cudaStreamPerThread);
                } else if (status == cudaSuccess && extra)
                    status = cudaMemcpyAsync(scales->data(), payload + data.size(), extra,
                        cudaMemcpyHostToDevice, cudaStreamPerThread);
            } else {
                if (!data.empty()) status = cudaMemcpyAsync(data.data(), payload,
                    data.size(), cudaMemcpyHostToDevice, cudaStreamPerThread);
                if (status == cudaSuccess && extra) status = cudaMemcpyAsync(scales->data(),
                    payload + data.size(), extra, cudaMemcpyHostToDevice, cudaStreamPerThread);
            }
            // The ready flag must not precede transfers on another worker's
            // PTDS stream, even when the pageable staging copy is asynchronous.
            const auto completion = cudaStreamSynchronize(cudaStreamPerThread);
            if (status != cudaSuccess || completion != cudaSuccess) {
                std::fprintf(stderr, "MoE: CUDA expert upload failed\n"); return false;
            }
            return true;
        };
        for (Entry* entry : job.entries) {
            if (job.component == IoJob::ExpertPair) {
                uint8_t* payload = read_staging(component_offset(*entry, 0), entry->bytes());
                if (!payload ||
                    !upload(*entry, 0, 2, payload) ||
                    !upload(*entry, 2, 2, payload + entry->gate_up_data.size() +
                                                 entry->gate_up_scales.size())) return false;
                continue;
            }
            const uint8_t first = job.component == 4 ? 0 : job.component == 5 ? 2 : job.component;
            const int count = job.component >= 4 ? 2 : 1;
            const size_t bytes = component_buffer(*entry, first).size() +
                (count == 2 ? component_buffer(*entry, first + 1).size() : 0);
            if (!bytes) continue;
            // Combined tensor jobs are queued only when its scales follow its codes.
            uint8_t* payload = read_staging(component_offset(*entry, first), bytes);
            if (!payload ||
                !upload(*entry, first, count, payload)) return false;
        }
        return true;
    }
#endif
    if (job.component == IoJob::ExpertPair) {
        Entry& entry = *job.entries.front();
        const uint64_t offset = component_offset(entry, 0);
#if !defined(__APPLE__)
        ByteBuffer& gate = entry.gate_up_data;
        if (entry.gate_up_scales.is_view) {
            if (!read_buffer(gate, offset)) return false;
            bind_pair_views(entry);
            lock_read_buffer(gate);
            return true;
        }
#endif
#if defined(__linux__)
        if (entry.slot && entry.pool->component_span == entry.bytes())
            return read_exact(offset, gate.data(), entry.bytes());
#endif
        std::vector<mollm::ReadSegment> segments;
        for (uint8_t i = 0; i < 4; ++i) {
            auto& part = component_buffer(entry, i);
            segments.push_back({part.data(), part.size()});
        }
        if (!transport_->read_segments(offset, segments)) return false;
        for (uint8_t i = 0; i < 4; ++i) lock_read_buffer(component_buffer(entry, i));
        return true;
    }
    if (job.component == 4 || job.component == 5) {
        Entry& entry = *job.entries.front();
        auto read_tensor = [&](uint8_t data_component,
                               uint8_t scales_component) {
            ByteBuffer& data = component_buffer(entry, data_component);
            ByteBuffer& scales = component_buffer(entry, scales_component);
            const uint64_t data_offset =
                component_offset(entry, data_component);
            const uint64_t scales_offset =
                component_offset(entry, scales_component);
#if defined(__APPLE__)
            const bool shared = false;
#else
            // One aligned read fills the data and the scales that follow it.
            const bool shared = scales.is_view && data.trailing == scales.size();
            if (shared) {
                if (scales_offset != data_offset + data.size() || !read_buffer(data, data_offset))
                    return false;
                scales.point(data.data() + data.size());
            }
#endif
            if (shared) {
            } else if (scales.empty() || scales_offset != data_offset + data.size()) {
                if (!read_buffer(data, data_offset) || !read_buffer(scales, scales_offset))
                    return false;
            } else {
                if (!transport_->read_segments(data_offset, {
                        {data.data(), data.size()},
                        {scales.data(), scales.size()}}))
                    return false;
            }
            lock_read_buffer(data);
            lock_read_buffer(scales);
            return true;
        };
        return job.component == 4 ? read_tensor(0, 1)
                                  : read_tensor(2, 3);
    }
    const size_t bytes_per_entry = component_buffer(*job.entries.front(), job.component).size();
    if (bytes_per_entry == 0) return true;
    const uint64_t offset = component_offset(*job.entries.front(), job.component);
    if (job.entries.size() == 1) {
        ByteBuffer& dst = component_buffer(*job.entries.front(), job.component);
#if defined(__APPLE__)
        if (read_alignment_) {
            const size_t head = offset % read_alignment_;
            const uint64_t start = offset - head;
            if (start > transport_size() || dst.size() > dst.active_bytes - head)
                return false;
            const size_t needed = head + dst.size();
            const size_t rounded = (needed + read_alignment_ - 1) /
                                   read_alignment_ * read_alignment_;
            const size_t count = static_cast<size_t>(
                std::min<uint64_t>(rounded, transport_size() - start));
            if (count < needed || count > dst.active_bytes) return false;
            dst.payload_offset = head;
            if (!read_exact(start, dst.storage, count)) return false;
        } else
#endif
        if (!read_buffer(dst, offset)) return false;
        lock_read_buffer(dst);
        return true;
    }
#if !defined(__APPLE__)
    if (component_buffer(*job.entries.front(), job.component).direct()) {
        for (size_t i = 0; i < job.entries.size(); ++i) {
            ByteBuffer& dst = component_buffer(*job.entries[i], job.component);
            if (dst.size() != bytes_per_entry || !read_buffer(dst, offset + i * bytes_per_entry))
                return false;
            lock_read_buffer(dst);
        }
        return true;
    }
#endif

    // These entries are adjacent in the package. Scatter one contiguous file
    // read directly into their final cache buffers instead of allocating a
    // temporary merged buffer and copying several megabytes a second time.
    std::vector<mollm::ReadSegment> segments;
    segments.reserve(job.entries.size());
    for (Entry* entry : job.entries) {
        ByteBuffer& dst = component_buffer(*entry, job.component);
        if (dst.size() != bytes_per_entry) return false;
        segments.push_back({dst.data(), dst.size()});
    }
    if (!transport_->read_segments(offset, segments))
        return false;
    for (Entry* entry : job.entries)
        lock_read_buffer(component_buffer(*entry, job.component));
    return true;
}

// Called only as an I/O worker chooses its next operation. Queued transports
// have one owner; blocking transports may have several workers under mutex_.
// Each admitted logical expert is charged until its last component completes.
void MoeExpertCache::admit_next_hint_locked() {
    if (prefetch_in_flight_ >= kPrefetchWindow ||
        (read_queue_ && !read_queue_->can_dispatch_hint()))
        return;
    for (auto& target : pending_predictions_) {
        auto& hint = target.second;
        while (hint.next < hint.selected) {
            const auto rank = hint.next++;
            const int expert = hint.experts[rank];
            if (!hint.cold_at_offer[rank] || expert < 0 || expert >= hint.gate->spec.num_experts ||
                find_entry_locked(hint.gate, hint.down, expert))
                continue;
            const float confidence = rank < hint.confidence.size() ? hint.confidence[rank] : 0.0f;
            Entry* entry = reserve_entry_locked(hint.gate, hint.down, expert, true, confidence);
            if (!entry) {
                ++cross_layer_rejected_;
                continue;
            }
            ++prefetch_in_flight_;
            ++cross_layer_experts_;
            ++layer_stats_[target.first].prefetch_admitted;
            enqueue_entry_reads_locked({entry}, true);
            if (low_priority_io_jobs_.size() > 1) io_cv_.notify_all();
            return;
        }
    }
}

bool MoeExpertCache::take_io_job(IoJob& job, bool wait) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto work_available = [&] {
        if (io_jobs_.empty() && low_priority_io_jobs_.empty() && !pending_predictions_.empty() && !stop_io_)
            admit_next_hint_locked();
        return stop_io_ || !io_jobs_.empty() || !low_priority_io_jobs_.empty();
    };
    if (wait)
        wait_for_queue(lock, io_cv_, poll_decode_io_, io_generation_, work_available);
    else
        work_available();
    auto& jobs = io_jobs_.empty() ? low_priority_io_jobs_ : io_jobs_;
    if (jobs.empty()) return false;
    job = std::move(jobs.front());
    jobs.pop_front();
    return true;
}

void MoeExpertCache::complete_io_job(const IoJob& job, bool ok, int slot) {
    std::string trace_args;
    if (mollm_trace::enabled() && !job.entries.empty()) {
        const Entry& first = *job.entries.front();
        const char* component = job.component == IoJob::ExpertPair ? "expert_pair"
                              : job.component == 4 ? "gate_tensor"
                              : job.component == 5 ? "down_tensor"
                              : job.component == 0 ? "gate_data"
                              : job.component == 1 ? "gate_scales"
                              : job.component == 2 ? "down_data" : "down_scales";
        trace_args = "{\"layer\":" + std::to_string(first.gate_up->spec.layer) +
                     ",\"first_expert\":" + std::to_string(first.expert) +
                     ",\"experts\":" + std::to_string(job.entries.size()) +
                     ",\"component\":\"" + component + "\""
                     ",\"kind\":\"" + (job.speculative ? "prefetch" : "route") + "\"}";
    }
    if (job.read_start_ns) {
        const char* name = job.speculative ? "pread.prefetch" : "pread.route";
        mollm_trace::record_duration("ssd.io", name, job.read_start_ns, mollm_trace::now_ns(),
                                     trace_args, job.speculative ? "yellow" : "good", slot);
    }
    if (job.trace_id != 0) {
        mollm_trace::record_flow("ssd.io", "queued_read", mollm_trace::now_ns(),
                                 job.trace_id, false, trace_args, slot);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (Entry* entry : job.entries) {
            if (entry->pending_reads > 0) --entry->pending_reads;
            if (!ok && entry->state == Entry::State::Loading)
                entry->state = Entry::State::LoadingFailed;
            if (entry->pending_reads == 0) {
                if (entry->load_origin_speculative) --prefetch_in_flight_;
                entry->state = entry->state == Entry::State::LoadingFailed
                                   ? Entry::State::Failed
                                   : Entry::State::Ready;
                for (auto& waiter : entry->waiters) {
                    if (auto queue = waiter.lock()) {
                        --queue->loading;
                        if (entry->is_ready()) queue->ready.push_back(entry->expert);
                        else queue->read_failed = true;
                        queue->generation.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                entry->waiters.clear();
                if (entry->is_ready()) {
                    const uint64_t bytes = entry->bytes();
                    bytes_read_ += bytes;
                    if (entry->load_origin_speculative)
                        prefetch_load_bytes_ += bytes;
                    else
                        demand_load_bytes_ += bytes;
                }
            }
        }
    }
    ready_cv_.notify_all();
}

void MoeExpertCache::io_worker_main(int worker_index) {
#if defined(__APPLE__)
    // These threads unblock the foreground decode path. Explicitly keep them
    // out of the utility/background QoS classes when the compute pool is
    // continuously busy on heterogeneous Apple Silicon cores.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    if (mollm_trace::enabled()) {
        const std::string name = read_queue_ ? "ssd-aio" : "ssd-io-" + std::to_string(worker_index);
        mollm_trace::set_thread_name(name.c_str());
    }
    // An ordinary worker owns one blocking job. A queued backend uses one
    // thread for submission and completion and one stable job slot per read.
    const size_t depth = read_queue_ ? std::min(size_t(io_workers_count_), read_queue_->max_depth()) : 0;
    std::vector<IoJob> pending(depth);
    std::vector<size_t> available;
    for (size_t i = 0; i < depth; ++i) available.push_back(i);
    for (;;) {
        const bool in_flight = available.size() < depth;
        IoJob job;
        if ((!read_queue_ || !available.empty()) && take_io_job(job, !in_flight)) {
            job.read_start_ns = mollm_trace::now_ns();
#if !defined(__APPLE__)
            if (read_queue_ && (job.component == 4 || job.component == 5) && job.entries.size() == 1) {
                auto& entry = *job.entries.front();
                if (entry.pool && entry.pool->mapped_host && transport_->direct_alignment() &&
                    entry.gate_up->spec.precision == Precision::MXFP4 &&
                    entry.down->spec.precision == Precision::MXFP4) {
                    // Data and scales already occupy one aligned file window
                    // in the mapped slot. Publish readiness after both
                    // independently queued projections have completed.
                    const uint8_t first = job.component == 4 ? 0 : 2;
                    const auto offset = component_offset(entry, first);
                    auto& payload = component_buffer(entry, first);
                    const size_t bytes = payload.size() + component_buffer(entry, first + 1).size();
                    const auto window = DemandSlots::read_window(
                        offset, payload.data(), bytes, transport_->direct_alignment());
                    const auto slot = available.back();
                    if (read_queue_->submit(slot, window.offset, window.data, window.bytes)) {
                        pending[slot] = std::move(job);
                        available.pop_back();
                        continue;
                    }
                }
            }
            if (read_queue_ && job.component == IoJob::ExpertPair && job.entries.size() == 1) {
                auto& entry = *job.entries.front();
                auto& gate = entry.gate_up_data;
                const auto offset = component_offset(entry, 0);
                const size_t slot = available.back();
                bool submitted = false;
                if (entry.pool && entry.pool->device_id >= 0) {
                    auto& pool = *entry.pool;
                    auto* base = pool.mapped_host ? entry.slot : pool.staging_slot(slot);
                    auto* payload = pool.mapped_host ? gate.data() : pool.payload(slot, offset);
                    const size_t capacity = pool.mapped_host ? pool.stride : pool.staging_stride;
                    const size_t prefix = size_t(payload - base);
                    const size_t alignment = transport_->direct_alignment();
                    if (alignment) {
                        const auto window = DemandSlots::read_window(offset, payload, entry.bytes(), alignment);
                        submitted = read_queue_->submit(slot, window.offset, window.data, window.bytes);
                    } else {
                        submitted = read_queue_->submit_expert(slot, offset, payload, entry.bytes(),
                            job.batch_index, job.batch_size, prefix, capacity - prefix - entry.bytes());
                    }
                } else if (gate.direct() && entry.gate_up_scales.is_view) {
                    const auto range = gate.direct_range(offset);
                    submitted = range.bytes <= gate.allocated &&
                        read_queue_->submit(slot, range.offset, gate.storage.get(), range.bytes);
                }
#if defined(__linux__)
                else if (entry.slot && entry.pool->component_span == entry.bytes()) {
                    const size_t prefix = gate.data() - entry.slot;
                    submitted = read_queue_->submit_expert(slot, offset, gate.data(), entry.bytes(),
                        job.batch_index, job.batch_size, prefix, entry.pool->stride - prefix - entry.bytes());
                }
#endif
                if (submitted) {
                    pending[slot] = std::move(job);
                    available.pop_back();
                    continue;
                }
            }
#endif
            const bool ok = read_job(job, read_queue_ ? available.back() : size_t(worker_index));
            complete_io_job(job, ok);
            continue;
        }
        if (!in_flight) return;  // Stopping with both queues empty.
        const auto done = read_queue_->wait_for_completion(poll_decode_io_);
        auto& completed = pending[done.slot];
        bool ok = done.ok;
#if !defined(__APPLE__)
        if (ok && completed.component == IoJob::ExpertPair) {
            Entry& entry = *completed.entries.front();
#if defined(MOLLM_CUDA)
            if (entry.device_only_id() >= 0 && entry.pool) {
                MoeCudaDeviceScope scope(entry.device_only_id());
                auto* payload = entry.pool->payload(done.slot, component_offset(entry, 0));
                ok = scope.ok;
                if (ok && entry.pool->component_span == entry.bytes()) {
                    ok = cudaMemcpyAsync(entry.slot, payload, entry.bytes(), cudaMemcpyHostToDevice,
                                         cudaStreamPerThread) == cudaSuccess;
                } else {
                    for (int i = 0; ok && i < 4; ++i) {
                        auto& part = component_buffer(entry, i);
                        ok = cudaMemcpyAsync(part.data(), payload, part.size(), cudaMemcpyHostToDevice,
                                             cudaStreamPerThread) == cudaSuccess;
                        payload += part.size();
                    }
                }
                if (scope.ok && cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) ok = false;
            } else
#endif
            if (entry.gate_up_scales.is_view) {
                bind_pair_views(entry);
                lock_read_buffer(entry.gate_up_data);
            }
        }
#endif
        complete_io_job(completed, ok, static_cast<int>(done.slot));
        available.push_back(done.slot);
    }
}

void MoeExpertCache::cross_layer_worker_main() {
    if (mollm_trace::enabled()) mollm_trace::set_thread_name("ssd-predict");
    for (;;) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cross_layer_cv_.wait(lock, [&] { return stop_io_ || !cross_layer_tasks_.empty(); });
            if (stop_io_) return;
            task = std::move(cross_layer_tasks_.front());
            cross_layer_tasks_.pop_front();
        }
        mollm_trace::ScopedEvent trace_event("ssd.predict", "cross_layer_gate");
        task();
    }
}
