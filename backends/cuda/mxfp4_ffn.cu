#include "backends/cuda/backend_internal.h"
#include "kernels/cuda/dsv4_mix.h"
#include "kernels/cuda/mxfp4.h"
#include "kernels/cuda/fp8_decode.h"
#include "kernels/cuda/mxfp8_prefill.h"
#include "kernels/cpu/matmul/matmul_config.h"
#include "kernels/cpu/moe/moe_routing.h"
#include "runtime/expert_stream.h"
#include "runtime/trace.h"
#include "runtime/threading.h"
#include <cstdlib>

namespace {
bool mxfp4_pair(const ExpertLease& lease, int hidden, int intermediate) {
    auto matches = [](const Tensor& t, int n, int k) {
        return t.prec == Precision::MXFP4 && t.group_size == 32 && t.data && t.e8m0_scales &&
               t.shape[0] == n && t.shape[1] == k && t.shape[2] == 1 && t.shape[3] == 1 &&
               t.is_contiguous();
    };
    return lease && matches(lease.gate_up, 2 * intermediate, hidden) &&
           matches(lease.down, hidden, intermediate);
}
mollm_cuda::Mxfp4Expert expert_job(const ExpertLease& lease, float scale) {
    auto matrix = [](const Tensor& t) -> mollm_cuda::Mxfp4Matrix {
        return {t.ptr<uint8_t>(), t.e8m0_scales, t.mxfp4_compact_scales};
    };
    return {matrix(lease.gate_up), matrix(lease.down), scale};
}
} // namespace

void CudaBackend::Impl::prepare_mxfp4_decode_scales(mollm_cuda::Mxfp4Jobs& jobs,
    const ExpertSource* gate, const ExpertSource* down, const std::vector<int>& experts, cudaStream_t stream) {
    using namespace mollm_cuda;
    constexpr size_t chunk_slots = 64;
    constexpr size_t words = mxfp4_v41_gate_scale_words + mxfp4_v41_down_scale_words;
    Mxfp4ScalePackJobs pack{};
    std::array<Mxfp4ScaleSlot*, Mxfp4Jobs::capacity> staged{};
    int pending = 0;
    for (size_t j = 0; j < experts.size(); ++j) {
        auto& expert = jobs.experts[j];
        if (expert.gate_up.compact_scales && expert.down.compact_scales) continue;
        auto it = mxfp4_scale_slots.find(expert.gate_up.codes);
        if (it == mxfp4_scale_slots.end()) {
            if (!mxfp4_scale_spare_count) {
                if (mxfp4_scale_growth_failed) continue;
                const size_t bytes = chunk_slots * words * sizeof(uint32_t);
                if (!mollm_memory::cuda_host_allocation_allowed(bytes, "MXFP4 compact scales")) {
                    mxfp4_scale_growth_failed = true;
                    continue;
                }
                const auto allocated = cudaMalloc(&mxfp4_scale_spare, bytes);
                if (allocated != cudaSuccess) {
                    (void)cudaGetLastError();
                    mxfp4_scale_growth_failed = true;
                    continue;
                }
                device_allocations.push_back(mxfp4_scale_spare);
                mxfp4_scale_spare_count = chunk_slots;
            }
            Mxfp4ScaleSlot slot;
            slot.packed = mxfp4_scale_spare;
            mxfp4_scale_spare += words;
            --mxfp4_scale_spare_count;
            it = mxfp4_scale_slots.emplace(expert.gate_up.codes, slot).first;
        }
        auto& slot = it->second;
        if (slot.gate != gate || slot.down != down || slot.expert != experts[j]) {
            slot.expert = -1; // Do not reuse an older identity if packing fails.
            pack.experts[pending++] = {expert.gate_up.scales, expert.down.scales, slot.packed};
            staged[j] = &slot;
        } else {
            expert.gate_up.compact_scales = slot.packed;
            expert.down.compact_scales = slot.packed + mxfp4_v41_gate_scale_words;
        }
    }
    if (!pending || !report_cuda(pack_mxfp4_v41_scales(pack, pending, stream), "MXFP4 compact scales")) return;
    // The raw pair is leased until this stream finishes, including the packing
    // launch. Recycling the slot for another expert changes this identity.
    for (size_t j = 0; j < experts.size(); ++j) {
        auto* slot = staged[j];
        if (!slot) continue;
        slot->gate = gate;
        slot->down = down;
        slot->expert = experts[j];
        jobs.experts[j].gate_up.compact_scales = slot->packed;
        jobs.experts[j].down.compact_scales = slot->packed + mxfp4_v41_gate_scale_words;
        ++mxfp4_scale_packs;
    }
}

bool CudaBackend::supports_moe_hc_post_fusion() const {
    return supports_hc_pre_norm_fusion() && !impl_->options.disable_mxfp4_ffn &&
        impl_->coherent_host_weights && !logical_prefill_batch_active_;
}

bool CudaBackend::dispatch_moe_hc_post(const GraphNode& moe, const GraphNode& post,
    const std::vector<const Tensor*>& inputs, const std::vector<const Tensor*>& post_inputs,
    Tensor& branch, Tensor& output, ThreadPool* threads) {
    using mollm::cuda_backend_detail::device_pointer;
    using mollm::cuda_backend_detail::device_pointer_const;
    constexpr int hidden = 5120;
    const auto vector = [](const Tensor& tensor, int width) {
        return tensor.device.buffer && tensor.prec == Precision::FP32 && tensor.is_contiguous() &&
            tensor.shape[0] == width && tensor.shape[1] == 1 && tensor.shape[2] == 1 && tensor.shape[3] == 1;
    };
    if (!supports_moe_hc_post_fusion() || post.op_type != OpType::HC_POST ||
        !graph_params::get_i32(post.params, 2, 0) || post_inputs.size() != 3 ||
        post_inputs[0] != &branch || !post_inputs[1] || !post_inputs[2] ||
        graph_params::get_i32(post.params, 0, 0) != hidden ||
        !vector(branch, hidden) || !vector(output, 4 * hidden) ||
        !vector(*post_inputs[1], 4 * hidden) || !vector(*post_inputs[2], hidden + 24) ||
        output.device.buffer == branch.device.buffer ||
        output.device.buffer == post_inputs[1]->device.buffer || output.device.buffer == post_inputs[2]->device.buffer)
        return false;
    Impl::Mxfp4HcPost pair{&branch, device_pointer_const<float>(*post_inputs[1]),
                           device_pointer_const<float>(*post_inputs[2]), device_pointer<float>(output)};
    impl_->mxfp4_hc_post = &pair;
    const bool branch_ok = dispatch_bf16(moe, inputs, branch, threads);
    impl_->mxfp4_hc_post = nullptr;
    if (!branch_ok) impl_->failed = true;
    else if (pair.done) ++impl_->native_ops[static_cast<uint32_t>(OpType::HC_POST)];
    else if (!dispatch_bf16(post, post_inputs, output, threads)) impl_->failed = true;
    return true;
}

bool CudaBackend::try_mxfp4_decode_moe(const GraphNode& node, const std::vector<const Tensor*>& inputs,
                                      Tensor* output, ThreadPool* thread_pool) {
    using namespace mollm_cuda;
    using mollm::cuda_backend_detail::device_pointer;
    using mollm::cuda_backend_detail::device_pointer_const;
    const auto& p = node.params;
    const int hidden = graph_params::get_i32(p, 0, 0);
    const int experts = graph_params::get_i32(p, 1, 0);
    const int top_k = graph_params::get_i32(p, 2, 0);
    const int intermediate = graph_params::get_i32(p, 3, 0);
    const int shared_inter = graph_params::get_i32(p, 4, intermediate);
    const int bias_slot = graph_params::get_i32(p, 11, -1);
    if (impl_->options.disable_mxfp4_ffn || impl_->retained_verification ||
        inputs.size() < 7 || std::any_of(inputs.begin(), inputs.begin() + 7,
                                       [](const Tensor* input) { return !input; }) ||
        !output || hidden <= 0 || top_k <= 0 || top_k > Mxfp4Jobs::capacity || experts < top_k ||
        !graph_params::get_i32(p, 7, 1) || graph_params::get_i32(p, 10, 1) ||
        graph_params::get_i32(p, 12, -1) >= 0 || graph_params::get_i32(p, 13, -1) >= 0)
        return false;
    const auto& x = *inputs[0];
    const auto& router = *inputs[1];
    const auto* gate_source = inputs[2]->expert_source;
    const auto* down_source = inputs[3]->expert_source;
    const auto* bias = bias_slot >= 0 && size_t(bias_slot) < inputs.size() ? inputs[bias_slot] : nullptr;
    const int64_t tokens = x.shape[1];
    const bool batch = tokens > 1;
    if (tokens < 1 || (batch && (impl_->v41_moe_verification == V41MoeVerification::PerToken || tokens > 6))) return false;
    const bool layer_ready = batch && impl_->v41_moe_verification == V41MoeVerification::LayerReadyExperts;
    const bool ready_mode = layer_ready || (batch && impl_->v41_moe_verification == V41MoeVerification::ReadyExperts);
    const bool paired_mode = ready_mode ||
        (batch && impl_->v41_moe_verification == V41MoeVerification::PairedExperts);
    const auto is_matrix = [](const Tensor& tensor, int width, int64_t rows) {
        return tensor.prec == Precision::FP32 && tensor.is_contiguous() &&
            tensor.shape[0] == width && tensor.shape[1] == rows &&
            tensor.shape[2] == 1 && tensor.shape[3] == 1;
    };
    if (!impl_->coherent_host_weights || !is_matrix(x, hidden, tokens) || !is_matrix(*output, hidden, tokens) ||
        !impl_->find_weight(router) || !router.data || router.prec != Precision::FP32 ||
        router.shape[0] != experts || router.shape[1] != hidden ||
        router.shape[2] != 1 || router.shape[3] != 1 ||
        (bias_slot >= 0 && (!bias || !bias->data || !is_matrix(*bias, experts, 1) ||
                            (bias->device.buffer && !impl_->find_weight(*bias)))) ||
        inputs[2]->prec != Precision::MXFP4 || inputs[3]->prec != Precision::MXFP4 ||
        !gate_source || !down_source || !gate_source->provider ||
        gate_source->provider != down_source->provider ||
        !impl_->can_run_shared_fp8(x, *inputs[4], *inputs[5], *inputs[6]) ||
        inputs[4]->shape[0] != shared_inter)
        return false;
    const auto* gate = impl_->find_fp8(*inputs[4], false);
    const auto* up = impl_->find_fp8(*inputs[5], false);
    const auto* down = impl_->find_fp8(*inputs[6], false);
    constexpr auto scale = Mxfp4ActivationScale::Group32;
    const size_t shared_bytes = fp8_block32_shared_scratch(hidden, shared_inter, int(tokens));
    const size_t routed_bytes = mxfp4_ffn_scratch_bytes(hidden, intermediate, top_k, false, scale);
    const auto* source = device_pointer_const<float>(x);
    auto* destination = device_pointer<float>(*output);
    if (!gate->block32 || !up->block32 || !down->block32 ||
        !shared_bytes || !routed_bytes || !source || !destination)
        return false;

    const auto fail = [&] {
        impl_->failed = true;
        return true;
    };
    const size_t input_bytes = size_t(hidden) * sizeof(float);
    const size_t batch_bytes = size_t(tokens) * input_bytes;
    if (impl_->mxfp4_router_input_bytes < batch_bytes) {
        void* replacement = nullptr;
        float* mapped = nullptr;
        if (impl_->policy.fuse_fp8_router_staging) {
            if (cudaHostAlloc(&replacement, batch_bytes, cudaHostAllocMapped) != cudaSuccess) {
                replacement = nullptr;
                (void)cudaGetLastError();
            } else if (cudaHostGetDevicePointer(&mapped, replacement, 0) != cudaSuccess) {
                mapped = nullptr;
                (void)cudaGetLastError();
            }
        }
        if (!replacement && !report_cuda(cudaMallocHost(&replacement, batch_bytes), "MXFP4 router staging"))
            return fail();
        if (impl_->mxfp4_router_input)
            cudaFreeHost(impl_->mxfp4_router_input);
        impl_->mxfp4_router_input = replacement;
        impl_->mxfp4_router_input_device = mapped;
        impl_->mxfp4_router_input_bytes = batch_bytes;
    }
    if (!impl_->mxfp4_router_input_ready &&
        !report_cuda(cudaEventCreateWithFlags(&impl_->mxfp4_router_input_ready, cudaEventDisableTiming),
                     "MXFP4 router input event"))
        return fail();
    if (!impl_->mxfp4_leases_ready &&
        !report_cuda(cudaEventCreateWithFlags(&impl_->mxfp4_leases_ready, cudaEventDisableTiming),
                     "MXFP4 lease completion event"))
        return fail();
    impl_->mxfp4_pending_leases.reserve(size_t(tokens) * top_k);
    const bool tensor_core = mxfp4_tensor_core_enabled();
    const bool pair_experts = paired_mode && hidden == 5120 && intermediate == 2304 &&
        impl_->options.v41_pack_expert_scales && !tensor_core;
    const size_t grouped_bytes = pair_experts ? mxfp4_v41_batch_scratch(int(tokens), top_k) : 0;
    const size_t scratch_bytes = std::max({shared_bytes, routed_bytes, grouped_bytes});
    const size_t result_offset = (scratch_bytes + 255) & ~size_t(255);
    const size_t routed_rows = pair_experts ? size_t(tokens) * top_k : top_k;
    // The streaming acquisition path: the layer's experts are fetched one
    // batch at a time and each batch is projected while the next one is still
    // on its way from the disk. Decode uses it as well as the verification
    // batches, so a decode miss no longer leaves the operator.
    const bool stream_geometry = hidden == 5120 && intermediate == 2304 && !tensor_core;
    const bool stream_rows = (ready_mode || tokens == 1) && stream_geometry;
    const size_t staged_rows = stream_rows ? top_k : 0;
    if (!impl_->reserve(impl_->moe_scratch, impl_->moe_scratch_bytes,
                        result_offset + (routed_rows + tokens + staged_rows) * input_bytes))
        return fail();
    auto* shared = reinterpret_cast<float*>(static_cast<uint8_t*>(impl_->moe_scratch) + result_offset);
    auto* routed = shared + size_t(tokens) * hidden;
    const auto stream = cudaStreamPerThread;
    const float limit = graph_params::get_f32(p, 1, 0.0f);
    const float shared_limit = graph_params::get_f32(p, 2, limit);
    const Fp8RouterStage router_stage{impl_->mxfp4_router_input_device, impl_->mxfp4_router_input_ready};
    if (!router_stage.mapped_input &&
        (!report_cuda(cudaMemcpyAsync(impl_->mxfp4_router_input, source, batch_bytes,
                                    cudaMemcpyDeviceToHost, stream), "MXFP4 router input") ||
         !report_cuda(cudaEventRecord(router_stage.ready, stream), "MXFP4 router input event")))
        return fail();

    // The shared expert depends only on the device activation, so it never
    // waits for a routed weight. Issue it before the host waits for the router
    // input: the host then computes the route while the GPU computes the
    // shared projection. Deferring it past the route (to hide it behind the
    // disk instead) measured slower - the shared projection is needed before
    // the layer can proceed, so overlapping it with the disk only moves the
    // wait, while overlapping it with the host's route removes one.
    if (!report_cuda(launch_fp8_block32_shared_ffn(source, {gate->data, gate->scales()},
                    {up->data, up->scales()}, {down->data, down->scales()}, shared,
                    hidden, shared_inter, shared_limit < 0.0f ? limit : shared_limit,
                    impl_->moe_scratch, stream, int(tokens), router_stage, impl_->v41_verification),
                    "MXFP4 shared FFN"))
        return fail();
    if (!report_cuda(cudaEventSynchronize(impl_->mxfp4_router_input_ready), "MXFP4 router input ready"))
        return fail();
    // On the decode stream the previous batch has finished before this input
    // arrives. Release its pins before asking the provider for another batch.
    if (!impl_->mxfp4_pending_leases.empty()) {
        if (!report_cuda(cudaEventSynchronize(impl_->mxfp4_leases_ready), "MXFP4 previous batch"))
            return fail();
        impl_->mxfp4_pending_leases.clear();
    }
    std::vector<float> logits(size_t(tokens) * experts), weights;
    std::vector<int> ranked;
    {
        mollm_trace::ScopedEvent trace("compute", "moe.router");
        auto* router_input = static_cast<float*>(impl_->mxfp4_router_input);
        int rows_per_projection = 1;
#if defined(__aarch64__)
        if (batch && (impl_->v41_moe_verification == V41MoeVerification::SharedRouter || paired_mode) &&
            router.fp32_bf16_data && experts == 384 && hidden == 5120 &&
            thread_pool && thread_pool->num_threads() > 1) {
            rows_per_projection = int(tokens);
            ++impl_->mxfp4_verification_shared_routers;
        }
#endif
        for (int row = 0; row < tokens; row += rows_per_projection) {
            auto host_x = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                         hidden, rows_per_projection, 1, 1,
                                         router_input + size_t(row) * hidden);
            auto host_logits = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                             experts, rows_per_projection, 1, 1,
                                             logits.data() + size_t(row) * experts);
            mollm::detail::project_moe_router(host_x, router, host_logits, thread_pool);
        }
    }
    {
        mollm_trace::ScopedEvent trace("compute", "moe.topk");
        const mollm::detail::MoeRoutingParams routing{
            experts, top_k, graph_params::get_i32(p, 5, 0), graph_params::get_i32(p, 6, 1) != 0,
            graph_params::get_i32(p, 8, 1), graph_params::get_i32(p, 9, 1),
            graph_params::get_f32(p, 0, 1.0f)};
        if (!mollm::detail::select_moe_routes(logits.data(), int(tokens), bias ? bias->ptr<float>() : nullptr,
                                             routing, ranked, weights))
            return fail();
    }

    auto& provider = *gate_source->provider;
    const bool round_output = impl_->bf16_output_request == output;
    const auto finish_rows = [&](auto& leases, size_t lease_count) {
        if (!report_cuda(cudaEventRecord(impl_->mxfp4_leases_ready, stream), "MXFP4 lease completion")) {
            cudaStreamSynchronize(stream);
            return fail();
        }
        for (size_t job = 0; job < lease_count; ++job)
            impl_->mxfp4_pending_leases.push_back(std::move(leases[job]));
        if (round_output) impl_->bf16_output_done = true;
        if (batch) ++impl_->mxfp4_verification_moe_batches;
        impl_->mxfp4_decode_moe_calls += tokens;
        impl_->mxfp4_ffn_batches += tokens;
        impl_->mxfp4_ffn_experts += size_t(tokens) * top_k;
        return true;
    };
    if (!std::all_of(ranked.begin(), ranked.end(), [&](int id) {
            return provider.is_ready(gate_source, down_source, id);
        })) {
        // Every route in this layer is already known. Submit the missing
        // weights together so the streaming acquisition below can use the
        // in-flight reads without waiting for each row to route again.
        auto demand = ranked;
        const bool requested = [&] {
            mollm_trace::ScopedEvent trace("compute", "moe.verify_demand");
            std::sort(demand.begin(), demand.end());
            demand.erase(std::unique(demand.begin(), demand.end()), demand.end());
            return provider.request_many(gate_source, down_source, demand);
        }();
        // Deferred requests can need slots freed by earlier rows. Use the
        // ordinary refill path rather than pin a partially admitted layer.
        if (stream_rows && requested &&
            provider.resident_count(gate_source, down_source, demand) == demand.size()) {
            mollm_trace::ScopedEvent trace("compute", "moe.verify_ready_rows");
            std::array<ExpertLease, 6 * Mxfp4Jobs::capacity> leases;
            uint64_t ready_batches = 0;
            auto* staged = routed + routed_rows * hidden;
            const auto abort_partial = [&] {
                if (!report_cuda(cudaStreamSynchronize(stream), "V4.1 partial row synchronization"))
                    return fail();
                return false;
            };
            if (layer_ready && pair_experts) {
                // The combine kernel expects each token's routes in expert-id order.
                // One lease covers every token using that expert, even across rows.
                std::vector<int> ids = ranked;
                std::vector<float> ordered_weights(weights.size());
                for (int row = 0; row < tokens; ++row) {
                    const int base = row * top_k;
                    const auto first = ranked.begin() + base;
                    provider.retain_for_next_forward(gate_source, down_source,
                                                     std::vector<int>(first, first + top_k), true);
                    std::sort(ids.begin() + base, ids.begin() + base + top_k);
                    for (int slot = base; slot < base + top_k; ++slot) {
                        const auto rank = std::find(first, first + top_k, ids[slot]) - ranked.begin();
                        ordered_weights[slot] = weights[rank];
                    }
                }
                ExpertStream layer(provider);
                if (!layer.begin(gate_source, down_source, demand, ids, ordered_weights, {}, {},
                                 false, true, /*submit=*/false)) return abort_partial();
                size_t held = 0;
                uint64_t completed = 0;
                while (layer.outstanding()) {
                    ExpertUnit unit = layer.next();
                    if (unit.kind != ExpertUnitKind::Routed || unit.experts.empty() ||
                        unit.experts.size() != unit.leases.size() ||
                        held + unit.leases.size() > demand.size()) return abort_partial();
                    // Prepare each newly arrived expert once, in scale-pack packets.
                    std::array<Mxfp4Expert, Mxfp4V41Batch::max_routes> unique;
                    for (size_t base = 0; base < unit.experts.size(); base += Mxfp4Jobs::capacity) {
                        const auto end = std::min(unit.experts.size(), base + Mxfp4Jobs::capacity);
                        Mxfp4Jobs packet{};
                        for (size_t i = base; i < end; ++i) {
                            if (!mxfp4_pair(unit.leases[i], hidden, intermediate)) return abort_partial();
                            leases[held++] = std::move(unit.leases[i]);
                            packet.experts[i - base] = expert_job(leases[held - 1], 0.f);
                        }
                        impl_->prepare_mxfp4_decode_scales(packet, gate_source, down_source,
                            std::vector<int>(unit.experts.begin() + base, unit.experts.begin() + end), stream);
                        std::copy_n(packet.experts, end - base, unique.begin() + base);
                    }
                    std::array<Mxfp4Jobs, Mxfp4V41Batch::max_tokens> rows{};
                    uint64_t active = 0;
                    for (size_t i = 0; i < unit.route_slot.size(); ++i) {
                        const int slot = unit.route_slot[i];
                        auto& job = rows[slot / top_k].experts[slot % top_k];
                        job = unique[unit.route_lease[i]];
                        job.down_input_weight = unit.route_weight[i];
                        active |= uint64_t{1} << slot;
                    }
                    Mxfp4V41Batch part;
                    if ((completed & active) ||
                        !plan_mxfp4_v41_subset(rows.data(), int(tokens), top_k, active, part))
                        return abort_partial();
                    if (!report_cuda(launch_mxfp4_v41_batch(part, source, limit, impl_->moe_scratch,
                                                           routed, stream), "V4.1 layer ready subset")) {
                        abort_partial();
                        return fail();
                    }
                    completed |= active;
                    ++ready_batches;
                }
                if (completed != (uint64_t{1} << ids.size()) - 1) return abort_partial();
                launch_moe_combine(routed, shared, nullptr, destination, int(tokens), hidden,
                                   top_k, stream, round_output);
                if (!report_cuda(cudaGetLastError(), "V4.1 layer ready combine")) {
                    abort_partial();
                    return fail();
                }
                ++impl_->mxfp4_verification_ready_layers;
                impl_->mxfp4_verification_ready_batches += ready_batches;
                return finish_rows(leases, held);
            }
            for (int row = 0; row < tokens; ++row) {
                const auto first = ranked.begin() + row * top_k;
                const auto last = first + top_k;
                std::vector<int> ids(first, last);
                provider.retain_for_next_forward(gate_source, down_source, ids, true);
                std::sort(ids.begin(), ids.end());
                // The reduction reads the row's experts in id order, so the
                // routes are numbered that way and each keeps the router
                // weight of its own route.
                std::vector<int> wanted(ids.begin(), ids.end());
                wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
                std::vector<float> row_weights(ids.size());
                for (size_t slot = 0; slot < ids.size(); ++slot) {
                    const auto rank = std::find(first, last, ids[slot]) - ranked.begin();
                    row_weights[slot] = weights[rank];
                }
                std::vector<int> row_tokens(ids.size(), row);
                // The shared acquisition pipeline: the layer's demand is already
                // submitted, so the stream only hands out the experts as their
                // weights arrive.
                ExpertStream expert_stream(provider);
                if (!expert_stream.begin(gate_source, down_source, wanted, ids, row_weights,
                                         row_tokens, {}, false, true, /*submit=*/false)) {
                    abort_partial();
                    return fail();
                }
                int delivered = 0;
                const size_t offset = size_t(row) * hidden;
                while (delivered < top_k) {
                    ExpertUnit unit = expert_stream.poll();
                    if (unit.kind == ExpertUnitKind::Empty) unit = expert_stream.next();
                    if (unit.kind != ExpertUnitKind::Routed) return abort_partial();
                    Mxfp4Jobs subset{};
                    std::vector<int> subset_ids;
                    std::array<int, Mxfp4Jobs::capacity> slots{};
                    for (size_t index = 0; index < unit.route_slot.size(); ++index) {
                        const int slot = unit.route_slot[index];
                        auto& holder = leases[size_t(row) * top_k + slot];
                        holder = std::move(unit.leases[size_t(unit.route_lease[index])]);
                        if (!mxfp4_pair(holder, hidden, intermediate)) return abort_partial();
                        subset.experts[index] = expert_job(holder, unit.route_weight[index]);
                        subset_ids.push_back(unit.route_expert[index]);
                        slots[index] = slot;
                    }
                    if (subset_ids.empty()) return abort_partial();
                    if (impl_->options.v41_pack_expert_scales)
                        impl_->prepare_mxfp4_decode_scales(subset, gate_source, down_source, subset_ids, stream);
                    const int count = int(subset_ids.size());
                    const bool contiguous = slots[count - 1] - slots[0] == count - 1;
                    float* result = contiguous ? routed + size_t(slots[0]) * hidden : staged;
                    if (!report_cuda(launch_mxfp4_ffn(subset, count, source + offset, hidden, intermediate,
                                                     limit, impl_->moe_scratch, result, stream, false, scale),
                                     "V4.1 ready subset")) {
                        abort_partial();
                        return fail();
                    }
                    if (!contiguous) {
                        for (int i = 0; i < count; ++i) {
                            if (!report_cuda(cudaMemcpyAsync(routed + size_t(slots[i]) * hidden,
                                                 staged + size_t(i) * hidden, input_bytes,
                                                 cudaMemcpyDeviceToDevice, stream), "V4.1 ready subset output")) {
                                abort_partial();
                                return fail();
                            }
                        }
                    }
                    ++ready_batches;
                    delivered += count;
                }
                // The leases stay in `leases` until finish_rows hands them to
                // the pending-lease list, which releases them after the next
                // step's event.
                launch_moe_combine(routed, shared + offset, nullptr, destination + offset,
                                   1, hidden, top_k, stream, round_output);
                if (!report_cuda(cudaGetLastError(), "V4.1 ready subset combine")) {
                    abort_partial();
                    return fail();
                }
            }
            ++impl_->mxfp4_verification_ready_layers;
            impl_->mxfp4_verification_ready_batches += ready_batches;
            return finish_rows(leases, ranked.size());
        }
        return false;
    }
    std::array<ExpertLease, 6 * Mxfp4Jobs::capacity> leases;
    std::array<Mxfp4Jobs, 6> jobs{};
    std::array<std::vector<int>, 6> ordered;
    // Acquire every row before enqueueing routed work. If a lease is
    // unavailable, the caller still has the single-token miss path.
    for (int row = 0; row < tokens; ++row) {
        const size_t first = size_t(row) * top_k;
        const auto begin = ranked.begin() + first;
        const auto end = begin + top_k;
        auto& ids = ordered[row];
        ids.assign(begin, end);
        auto ranked_ids = ids;
        std::sort(ids.begin(), ids.end());
        provider.retain_for_next_forward(gate_source, down_source, ranked_ids, true);
        if (!provider.request_many(gate_source, down_source, ids))
            return fail();
        for (int job = 0; job < top_k; ++job) {
            const int id = ids[job];
            auto& lease = leases[first + job];
            if (!provider.borrow_native(gate_source, down_source, id, lease, false) ||
                !mxfp4_pair(lease, hidden, intermediate))
                return false;
            const auto rank = std::find(begin, end, id) - ranked.begin();
            jobs[row].experts[job] = expert_job(lease, weights[rank]);
        }
    }
    if (impl_->options.v41_pack_expert_scales && hidden == 5120 && intermediate == 2304)
        for (int row = 0; row < tokens; ++row)
            impl_->prepare_mxfp4_decode_scales(jobs[row], gate_source, down_source, ordered[row], stream);
    Mxfp4V41Batch routed_batch;
    if (pair_experts &&
        plan_mxfp4_v41_batch(jobs.data(), int(tokens), top_k, routed_batch, Mxfp4RouteGroup::max_slots)) {
        if (!report_cuda(launch_mxfp4_v41_batch(routed_batch, source, limit, impl_->moe_scratch,
                                               routed, stream), "V4.1 grouped experts")) {
            cudaStreamSynchronize(stream);
            return fail();
        }
        launch_moe_combine(routed, shared, nullptr, destination, int(tokens), hidden, top_k, stream, round_output);
        if (!report_cuda(cudaGetLastError(), "V4.1 grouped expert combine")) {
            cudaStreamSynchronize(stream);
            return fail();
        }
        ++impl_->mxfp4_verification_paired_layers;
        impl_->mxfp4_verification_expert_pairs += routed_batch.counts[1];
        impl_->mxfp4_verification_expert_triples += routed_batch.counts[2];
        impl_->mxfp4_verification_expert_fours += routed_batch.counts[3];
        impl_->mxfp4_verification_expert_fives += routed_batch.counts[4];
    } else {
        for (int row = 0; row < tokens; ++row) {
            const size_t offset = size_t(row) * hidden;
            const auto launched = launch_mxfp4_ffn(jobs[row], top_k, source + offset, hidden, intermediate, limit,
                                                  impl_->moe_scratch, routed, stream, false, scale);
            cudaError_t combined = cudaSuccess;
            if (launched == cudaSuccess) {
                auto* post = impl_->mxfp4_hc_post;
                if (!batch && post && post->branch == output && round_output && hidden == 5120) {
                    mollm_trace::ScopedEvent trace("compute", "moe.hc_post");
                    combined = launch_hc_post4_moe(routed, shared, top_k, destination, post->residual,
                                                    post->coefficients, hidden, post->output, stream);
                    post->done = combined == cudaSuccess;
                } else {
                    launch_moe_combine(routed, shared + offset, nullptr, destination + offset, 1,
                                       hidden, top_k, stream, round_output);
                    combined = cudaGetLastError();
                }
            }
            if (!report_cuda(launched, "MXFP4 routed FFN") || !report_cuda(combined, "MXFP4 FFN combine")) {
                cudaStreamSynchronize(stream);
                return fail();
            }
        }
    }
    return finish_rows(leases, ranked.size());
}

HostFfnResult CudaBackend::Impl::run_ready_batch(ExpertProvider&, const std::vector<ExpertLease>& leases,
                                                 const float* input, int hidden, int intermediate,
                                                 float limit, const float* down_input_weights,
                                                 float* result, ThreadPool*) {
    using namespace mollm_cuda;
    const int capacity = static_cast<int>(std::min<size_t>(leases.size(), Mxfp4Jobs::capacity));
    const auto scale = mxfp4_group32_activations ? Mxfp4ActivationScale::Group32
                                                 : Mxfp4ActivationScale::Block128;
    const size_t bytes = mxfp4_ffn_scratch_bytes(hidden, intermediate, capacity, false, scale);
    if (!coherent_host_weights || !bytes || !input || !result || !down_input_weights)
        return HostFfnResult::Declined;
    for (const auto& lease : leases)
        if (!mxfp4_pair(lease, hidden, intermediate)) return HostFfnResult::Declined;
    mollm_trace::ScopedEvent trace("compute", "moe.cuda_mxfp4_ready_ffn");
    if (!reserve(moe_scratch, moe_scratch_bytes, bytes)) return HostFfnResult::Declined;
    cudaError_t launched = cudaSuccess;
    for (size_t base = 0; base < leases.size(); base += capacity) {
        Mxfp4Jobs jobs{};
        int count = static_cast<int>(std::min<size_t>(leases.size() - base, capacity));
        for (int i = 0; i < count; ++i) {
            const auto& lease = leases[base + i];
            jobs.experts[i] = expert_job(lease, down_input_weights[base + i]);
        }
        launched = launch_mxfp4_ffn(jobs, count, input, hidden, intermediate, limit, moe_scratch,
                                    result + base * hidden, cudaStreamPerThread, false,
                                    scale);
        if (launched != cudaSuccess) break;
    }
    // Cache weights and the host output belong to the caller as soon as we return.
    const cudaError_t completed = cudaStreamSynchronize(cudaStreamPerThread);
    if (!report_cuda(launched, "MXFP4 FFN launch") || !report_cuda(completed, "MXFP4 FFN completion"))
        return HostFfnResult::Failed;
    ++mxfp4_ffn_batches;
    mxfp4_ffn_experts += leases.size();
    return HostFfnResult::Complete;
}

HostFfnResult CudaBackend::Impl::run_ready_prefill(ExpertStream& experts, const HostMoePrefill& p) {
    using namespace mollm_cuda;
    if (!options.mxfp4_prefill_ready || options.disable_mxfp4_prefill_grouping ||
        !coherent_host_weights || !mxfp4_group32_activations || mxfp4_tensor_core_enabled() ||
        p.hidden != 5120 || p.intermediate != 2304 || p.tokens < 2 || p.tokens > 2048 ||
        p.top_k < 1 || p.top_k > Mxfp4Jobs::capacity)
        return HostFfnResult::Declined;

    // offsets are in expert-id order, so each token's combine order is
    // independent of the order in which its weights arrive.
    std::vector<int> next(p.tokens, 0), slots;
    slots.reserve(p.route_tokens.size());
    for (int t : p.route_tokens) slots.push_back(t * p.top_k + next[t]++);

    constexpr int capacity = mxfp4_v41_expert_rows_capacity;
    const size_t tile = mxfp4_v41_expert_rows_scratch(capacity);
    const size_t packed_bytes = mxfp4_v41_prefill_input_bytes(p.tokens);
    const size_t elements = size_t(p.tokens) * p.hidden;
    const size_t bytes = elements * sizeof(float);
    if (!reserve(moe_scratch, moe_scratch_bytes, tile + packed_bytes + bytes * (p.top_k + 2), true))
        return HostFfnResult::Declined;
    auto* packed = static_cast<uint8_t*>(moe_scratch) + tile;
    auto* routed = reinterpret_cast<float*>(packed + packed_bytes);
    auto* shared = routed + elements * p.top_k;
    auto* output = shared + elements;  // also stages the input until quantization
    const auto stream = cudaStreamPerThread;
    mollm_trace::ScopedEvent trace("compute", "moe.cuda_mxfp4_ready_prefill");
    std::vector<ExpertLease> held;
    held.reserve(p.offsets.size() - 1);
    const auto drain = [&](bool ok) {
        const bool synced = report_cuda(cudaStreamSynchronize(stream), "MXFP4 ready prefill completion");
        return synced && ok ? HostFfnResult::Complete : HostFfnResult::Failed;
    };
    if (!report_cuda(cudaMemcpyAsync(output, p.input, bytes, cudaMemcpyHostToDevice, stream),
                     "MXFP4 prefill input") ||
        !report_cuda(prepare_mxfp4_v41_prefill(output, p.tokens, packed, stream), "MXFP4 prefill pack") ||
        !report_cuda(cudaMemcpyAsync(shared, p.shared, bytes, cudaMemcpyHostToDevice, stream),
                     "MXFP4 prefill shared")) return drain(false);

    size_t submitted = 0;
    while (experts.outstanding()) {
        ExpertUnit unit = experts.next();
        if (unit.kind != ExpertUnitKind::Routed || unit.experts.size() != unit.leases.size())
            return drain(false);
        for (size_t i = 0; i < unit.experts.size(); ++i) {
            const int id = unit.experts[i];
            held.push_back(std::move(unit.leases[i]));
            if (!mxfp4_pair(held.back(), p.hidden, p.intermediate)) return drain(false);
            const auto job = expert_job(held.back(), 1.f);
            const int end = p.offsets[id + 1];
            for (int base = p.offsets[id]; base < end; base += capacity) {
                const int rows = std::min(end - base, capacity);
                if (!report_cuda(launch_mxfp4_v41_prefill_rows(job, rows, p.weights.data() + base,
                        slots.data() + base, p.top_k, packed, p.limit, moe_scratch, routed, stream),
                        "MXFP4 ready prefill rows")) return drain(false);
                submitted += rows;
            }
        }
    }
    if (submitted != slots.size()) return drain(false);
    ++mxfp4_ready_prefill_layers;
    mxfp4_ready_prefill_routes += submitted;
    launch_moe_combine(routed, shared, nullptr, output, p.tokens, p.hidden, p.top_k, stream);
    return drain(report_cuda(cudaGetLastError(), "MXFP4 prefill combine") &&
                 report_cuda(cudaMemcpyAsync(p.output, output, bytes, cudaMemcpyDeviceToHost, stream),
                             "MXFP4 prefill output"));
}

HostFfnResult CudaBackend::Impl::run_expert_rows(const ExpertLease& lease, const float* input, int tokens,
                                                int hidden, int intermediate, float limit,
                                                const float* weights, float* result) {
    using namespace mollm_cuda;
    if (!coherent_host_weights || tokens <= 0 || !input || !weights || !result ||
        !mxfp4_pair(lease, hidden, intermediate)) return HostFfnResult::Declined;
    const auto scale = mxfp4_group32_activations ? Mxfp4ActivationScale::Group32
                                                 : Mxfp4ActivationScale::Block128;
    const auto expert = expert_job(lease, 1.f);
    const bool grouped = tokens > 1 && mxfp4_group32_activations && hidden == 5120 &&
        intermediate == 2304 && !options.disable_mxfp4_prefill_grouping &&
        !mxfp4_tensor_core_enabled() &&
        !((reinterpret_cast<uintptr_t>(expert.gate_up.codes) |
           reinterpret_cast<uintptr_t>(expert.down.codes)) & 15u);
    const int capacity = std::min(tokens, grouped ? mxfp4_v41_expert_rows_capacity : Mxfp4Jobs::capacity);
    const size_t bytes = grouped ? mxfp4_v41_expert_rows_scratch(capacity)
                                 : mxfp4_ffn_scratch_bytes(hidden, intermediate, capacity, true, scale);
    if (!bytes) return HostFfnResult::Declined;
    if (!reserve(moe_scratch, moe_scratch_bytes, bytes)) return HostFfnResult::Failed;
    mollm_trace::ScopedEvent trace("compute", "moe.cuda_mxfp4_token_rows");
    cudaError_t launched = cudaSuccess;
    for (int base = 0; base < tokens && launched == cudaSuccess; base += capacity) {
        const int count = std::min(tokens - base, capacity);
        const auto* x = input + size_t(base) * hidden;
        auto* y = result + size_t(base) * hidden;
        if (grouped) {
            launched = launch_mxfp4_v41_expert_rows(expert, count, weights + base, x, limit,
                                                   moe_scratch, y, cudaStreamPerThread);
        } else {
            Mxfp4Jobs jobs{};
            for (int i = 0; i < count; ++i) jobs.experts[i] = expert_job(lease, weights[base + i]);
            launched = launch_mxfp4_ffn(jobs, count, x, hidden, intermediate, limit, moe_scratch,
                                        y, cudaStreamPerThread, true, scale);
        }
    }
    const auto completed = cudaStreamSynchronize(cudaStreamPerThread);
    return report_cuda(launched, "MXFP4 token rows") && report_cuda(completed, "MXFP4 token rows completion")
               ? HostFfnResult::Complete : HostFfnResult::Failed;
}

bool CudaBackend::Impl::can_run_shared_fp8(const Tensor& x, const Tensor& gate, const Tensor& up,
                                            const Tensor& down) const {
    if (g_mollm_force_fp32_acc || !coherent_host_weights || x.prec != Precision::FP32 ||
        x.shape[0] <= 0 || x.shape[0] > INT_MAX || x.shape[1] < 1 || x.shape[1] > 65535 || x.shape[2] != 1 || x.shape[3] != 1 ||
        !x.is_contiguous() || gate.shape[0] <= 0 || gate.shape[0] > INT_MAX)
        return false;
    const int h = int(x.shape[0]), i = int(gate.shape[0]);
    auto matches = [&](const Tensor& w, int rows, int k) {
        if (w.shape[0] != rows || w.shape[1] != k || k % 32 != 0) return false;
        const auto* prepared = find_fp8(w, false);
        return prepared && !prepared->compact_fp8();
    };
    return matches(gate, i, h) && matches(up, i, h) && matches(down, h, i);
}

HostFfnResult CudaBackend::Impl::run_shared_bf16(const Tensor& x, const Tensor& gate, const Tensor& up,
                                                 const Tensor& down, float limit, Tensor& out) {
    using namespace mollm_cuda;
    if (!can_run_shared_fp8(x, gate, up, down) || !x.data || !out.data ||
        out.prec != Precision::FP32 || !out.is_contiguous() || out.nelements() != x.nelements())
        return HostFfnResult::Declined;
    const int h = int(x.shape[0]), i = int(gate.shape[0]);
    const auto* gate_weight = find_fp8(gate, false);
    const auto* up_weight = find_fp8(up, false);
    const auto* down_weight = find_fp8(down, false);
    if (gate_weight->block32 || up_weight->block32 || down_weight->block32) {
        const int tokens = int(x.shape[1]);
        const size_t bytes = fp8_block32_shared_scratch(h, i, tokens);
        if (!gate_weight->block32 || !up_weight->block32 || !down_weight->block32 || !bytes)
            return HostFfnResult::Declined;
        if (!reserve(moe_scratch, moe_scratch_bytes, bytes)) return HostFfnResult::Failed;
        mollm_trace::ScopedEvent trace("compute", "moe.cuda_shared_fp8_block32_ffn");
        const Fp8Block32Matrix g{gate_weight->data, gate_weight->scales()};
        const Fp8Block32Matrix u{up_weight->data, up_weight->scales()};
        const Fp8Block32Matrix d{down_weight->data, down_weight->scales()};
        cudaError_t launched = cudaErrorNotSupported;
#ifdef MOLLM_CUTLASS_MXFP8
        // Use only the original FFN's scratch budget. Admission must not depend
        // on spare capacity left by a previous request.
        if (options.v41_cutlass_shared && !v41_verification && segment_mode == SegmentMode::NONE) {
            launched = launch_mxfp8_shared(x.ptr<float>(), g, u, d, out.ptr<float>(), tokens,
                h, i, limit, moe_scratch, bytes, cudaStreamPerThread);
            if (launched == cudaSuccess) ++cutlass_shared_ffns;
        }
#endif
        if (launched == cudaErrorNotSupported)
            launched = launch_fp8_block32_shared_ffn(x.ptr<float>(), g, u, d, out.ptr<float>(),
                h, i, limit, moe_scratch, cudaStreamPerThread, tokens);
        auto completed = cudaStreamSynchronize(cudaStreamPerThread);
        return report_cuda(launched, "FP8 block-32 shared FFN launch") &&
                       report_cuda(completed, "FP8 block-32 shared FFN completion")
                   ? HostFfnResult::Complete
                   : HostFfnResult::Failed;
    }
    if (!reserve(moe_scratch, moe_scratch_bytes, size_t(x.shape[1]) * fp8_shared_scratch_bytes(h, i)))
        return HostFfnResult::Failed;
    auto matrix = [&](const Tensor& w) -> Q8DecodeMatrix {
        const auto* resident = find_fp8(w, false);
        return {reinterpret_cast<const int8_t*>(resident->data),
                reinterpret_cast<const float*>(resident->scales())};
    };
    mollm_trace::ScopedEvent trace("compute", "moe.cuda_shared_fp8_ffn");
    auto launched =
        launch_fp8_shared_ffn(x.ptr<float>(), matrix(gate), matrix(up), matrix(down), out.ptr<float>(),
                              h, i, limit, moe_scratch, cudaStreamPerThread, int(x.shape[1]));
    auto completed = cudaStreamSynchronize(cudaStreamPerThread);
    return report_cuda(launched, "FP8 shared FFN launch") &&
                   report_cuda(completed, "FP8 shared FFN completion")
               ? HostFfnResult::Complete
               : HostFfnResult::Failed;
}
