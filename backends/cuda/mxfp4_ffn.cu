#include "backends/cuda/backend_internal.h"
#include "kernels/cuda/dsv4_mix.h"
#include "kernels/cuda/mxfp4.h"
#include "kernels/cuda/fp8_decode.h"
#include "kernels/cpu/matmul/matmul_config.h"
#include "kernels/cpu/moe/moe_routing.h"
#include "runtime/trace.h"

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
    return {{lease.gate_up.ptr<uint8_t>(), lease.gate_up.e8m0_scales},
            {lease.down.ptr<uint8_t>(), lease.down.e8m0_scales}, scale};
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
    const auto is_vector = [&](const Tensor& tensor, int width) {
        return tensor.prec == Precision::FP32 && tensor.is_contiguous() &&
            tensor.shape[0] == width && tensor.shape[1] == 1 &&
            tensor.shape[2] == 1 && tensor.shape[3] == 1;
    };
    if (!impl_->coherent_host_weights || !is_vector(x, hidden) || !is_vector(*output, hidden) ||
        !impl_->find_weight(router) || !router.data || router.prec != Precision::FP32 ||
        router.shape[0] != experts || router.shape[1] != hidden ||
        router.shape[2] != 1 || router.shape[3] != 1 ||
        (bias_slot >= 0 && (!bias || !bias->data || !is_vector(*bias, experts) ||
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
    const size_t shared_bytes = fp8_block32_shared_scratch(hidden, shared_inter, 1);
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
    if (impl_->mxfp4_router_input_bytes < input_bytes) {
        void* replacement = nullptr;
        float* mapped = nullptr;
        if (impl_->policy.fuse_fp8_router_staging) {
            if (cudaHostAlloc(&replacement, input_bytes, cudaHostAllocMapped) != cudaSuccess) {
                replacement = nullptr;
                (void)cudaGetLastError();
            } else if (cudaHostGetDevicePointer(&mapped, replacement, 0) != cudaSuccess) {
                mapped = nullptr;
                (void)cudaGetLastError();
            }
        }
        if (!replacement && !report_cuda(cudaMallocHost(&replacement, input_bytes), "MXFP4 router staging"))
            return fail();
        if (impl_->mxfp4_router_input)
            cudaFreeHost(impl_->mxfp4_router_input);
        impl_->mxfp4_router_input = replacement;
        impl_->mxfp4_router_input_device = mapped;
        impl_->mxfp4_router_input_bytes = input_bytes;
    }
    if (!impl_->mxfp4_router_input_ready &&
        !report_cuda(cudaEventCreateWithFlags(&impl_->mxfp4_router_input_ready, cudaEventDisableTiming),
                     "MXFP4 router input event"))
        return fail();
    if (!impl_->mxfp4_leases_ready &&
        !report_cuda(cudaEventCreateWithFlags(&impl_->mxfp4_leases_ready, cudaEventDisableTiming),
                     "MXFP4 lease completion event"))
        return fail();
    impl_->mxfp4_pending_leases.reserve(Mxfp4Jobs::capacity);
    const size_t scratch_bytes = std::max(shared_bytes, routed_bytes);
    const size_t result_offset = (scratch_bytes + 255) & ~size_t(255);
    if (!impl_->reserve(impl_->moe_scratch, impl_->moe_scratch_bytes,
                        result_offset + size_t(top_k + 1) * input_bytes))
        return fail();
    auto* shared = reinterpret_cast<float*>(static_cast<uint8_t*>(impl_->moe_scratch) + result_offset);
    auto* routed = shared + hidden;
    const auto stream = cudaStreamPerThread;
    const float limit = graph_params::get_f32(p, 1, 0.0f);
    const float shared_limit = graph_params::get_f32(p, 2, limit);
    const Fp8RouterStage router_stage{impl_->mxfp4_router_input_device, impl_->mxfp4_router_input_ready};
    if (!router_stage.mapped_input &&
        (!report_cuda(cudaMemcpyAsync(impl_->mxfp4_router_input, source, input_bytes,
                                    cudaMemcpyDeviceToHost, stream), "MXFP4 router input") ||
         !report_cuda(cudaEventRecord(router_stage.ready, stream), "MXFP4 router input event")))
        return fail();

    // The shared expert depends only on the device activation. Let it execute
    // while the host projects the router and borrows the routed weights.
    if (!report_cuda(launch_fp8_block32_shared_ffn(source, {gate->data, gate->scales()},
                    {up->data, up->scales()}, {down->data, down->scales()}, shared,
                    hidden, shared_inter, shared_limit < 0.0f ? limit : shared_limit,
                    impl_->moe_scratch, stream, 1, router_stage), "MXFP4 shared FFN") ||
        !report_cuda(cudaEventSynchronize(impl_->mxfp4_router_input_ready), "MXFP4 router input ready"))
        return fail();
    // On the decode stream the previous batch has finished before this input
    // arrives. Release its pins before asking the provider for another batch.
    if (!impl_->mxfp4_pending_leases.empty()) {
        if (!report_cuda(cudaEventSynchronize(impl_->mxfp4_leases_ready), "MXFP4 previous batch"))
            return fail();
        impl_->mxfp4_pending_leases.clear();
    }
    std::vector<float> logits(experts), weights;
    std::vector<int> ranked;
    const auto host_x = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                        hidden, 1, 1, 1, impl_->mxfp4_router_input);
    auto host_logits = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                     experts, 1, 1, 1, logits.data());
    {
        mollm_trace::ScopedEvent trace("compute", "moe.router");
        mollm::detail::project_moe_router(host_x, router, host_logits, thread_pool);
    }
    {
        mollm_trace::ScopedEvent trace("compute", "moe.topk");
        const mollm::detail::MoeRoutingParams routing{
            experts, top_k, graph_params::get_i32(p, 5, 0),
            graph_params::get_i32(p, 6, 1) != 0, graph_params::get_i32(p, 8, 1),
            graph_params::get_i32(p, 9, 1), graph_params::get_f32(p, 0, 1.0f)};
        if (!mollm::detail::select_moe_routes(logits.data(), 1, bias ? bias->ptr<float>() : nullptr,
                                               routing, ranked, weights))
            return fail();
    }

    auto& provider = *gate_source->provider;
    if (!std::all_of(ranked.begin(), ranked.end(), [&](int id) {
            return provider.is_ready(gate_source, down_source, id);
        }))
        return false;
    auto ordered = ranked;
    std::sort(ordered.begin(), ordered.end());
    provider.retain_for_next_forward(gate_source, down_source, ranked, true);
    if (!provider.request_many(gate_source, down_source, ordered))
        return fail();
    std::array<ExpertLease, Mxfp4Jobs::capacity> leases;
    Mxfp4Jobs jobs{};
    for (int job = 0; job < top_k; ++job) {
        const int id = ordered[job];
        if (!provider.borrow_native(gate_source, down_source, id, leases[job], false) ||
            !mxfp4_pair(leases[job], hidden, intermediate))
            return false;
        const auto rank = std::find(ranked.begin(), ranked.end(), id) - ranked.begin();
        jobs.experts[job] = expert_job(leases[job], weights[rank]);
    }
    if (impl_->options.v41_pack_expert_scales && hidden == 5120 && intermediate == 2304)
        impl_->prepare_mxfp4_decode_scales(jobs, gate_source, down_source, ordered, stream);
    const auto launched = launch_mxfp4_ffn(jobs, top_k, source, hidden, intermediate, limit,
                                          impl_->moe_scratch, routed, stream, false, scale);
    const bool round_output = impl_->bf16_output_request == output;
    cudaError_t combined = cudaSuccess;
    if (launched == cudaSuccess) {
        auto* post = impl_->mxfp4_hc_post;
        if (post && post->branch == output && round_output && hidden == 5120) {
            mollm_trace::ScopedEvent trace("compute", "moe.hc_post");
            combined = launch_hc_post4_moe(routed, shared, top_k, destination, post->residual,
                                            post->coefficients, hidden, post->output, stream);
            post->done = combined == cudaSuccess;
        } else {
            launch_moe_combine(routed, shared, nullptr, destination, 1, hidden, top_k, stream, round_output);
            combined = cudaGetLastError();
        }
    }
    if (!report_cuda(launched, "MXFP4 routed FFN") || !report_cuda(combined, "MXFP4 FFN combine") ||
        !report_cuda(cudaEventRecord(impl_->mxfp4_leases_ready, stream), "MXFP4 lease completion")) {
        // A partial launch may still be using the weights.
        cudaStreamSynchronize(stream);
        return fail();
    }
    for (int job = 0; job < top_k; ++job)
        impl_->mxfp4_pending_leases.push_back(std::move(leases[job]));
    if (round_output) impl_->bf16_output_done = true;
    ++impl_->mxfp4_decode_moe_calls;
    ++impl_->mxfp4_ffn_batches;
    impl_->mxfp4_ffn_experts += top_k;
    return true;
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

HostFfnResult CudaBackend::Impl::run_expert_rows(const ExpertLease& lease, const float* input, int tokens,
                                                int hidden, int intermediate, float limit,
                                                const float* weights, float* result) {
    using namespace mollm_cuda;
    const int capacity = std::min(tokens, Mxfp4Jobs::capacity);
    const auto scale = mxfp4_group32_activations ? Mxfp4ActivationScale::Group32
                                                 : Mxfp4ActivationScale::Block128;
    const size_t bytes = mxfp4_ffn_scratch_bytes(hidden, intermediate, capacity, true, scale);
    if (!coherent_host_weights || !bytes || !input || !weights || !result ||
        !mxfp4_pair(lease, hidden, intermediate)) return HostFfnResult::Declined;
    if (!reserve(moe_scratch, moe_scratch_bytes, bytes)) return HostFfnResult::Failed;
    mollm_trace::ScopedEvent trace("compute", "moe.cuda_mxfp4_token_rows");
    cudaError_t launched = cudaSuccess;
    for (int base = 0; base < tokens && launched == cudaSuccess; base += capacity) {
        Mxfp4Jobs jobs{};
        const int count = std::min(tokens - base, capacity);
        for (int i = 0; i < count; ++i) jobs.experts[i] = expert_job(lease, weights[base + i]);
        launched = launch_mxfp4_ffn(jobs, count, input + size_t(base) * hidden, hidden, intermediate,
                                    limit, moe_scratch, result + size_t(base) * hidden, cudaStreamPerThread, true,
                                    scale);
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
        auto launched = launch_fp8_block32_shared_ffn(
            x.ptr<float>(), {gate_weight->data, gate_weight->scales()}, {up_weight->data, up_weight->scales()},
            {down_weight->data, down_weight->scales()}, out.ptr<float>(), h, i, limit, moe_scratch,
            cudaStreamPerThread, tokens);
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
