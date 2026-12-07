#include "backends/cuda/backend_internal.h"
#include "kernels/cuda/mxfp4.h"
#include "kernels/cuda/fp8_decode.h"
#include "kernels/cpu/matmul/matmul_config.h"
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
        return w.shape[0] == rows && w.shape[1] == k && k % 32 == 0 && find_fp8(w, false);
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
