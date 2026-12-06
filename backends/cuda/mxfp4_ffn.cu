#include <math_constants.h>
#include "backends/cuda/backend_internal.h"
#include "kernels/cuda/mxfp4.h"
#include "kernels/cuda/fp8_decode.h"
#include "kernels/cpu/matmul/matmul_config.h"
#include "runtime/trace.h"
#include "kernels/cpu/moe/moe_routing.h"
#include "graph/graph.h"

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

namespace {
constexpr int v41_route_count = 6;

__global__ void select_v41_moe_routes(const float* logits, const float* bias, int experts,
                                      bool normalize, float scale, int* indices, float* weights) {
    extern __shared__ float scores[];
    const int row = blockIdx.x;
    logits += size_t(row) * experts;
    for (int expert = threadIdx.x; expert < experts; expert += blockDim.x) {
        const float value = logits[expert];
        scores[expert] = sqrtf(value > 20.f ? value : log1pf(expf(value)));
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    int selected[v41_route_count] = {};
    float best[v41_route_count];
    for (int i = 0; i < v41_route_count; ++i) best[i] = -CUDART_INF_F;
    for (int expert = 0; expert < experts; ++expert) {
        const float choice = scores[expert] + bias[expert];
        for (int rank = 0; rank < v41_route_count; ++rank) {
            if (choice <= best[rank]) continue;
            for (int shift = v41_route_count - 1; shift > rank; --shift) {
                best[shift] = best[shift - 1];
                selected[shift] = selected[shift - 1];
            }
            best[rank] = choice;
            selected[rank] = expert;
            break;
        }
    }
    for (int i = 0; i < v41_route_count; ++i)
        best[i] = scores[selected[i]];
    const float sum = ((best[0] + best[4]) + best[2]) +
                      ((best[1] + best[5]) + best[3]);
    for (int i = 0; i < v41_route_count; ++i) {
        indices[row * v41_route_count + i] = selected[i];
        weights[row * v41_route_count + i] =
            (normalize ? best[i] / (sum + 1e-20f) : best[i]) * scale;
    }
}
} // namespace

bool CudaBackend::try_v41_moe_routes(const GraphNode& node,
                                    const std::vector<const Tensor*>& inputs,
                                    mollm::detail::MoeRoutingSelection& routes) {
    using mollm::cuda_backend_detail::device_pointer_const;
    const int hidden = graph_params::get_i32(node.params, 0, 0);
    const int experts = graph_params::get_i32(node.params, 1, 0);
    const int top_k = graph_params::get_i32(node.params, 2, 0);
    const int bias_index = graph_params::get_i32(node.params, 11, -1);
    if (!impl_->cublas || hidden <= 0 || experts < top_k || experts > 1024 ||
        top_k != v41_route_count || graph_params::get_i32(node.params, 5, 0) != 2 ||
        graph_params::get_i32(node.params, 8, 1) > 1 ||
        graph_params::get_i32(node.params, 13, -1) >= 0 ||
        bias_index < 0 || size_t(bias_index) >= inputs.size())
        return false;
    const Tensor* x = inputs[0];
    const Tensor* w = inputs[1];
    const Tensor* bias = inputs[bias_index];
    if (!x || !w || !bias || x->prec != Precision::FP32 || w->prec != Precision::FP32 ||
        bias->prec != Precision::FP32 || x->shape[0] != hidden || w->shape[0] != experts ||
        w->shape[1] != hidden || bias->nelements() != size_t(experts) ||
        !x->is_contiguous() || !w->is_contiguous() || !bias->is_contiguous() ||
        x->shape[1] <= 0 || x->shape[1] > 65535)
        return false;
    const auto* device_input = device_pointer_const<float>(*x);
    const auto* device_router = device_pointer_const<float>(*w);
    const auto* device_bias = device_pointer_const<float>(*bias);
    if (!device_input || !device_router || !device_bias)
        return false;

    const int rows = int(x->shape[1]);
    const size_t count = size_t(rows) * top_k;
    auto fail = [&] {
        impl_->failed = true;
        return false;
    };
    if (!impl_->reserve(impl_->activation, impl_->activation_bytes,
                        size_t(rows) * experts * sizeof(float) +
                            count * (sizeof(int) + sizeof(float))))
        return fail();
    auto* logits = static_cast<float*>(impl_->activation);
    auto* weights = logits + size_t(rows) * experts;
    auto* indices = reinterpret_cast<int*>(weights + count);
    const float one = 1.f, zero = 0.f;
    if (!mollm_cuda::report_cublas(cublasSgemm(
            impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, experts, rows, hidden,
            &one, device_router, hidden, device_input, hidden, &zero, logits, experts), "V4.1 route projection"))
        return fail();
    select_v41_moe_routes<<<rows, 128, size_t(experts) * sizeof(float), cudaStreamPerThread>>>(
        logits, device_bias, experts, graph_params::get_i32(node.params, 6, 1) != 0,
        graph_params::get_f32(node.params, 0, 1.0f), indices, weights);
    if (!mollm_cuda::report_cuda(cudaGetLastError(), "V4.1 route selection"))
        return fail();
    routes.indices.resize(count);
    routes.weights.resize(count);
    if (!mollm_cuda::copy_memory(routes.indices.data(), indices, count * sizeof(int),
                                 cudaMemcpyDeviceToHost, "V4.1 route indices") ||
        !mollm_cuda::copy_memory(routes.weights.data(), weights, count * sizeof(float),
                                 cudaMemcpyDeviceToHost, "V4.1 route weights"))
        return fail();
    return true;
}
