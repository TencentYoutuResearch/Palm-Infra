#include "backends/cuda/backend_internal.h"
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include "kernels/cuda/dsv4_sparse.h"
#include "kernels/cuda/dsv4_mix.h"
#include "kernels/cuda/fp8_decode.h"
#include "kernels/cpu/matmul/matmul_config.h"
#include "runtime/host_compute.h"
#include <cmath>
#include <climits>

using mollm::cuda_backend_detail::device_pointer;
using mollm::cuda_backend_detail::device_pointer_const;

namespace {
bool matrix(const Tensor* t, Precision prec, int64_t n, int64_t m) {
    return t && t->prec == prec && t->shape[0] == n && t->shape[1] == m && t->shape[2] == 1 &&
           t->shape[3] == 1 && t->is_contiguous() && t->device.buffer;
}
int token_rows(const Tensor* t) {
    return t && t->shape[1] > 0 && t->shape[1] < INT_MAX ? int(t->shape[1]) : 0;
}
bool scalar(const Tensor* t) {
    return t && t->prec == Precision::INT32 && t->nelements() == 1 && (t->device.buffer || t->data);
}
} // namespace
// Key by the immutable source, so prefill, decode and host-scheduled MoE all
// find the same device allocation even when reference dispatch clears device.buffer.
const CudaBackend::Impl::Fp8Weight* CudaBackend::Impl::find_fp8(const Tensor& t, bool grouped) const {
    if (t.prec != Precision::FP8_E4M3 || t.device.offset || !t.data ||
        (!t.is_fp8_block128 && (!grouped || t.group_size != 32)) || !t.is_contiguous() || t.shape[2] != 1 || t.shape[3] != 1)
        return nullptr;
    auto range = fp8_weights.equal_range(t.data);
    for (auto it = range.first; it != range.second; ++it) {
        const auto& w = it->second;
        if (w.source_scales == t.e8m0_scales && w.rows == t.shape[0] &&
            w.inner == t.shape[1] && w.grouped == grouped)
            return &w;
    }
    return nullptr;
}

bool CudaBackend::prepare_fp8_weight(const Tensor& t, bool grouped, bool& handled) {
    handled = false;
    if (t.prec == Precision::FP8_E4M3 && !t.is_fp8_block128 && t.group_size == 32)
        impl_->reference_arithmetic = true;
    if (!available() || t.prec != Precision::FP8_E4M3 ||
        (!t.is_fp8_block128 && (!grouped || t.group_size != 32)) || !t.data ||
        !t.e8m0_scales || !t.is_contiguous() || t.device.offset || t.shape[2] != 1 || t.shape[3] != 1 ||
        t.shape[0] <= 0 || t.shape[0] > INT_MAX - 127 || t.shape[1] <= 0 || t.shape[1] > INT_MAX - 127)
        return true;
    if (impl_->find_fp8(t, grouped)) { handled = true; return true; }
    const int n = int(t.shape[0]), k = int(t.shape[1]);
    if (!t.is_fp8_block128) {
        const size_t elements = size_t(n) * k;
        const size_t scales = size_t((n + 31) / 32) * ((k + 31) / 32);
        void* pack = nullptr;
        if (!mollm_cuda::malloc_device(&pack, elements * sizeof(uint16_t), "V4.1 grouped BF16 weight"))
            return false;
        const auto cleanup = [&] { cudaFree(pack); };
        if (!impl_->reserve(impl_->activation, impl_->activation_bytes, elements + scales)) {
            cleanup();
            return false;
        }
        auto* codes = static_cast<uint8_t*>(impl_->activation);
        if (!mollm_cuda::copy_memory(codes, t.data, elements, cudaMemcpyHostToDevice, "V4.1 grouped FP8 codes") ||
            !mollm_cuda::copy_memory(codes + elements, t.e8m0_scales, scales,
                                     cudaMemcpyHostToDevice, "V4.1 grouped FP8 scales") ||
            !mollm_cuda::report_cuda(mollm_cuda::unpack_grouped_fp8_bf16(
                codes, codes + elements, n, k, pack, cudaStreamPerThread), "V4.1 grouped BF16 unpack") ||
            !mollm_cuda::report_cuda(cudaStreamSynchronize(cudaStreamPerThread), "V4.1 grouped BF16 pack")) {
            cleanup();
            return false;
        }
        auto* device = static_cast<uint8_t*>(pack);
        impl_->device_allocations.push_back(device);
        impl_->fp8_weights.emplace(t.data, Impl::Fp8Weight{
            t.e8m0_scales, n, k, true, false, device, elements * sizeof(uint16_t), 0});
        impl_->fp8_grouped_bytes += elements * sizeof(uint16_t);
        handled = true;
        return true;
    }
    const void* codes = t.data;
    const void* scales = t.e8m0_scales;
    size_t code_bytes = size_t(n) * k, scale_bytes = size_t((n + 127) / 128) * ((k + 127) / 128);
    HostPackedWeightMap packing;
    if (!grouped) {
        // Reuse the reference packer, including its platform and numerical policy.
        // Only this matrix's host scratch is live during upload.
        Tensor packed = t;
        PreparedWeightMap layouts;
        host_prepare_matmul_weight(packed, "", t.data, packing, layouts, false, true);
        if (!packed.q8_repack_data || !packed.fp8_q8_scales) return true;
        codes = packed.q8_repack_data;
        scales = packed.fp8_q8_scales;
        code_bytes = size_t((n + 7) / 8) * 8 * k;
        scale_bytes = size_t(n) * (k / 32) * sizeof(float);
    }
    void* allocation = nullptr;
    if (!mollm_cuda::malloc_device(&allocation, code_bytes + scale_bytes, "cudaMalloc FP8 weight"))
        return false;
    auto* device = static_cast<uint8_t*>(allocation);
    if (!mollm_cuda::copy_memory(device, codes, code_bytes, cudaMemcpyHostToDevice, "FP8 weight upload") ||
        !mollm_cuda::copy_memory(device + code_bytes, scales, scale_bytes, cudaMemcpyHostToDevice,
                                 "FP8 scale upload")) {
        cudaFree(device);
        return false;
    }
    impl_->device_allocations.push_back(device);
    impl_->fp8_weights.emplace(t.data, Impl::Fp8Weight{t.e8m0_scales, n, k, grouped,
        grouped && host_arm_neon_available(), device, code_bytes, scale_bytes});
    (grouped ? impl_->fp8_grouped_bytes : impl_->fp8_q8_bytes) += code_bytes + scale_bytes;
    handled = true;
    return true;
}

bool CudaBackend::Impl::stage_fp8(const Fp8Weight& w, Tensor& host, std::vector<uint64_t>& storage) {
    size_t bytes = w.code_bytes + w.scale_bytes;
    void* src = w.data;
    if (w.grouped) {
        if (!w.host_half) return true; // The portable CPU kernel consumes the mapped tiles.
        bytes = size_t((w.rows + 7) / 8) * 8 * w.inner * sizeof(__half);
        if (!reserve(activation, activation_bytes, bytes) ||
            !mollm_cuda::report_cuda(mollm_cuda::unpack_grouped_fp8_half(
                w.data, w.scales(), w.rows, w.inner, activation, cudaStreamPerThread),
                "prepare grouped FP8 host view"))
            return false;
        src = activation;
    }
    storage.resize((bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
    if (!mollm_cuda::copy_memory(storage.data(), src, bytes, cudaMemcpyDeviceToHost, "FP8 reference staging"))
        return false;
    if (w.grouped) host.fp8_bf16_fp16_data = storage.data();
    else {
        host.q8_repack_data = storage.data();
        host.fp8_q8_scales = reinterpret_cast<const float*>(
            reinterpret_cast<const uint8_t*>(storage.data()) + w.code_bytes);
    }
    return true;
}

bool CudaBackend::read_decode_scalars(const Tensor& position, const Tensor& length, int& pos,
                                      int& valid) {
    auto read = [&](const Tensor& t, const Impl::UploadedInt& input, int& value) {
        if (input.tensor == &t && input.buffer == t.device.buffer && !t.device.offset) {
            value = input.value;
            return true;
        }
        return copy_to_host(t, &value, sizeof(value));
    };
    return read(position, impl_->decode_position, pos) && read(length, impl_->decode_length, valid);
}

bool CudaBackend::try_dsv4_sparse_decode(const GraphNode& node, const std::vector<const Tensor*>& inputs,
                                         Tensor* output) {
    if (graph_params::get_i32(node.params, 9, 0) != 0) return false;
    if (impl_->segment_mode != Impl::SegmentMode::NONE || inputs.size() < 6 || !output) return false;
    auto i32 = [&](int i, int fallback) { return graph_params::get_i32(node.params, i, fallback); };
    auto f32 = [&](int i, float fallback) { return graph_params::get_f32(node.params, i, fallback); };
    const int heads = i32(0, 64), dim = i32(1, 512), window = i32(2, 128), ratio = i32(3, 0);
    const int rotary = i32(5, 64), ci = i32(7, -1), ii = i32(8, -1);
    constexpr Precision fp = Precision::FP32;
    const int rows = token_rows(output);
    if (!rows || dim != 512 || heads <= 0 || window <= 0 || ratio < 0 || rotary < 0 || rotary > 64 ||
        rotary % 2 || !matrix(inputs[0], fp, int64_t(heads) * dim, rows) ||
        !matrix(inputs[1], fp, dim, rows) || !matrix(inputs[2], fp, heads, 1) ||
        !matrix(inputs[3], fp, dim, window) || !matrix(output, fp, int64_t(heads) * dim, rows))
        return false;
    auto input = [&](int i) -> const Tensor* {
        return i >= 0 && size_t(i) < inputs.size() ? inputs[i] : nullptr;
    };
    const Tensor* cache = input(ci);
    const Tensor* indices = input(ii);
    if (ratio && (!cache || cache->shape[1] < 1 || cache->shape[1] > INT_MAX - window ||
                  !matrix(cache, fp, dim, cache->shape[1]) ||
                  (ii >= 0 && (!indices || indices->shape[0] <= 0 || indices->shape[0] > INT_MAX ||
                               !matrix(indices, Precision::INT32, indices->shape[0], rows)))))
        return false;
    if (!scalar(inputs[4]) || !scalar(inputs[5])) return false;
    int pos, valid;
    if (!read_decode_scalars(*inputs[4], *inputs[5], pos, valid)) return true;
    const int tokens = std::min(valid, rows);
    if (tokens <= 0 || pos < 0 || pos > INT_MAX - tokens) return false;
    int capacity = ratio ? static_cast<int>(cache->shape[1]) : 0;
    int selected = ratio && indices ? static_cast<int>(indices->shape[0]) : 0;
    int64_t max_keys = std::min(window, pos + tokens) +
                       int64_t(ratio ? (indices ? selected : std::min(capacity, (pos + tokens) / ratio)) : 0);
    if (max_keys >= INT_MAX) return false;
    const size_t score_elements = max_keys > 4096 ? size_t(max_keys) * heads : 0;
    mollm_cuda::SparseDecode512 p{heads,     window,       ratio,  capacity,
                                  selected,  pos,          rotary, static_cast<int>(max_keys),
                                  f32(0, 0), f32(1, 1e-6f)};
    if (p.scale <= 0) p.scale = 1.f / std::sqrt(float(dim));
    Dsv4RopeConfig rope;
    rope.rope_dim = rotary;
    rope.original_context = i32(6, 65536);
    rope.theta = f32(2, 160000.f);
    rope.factor = f32(3, 16.f);
    rope.beta_fast = f32(4, 32.f);
    rope.beta_slow = f32(5, 1.f);
    if (!impl_->reserve(impl_->activation, impl_->activation_bytes,
                        size_t(max_keys + 1) * sizeof(int) + score_elements * sizeof(float))) {
        impl_->failed = true;
        return true;
    }
    auto* keys = static_cast<int*>(impl_->activation);
    float* scores = score_elements ? reinterpret_cast<float*>(keys + max_keys + 1) : nullptr;
    const size_t width = size_t(heads) * dim;
    float* result = device_pointer<float>(*output);
    cudaError_t err = cudaSuccess;
    if (rows > tokens)
        err = cudaMemsetAsync(result + size_t(tokens) * width, 0, size_t(rows - tokens) * width * sizeof(float));
    for (int row = 0; row < tokens && err == cudaSuccess; ++row) {
        p.position = pos + row;
        dsv4_rope_angles(p.position, rope, p.cosine, p.sine);
        err = mollm_cuda::launch_dsv4_sparse512(
            p, device_pointer_const<float>(*inputs[0]) + row * width,
            device_pointer_const<float>(*inputs[1]) + size_t(row) * dim,
            device_pointer_const<float>(*inputs[2]), device_pointer<float>(*inputs[3]),
            ratio ? device_pointer_const<float>(*cache) : nullptr,
            selected ? device_pointer_const<int32_t>(*indices) + size_t(row) * selected : nullptr,
            keys, result + row * width, nullptr, scores);
    }
    if (!mollm_cuda::report_cuda(err, "DSV4 sparse decode")) impl_->failed = true;
    return true;
}

bool CudaBackend::try_engram_inject(const GraphNode& node,
                                    const std::vector<const Tensor*>& inputs, Tensor* output) {
    constexpr int hidden = 5120;
    constexpr int copies = 4;
    const int tokens = output ? token_rows(output) : 0;
    const float epsilon = graph_params::get_f32(node.params, 0, 0.f);
    if (impl_->segment_mode != Impl::SegmentMode::NONE || inputs.size() != 4 || !tokens ||
        graph_params::get_i32(node.params, 0, 0) != hidden ||
        graph_params::get_i32(node.params, 1, 0) != copies || !(epsilon > 0.f) ||
        !matrix(inputs[0], Precision::FP32, hidden * copies, tokens) ||
        !matrix(inputs[1], Precision::FP32, hidden * (copies + 1), tokens) ||
        !matrix(inputs[2], Precision::FP32, hidden * copies, 1) ||
        !matrix(inputs[3], Precision::FP32, hidden * copies, 1) ||
        !matrix(output, Precision::FP32, hidden * copies, tokens))
        return false;
    auto ptr = [&](size_t i) { return device_pointer_const<float>(*inputs[i]); };
    const auto status = mollm_cuda::launch_engram_inject(
        ptr(0), ptr(1), ptr(2), ptr(3), device_pointer<float>(*output),
        tokens, epsilon, cudaStreamPerThread);
    if (!mollm_cuda::report_cuda(status, "V4.1 Engram injection"))
        impl_->failed = true;
    return true;
}

bool CudaBackend::try_hc_decode(const GraphNode& node, const std::vector<const Tensor*>& in,
                                Tensor* out) {
    constexpr Precision fp = Precision::FP32;
    const bool pre = node.op_type == OpType::HC_PRE;
    const bool head = node.op_type == OpType::HC_HEAD;
    const bool collapse = head && graph_params::get_i32(node.params, 2, 0) != 0;
    const bool carry = !head && graph_params::get_i32(node.params, pre ? 3 : 2, 0) != 0;
    const int h = graph_params::get_i32(node.params, 0, 0);
    const bool has_previous = pre && carry && in.size() == 5;
    const size_t expected_inputs = collapse ? 2 : (pre || head ? 4 + has_previous : 3);
    if (impl_->segment_mode != Impl::SegmentMode::NONE || !out || out->shape[1] < 1 ||
        out->shape[1] > 65535 || graph_params::get_i32(node.params, 1, 4) != 4 ||
        h <= 0 || h > INT_MAX / 4 || in.size() != expected_inputs)
        return false;
    const int tokens = int(out->shape[1]);
    const int packed = h + 20 + (carry ? 4 : 0);
    if (!matrix(out, fp, pre ? packed : head ? h : h * 4, tokens)) return false;
    auto ptr = [&](size_t i) { return device_pointer_const<float>(*in[i]); };
    float* y = device_pointer<float>(*out);
    cudaError_t status;
    if (collapse) {
        if (!matrix(in[0], fp, 4 * h, tokens) || !matrix(in[1], fp, h + 24, tokens))
            return false;
        status = mollm_cuda::launch_hc_collapse4(ptr(0), ptr(1), h, y, nullptr, tokens);
    } else if (pre || head) {
        const int projections = head ? 4 : 24;
        const int iters = graph_params::get_i32(node.params, 2, 20);
        if ((pre && iters <= 0) || !matrix(in[0], fp, 4 * h, tokens) ||
            !matrix(in[1], fp, projections, 4 * h) || !matrix(in[2], fp, head ? 1 : 3, 1) ||
            !matrix(in[3], fp, projections, 1) ||
            (has_previous && !matrix(in[4], fp, packed, tokens))) return false;
        if (!impl_->reserve(impl_->activation, impl_->activation_bytes,
                            size_t(tokens) * mollm_cuda::hc_pre_scratch_floats * sizeof(float))) {
            impl_->failed = true;
            return true;
        }
        auto* scratch = static_cast<float*>(impl_->activation);
        const float norm_eps = graph_params::get_f32(node.params, 0, 1e-6f);
        const float hc_eps = graph_params::get_f32(node.params, 1, 1e-6f);
        // The reference's FP32 mean uses a fixed extent for the V4.1 Flash residual.
        const bool reference_projection = pre && carry && h == 5120 && impl_->cublas;
        if (reference_projection) {
            const float one = 1.f, zero = 0.f;
            if (!mollm_cuda::report_cublas(cublasSgemm(
                    impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, projections, tokens, 4 * h,
                    &one, ptr(1), 4 * h, ptr(0), 4 * h, &zero, scratch,
                    mollm_cuda::hc_pre_scratch_floats), "V4.1 HC projection")) {
                impl_->failed = true;
                return true;
            }
        }
        status = head ? mollm_cuda::launch_hc_head4(ptr(0), ptr(1), ptr(2), ptr(3), h,
                                                   norm_eps, hc_eps, scratch, y, nullptr, tokens)
                      : mollm_cuda::launch_hc_pre4(ptr(0), ptr(1), ptr(2), ptr(3), h, iters,
                                                  norm_eps, hc_eps, scratch, y, nullptr, tokens,
                                                  carry, has_previous ? ptr(4) : nullptr, reference_projection);
    } else {
        if (!matrix(in[0], fp, h, tokens) || !matrix(in[1], fp, 4 * h, tokens) ||
            !matrix(in[2], fp, packed, tokens)) return false;
        status = mollm_cuda::launch_hc_post4(ptr(0), ptr(1), ptr(2), h, y, nullptr, tokens, carry);
    }
    if (!mollm_cuda::report_cuda(status, "HC decode")) impl_->failed = true;
    return true;
}

bool CudaBackend::try_compressor_decode(const GraphNode& node, const std::vector<const Tensor*>& in,
                                        Tensor* out) {
    constexpr Precision fp = Precision::FP32;
    const int h = graph_params::get_i32(node.params, 0, 4096),
              dim = graph_params::get_i32(node.params, 1, 512);
    const int ratio = graph_params::get_i32(node.params, 2, 4);
    const int coff = graph_params::get_i32(node.params, 3, 1) ? 2 : 1;
    if (impl_->segment_mode != Impl::SegmentMode::NONE || in.size() < 10 || h <= 0 || dim <= 0 ||
        dim > INT_MAX / coff || ratio <= 0 || ratio > INT_MAX / coff)
        return false;
    const int n = dim * coff, state = ratio * coff;
    const int rows = token_rows(in[0]);
    if (!rows || !matrix(in[0], fp, h, rows) || !matrix(in[1], fp, n, h) || !matrix(in[2], fp, n, h) ||
        !matrix(in[3], fp, n, ratio) || !matrix(in[4], fp, dim, 1) || !matrix(in[5], fp, n, state) ||
        !matrix(in[6], fp, n, state) || !in[7] || in[7]->shape[1] < 1 ||
        !matrix(in[7], fp, dim, in[7]->shape[1]) || !scalar(in[8]) || !scalar(in[9]) ||
        !matrix(out, fp, 1, 1))
        return false;
    int pos, valid;
    if (!read_decode_scalars(*in[8], *in[9], pos, valid)) return true;
    const int tokens = std::min(rows, valid);
    if (pos < 0 || tokens <= 0 || pos > INT_MAX - tokens) return false;
    int rotary = graph_params::get_i32(node.params, 5, 64);
    if ((dim != 128 && dim != 512) || rotary < 0 || rotary > 64 || rotary % 2 ||
        (pos + tokens) / ratio > in[7]->shape[1])
        return false;
    mollm_cuda::CompressorDecode p{h,
                                   dim,
                                   ratio,
                                   coff,
                                   pos,
                                   rotary,
                                   graph_params::get_f32(node.params, 0, 1e-6f),
                                   graph_params::get_i32(node.params, 4, 0) != 0};
    Dsv4RopeConfig rope{rotary, graph_params::get_f32(node.params, 1, 160000.f),
                        graph_params::get_i32(node.params, 6, 65536),
                        graph_params::get_f32(node.params, 2, 16.f),
                        graph_params::get_f32(node.params, 3, 32.f),
                        graph_params::get_f32(node.params, 4, 1.f)};
    auto ptr = [&](size_t i) { return device_pointer<float>(*in[i]); };
    cudaError_t status = pos == 0 ? mollm_cuda::reset_compressor(
        ptr(5), ptr(6), in[5]->nelements(), ptr(7), in[7]->nelements(), nullptr) : cudaSuccess;
    for (int row = 0; row < tokens && status == cudaSuccess; ++row) {
        p.position = pos + row;
        if (p.position % ratio == ratio - 1)
            dsv4_rope_angles(p.position - (ratio - 1), rope, p.cosine, p.sine);
        status = mollm_cuda::launch_compressor_decode(
            p, ptr(0) + size_t(row) * h, ptr(1), ptr(2), ptr(3), ptr(4), ptr(5), ptr(6), ptr(7),
            device_pointer<float>(*out), nullptr, p.position / ratio - pos / ratio);
    }
    if (!mollm_cuda::report_cuda(status, "compressor decode")) impl_->failed = true;
    return true;
}

bool CudaBackend::try_indexer_decode(const GraphNode& node, const std::vector<const Tensor*>& in,
                                     Tensor* out) {
    if (impl_->segment_mode != Impl::SegmentMode::NONE ||
        in.size() < 13 || g_mollm_force_fp32_acc || !g_matmul_config.use_interleave_pack ||
        !g_matmul_config.use_fp16_accumulate)
        return false;
    auto ip = [&](int j, int def) { return graph_params::get_i32(node.params, j, def); };
    auto fp = [&](int j, float def) { return graph_params::get_f32(node.params, j, def); };
    const int h = ip(0, 4096), k = ip(1, 1024), heads = ip(2, 64), dim = ip(3, 128), top_k = ip(4, 512);
    const int ratio = ip(5, 4), copies = ip(6, 1) ? 2 : 1, rotary = ip(8, 64);
    if (dim != 128 || heads != 64 || top_k <= 0 || top_k > 512 || h <= 0 || h % 8 || k <= 0 || k % 32 ||
        (g_matmul_config.k_block > 0 && int64_t(g_matmul_config.k_block) * 2 < h) || ratio <= 0 ||
        ratio > INT_MAX / copies || rotary < 0 || rotary > 64 || rotary % 2)
        return false;
    const int n = dim * copies, nq = heads * dim;
    constexpr auto F = Precision::FP32;
    const int rows = token_rows(out);
    const auto* projection = in[2] ? impl_->find_fp8(*in[2], false) : nullptr;
    if (!rows || !matrix(in[0], F, h, rows) || !matrix(in[1], F, k, rows) || !projection ||
        in[2]->prec != Precision::FP8_E4M3 || !in[2]->is_fp8_block128 || in[2]->shape[0] != nq || in[2]->shape[1] != k || in[2]->shape[2] != 1 ||
        in[2]->shape[3] != 1 || in[2]->device.offset || !matrix(in[3], Precision::FP16, heads, h) ||
        !in[3]->is_interleaved || !matrix(in[4], F, n, h) || !matrix(in[5], F, n, h) ||
        !matrix(in[6], F, n, ratio) || !matrix(in[7], F, dim, 1) ||
        !matrix(in[8], F, n, ratio * copies) || !matrix(in[9], F, n, ratio * copies) || !in[10] ||
        in[10]->shape[1] < 1 || in[10]->shape[1] > INT_MAX ||
        !matrix(in[10], F, dim, in[10]->shape[1]) || !scalar(in[11]) || !scalar(in[12]) ||
        !matrix(out, Precision::INT32, top_k, rows))
        return false;
    const auto* head_weight = impl_->find_weight(*in[3]);
    if (!head_weight || in[3]->device.offset || head_weight->type != CUDA_R_16F ||
        head_weight->n != heads || head_weight->k != h || !in[3]->rowmajor_data)
        return false;
    int pos, valid;
    if (!read_decode_scalars(*in[11], *in[12], pos, valid)) return true;
    const int tokens = std::min(rows, valid);
    if (tokens <= 0 || pos < 0 || pos > INT_MAX - tokens) return false;
    const int available = (pos + tokens) / ratio;
    if (available > in[10]->shape[1]) return false;
    size_t tmp_bytes =
        (size_t(nq) + heads + available) * sizeof(float) + mollm_cuda::fp8_q8_decode_scratch(k);
    size_t order_bytes = 0;
    if (available > top_k) {
        tmp_bytes = (tmp_bytes + 255) & ~size_t(255);
        if (!mollm_cuda::report_cuda(mollm_cuda::pruned_index_scratch(available, order_bytes),
                                     "indexer ordering scratch")) {
            impl_->failed = true;
            return true;
        }
    }
    if (!impl_->reserve(impl_->activation, impl_->activation_bytes, tmp_bytes + order_bytes)) {
        impl_->failed = true;
        return true;
    }
    auto ptr = [&](int i) { return device_pointer<float>(*in[i]); };
    auto* q = static_cast<float*>(impl_->activation);
    float* head_scores = q + nq;
    float* scores = head_scores + heads;
    auto* workspace = scores + available;
    Dsv4RopeConfig rope{rotary, fp(1, 160000.f), ip(9, 65536), fp(2, 16.f), fp(3, 32.f), fp(4, 1.f)};
    mollm_cuda::CompressorDecode p{h, dim, ratio, copies, pos, rotary, fp(0, 1e-6f), ip(7, 1) != 0};
    int32_t* indices = device_pointer<int32_t>(*out);
    cudaError_t status = pos == 0 ? mollm_cuda::reset_compressor(
        ptr(8), ptr(9), in[8]->nelements(), ptr(10), in[10]->nelements(), nullptr) : cudaSuccess;
    if (status == cudaSuccess && rows > tokens)
        status = cudaMemsetAsync(indices + size_t(tokens) * top_k, 0xff,
                                 size_t(rows - tokens) * top_k * sizeof(int32_t));
    for (int row = 0; row < tokens && status == cudaSuccess; ++row) {
        p.position = pos + row;
        int count = (p.position + 1) / ratio;
        if (p.position % ratio == ratio - 1)
            dsv4_rope_angles(p.position - (ratio - 1), rope, p.cosine, p.sine);
        const float* hidden = ptr(0) + size_t(row) * h;
        status = mollm_cuda::launch_compressor_decode(p, hidden, ptr(4), ptr(5), ptr(6), ptr(7), ptr(8),
                                                       ptr(9), ptr(10), nullptr, nullptr);
        if (status == cudaSuccess && count) {
            dsv4_rope_angles(p.position, rope, p.cosine, p.sine);
            status = mollm_cuda::launch_fp8_q8_decode(ptr(1) + size_t(row) * k,
                reinterpret_cast<const int8_t*>(projection->data),
                reinterpret_cast<const float*>(projection->scales()), q, nq, k, workspace, nullptr);
        }
        if (status == cudaSuccess)
            status = mollm_cuda::launch_indexer128(p, q, hidden, device_pointer_const<void>(*in[3]), ptr(10),
                heads, count, top_k, head_scores, scores, indices + size_t(row) * top_k, nullptr,
                order_bytes ? static_cast<unsigned char*>(impl_->activation) + tmp_bytes : nullptr, order_bytes);
    }
    if (!mollm_cuda::report_cuda(status, "DSV4 indexer decode")) impl_->failed = true;
    return true;
}

// DeepSeek V4.1 keeps a few linear layers in BF16 (the ratio-1 compressor and
// the indexer's key and head-weight projections). Its reference runs them as
// PyTorch BF16 matmuls, that is cuBLAS BF16 GEMMs with FP32 accumulation, and
// the result differs in the last BF16 bit from an FP16 or FP32 product often
// enough to change a quantized cache entry. Issue the same GEMM.
bool CudaBackend::try_bf16_reference_projection(const GraphNode& node,
                                                const std::vector<const Tensor*>& inputs, Tensor* output) {
    if (node.op_type != OpType::MATMUL || !impl_->cublas ||
        impl_->segment_mode != Impl::SegmentMode::NONE || inputs.size() != 2 || !inputs[0] || !inputs[1] ||
        !output || graph_params::get_i32(node.params, 0, 0) != 0)
        return false;
    const auto& weight = *inputs[1];
    if (weight.prec != Precision::FP32 || !weight.bf16_values || !weight.data || !weight.is_contiguous() ||
        weight.shape[2] != 1 || weight.shape[3] != 1 ||
        weight.shape[0] < 1 || weight.shape[0] > INT_MAX || weight.shape[1] < 1 || weight.shape[1] > INT_MAX)
        return false;
    const int rows = int(weight.shape[0]), inner = int(weight.shape[1]);
    const auto tokens = inputs[0]->shape[1];
    if (tokens < 1 || tokens > 65535 ||
        !matrix(inputs[0], Precision::FP32, inner, tokens) || !matrix(output, Precision::FP32, rows, tokens))
        return false;
    auto fail = [&] { impl_->failed = true; return true; };
    const size_t weight_elements = size_t(rows) * inner;
    auto found = impl_->reference_bf16_weights.find(weight.data);
    if (found == impl_->reference_bf16_weights.end()) {
        void* copy = nullptr;
        if (!mollm_cuda::malloc_device(&copy, weight_elements * sizeof(uint16_t), "V4.1 BF16 weight")) return fail();
        impl_->device_allocations.push_back(copy);
        if (!impl_->reserve(impl_->activation, impl_->activation_bytes, weight_elements * sizeof(float)) ||
            !mollm_cuda::copy_memory(impl_->activation, weight.data, weight_elements * sizeof(float),
                                     cudaMemcpyHostToDevice, "V4.1 BF16 weight upload") ||
            !mollm_cuda::report_cuda(mollm_cuda::cast_float_to_bf16(
                static_cast<const float*>(impl_->activation), copy, weight_elements, cudaStreamPerThread),
                "V4.1 BF16 weight cast") ||
            !mollm_cuda::report_cuda(cudaStreamSynchronize(cudaStreamPerThread), "V4.1 BF16 weight cast"))
            return fail();
        found = impl_->reference_bf16_weights.emplace(weight.data, copy).first;
    }
    const size_t input_elements = size_t(inner) * tokens, output_elements = size_t(rows) * tokens;
    if (!impl_->reserve(impl_->activation, impl_->activation_bytes,
                        (input_elements + output_elements) * sizeof(uint16_t)))
        return fail();
    auto* input = static_cast<uint16_t*>(impl_->activation);
    auto* result = input + input_elements;
    const float one = 1.f, zero = 0.f;
    cublasMath_t old_mode;
    if (!mollm_cuda::report_cuda(mollm_cuda::cast_float_to_bf16(
            device_pointer_const<float>(*inputs[0]), input, input_elements, cudaStreamPerThread),
            "V4.1 BF16 activation cast") ||
        !mollm_cuda::report_cublas(cublasGetMathMode(impl_->cublas, &old_mode), "read cuBLAS math mode") ||
        !mollm_cuda::report_cublas(cublasSetMathMode(impl_->cublas,
            CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION), "set V4.1 BF16 math mode"))
        return fail();
    // PyTorch gives cuBLAS a 32 MiB workspace and keeps it for every call, and
    // cuBLAS chooses its GEMM kernels with that in view: without it this
    // product differs from PyTorch's once there are enough rows. Install it
    // once and leave it; handing the workspace back changes the kernels the
    // later SGEMMs get.
    constexpr size_t reference_workspace_bytes = size_t(32) << 20;
    if (!impl_->reference_cublas_workspace) {
        void* workspace = nullptr;
        if (!mollm_cuda::malloc_device(&workspace, reference_workspace_bytes, "V4.1 cuBLAS workspace"))
            return fail();
        impl_->device_allocations.push_back(workspace);
        if (!mollm_cuda::report_cublas(cublasSetWorkspace(impl_->cublas, workspace, reference_workspace_bytes),
                                       "set V4.1 cuBLAS workspace"))
            return fail();
        impl_->reference_cublas_workspace = workspace;
    }
    // Row-major [rows, inner] weights are a column-major [inner, rows] matrix,
    // so y = W x is op(A) = transpose, as PyTorch issues it.
    const auto gemm = cublasGemmEx(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, rows, int(tokens), inner, &one,
        found->second, CUDA_R_16BF, inner, input, CUDA_R_16BF, inner, &zero, result, CUDA_R_16BF, rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    const auto restore = cublasSetMathMode(impl_->cublas, old_mode);
    if (!mollm_cuda::report_cublas(gemm, "V4.1 BF16 matmul") ||
        !mollm_cuda::report_cublas(restore, "restore cuBLAS math mode") ||
        !mollm_cuda::report_cuda(mollm_cuda::widen_grouped_bf16(
            result, device_pointer<float>(*output), output_elements, cudaStreamPerThread), "V4.1 BF16 widen"))
        return fail();
    return true;
}

// Both projection layouts are immutable backend-owned device allocations.
bool CudaBackend::try_fp8_decode_projection(const GraphNode& node,
                                            const std::vector<const Tensor*>& inputs, Tensor* output) {
    if (impl_->segment_mode != Impl::SegmentMode::NONE ||
        g_mollm_force_fp32_acc || inputs.size() != 2 || !inputs[0] || !inputs[1] || !output)
        return false;

    const auto& weight = *inputs[1];
    const bool grouped = node.op_type == OpType::DSV4_GROUPED_LINEAR;
    if (weight.prec != Precision::FP8_E4M3 ||
        (!weight.is_fp8_block128 && (!grouped || weight.group_size != 32)) || !weight.is_contiguous() ||
        weight.device.offset || weight.shape[2] != 1 || weight.shape[3] != 1 || weight.shape[0] < 1 ||
        weight.shape[0] > INT_MAX || weight.shape[1] < 1 || weight.shape[1] > INT_MAX)
        return false;
    const int rows = static_cast<int>(weight.shape[0]);
    const int inner = static_cast<int>(weight.shape[1]);
    const auto* prepared = impl_->find_fp8(weight, grouped);
    if (!prepared) return false;
    const int groups = grouped ? graph_params::get_i32(node.params, 0, 8) : 1;
    const auto tokens = inputs[0]->shape[1];
    if (tokens < 1 || tokens > 65535 || groups < 1 || rows % groups || !matrix(inputs[0], Precision::FP32, int64_t(groups) * inner, tokens) ||
        !matrix(output, Precision::FP32, rows, tokens))
        return false;

    const float* x = device_pointer_const<float>(*inputs[0]);
    float* y = device_pointer<float>(*output);
    cudaError_t status;
    if (!weight.is_fp8_block128) {
        if (!impl_->cublas || inner % 32 || groups > INT_MAX / inner) return false;
        const int rank = rows / groups;
        const int width = groups * inner;
        const size_t input_elements = size_t(width) * tokens;
        const size_t output_elements = size_t(rows) * tokens;
        if (!impl_->reserve(impl_->activation, impl_->activation_bytes,
                            (input_elements + output_elements) * sizeof(uint16_t))) {
            impl_->failed = true;
            return true;
        }
        auto* input = static_cast<uint16_t*>(impl_->activation);
        auto* result = input + input_elements;
        const float one = 1.f, zero = 0.f;
        cublasMath_t old_mode;
        if (!mollm_cuda::report_cuda(mollm_cuda::quantize_grouped_fp8_bf16(
                 x, input, width, int(tokens), cudaStreamPerThread), "V4.1 grouped activation") ||
            !mollm_cuda::report_cublas(cublasGetMathMode(impl_->cublas, &old_mode), "read cuBLAS math mode") ||
            !mollm_cuda::report_cublas(cublasSetMathMode(impl_->cublas,
                CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION), "set V4.1 grouped math mode")) {
            impl_->failed = true;
            return true;
        }
        const auto gemm = cublasGemmStridedBatchedEx(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            rank, int(tokens), inner, &one, prepared->data, CUDA_R_16BF, inner,
            static_cast<long long>(rank) * inner, input, CUDA_R_16BF, width, inner, &zero,
            result, CUDA_R_16BF, rows, rank, groups, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        const auto restore = cublasSetMathMode(impl_->cublas, old_mode);
        if (!mollm_cuda::report_cublas(gemm, "V4.1 grouped BF16 matmul") ||
            !mollm_cuda::report_cublas(restore, "restore cuBLAS math mode")) {
            impl_->failed = true;
            return true;
        }
        status = mollm_cuda::widen_grouped_bf16(result, y, output_elements, cudaStreamPerThread);
    } else if (grouped) {
        const int rank = rows / groups;
        const bool half = prepared->host_half;
        // A non-tile-aligned group in the CPU reference may switch weight views.
        if ((half ? rank % 8 : (groups > 1 && rank % 128)) ||
            inner % 4 || reinterpret_cast<uintptr_t>(x) % alignof(float4) ||
            reinterpret_cast<uintptr_t>(prepared->data) % 4)
            return false;
        status = mollm_cuda::launch_grouped_fp8_decode(x, prepared->data, prepared->scales(), y,
                                                       groups, rank, inner, half, nullptr, int(tokens));
    } else {
        if (graph_params::get_i32(node.params, 0, 0) != 0 || inner % 32)
            return false;
        if (!impl_->reserve(impl_->activation, impl_->activation_bytes,
                            size_t(tokens) * mollm_cuda::fp8_q8_decode_scratch(inner))) {
            impl_->failed = true;
            return true;
        }
        status = mollm_cuda::launch_fp8_q8_decode(x, reinterpret_cast<const int8_t*>(prepared->data),
                                                  reinterpret_cast<const float*>(prepared->scales()), y, rows, inner,
                                                  impl_->activation, nullptr, int(tokens));
    }
    if (!mollm_cuda::report_cuda(status, "FP8 decode projection")) impl_->failed = true;
    return true;
}
