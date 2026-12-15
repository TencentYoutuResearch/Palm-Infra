#include "backends/cuda/backend_internal.h"
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include "kernels/cuda/dsv4_sparse.h"
#include "kernels/cuda/dsv4_mix.h"
#include "kernels/cuda/fp8_decode.h"
#include "kernels/cuda/mxfp8_prefill.h"
#include "kernels/cpu/matmul/matmul_config.h"
#include "kernels/cpu/tensor_core.h"
#include "runtime/host_compute.h"
#include <cmath>
#include <climits>

using mollm::cuda_backend_detail::device_pointer;
using mollm::cuda_backend_detail::device_pointer_const;

namespace {
// Five draft tokens plus the target-selected anchor in a DSpark round.
constexpr int v41_verification_rows = 6;

// FP8 E4M3 bit 6 is the high exponent bit. Store the other seven inline
// and use a mask only for blocks where bit 6 is zero for any weight.
struct PackedAttentionFp8 {
    std::vector<uint32_t> codes_and_directory;
    std::vector<uint32_t> exceptions;
    size_t directory_offset;

    PackedAttentionFp8(const uint8_t* values, size_t count)
        : codes_and_directory(count / 32 * 7 + count / 1024 * 2),
          directory_offset(count / 32 * 7 * sizeof(uint32_t)) {
        auto* directory = codes_and_directory.data() + directory_offset / sizeof(uint32_t);
        for (size_t b = 0; b < count / 32; ++b) {
            auto* words = codes_and_directory.data() + b * 7;
            auto* tile = directory + b / 32 * 2;
            if (b % 32 == 0) tile[1] = uint32_t(exceptions.size());
            uint32_t mask = 0;
            for (int i = 0; i < 32; ++i) {
                const uint32_t value = values[b * 32 + i];
                if (!(value & 64u)) mask |= 1u << i;
                const uint32_t code = (value & 63u) | ((value >> 1) & 64u);
                const int bit = i * 7;
                words[bit / 32] |= code << (bit % 32);
                if (bit % 32 > 25) words[bit / 32 + 1] |= code >> (32 - bit % 32);
            }
            if (!mask) continue;
            tile[0] |= 1u << (b % 32);
            exceptions.push_back(mask);
        }
    }
};

// Retain the sign, mantissa and low two exponent bits. The upper exponent
// bits have a fixed predictor. Store only the nonzero bytes of its two
// correction masks, in the order described by each 32-weight block's tag.
struct PackedAttentionFp8Planes {
    std::vector<uint32_t> codes, offsets, corrections;
    std::vector<uint8_t> tags;

    PackedAttentionFp8Planes(const uint8_t* values, int rows, int inner)
        : codes(size_t(rows) * (inner / 32) * 6),
          offsets(size_t(rows) * ((inner / 32 + 31) / 32)),
          tags(size_t(rows) * (inner / 32)) {
        const int groups = inner / 32, bands = (groups + 31) / 32;
        size_t correction_bytes = 0;
        for (int row = 0; row < rows; ++row) {
            for (int g = 0; g < groups; ++g) {
                if (g % 32 == 0) offsets[size_t(row) * bands + g / 32] = correction_bytes;
                const size_t block = size_t(row) * groups + g;
                uint32_t words[6]{};
                unsigned low = 0, high = 0;
                for (int i = 0; i < 32; ++i) {
                    const unsigned value = values[block * 32 + i];
                    const unsigned code = (value & 31u) | ((value >> 2) & 32u);
                    const int bit = i * 6;
                    words[bit / 32] |= code << (bit % 32);
                    if (bit % 32 > 26) words[bit / 32 + 1] |= code >> (32 - bit % 32);
                    low |= (((value >> 5) & 1u) ^ unsigned((value & 24u) != 24u)) << i;
                    high |= (((value >> 6) & 1u) ^ 1u) << i;
                }
                // Lay out a four-word vector and a two-word vector for each
                // block. Grouping 32 blocks keeps both vector loads aligned.
                auto* tile = codes.data() + (block / 32) * 32 * 6;
                const size_t lane = block % 32;
                std::copy_n(words, 4, tile + lane * 4);
                std::copy_n(words + 4, 2, tile + 32 * 4 + lane * 2);
                const unsigned masks[2] = {low, high};
                for (int plane = 0; plane < 2; ++plane) {
                    for (int byte = 0; byte < 4; ++byte) {
                        const unsigned value = (masks[plane] >> (byte * 8)) & 255u;
                        if (!value) continue;
                        tags[block] |= 1u << (plane * 4 + byte);
                        if (correction_bytes % 4 == 0) corrections.push_back(0);
                        corrections.back() |= value << ((correction_bytes % 4) * 8);
                        ++correction_bytes;
                    }
                }
            }
        }
        // Unaligned 32-bit reads use two aligned words, including at the tail.
        corrections.resize(corrections.size() + 2);
    }
};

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
Dsv4RopeConfig v41_rope(const OpParams& p) {
    return {
        graph_params::get_i32(p, 1, 64), graph_params::get_f32(p, 0, 160000.f),
        graph_params::get_i32(p, 2, 65536), graph_params::get_f32(p, 1, 16.f),
        graph_params::get_f32(p, 2, 32.f), graph_params::get_f32(p, 3, 1.f)
    };
}
} // namespace

void CudaBackend::set_v41_verification(bool enabled, V41MoeVerification moe) {
    impl_->v41_verification = enabled;
    impl_->v41_moe_verification = enabled ? moe : V41MoeVerification::PerToken;
}

cudaError_t CudaBackend::Impl::capture_state_prefix_row(const Tensor& tensor, int tokens, int row,
                                                       cudaStream_t stream) {
    if (!v41_verification || tokens != state_prefix_tokens) return cudaSuccess;
    const size_t bytes = tensor.view_span_bytes();
    auto* source = device_pointer<uint8_t>(tensor);
    auto* storage = reinterpret_cast<uint8_t*>(state_prefix_output(source, bytes, tokens));
    return storage ? cudaMemcpyAsync(storage + size_t(row) * bytes, source, bytes,
                                     cudaMemcpyDeviceToDevice, stream) : cudaSuccess;
}

// Key by the immutable source, so prefill, decode and host-scheduled MoE all
// find the same device allocation even when reference dispatch clears device.buffer.
const CudaBackend::Impl::Fp8Weight* CudaBackend::Impl::find_fp8(const Tensor& t, bool grouped) const {
    const bool block32 = !t.is_fp8_block128 && t.group_size == 32;
    if (t.prec != Precision::FP8_E4M3 || t.device.offset || !t.data ||
        (!t.is_fp8_block128 && !block32) || !t.is_contiguous() || t.shape[2] != 1 || t.shape[3] != 1)
        return nullptr;
    auto range = fp8_weights.equal_range(t.data);
    for (auto it = range.first; it != range.second; ++it) {
        const auto& w = it->second;
        if (w.source_scales == t.e8m0_scales && w.rows == t.shape[0] &&
            w.inner == t.shape[1] && w.grouped == grouped && w.block32 == block32)
            return &w;
    }
    return nullptr;
}

bool CudaBackend::prepare_fp8_weight(const Tensor& t, bool grouped, bool& handled) {
    handled = false;
    if (t.prec == Precision::FP8_E4M3 && !t.is_fp8_block128 && t.group_size == 32)
        impl_->reference_arithmetic = true;
    const bool block32 = !t.is_fp8_block128 && t.group_size == 32;
    if (!available() || t.prec != Precision::FP8_E4M3 || (!t.is_fp8_block128 && !block32) || !t.data ||
        !t.e8m0_scales || !t.is_contiguous() || t.device.offset || t.shape[2] != 1 || t.shape[3] != 1 ||
        t.shape[0] <= 0 || t.shape[0] > INT_MAX - 127 || t.shape[1] <= 0 || t.shape[1] > INT_MAX - 127)
        return true;
    if (impl_->find_fp8(t, grouped)) { handled = true; return true; }
    const int n = int(t.shape[0]), k = int(t.shape[1]);
    if (block32) {
        // The package bytes are already what the kernel reads: E4M3 codes and
        // one E8M0 scale per 32x32 tile. Leave shapes it cannot take to the host.
        if (k % 32 || !mollm_cuda::fp8_block32_scratch(k, 1)) return true;
        const size_t code_bytes = size_t(n) * k, scale_bytes = size_t((n + 31) / 32) * (k / 32);
        const bool attention_shape = grouped ? (n == 8192 && k == 4096)
            : ((n == 32768 && k == 1280) || (n == 5120 && k == 8192));
        bool pack_attention = impl_->options.v41_pack_attention_fp8;
#ifdef MOLLM_CUTLASS_MXFP8
        pack_attention |= impl_->policy.prefer_fp8_exponent_planes;
#endif
        if (attention_shape && pack_attention) {
            if (impl_->policy.prefer_fp8_exponent_planes) {
                const PackedAttentionFp8Planes planes(t.ptr<uint8_t>(), n, k);
                const size_t tags = planes.codes.size() * sizeof(uint32_t);
                const size_t offsets = tags + planes.tags.size();
                const size_t corrections = offsets + planes.offsets.size() * sizeof(uint32_t);
                const size_t packed_bytes = corrections + planes.corrections.size() * sizeof(uint32_t);
                if (packed_bytes < code_bytes) {
                    void* allocation = nullptr;
                    if (!mollm_cuda::malloc_device(&allocation, packed_bytes + scale_bytes, "FP8 exponent planes"))
                        return false;
                    auto* device = static_cast<uint8_t*>(allocation);
                    const auto upload = [&](size_t offset, const void* src, size_t bytes) {
                        return mollm_cuda::copy_memory(device + offset, src, bytes,
                            cudaMemcpyHostToDevice, "FP8 exponent plane upload");
                    };
                    if (!upload(0, planes.codes.data(), tags) ||
                        !upload(tags, planes.tags.data(), offsets - tags) ||
                        !upload(offsets, planes.offsets.data(), corrections - offsets) ||
                        !upload(corrections, planes.corrections.data(), packed_bytes - corrections) ||
                        !upload(packed_bytes, t.e8m0_scales, scale_bytes)) {
                        cudaFree(allocation);
                        return false;
                    }
                    impl_->device_allocations.push_back(allocation);
                    Impl::Fp8Weight weight{t.e8m0_scales, n, k, grouped, false, device, packed_bytes, scale_bytes};
                    weight.block32 = true;
                    weight.fp8_exponent_planes = true;
                    weight.compact_fp8_directory_offset = tags;
                    weight.compact_fp8_exceptions_offset = offsets;
                    impl_->fp8_weights.emplace(t.data, weight);
                    impl_->fp8_q8_bytes += packed_bytes + scale_bytes;
                    ++impl_->fp8_attention_packed_weights;
                    impl_->fp8_attention_packed_saved += code_bytes - packed_bytes;
                    handled = true;
                    return true;
                }
            }
            const PackedAttentionFp8 packed(t.ptr<uint8_t>(), code_bytes);
            const size_t sidecar = packed.codes_and_directory.size() * sizeof(uint32_t);
            const size_t exceptions = packed.exceptions.size() * sizeof(uint32_t);
            const size_t packed_bytes = sidecar + exceptions;
            if (packed_bytes < code_bytes) {
                void* allocation = nullptr;
                if (!mollm_cuda::malloc_device(&allocation, packed_bytes + scale_bytes, "packed FP8 block-32 weight"))
                    return false;
                auto* device = static_cast<uint8_t*>(allocation);
                if (!mollm_cuda::copy_memory(device, packed.codes_and_directory.data(), sidecar,
                                             cudaMemcpyHostToDevice, "packed FP8 codes and directory") ||
                    (exceptions && !mollm_cuda::copy_memory(device + sidecar, packed.exceptions.data(), exceptions,
                                                            cudaMemcpyHostToDevice, "packed FP8 exception masks")) ||
                    !mollm_cuda::copy_memory(device + packed_bytes, t.e8m0_scales, scale_bytes,
                                             cudaMemcpyHostToDevice, "packed FP8 block scales")) {
                    cudaFree(device);
                    return false;
                }
                impl_->device_allocations.push_back(device);
                Impl::Fp8Weight weight{t.e8m0_scales, n, k, grouped, false, device, packed_bytes, scale_bytes};
                weight.block32 = true;
                weight.compact_fp8_directory_offset = packed.directory_offset;
                weight.compact_fp8_exceptions_offset = sidecar;
                impl_->fp8_weights.emplace(t.data, weight);
                impl_->fp8_q8_bytes += packed_bytes + scale_bytes;
                ++impl_->fp8_attention_packed_weights;
                impl_->fp8_attention_packed_saved += code_bytes - packed_bytes;
                handled = true;
                return true;
            }
        }
        void* allocation = nullptr;
        if (!mollm_cuda::malloc_device(&allocation, code_bytes + scale_bytes, "cudaMalloc FP8 block-32 weight"))
            return false;
        auto* device = static_cast<uint8_t*>(allocation);
        if (!mollm_cuda::copy_memory(device, t.data, code_bytes, cudaMemcpyHostToDevice, "FP8 block-32 upload") ||
            !mollm_cuda::copy_memory(device + code_bytes, t.e8m0_scales, scale_bytes, cudaMemcpyHostToDevice,
                                     "FP8 block-32 scale upload")) {
            cudaFree(device);
            return false;
        }
        impl_->device_allocations.push_back(device);
        Impl::Fp8Weight weight{t.e8m0_scales, n, k, grouped, false, device, code_bytes, scale_bytes};
        weight.block32 = true;
        impl_->fp8_weights.emplace(t.data, weight);
        impl_->fp8_q8_bytes += code_bytes + scale_bytes;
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
    // The host block-32 kernel reads the mapped package bytes; it has no sidecar.
    if (w.block32) return true;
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
    auto read = [&](const Tensor& tensor, int32_t& value) {
        return impl_->read_uploaded_int(tensor, value) ||
               copy_to_host(tensor, &value, sizeof(value));
    };
    return read(position, pos) && read(length, valid);
}

bool CudaBackend::try_dsv4_sparse_decode(const GraphNode& node, const std::vector<const Tensor*>& inputs,
                                         Tensor* output) {
    const bool full_kv = graph_params::get_i32(node.params, 9, 0) != 0;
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
    // V4.1 always passes the indexer's selection for compressed layers.
    if (full_kv && ratio && !indices) return false;
    int64_t max_keys = (full_kv ? window : std::min(window, pos + tokens)) +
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
    const size_t scratch_bytes = size_t(max_keys + 1) * sizeof(int) + score_elements * sizeof(float);
    p.full_kv = full_kv;
    // Verification captures a ring snapshot after each token. Ordinary
    // prefill only needs the final ring, so its queries can run together.
    const size_t batch_bytes = impl_->v41_verification ? 0 : mollm_cuda::sparse_prefill_bytes(p, tokens);
    const bool batch = batch_bytes && impl_->reserve(impl_->activation, impl_->activation_bytes, batch_bytes);
    if (batch) impl_->sparse_rows.resize(tokens);
    // With a full window, gathering once reduces the repeated reads by the heads.
    const bool pack_kv = full_kv && rows == 1 && pos >= window && max_keys <= 4096 &&
        impl_->reserve(impl_->activation, impl_->activation_bytes,
                       scratch_bytes + sizeof(unsigned) + size_t(max_keys) * dim * sizeof(uint16_t));
    if (!batch && !pack_kv && !impl_->reserve(impl_->activation, impl_->activation_bytes, scratch_bytes)) {
        impl_->failed = true;
        return true;
    }
    auto* keys = static_cast<int*>(impl_->activation);
    float* scores = score_elements ? reinterpret_cast<float*>(keys + max_keys + 1) : nullptr;
    mollm_cuda::SparsePackedKvWorkspace packed;
    if (pack_kv) {
        packed.inexact = reinterpret_cast<unsigned*>(static_cast<uint8_t*>(impl_->activation) + scratch_bytes);
        packed.values = reinterpret_cast<uint16_t*>(packed.inexact + 1);
    }
    const size_t width = size_t(heads) * dim;
    float* result = device_pointer<float>(*output);
    cudaError_t err = cudaSuccess;
    if (rows > tokens)
        err = cudaMemsetAsync(result + size_t(tokens) * width, 0, size_t(rows - tokens) * width * sizeof(float));
    for (int row = 0; row < tokens && err == cudaSuccess; ++row) {
        p.position = pos + row;
        if (full_kv) {
            // A prefill from position 0 pads the visible window to the call's
            // width; later calls keep the still-empty slots in front.
            p.leading_slots = pos ? std::max(0, window - (p.position + 1)) : 0;
            p.window_slots = pos ? 0 : std::min(window, tokens);
        }
        dsv4_rope_angles(p.position, rope, p.cosine, p.sine);
        if (batch) {
            impl_->sparse_rows[row] = p;
            continue;
        }
        err = mollm_cuda::launch_dsv4_sparse512(
            p, device_pointer_const<float>(*inputs[0]) + row * width,
            device_pointer_const<float>(*inputs[1]) + size_t(row) * dim,
            device_pointer_const<float>(*inputs[2]), device_pointer<float>(*inputs[3]),
            ratio ? device_pointer_const<float>(*cache) : nullptr,
            selected ? device_pointer_const<int32_t>(*indices) + size_t(row) * selected : nullptr,
            keys, result + row * width, nullptr, scores, packed);
        if (full_kv && err == cudaSuccess)
            err = impl_->capture_state_prefix_row(*inputs[3], tokens, row, cudaStreamPerThread);
    }
    if (batch && err == cudaSuccess) {
        err = mollm_cuda::launch_dsv4_sparse_prefill(impl_->sparse_rows.data(), tokens,
            device_pointer_const<float>(*inputs[0]), device_pointer_const<float>(*inputs[1]),
            device_pointer_const<float>(*inputs[2]), device_pointer<float>(*inputs[3]),
            ratio ? device_pointer_const<float>(*cache) : nullptr,
            selected ? device_pointer_const<int32_t>(*indices) : nullptr,
            result, impl_->activation, impl_->activation_bytes, cudaStreamPerThread);
    }
    if (!mollm_cuda::report_cuda(err, "DSV4 sparse attention")) impl_->failed = true;
    else if (full_kv && impl_->bf16_output_request == output) impl_->bf16_output_done = true;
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
        tokens, epsilon, cudaStreamPerThread, impl_->v41_verification);
    if (!mollm_cuda::report_cuda(status, "V4.1 Engram injection"))
        impl_->failed = true;
    return true;
}

bool CudaBackend::supports_hc_pre_norm_fusion() const {
    return impl_->reference_arithmetic && impl_->policy.fuse_hc_pre_norm;
}

bool CudaBackend::dispatch_hc_pre_norm(const GraphNode& pre, const GraphNode& norm,
    const std::vector<const Tensor*>& inputs, const Tensor& weight, Tensor& packed, Tensor& output) {
    constexpr int hidden = 5120;
    if (!supports_hc_pre_norm_fusion() || pre.op_type != OpType::HC_PRE ||
        norm.op_type != OpType::RMS_NORM || graph_params::get_i32(pre.params, 0, 0) != hidden ||
        !graph_params::get_i32(pre.params, 3, 0) ||
        !matrix(&weight, Precision::FP32, hidden, 1) || !matrix(&output, Precision::FP32, hidden, 1) ||
        output.device.buffer == packed.device.buffer || output.device.buffer == weight.device.buffer)
        return false;
    mollm_cuda::HcBranchNorm branch{device_pointer_const<float>(weight), device_pointer<float>(output),
                                    graph_params::get_f32(norm.params, 0, 1e-6f)};
    if (impl_->v41_decode_graph()) {
        update_decode_segment_scope(pre);
        uint32_t epsilon_bits = 0;
        std::memcpy(&epsilon_bits, &branch.epsilon, sizeof(epsilon_bits));
        if (try_decode_segment(pre, inputs, &packed, nullptr,
                               Impl::hc_pre_norm_segment_tag ^ epsilon_bits, branch.weight, branch.output))
            return true;
    }
    if (!try_hc_decode(pre, inputs, &packed, &branch)) {
        if (impl_->segment_mode == Impl::SegmentMode::CAPTURE &&
            impl_->active_segment->records.back().node == &pre) {
            impl_->active_segment->records.pop_back();
            --impl_->segment_cursor;
            finish_decode_segment();
        }
        return false;
    }
    if (impl_->segment_mode == Impl::SegmentMode::CAPTURE) {
        auto& record = impl_->active_segment->records.back();
        record.dispatch_kind = Impl::SegmentDispatch::HcPreNorm;
        record.branch_norm = &norm;
        record.branch_weight = &weight;
        record.branch_output = &output;
    }
    if (!branch.done && !impl_->failed) {
        mollm_cuda::launch_rms_norm(device_pointer_const<float>(packed), branch.weight,
            branch.output, hidden, 1, branch.epsilon, hidden, true, true);
        if (!mollm_cuda::report_cuda(cudaGetLastError(), "HC branch RMSNorm")) impl_->failed = true;
    }
    if (!impl_->failed) {
        ++impl_->native_ops[static_cast<uint32_t>(OpType::HC_PRE)];
        ++impl_->native_ops[static_cast<uint32_t>(OpType::RMS_NORM)];
    }
    return true;
}

bool CudaBackend::try_hc_decode(const GraphNode& node, const std::vector<const Tensor*>& in,
                                Tensor* out, mollm_cuda::HcBranchNorm* branch_norm) {
    constexpr Precision fp = Precision::FP32;
    const bool pre = node.op_type == OpType::HC_PRE;
    const bool head = node.op_type == OpType::HC_HEAD;
    const bool collapse = head && graph_params::get_i32(node.params, 2, 0) != 0;
    const bool carry = !head && graph_params::get_i32(node.params, pre ? 3 : 2, 0) != 0;
    const int h = graph_params::get_i32(node.params, 0, 0);
    const bool has_previous = pre && carry && in.size() == 5;
    const size_t expected_inputs = collapse ? 2 : (pre || head ? 4 + has_previous : 3);
    if ((impl_->segment_mode != Impl::SegmentMode::NONE && !impl_->v41_decode_graph()) ||
        !out || out->shape[1] < 1 ||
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
        status = head ? mollm_cuda::launch_hc_head4(ptr(0), ptr(1), ptr(2), ptr(3), h,
                                                   norm_eps, hc_eps, scratch, y, nullptr, tokens)
                      : mollm_cuda::launch_hc_pre4(ptr(0), ptr(1), ptr(2), ptr(3), h, iters,
                                                  norm_eps, hc_eps, scratch, y, nullptr, tokens,
                                                  carry, has_previous ? ptr(4) : nullptr, branch_norm);
    } else {
        if (!matrix(in[0], fp, h, tokens) || !matrix(in[1], fp, 4 * h, tokens) ||
            !matrix(in[2], fp, packed, tokens)) return false;
        status = mollm_cuda::launch_hc_post4(ptr(0), ptr(1), ptr(2), h, y, nullptr, tokens, carry);
    }
    if (!mollm_cuda::report_cuda(status, "HC decode")) impl_->failed = true;
    else if (node.op_type != OpType::HC_PRE && impl_->bf16_output_request == out)
        impl_->bf16_output_done = true;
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

bool CudaBackend::try_v41_compressor_decode(const GraphNode& node,
                                           const std::vector<const Tensor*>& in, Tensor* out) {
    const int rows = token_rows(out);
    if (impl_->segment_mode != Impl::SegmentMode::NONE || mollm_tensor_core::reference_arithmetic() ||
        in.size() < 7 || rows < 1 || rows > v41_verification_rows ||
        (rows > 1 && !impl_->v41_verification) || !scalar(in[5]) || !scalar(in[6]))
        return false;
    const int ratio = graph_params::get_i32(node.params, 0, 0);
    const float epsilon = graph_params::get_f32(node.params, 4, 1e-20f);
    const auto rope = v41_rope(node.params);
    if ((out->shape[0] != 128 && out->shape[0] != 512) || (ratio != 1 && ratio != 2) ||
        rope.rope_dim < 0 || rope.rope_dim > 64 || rope.rope_dim % 2 ||
        !(rope.theta > 0) || !(rope.factor > 0) || !(epsilon > 0))
        return false;
    const int width = static_cast<int>(out->shape[0]);
    constexpr auto fp = Precision::FP32;
    if (!matrix(out, fp, width, rows) || !matrix(in[0], fp, width, rows) ||
        !matrix(in[2], fp, width, 1) || !in[4] || in[4]->shape[1] < 1 ||
        !matrix(in[4], fp, width, in[4]->shape[1]) ||
        (ratio == 2 && (!matrix(in[1], fp, width, rows) || !matrix(in[3], fp, width, 2))))
        return false;
    int32_t position, tokens;
    if (!impl_->read_uploaded_int(*in[5], position) || !impl_->read_uploaded_int(*in[6], tokens) ||
        position < 0 || position > INT_MAX - rows || tokens != rows ||
        (rows > 1 && position == 0) || (position + rows - 1) / ratio >= in[4]->shape[1])
        return false;
    mollm_cuda::V41CompressorDecode p{width, position, ratio, rope.rope_dim, epsilon, {}, {}};
    const auto* projected = device_pointer_const<float>(*in[0]);
    const auto* gates = ratio == 2 ? device_pointer_const<float>(*in[1]) : nullptr;
    const auto* norm = device_pointer_const<float>(*in[2]);
    auto* partial = ratio == 2 ? device_pointer<float>(*in[3]) : nullptr;
    auto* cache = device_pointer<float>(*in[4]);
    auto* latent = device_pointer<float>(*out);
    for (int row = 0; row < rows; ++row) {
        p.position = position + row;
        if ((p.position + 1) % ratio == 0)
            dsv4_rope_angles(p.position + 1 - ratio, rope, p.cosine, p.sine);
        const size_t offset = size_t(row) * width;
        auto status = mollm_cuda::launch_v41_compressor_decode(p,
                projected + offset, gates ? gates + offset : nullptr, norm, partial, cache,
                latent + offset, cudaStreamPerThread);
        if (status == cudaSuccess)
            status = impl_->capture_state_prefix_row(*in[4], rows, row, cudaStreamPerThread);
        if (status == cudaSuccess && partial)
            status = impl_->capture_state_prefix_row(*in[3], rows, row, cudaStreamPerThread);
        if (!mollm_cuda::report_cuda(status, "V4.1 KV compressor decode")) {
            impl_->failed = true;
            break;
        }
    }
    return true;
}

bool CudaBackend::try_v41_index_decode(const GraphNode& node,
                                      const std::vector<const Tensor*>& in, Tensor* out) {
    using namespace mollm_cuda;
    const int rows = token_rows(out);
    if (impl_->segment_mode != Impl::SegmentMode::NONE || in.size() < 7 ||
        rows < 1 || (impl_->v41_verification && rows > v41_verification_rows) ||
        !scalar(in[5]) || !scalar(in[6]))
        return false;
    const auto ip = [&](int i, int fallback = 0) {
        return graph_params::get_i32(node.params, i, fallback);
    };
    const auto rope = v41_rope(node.params);
    const int ratio = ip(0), rotary = rope.rope_dim, heads = ip(5), width = ip(6);
    const int mode = ip(4), block_size = ip(7), keep_blocks = ip(8);
    const bool owns_keys = ip(3) != 0;
    constexpr auto F = Precision::FP32;
    if ((ratio != 1 && ratio != 2) || (heads != 32 && heads != 64) ||
        width != v41_index_width || rotary < 0 || rotary > 64 || rotary % 2 ||
        mode < -1 || mode > 1 || (mode == 1 && (block_size <= 0 || keep_blocks <= 0)) ||
        out->shape[0] < 1 || out->shape[0] > v41_index_max_visible ||
        !matrix(out, Precision::INT32, out->shape[0], rows) ||
        !matrix(in[0], F, heads * width, rows) || !matrix(in[1], F, heads, rows) ||
        (owns_keys && !matrix(in[2], F, width, rows)) ||
        !in[3] || in[3]->shape[1] < 1 || !matrix(in[3], F, width, in[3]->shape[1]) ||
        (mode && (!in[4] || in[4]->shape[0] > INT_MAX - 128 || in[4]->shape[1] < rows ||
                  !matrix(in[4], Precision::RAW_U8, in[4]->shape[0], in[4]->shape[1]))))
        return false;
    int32_t position, tokens;
    if (!impl_->read_uploaded_int(*in[5], position) || !impl_->read_uploaded_int(*in[6], tokens) ||
        position < 0 || position > INT_MAX - rows || tokens != rows ||
        (impl_->v41_verification && rows > 1 && position == 0))
        return false;
    const int visible = (position + rows) / ratio;
    if (visible > v41_index_max_visible || visible > in[3]->shape[1] ||
        (mode && in[4]->shape[0] < visible))
        return false;
    if (!(rope.theta > 0) || !(rope.factor > 0))
        return false;
    V41IndexDecode p{};
    p.heads = heads;
    p.rotary = rotary;
    p.top_k = static_cast<int>(out->shape[0]);
    p.candidate_mode = mode;
    p.candidate_width = mode ? static_cast<int>(in[4]->shape[0]) : 0;
    // Prefill shares a candidate table across layers. Match the CPU mask
    // through the last block, even when a row sees only part of that block.
    if (mode == 1 && !impl_->v41_verification && rows > 1) p.mask_extent = visible;
    p.block_size = block_size;
    p.keep_blocks = keep_blocks;
    p.head_scale = (1.f / std::sqrt(float(heads))) * (1.f / std::sqrt(float(width)));
    if (!impl_->reserve(impl_->activation, impl_->activation_bytes,
                        size_t(heads * width + visible) * sizeof(float))) {
        impl_->failed = true;
        return true;
    }
    const auto* query = device_pointer_const<float>(*in[0]);
    const auto* weights = device_pointer_const<float>(*in[1]);
    const auto* new_keys = owns_keys ? device_pointer_const<float>(*in[2]) : nullptr;
    auto* cache = device_pointer<float>(*in[3]);
    auto* candidates = mode ? device_pointer<uint8_t>(*in[4]) : nullptr;
    auto* indices = device_pointer<int32_t>(*out);
    // The same stream orders appends and queries, so all prefill rows can
    // reuse one score buffer. Only verification needs intermediate snapshots.
    for (int row = 0; row < rows; ++row) {
        const int current = position + row;
        p.visible = (current + 1) / ratio;
        const bool append = owns_keys && (current + 1) % ratio == 0;
        if (p.visible)
            dsv4_rope_angles(current, rope, p.query_cos, p.query_sin);
        if (append)
            dsv4_rope_angles(current + 1 - ratio, rope, p.key_cos, p.key_sin);
        auto status = launch_v41_index_decode(p, query + size_t(row) * heads * width,
                weights + size_t(row) * heads, append ? new_keys + size_t(row) * width : nullptr,
                cache, candidates ? candidates + size_t(row) * p.candidate_width : nullptr,
                indices + size_t(row) * p.top_k, static_cast<float*>(impl_->activation), cudaStreamPerThread);
        if (status == cudaSuccess && owns_keys && impl_->v41_verification)
            status = impl_->capture_state_prefix_row(*in[3], rows, row, cudaStreamPerThread);
        if (!report_cuda(status, "V4.1 index decode")) {
            impl_->failed = true;
            break;
        }
    }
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

// Both projection layouts are immutable backend-owned device allocations.
bool CudaBackend::try_fp8_decode_projection(const GraphNode& node,
                                            const std::vector<const Tensor*>& inputs, Tensor* output) {
    if ((impl_->segment_mode != Impl::SegmentMode::NONE && !impl_->v41_decode_graph()) ||
        g_mollm_force_fp32_acc || inputs.size() != 2 || !inputs[0] || !inputs[1] || !output)
        return false;

    const auto& weight = *inputs[1];
    if (weight.prec != Precision::FP8_E4M3 || !weight.is_contiguous() ||
        weight.device.offset || weight.shape[2] != 1 || weight.shape[3] != 1 || weight.shape[0] < 1 ||
        weight.shape[0] > INT_MAX || weight.shape[1] < 1 || weight.shape[1] > INT_MAX)
        return false;
    const int rows = static_cast<int>(weight.shape[0]);
    const int inner = static_cast<int>(weight.shape[1]);
    const bool grouped = node.op_type == OpType::DSV4_GROUPED_LINEAR;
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
    if (prepared->block32) {
        const size_t scratch = mollm_cuda::fp8_block32_scratch(inner, int(tokens), groups);
        if ((!grouped && graph_params::get_i32(node.params, 0, 0) != 0) || !scratch ||
            (groups > 1 && (rows / groups) % 32))
            return false;
        size_t mx_bytes = 0;
#ifdef MOLLM_CUTLASS_MXFP8
        if (!impl_->v41_verification &&
            impl_->segment_mode == Impl::SegmentMode::NONE) {
            if (prepared->fp8_exponent_planes && impl_->bf16_output_request == output)
                mx_bytes = mollm_cuda::mxfp8_prefill_scratch(int(tokens), rows, inner, groups);
            else if (!prepared->compact_fp8() &&
                     !grouped && rows == 25600 && inner == 6144)
                mx_bytes = mollm_cuda::mxfp8_raw_scratch(int(tokens), rows, inner);
        }
#endif
        if (mx_bytes && !impl_->reserve(impl_->activation, impl_->activation_bytes, std::max(scratch, mx_bytes), true))
            mx_bytes = 0;
        if (!mx_bytes && !impl_->reserve(impl_->activation, impl_->activation_bytes, scratch)) {
            impl_->failed = true;
            return true;
        }
        if (prepared->fp8_exponent_planes) {
            const auto* data = prepared->data;
            const auto* offsets = data + prepared->compact_fp8_exceptions_offset;
            const auto* corrections = offsets + size_t(rows) * ((inner / 32 + 31) / 32) * sizeof(uint32_t);
            const mollm_cuda::Fp8ExponentPlaneMatrix packed{
                reinterpret_cast<const uint32_t*>(data),
                data + prepared->compact_fp8_directory_offset,
                reinterpret_cast<const uint32_t*>(offsets),
                reinterpret_cast<const uint32_t*>(corrections),
                prepared->scales()};
            status = cudaErrorNotSupported;
#ifdef MOLLM_CUTLASS_MXFP8
            if (mx_bytes) {
                status = mollm_cuda::launch_mxfp8_prefill(x, packed, y, int(tokens), rows, inner, groups,
                    impl_->activation, impl_->activation_bytes, cudaStreamPerThread);
                if (status == cudaSuccess) ++impl_->cutlass_mxfp8_projections;
            }
#endif
            if (status == cudaErrorNotSupported) {
                status = mollm_cuda::launch_fp8_exponent_plane_projection(
                    x, packed, y, rows, inner, impl_->activation, cudaStreamPerThread,
                    int(tokens), groups, impl_->bf16_output_request == output,
                    impl_->v41_verification || tokens > 6 ? 6 : 1);
            }
        } else if (prepared->compact_fp8()) {
            const auto* data = prepared->data;
            const mollm_cuda::PackedFp8Block32Matrix packed{
                reinterpret_cast<const uint32_t*>(data),
                reinterpret_cast<const uint32_t*>(data + prepared->compact_fp8_directory_offset),
                reinterpret_cast<const uint32_t*>(data + prepared->compact_fp8_exceptions_offset),
                prepared->scales()};
            status = mollm_cuda::launch_packed_fp8_block32_projection(
                x, packed, y, rows, inner, impl_->activation, cudaStreamPerThread,
                int(tokens), groups, impl_->bf16_output_request == output);
        } else {
            const mollm_cuda::Fp8Block32Matrix matrix{prepared->data, prepared->scales()};
            const bool round = impl_->bf16_output_request == output;
            status = cudaErrorNotSupported;
#ifdef MOLLM_CUTLASS_MXFP8
            if (mx_bytes) {
                status = mollm_cuda::launch_mxfp8_raw(x, matrix, y, int(tokens), rows, inner, round,
                    impl_->activation, impl_->activation_bytes, cudaStreamPerThread);
                if (status == cudaSuccess) ++impl_->cutlass_engram_projections;
            }
#endif
            if (status == cudaErrorNotSupported)
                status = mollm_cuda::launch_fp8_block32_projection(x, matrix, y, rows, inner,
                    impl_->activation, cudaStreamPerThread, int(tokens), groups, round,
                    impl_->policy.tune_fp8_block32_decode, impl_->v41_verification);
        }
        if (status == cudaSuccess && impl_->bf16_output_request == output)
            impl_->bf16_output_done = true;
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
