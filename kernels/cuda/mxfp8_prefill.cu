#include "kernels/cuda/mxfp8_prefill.h"
#include "kernels/cuda/fp8_planes.cuh"
#include "kernels/cuda/fp8.cuh"
#include "kernels/cuda/bf16.cuh"

#include <algorithm>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace mollm_cuda {
namespace {
using Operand = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using Arch = cutlass::arch::Sm120;
using Op = cutlass::arch::OpClassBlockScaledTensorOp;
using Tile = cute::Shape<cute::_128, cute::_128, cute::_128>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using Row = cutlass::layout::RowMajor;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, float, Row, 4, float, Row, 4,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Op, Operand, Row, 16, Operand, cutlass::layout::ColumnMajor, 16,
    float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int, int, int, int>, Mainloop, Epilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using Config = Mainloop::Sm1xxBlkScaledConfig;

__global__ void unpack_weights(Fp8ExponentPlaneMatrix w, int first, int k,
                               uint8_t* data, uint8_t* scales, Mainloop::LayoutSFB layout) {
    const int local = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = first + local, lane = threadIdx.x % 32;
    const int blocks = k / 32, band = blockIdx.y, g = band * 32 + lane;
    if (g >= blocks) return;
    const size_t block = size_t(row) * blocks + g;
    const unsigned tags = w.tags[block], bytes = __popc(tags);
    unsigned prefix = bytes;
    const unsigned mask = __activemask();
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const unsigned prev = __shfl_up_sync(mask, prefix, step);
        if (lane >= step) prefix += prev;
    }
    const uint32_t offset = w.offsets[row * ((blocks + 31) / 32) + band] + prefix - bytes;
    const auto select = [](unsigned flags) {
        unsigned selector = 0, next = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            selector |= ((flags >> i & 1u) ? next++ : 4u) << (4 * i);
        return selector;
    };
    uint32_t words[8] = {};
    detail::decode_plane_pairs(w, block, offset, tags, select, [&](int i, uint32_t pair) {
        words[i / 4] |= pair << (8 * (i % 4));
    });
    auto* dst = reinterpret_cast<uint4*>(data + local * k + g * 32);
    dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
    dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
    scales[layout(local, g * 32, 0)] = w.scales[(row / 32) * blocks + g];
}

__global__ void pack_input(const float* x, int k, int stride, uint8_t* data,
                           uint8_t* scales, Mainloop::LayoutSFA layout) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    const float v = x[size_t(row) * stride + i];
    const float maximum = __uint_as_float(__reduce_max_sync(
        0xffffffffu, __float_as_uint(fmaxf(fabsf(v), 1.e-4f))));
    const unsigned exponent = __float_as_uint(detail::activation_e8m0_scale(maximum)) >> 23;
    const float normalized = v * __uint_as_float((254u - exponent) << 23);
    data[row * k + i] = __nv_cvt_float_to_fp8(isnan(normalized) ? copysignf(448.f, normalized) : normalized,
                                               __NV_SATFINITE, __NV_E4M3);
    if (i % 32 == 0) scales[layout(row, i, 0)] = exponent;
}

__global__ void round_output(const float* x, float* y, int rows) {
    const size_t i = size_t(blockIdx.y) * rows + blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = detail::round_bf16(x[i]);
}

__global__ void expand_scales(const uint8_t* source, uint8_t* dest, int k, Mainloop::LayoutSFB layout) {
    const int row = blockIdx.x * 128 + threadIdx.x, block = blockIdx.y;
    dest[layout(row, block * 32, 0)] = source[(row / 32) * (k / 32) + block];
}

Gemm::Arguments arguments(int tokens, int n, int inner, int rows, uint8_t* a, const uint8_t* b,
                          uint8_t* sa, uint8_t* sb, float* out) {
    const auto shape = cute::make_shape(tokens, n, inner, 1);
    const auto la = Config::tile_atom_to_shape_SFA(shape);
    const auto lb = Config::tile_atom_to_shape_SFB(shape);
    const auto da = cutlass::make_cute_packed_stride(Kernel::StrideA{}, {tokens, inner, 1});
    const auto db = cutlass::make_cute_packed_stride(Kernel::StrideB{}, {n, inner, 1});
    // Store each group directly into its columns of the full output matrix.
    const auto dy = cutlass::make_cute_packed_stride(Kernel::StrideD{}, {tokens, rows, 1});
    return {
        cutlass::gemm::GemmUniversalMode::kGemm, shape,
        {reinterpret_cast<Operand::DataType*>(a), da, reinterpret_cast<const Operand::DataType*>(b), db,
         reinterpret_cast<Operand::ScaleFactorType*>(sa), la, reinterpret_cast<Operand::ScaleFactorType*>(sb), lb},
        {{1.f, 0.f}, out, dy, out, dy}};
}

cudaError_t run_gemm(const Gemm::Arguments& args, cudaStream_t stream) {
    if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    Gemm gemm;
    if (gemm.initialize(args, nullptr, stream) != cutlass::Status::kSuccess ||
        gemm.run(stream) != cutlass::Status::kSuccess) return cudaErrorLaunchFailure;
    return cudaSuccess;
}

cudaError_t project_raw(const float* x, Fp8Block32Matrix w, float* y, int tokens, int rows,
                        int inner, uint8_t* a, bool reuse_input, cudaStream_t stream) {
    const size_t elements = size_t((tokens + 127) / 128 * 128) * inner;
    auto* sa = a + elements;
    auto* sb = sa + elements / 32;
    const auto args = arguments(tokens, rows, inner, rows, a, w.codes, sa, sb, y);
    if (Gemm::get_workspace_size(args) || Gemm::can_implement(args) != cutlass::Status::kSuccess)
        return cudaErrorNotSupported;
    const auto shape = cute::make_shape(tokens, rows, inner, 1);
    if (!reuse_input)
        pack_input<<<dim3(inner / 128, tokens), 128, 0, stream>>>(
            x, inner, inner, a, sa, Config::tile_atom_to_shape_SFA(shape));
    expand_scales<<<dim3(rows / 128, inner / 32), 128, 0, stream>>>(
        w.scales, sb, inner, Config::tile_atom_to_shape_SFB(shape));
    return run_gemm(args, stream);
}
} // namespace

size_t mxfp8_prefill_scratch(int tokens, int rows, int inner, int groups) {
    if (tokens < 128 || tokens > 65535 || groups < 1 || rows <= 0 || rows % groups ||
        (rows / groups) % 128 || rows % 256 || rows > 32768 ||
        (inner != 1280 && inner != 4096 && inner != 8192)) return 0;
    // One group at a time. Each scale tile covers 128 rows by 128 columns.
    const size_t elements = size_t((tokens + 127) / 128 * 128 + rows / groups) * inner;
    return elements + elements / 32;
}

cudaError_t launch_mxfp8_prefill(const float* x, Fp8ExponentPlaneMatrix weight, float* y,
                                 int tokens, int rows, int inner, int groups,
                                 void* scratch, size_t capacity, cudaStream_t stream) {
    const size_t required = mxfp8_prefill_scratch(tokens, rows, inner, groups);
    if (!required || capacity < required || x == y || reinterpret_cast<uintptr_t>(y) % 16)
        return cudaErrorNotSupported;
    const int n = rows / groups, padded = (tokens + 127) / 128 * 128;
    auto* a = static_cast<uint8_t*>(scratch);
    auto* b = a + size_t(padded) * inner;
    auto* sa = b + size_t(n) * inner;
    auto* sb = sa + size_t(padded) * (inner / 32);
    const auto shape = cute::make_shape(tokens, n, inner, 1);
    const auto la = Config::tile_atom_to_shape_SFA(shape);
    const auto lb = Config::tile_atom_to_shape_SFB(shape);
    for (int group = 0; group < groups; ++group) {
        float* out = y + group * n;
        const auto args = arguments(tokens, n, inner, rows, a, b, sa, sb, out);
        if (!group && (Gemm::get_workspace_size(args) || Gemm::can_implement(args) != cutlass::Status::kSuccess))
            return cudaErrorNotSupported;
        unpack_weights<<<dim3(n / 4, (inner + 1023) / 1024), 128, 0, stream>>>(
            weight, group * n, inner, b, sb, lb);
        pack_input<<<dim3(inner / 128, tokens), 128, 0, stream>>>(
            x + group * inner, inner, groups * inner, a, sa, la);
        if (const auto err = run_gemm(args, stream); err != cudaSuccess) return err;
    }
    round_output<<<dim3(rows / 256, tokens), 256, 0, stream>>>(y, y, rows);
    return cudaGetLastError();
}

size_t mxfp8_raw_scratch(int tokens, int rows, int inner) {
    if (tokens < 128 || tokens > 65535 || rows <= 0 || rows > 32768 || rows % 256 ||
        inner <= 0 || inner > 8192 || inner % 128) return 0;
    const size_t elements = size_t((tokens + 127) / 128 * 128) * inner;
    return elements + elements / 32 + size_t(rows) * inner / 32;
}

cudaError_t launch_mxfp8_raw(const float* x, Fp8Block32Matrix weight, float* y,
                             int tokens, int rows, int inner, bool round,
                             void* scratch, size_t capacity, cudaStream_t stream) {
    const auto bytes = mxfp8_raw_scratch(tokens, rows, inner);
    if (!bytes || capacity < bytes || x == y) return cudaErrorNotSupported;
    const auto status = project_raw(x, weight, y, tokens, rows, inner,
                                    static_cast<uint8_t*>(scratch), false, stream);
    if (status != cudaSuccess || !round) return status;
    round_output<<<dim3(rows / 256, tokens), 256, 0, stream>>>(y, y, rows);
    return cudaGetLastError();
}

size_t mxfp8_shared_scratch(int tokens, int hidden, int intermediate) {
    const size_t gate = mxfp8_raw_scratch(tokens, intermediate, hidden);
    const size_t down = mxfp8_raw_scratch(tokens, hidden, intermediate);
    if (!gate || !down) return 0;
    return size_t(tokens) * std::max(2 * intermediate, hidden) * sizeof(float) + std::max(gate, down);
}

cudaError_t launch_mxfp8_shared(const float* x, Fp8Block32Matrix gate, Fp8Block32Matrix up,
                                Fp8Block32Matrix down, float* output, int tokens, int hidden,
                                int intermediate, float limit, void* scratch, size_t capacity,
                                cudaStream_t stream) {
    const size_t bytes = mxfp8_shared_scratch(tokens, hidden, intermediate);
    if (!bytes || capacity < bytes) return cudaErrorNotSupported;
    auto* g = static_cast<float*>(scratch);
    auto* u = g + size_t(tokens) * intermediate;
    auto* packed = reinterpret_cast<uint8_t*>(g + size_t(tokens) * std::max(2 * intermediate, hidden));
    // Gate and up share the same packed activation. Only the weight scales change.
    auto status = project_raw(x, gate, g, tokens, intermediate, hidden, packed, false, stream);
    if (status != cudaSuccess) return status;
    status = project_raw(x, up, u, tokens, intermediate, hidden, packed, true, stream);
    if (status != cudaSuccess) return status;
    status = launch_shared_swiglu(g, u, intermediate, tokens, limit, stream);
    if (status != cudaSuccess) return status;
    // Packing finishes before GEMM, so the down result can overwrite gate/up.
    status = project_raw(g, down, g, tokens, hidden, intermediate, packed, false, stream);
    if (status != cudaSuccess) return status;
    round_output<<<dim3(hidden / 256, tokens), 256, 0, stream>>>(g, output, hidden);
    return cudaGetLastError();
}
} // namespace mollm_cuda
