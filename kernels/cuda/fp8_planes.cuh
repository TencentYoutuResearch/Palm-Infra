#pragma once

#include "kernels/cuda/fp8_decode.h"

namespace mollm_cuda::detail {
__device__ __forceinline__ uint32_t fp8_correction_bytes(const uint32_t* corrections, uint32_t offset) {
    const auto* source = corrections + offset / 4;
    return __funnelshift_r(source[0], source[1], (offset % 4) * 8);
}

// Each lane owns 32 weights. Decode one E4M3 pair at a time so the
// scalar projection and the MXFP8 materializer share the exact bit layout.
template <typename Select, typename Consume>
__device__ __forceinline__ void decode_plane_pairs(
    const Fp8ExponentPlaneMatrix& weight, size_t block, uint32_t offset, unsigned tags,
    Select select, Consume consume) {
    const unsigned low_flags = tags & 15, high_flags = tags >> 4;
    const uint32_t low = __byte_perm(fp8_correction_bytes(weight.corrections, offset), 0, select(low_flags));
    const uint32_t high = __byte_perm(
        fp8_correction_bytes(weight.corrections, offset + __popc(low_flags)), 0, select(high_flags));
    const auto* tile = weight.codes + (block / 32) * 32 * 6;
    const size_t lane = block % 32;
    const uint4 a = reinterpret_cast<const uint4*>(tile)[lane];
    const uint2 b = reinterpret_cast<const uint2*>(tile + 32 * 4)[lane];
    const uint32_t words[7] = {a.x, a.y, a.z, a.w, b.x, b.y, 0};
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
        const int offset = i * 6;
        const uint32_t pair = __funnelshift_r(words[offset / 32], words[offset / 32 + 1], offset % 32) & 0xfffu;
        const uint32_t core = (pair & 0x01fu) | ((pair & 0x020u) << 2) |
                              ((pair & 0x7c0u) << 2) | ((pair & 0x800u) << 4);
        // Predict the top exponent bit as one and the next as one unless
        // the two stored exponent bits are both set. Apply the exact flips.
        const uint32_t predicted = 0x6060u ^ (((core & (core << 1)) << 1) & 0x2020u);
        const uint32_t flips = (((low >> i) & 1u) << 5) | (((low >> (i + 1)) & 1u) << 13) |
                               (((high >> i) & 1u) << 6) | (((high >> (i + 1)) & 1u) << 14);
        consume(i, core | (predicted ^ flips));
    }
}
} // namespace mollm_cuda::detail
