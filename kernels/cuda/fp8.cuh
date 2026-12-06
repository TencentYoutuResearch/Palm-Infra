#pragma once

#include "kernels/cuda/reduction.cuh"

namespace mollm_cuda::detail {
__device__ __forceinline__ float e8m0(unsigned code) {
    if (code == 255) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(code ? code << 23 : 1u << 22);
}

__device__ __forceinline__ float round_e4m3(float value) {
    const float magnitude = fminf(fabsf(value), 448.0f);
    if (magnitude < 0.015625f) return copysignf(rintf(magnitude * 512.0f) / 512.0f, value);
    unsigned bits = __float_as_uint(magnitude);
    bits += 0x7ffffu + ((bits >> 20) & 1u);
    return copysignf(__uint_as_float(bits & 0xfff00000u), value);
}

__device__ __forceinline__ float warp_max(float value) {
    return __shfl_sync(0xffffffffu, warp_reduce_max(value), 0);
}

// Dynamic E8M0 activation scale shared by E4M3 and MXFP4 projections.
__device__ __forceinline__ float activation_e8m0_scale(float maximum) {
    const unsigned bits = __float_as_uint(fmaxf(maximum, 1.0e-4f));
    return e8m0((bits >> 23) - 8 + ((bits & 0x7fffffu) > 0x600000u));
}
} // namespace mollm_cuda::detail
