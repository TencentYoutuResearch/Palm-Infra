#pragma once

#include "kernels/cuda/reduction.cuh"
#if CUDART_VERSION >= 11080
#include <cuda_fp8.h>
#endif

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

// All lanes of the warp supply one 32-value activation group.
__device__ __forceinline__ float fp8_block32_round(float value) {
    const float magnitude = fmaxf(fabsf(value), 1.0e-4f);
#if __CUDA_ARCH__ >= 800
    const float maximum = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(magnitude)));
#else
    const float maximum = warp_max(magnitude);
#endif
    const float scale = activation_e8m0_scale(maximum);
    // The clamped scale is a normal power of two, and so is its reciprocal.
    // Multiplication by the exact reciprocal has the same rounding as division.
    const unsigned exponent = __float_as_uint(scale) >> 23;
    const float inverse_scale = __uint_as_float((254u - exponent) << 23);
    const float normalized = value * inverse_scale;
#if __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 11080
    const float input = isnan(normalized) ? copysignf(448.f, normalized) : normalized;
    return __half2float(static_cast<__half>(__nv_cvt_fp8_to_halfraw(
        __nv_cvt_float_to_fp8(input, __NV_SATFINITE, __NV_E4M3), __NV_E4M3))) * scale;
#else
    return round_e4m3(normalized) * scale;
#endif
}
} // namespace mollm_cuda::detail
