#pragma once

#include <cuda_runtime.h>

namespace mollm_cuda::detail {
__device__ __forceinline__ float round_bf16(float value) {
    unsigned bits = __float_as_uint(value);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16) & 1u);
    return __uint_as_float(bits & 0xffff0000u);
}
}  // namespace mollm_cuda::detail
