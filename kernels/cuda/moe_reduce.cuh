#pragma once

#include "kernels/cuda/bf16.cuh"

namespace mollm_cuda::detail {

template<bool RoutedBf16 = false>
__device__ __forceinline__ float moe_routed_sum(const float* routed, size_t offset,
                                              int hidden, int top_k) {
    float sum = 0.f;
    for (int route = 0; route < top_k; ++route) {
        const size_t source = offset + size_t(route) * hidden;
        if constexpr (RoutedBf16)
            sum += __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(routed)[source]) << 16);
        else
            sum += round_bf16(routed[source]);
    }
    return sum;
}

} // namespace mollm_cuda::detail
