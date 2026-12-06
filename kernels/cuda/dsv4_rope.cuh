#pragma once
#include <cuda_runtime.h>

namespace mollm_cuda::detail {
// Interleaved pairs at the end of a head. Both sparse attention and the
// learned compressor use the host reference's precomputed YaRN angles.
__device__ __forceinline__ float rotate_pair(const float* v, int width, int j, int rotary,
                                             const float* cosine, const float* sine,
                                             bool inverse = false) {
    const int d = j - (width - rotary);
    if (d < 0) return v[j];
    const float c = cosine[d / 2], s = inverse ? -sine[d / 2] : sine[d / 2];
    // Same contraction as the reference's complex product: the cosine term is fused.
    return (d & 1) ? fmaf(v[j], c, v[j - 1] * s) : fmaf(v[j], c, -(v[j + 1] * s));
}
} // namespace mollm_cuda::detail
