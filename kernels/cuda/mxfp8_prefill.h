#pragma once

#include "kernels/cuda/fp8_decode.h"

namespace mollm_cuda {
// Zero means the scalar projection should handle this shape.
size_t mxfp8_prefill_scratch(int tokens, int rows, int inner, int groups);

// Requires a BF16 rounding boundary. cudaErrorNotSupported means no work was submitted.
cudaError_t launch_mxfp8_prefill(const float* x, Fp8ExponentPlaneMatrix weight, float* y,
                                 int tokens, int rows, int inner, int groups,
                                 void* scratch, size_t capacity, cudaStream_t stream);

// Raw E4M3 weights use one E8M0 scale per 32 x 32 tile. The codes are
// already device resident and can be consumed in place.
size_t mxfp8_raw_scratch(int tokens, int rows, int inner);
cudaError_t launch_mxfp8_raw(const float* x, Fp8Block32Matrix weight, float* y,
                             int tokens, int rows, int inner, bool round_output,
                             void* scratch, size_t capacity, cudaStream_t stream);
size_t mxfp8_shared_scratch(int tokens, int hidden, int intermediate);
cudaError_t launch_mxfp8_shared(const float* x, Fp8Block32Matrix gate, Fp8Block32Matrix up,
                                Fp8Block32Matrix down, float* output, int tokens, int hidden,
                                int intermediate, float limit, void* scratch, size_t capacity,
                                cudaStream_t stream);
} // namespace mollm_cuda
