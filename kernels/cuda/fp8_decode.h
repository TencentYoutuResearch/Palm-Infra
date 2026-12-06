#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace mollm_cuda {
cudaError_t unpack_grouped_fp8_bf16(const uint8_t* codes, const uint8_t* scales,
                                   int rows, int inner, void* packed, cudaStream_t stream);
cudaError_t quantize_grouped_fp8_bf16(const float* input, void* packed,
                                     int width, int tokens, cudaStream_t stream);
// Plain casts to BF16 for the reference's BF16 GEMMs.
cudaError_t cast_half_to_bf16(const void* input, void* output, size_t elements, cudaStream_t stream);
cudaError_t cast_float_to_bf16(const float* input, void* output, size_t elements, cudaStream_t stream);
cudaError_t widen_grouped_bf16(const void* input, float* output,
                                size_t elements, cudaStream_t stream);
// FP8 activation, Q8-dot weight sidecar [ceil(rows/8), inner/32, 8, 32].
// The weight scales are row major. Scratch is private to the calling stream.
size_t fp8_q8_decode_scratch(int inner);
cudaError_t launch_fp8_q8_decode(const float* x, const int8_t* weights, const float* scales, float* y,
                                 int rows, int inner, void* scratch, cudaStream_t stream, int tokens = 1);
struct Q8DecodeMatrix {
    const int8_t* codes;
    const float* scales;
};
size_t fp8_shared_scratch_bytes(int hidden, int intermediate);
cudaError_t launch_fp8_shared_ffn(const float* x, Q8DecodeMatrix gate, Q8DecodeMatrix up,
                                  Q8DecodeMatrix down, float* output, int hidden, int intermediate,
                                  float limit, void* scratch, cudaStream_t stream, int tokens = 1);
// Materialize the CPU grouped-linear eight-row FP16 layout on reference fallback.
cudaError_t unpack_grouped_fp8_half(const uint8_t* codes, const uint8_t* scales, int rows,
                                    int inner, void* packed, cudaStream_t stream);
// Native E4M3 matrix with E8M0 scales per 128x128 tile and group-local FP32 input.
// emulate_half matches the optional CPU sidecar's final FP16 storage conversion.
cudaError_t launch_grouped_fp8_decode(const float* x, const uint8_t* weights, const uint8_t* scales,
                                      float* y, int groups, int rows_per_group, int inner,
                                      bool emulate_half, cudaStream_t stream, int tokens = 1);
} // namespace mollm_cuda
