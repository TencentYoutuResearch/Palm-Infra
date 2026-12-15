#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace mollm_cuda {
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
// DeepSeek V4.1 stores E4M3 matrices with one E8M0 scale per 32x32 tile and
// quantizes activations in 32-wide blocks. codes is row major [rows, inner] and
// 16-byte aligned; scales is [ceil(rows/32), inner/32]. The projection writes
// unrounded FP32; the shared expert rounds at the reference's BF16 boundaries.
struct Fp8Block32Matrix {
    const uint8_t* codes;
    const uint8_t* scales;
};
struct PackedFp8Block32Matrix {
    const uint32_t* codes;
    const uint32_t* directory;
    const uint32_t* exceptions;
    const uint8_t* scales;
};
// Exact E4M3 with six bits per weight and sparse corrections for two
// exponent bits. Offsets start a group of up to 32 weight blocks in each row.
struct Fp8ExponentPlaneMatrix {
    const uint32_t* codes;
    const uint8_t* tags;
    const uint32_t* offsets;
    const uint32_t* corrections;
    const uint8_t* scales;
};
cudaError_t launch_fp8_exponent_plane_projection(const float* x, Fp8ExponentPlaneMatrix weight,
    float* y, int rows, int inner, void* scratch, cudaStream_t stream, int tokens,
    int groups, bool round_output, int shared_weight_rows = 1);
cudaError_t launch_packed_fp8_block32_projection(const float* x, PackedFp8Block32Matrix weight,
    float* y, int rows, int inner, void* scratch, cudaStream_t stream, int tokens,
    int groups, bool round_output);
// With groups > 1 the input row is groups * inner wide and each group of
// rows / groups output rows reads its own slice (the grouped output projection).
size_t fp8_block32_scratch(int inner, int tokens, int groups = 1);
cudaError_t launch_fp8_block32_projection(const float* x, Fp8Block32Matrix weight, float* y, int rows,
                                          int inner, void* scratch, cudaStream_t stream, int tokens = 1,
                                          int groups = 1, bool round_output = false, bool tune_decode = false,
                                          bool reuse_weights = false);
cudaError_t launch_shared_swiglu(float* gate, const float* up, int width, int tokens, float limit, cudaStream_t stream);
size_t fp8_block32_shared_scratch(int hidden, int intermediate, int tokens);
// Optional write of the original FP32 input rows to mapped host memory.
// The CPU may consume it once ready completes.
struct Fp8RouterStage {
    float* mapped_input = nullptr;
    cudaEvent_t ready = nullptr;
};
cudaError_t launch_fp8_block32_shared_ffn(const float* x, Fp8Block32Matrix gate, Fp8Block32Matrix up,
                                          Fp8Block32Matrix down, float* output, int hidden,
                                          int intermediate, float limit, void* scratch,
                                          cudaStream_t stream, int tokens = 1, Fp8RouterStage router = {},
                                          bool reuse_weights = false);
// Materialize the CPU grouped-linear eight-row FP16 layout on reference fallback.
cudaError_t unpack_grouped_fp8_half(const uint8_t* codes, const uint8_t* scales, int rows,
                                    int inner, void* packed, cudaStream_t stream);
// Native E4M3 matrix with E8M0 scales per 128x128 tile and group-local FP32 input.
// emulate_half matches the optional CPU sidecar's final FP16 storage conversion.
cudaError_t launch_grouped_fp8_decode(const float* x, const uint8_t* weights, const uint8_t* scales,
                                      float* y, int groups, int rows_per_group, int inner,
                                      bool emulate_half, cudaStream_t stream, int tokens = 1);
} // namespace mollm_cuda
