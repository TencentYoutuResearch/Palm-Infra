#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace mollm_cuda {

// Package-native row-major E2M1 pairs (low nibble first), one E8M0 byte per 32 columns.
struct Mxfp4Matrix {
    const uint8_t* codes;
    const uint8_t* scales;
    const uint32_t* compact_scales = nullptr;
};
struct Mxfp4Expert {
    Mxfp4Matrix gate_up, down;
    float down_input_weight;
};
// Kernel argument packet. Larger ready batches can be submitted in slices.
struct Mxfp4Jobs {
    static constexpr int capacity = 8;
    Mxfp4Expert experts[capacity];
};

// DeepSeek V4.1 5120 x 2304 experts. Each row starts with a raw-scale flag
// followed by one bit per group. Common scales 120 and 121 need only the bit.
inline constexpr size_t mxfp4_v41_gate_scale_words = 4608 * (1 + 5120 / 1024);
inline constexpr size_t mxfp4_v41_down_scale_words = 5120 * (1 + (2304 + 1023) / 1024);
struct Mxfp4ScalePackJob {
    const uint8_t* gate_scales;
    const uint8_t* down_scales;
    uint32_t* compact;
};
struct Mxfp4ScalePackJobs {
    Mxfp4ScalePackJob experts[Mxfp4Jobs::capacity];
};
cudaError_t pack_mxfp4_v41_scales(const Mxfp4ScalePackJobs& jobs, int count, cudaStream_t stream);

enum class Mxfp4ActivationScale { Block128, Group32 };
size_t mxfp4_ffn_scratch_bytes(int hidden, int intermediate, int jobs, bool separate_inputs = false,
                              Mxfp4ActivationScale scale = Mxfp4ActivationScale::Block128);

// All pointers (including those in jobs) must be GPU accessible until stream completion.
cudaError_t launch_mxfp4_ffn(const Mxfp4Jobs& jobs, int count, const float* input,
                             int hidden, int intermediate, float swiglu_limit,
                             void* scratch, float* output, cudaStream_t stream, bool separate_inputs = false,
                             Mxfp4ActivationScale scale = Mxfp4ActivationScale::Block128);

}  // namespace mollm_cuda
