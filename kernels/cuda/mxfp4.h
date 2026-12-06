#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace mollm_cuda {

// Package-native row-major E2M1 pairs (low nibble first), one E8M0 byte per 32 columns.
struct Mxfp4Matrix {
    const uint8_t* codes;
    const uint8_t* scales;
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

enum class Mxfp4ActivationScale { Block128, Group32 };
size_t mxfp4_ffn_scratch_bytes(int hidden, int intermediate, int jobs, bool separate_inputs = false,
                              Mxfp4ActivationScale scale = Mxfp4ActivationScale::Block128);

// All pointers (including those in jobs) must be GPU accessible until stream completion.
cudaError_t launch_mxfp4_ffn(const Mxfp4Jobs& jobs, int count, const float* input,
                             int hidden, int intermediate, float swiglu_limit,
                             void* scratch, float* output, cudaStream_t stream, bool separate_inputs = false,
                             Mxfp4ActivationScale scale = Mxfp4ActivationScale::Block128);

}  // namespace mollm_cuda
