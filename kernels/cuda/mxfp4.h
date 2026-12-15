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

// One layer of a V4.1 verification block. Share weight loads across routes
// using the same matrices. Slots retain their original per-token order.
struct Mxfp4RouteGroup {
    static constexpr int max_slots = 5;
    Mxfp4Matrix gate_up, down;
    int slots[max_slots];
    int count;
};
struct Mxfp4V41Batch {
    static constexpr int max_tokens = 6;
    static constexpr int max_routes = max_tokens * Mxfp4Jobs::capacity;
    Mxfp4RouteGroup groups[max_routes];
    float weights[max_routes];
    uint64_t active_slots;  // bit (token * top_k + rank in expert-id order)
    int tokens, top_k;
    int counts[Mxfp4RouteGroup::max_slots];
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
bool mxfp4_tensor_core_enabled();
size_t mxfp4_ffn_scratch_bytes(int hidden, int intermediate, int jobs, bool separate_inputs = false,
                              Mxfp4ActivationScale scale = Mxfp4ActivationScale::Block128);

// All pointers (including those in jobs) must be GPU accessible until stream completion.
cudaError_t launch_mxfp4_ffn(const Mxfp4Jobs& jobs, int count, const float* input,
                             int hidden, int intermediate, float swiglu_limit,
                             void* scratch, float* output, cudaStream_t stream, bool separate_inputs = false,
                             Mxfp4ActivationScale scale = Mxfp4ActivationScale::Block128);

size_t mxfp4_v41_batch_scratch(int tokens, int top_k);
bool plan_mxfp4_v41_batch(const Mxfp4Jobs* rows, int tokens, int top_k, Mxfp4V41Batch& batch,
                         int max_group = 2);
// Plan just the ready routes, including singleton groups. Other output slots
// retain their previous contents until their own subset is launched.
bool plan_mxfp4_v41_subset(const Mxfp4Jobs* rows, int tokens, int top_k, uint64_t active_slots,
                           Mxfp4V41Batch& batch, int max_group = Mxfp4RouteGroup::max_slots);
cudaError_t launch_mxfp4_v41_batch(const Mxfp4V41Batch& batch, const float* input, float limit,
                                   void* scratch, float* output, cudaStream_t stream);

inline constexpr int mxfp4_v41_expert_rows_capacity = 32;
size_t mxfp4_v41_expert_rows_scratch(int rows);
// Route slots are token * top_k + rank in expert-id order. The input
// activations are quantized once per layer and reused by all expert launches.
size_t mxfp4_v41_prefill_input_bytes(int tokens);
cudaError_t prepare_mxfp4_v41_prefill(const float* input, int tokens, void* packed, cudaStream_t stream);
cudaError_t launch_mxfp4_v41_prefill_rows(const Mxfp4Expert& expert, int rows, const float* weights,
    const int* slots, int top_k, const void* packed, float limit, void* scratch, float* routed,
    cudaStream_t stream);
// One 5120 x 2304 expert with aligned codes and package-native scales.
// Weights are host routing scalars. The tensors and scratch are GPU accessible.
cudaError_t launch_mxfp4_v41_expert_rows(const Mxfp4Expert& expert, int rows, const float* weights,
                                        const float* input, float limit, void* scratch, float* output,
                                        cudaStream_t stream);

}  // namespace mollm_cuda
