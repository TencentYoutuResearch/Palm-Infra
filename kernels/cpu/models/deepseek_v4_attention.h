#pragma once

#include <cstddef>

#include "core/tensor.h"

#include <vector>

class ThreadPool;

void dsv4_select_scored_indices(const float* scores, int available, int top_k, std::vector<int>& order,
                                int32_t* token_output);

struct Dsv4RopeConfig {
    int rope_dim = 64;
    float theta = 160000.0f;
    int original_context = 65536;
    float factor = 16.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
};

struct Dsv4CompressorConfig {
    int hidden_size = 4096;
    int head_dim = 512;
    int ratio = 4;
    bool overlap = true;
    bool rotate = false;
    float norm_eps = 1e-6f;
    Dsv4RopeConfig rope;
};

struct Dsv4IndexerConfig {
    int hidden_size = 4096;
    int q_lora_rank = 1024;
    int num_heads = 64;
    int head_dim = 128;
    int top_k = 512;
    Dsv4CompressorConfig compressor;
};

struct Dsv4SparseAttentionConfig {
    int num_heads = 64;
    int head_dim = 512;
    int window_size = 128;
    int compress_ratio = 0;
    int compressed_top_k = 512;
    float softmax_scale = 0.0f;
    float query_norm_eps = 1e-6f;
    bool normalize_query = true;
    bool quantize_full_kv = false;
    Dsv4RopeConfig rope;
};

// V4.1's reference kernel takes its exponentials from the GPU, whose expf ends
// in a hardware approximation that host arithmetic cannot reproduce. A backend
// with a device registers a batch evaluator here; it returns false when it
// cannot serve a call, and the host's exp is used instead.
using Dsv4ExpBatch = bool (*)(float* values, size_t count);
void dsv4_set_reference_exp(Dsv4ExpBatch function);
void dsv4_reference_exp(float* values, size_t count);

// The same arrangement for RMSNorm: weight * (x * rsqrt(mean(x^2) + eps)) over
// `rows` rows of `width`, in place, in PyTorch's CUDA reduction order with the
// device's rsqrt. Returns false when no device evaluator served the call; the
// values are then untouched.
using Dsv4RmsNormBatch = bool (*)(float* values, const float* weight, int rows, int width, float epsilon);
void dsv4_set_reference_rms_norm(Dsv4RmsNormBatch function);
bool dsv4_reference_rms_norm(float* values, const float* weight, int rows, int width, float epsilon);

// Stateful learned KV compression used by DeepSeek-V4.
//
// Tensor layouts follow mollm's dim0-fast convention:
//   hidden:       [hidden_size, sequence]
//   wkv/wgate:    [coff * head_dim, hidden_size]
//   ape:          [coff * head_dim, ratio]
//   norm_weight:  [head_dim]
//   kv_state:     [coff * head_dim, coff * ratio]
//   score_state:  [coff * head_dim, coff * ratio]
//   cache:        [head_dim, compressed_capacity]
//
// The state/cache tensors are mutated. `start_pos == 0` resets them. The
// function accepts arbitrary chunk sizes at any start position and returns
// the number of newly emitted compressed vectors, or -1 on invalid input.
int kernel_dsv4_compressor(
    const Tensor& hidden,
    const Tensor& wkv,
    const Tensor& wgate,
    const Tensor& ape,
    const Tensor& norm_weight,
    Tensor& kv_state,
    Tensor& score_state,
    Tensor& cache,
    int start_pos,
    const Dsv4CompressorConfig& config,
    ThreadPool* thread_pool = nullptr);

// Learned compressed-history selector used by ratio-4 attention layers.
// `indices` is INT32 [top_k, sequence]; unused slots are set to -1.
// The indexer compressor state/cache is updated before scoring, matching the
// reference implementation.
bool kernel_dsv4_indexer(
    const Tensor& hidden,
    const Tensor& q_lora,
    const Tensor& wq_b,
    const Tensor& weights_projection,
    const Tensor& compressor_wkv,
    const Tensor& compressor_wgate,
    const Tensor& compressor_ape,
    const Tensor& compressor_norm,
    Tensor& compressor_kv_state,
    Tensor& compressor_score_state,
    Tensor& index_cache,
    Tensor& indices,
    int start_pos,
    const Dsv4IndexerConfig& config,
    ThreadPool* thread_pool = nullptr);

// Shared-KV sparse attention. Q is [num_heads * head_dim, sequence], current
// KV is [head_dim, sequence], and output has Q's shape. The window cache is a
// plain FP32 [head_dim, window_size] ring. Compressed indices, when present,
// directly index `compressed_cache`; the serialized graph does not need to
// emulate the reference kernel's temporary combined-KV array.
bool kernel_dsv4_sparse_attention(
    const Tensor& query,
    const Tensor& current_kv,
    const Tensor& attention_sink,
    Tensor& window_cache,
    const Tensor* compressed_cache,
    const Tensor* compressed_indices,
    int start_pos,
    Tensor& output,
    const Dsv4SparseAttentionConfig& config,
    ThreadPool* thread_pool = nullptr);

// Group-specific low-rank output projection:
// input [groups * group_width, sequence],
// weight [groups * rank, group_width],
// output [groups * rank, sequence].
bool kernel_dsv4_grouped_linear(
    const Tensor& input, const Tensor& weight, Tensor& output,
    int groups, ThreadPool* thread_pool = nullptr);

// Model-specific numerical helpers exposed for deterministic unit/reference
// validation.
void dsv4_rope_angles(int position, const Dsv4RopeConfig& config,
                      float* cosines, float* sines);
void dsv4_apply_rope(float* values, int width, int position,
                     const Dsv4RopeConfig& config, bool inverse = false);
void dsv4_hadamard_rotate(float* values, int width);
void dsv4_fp4_simulate_inplace(float* values, int width,
                               int group_size = 32, bool fp8_scale = false);
void dsv4_fp8_simulate_inplace(float* values, int width,
                               int group_size = 64);

// ---------------------------------------------------------------------------
// Hy4 indexer (Gated DSA)
//
// Structurally simpler than the DeepSeek-V4 indexer above: Hy4 selects keys
// directly from the hidden state with a single `wk` projection, so there is no
// learned compressor, no compressor state and no ratio. The keys are scored
// once per position and cached, rather than reconstructed from compressed
// history.
//
// Layouts (dim0-fast):
//   hidden:        [hidden_size, sequence]
//   q_lora:        [q_lora_rank, sequence]        already normed by q_a_layernorm
//   wq_b:          [num_heads * head_dim, q_lora_rank]
//   wk:            [head_dim, hidden_size]
//   weights_proj:  [num_heads, hidden_size]
//   k_norm_weight: [head_dim]
//   k_norm_bias:   [head_dim]
//   key_cache:     [head_dim, capacity]           keys, RoPE already applied
//   indices:       INT32 [top_k, sequence]; unused slots are set to -1
//
// All written slots are in [0, position]. Positions beyond `capacity` are
// skipped and left as -1, matching the sparse attention consumer.
struct Hy4IndexerConfig {
    int hidden_size = 6144;
    int q_lora_rank = 2048;
    int num_heads = 32;
    int head_dim = 128;
    int rope_dim = 64;      // leading-none split: nope then rope
    int top_k = 2048;
    int capacity = 0;       // capacity of key_cache
    float norm_eps = 1e-5f; // key LayerNorm uses the model's rms_norm_eps
    bool round_bf16 = true; // legacy HF emulation; GGUF uses FP32 compute/cache
    Dsv4RopeConfig rope;
};

bool kernel_hy4_indexer(
    const Tensor& hidden,
    const Tensor& q_lora,
    const Tensor& wq_b,
    const Tensor& wk,
    const Tensor& weights_projection,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    Tensor& key_cache,
    Tensor& indices,
    int start_pos,
    const Hy4IndexerConfig& config,
    ThreadPool* thread_pool = nullptr);
