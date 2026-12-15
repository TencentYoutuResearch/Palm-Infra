#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct Tensor;
struct Dsv4RopeConfig;
class ThreadPool;

namespace mollm {
class RangeTransport;

struct EngramHashLayout {
    int32_t padding_id;
    std::vector<int32_t> token_map;
    std::vector<uint64_t> multipliers;
    std::vector<uint32_t> moduli;
    size_t heads;
};

// history includes the current token and is ordered oldest to newest.
bool engram_hash(const EngramHashLayout& layout, const int32_t* history,
                 size_t history_size, uint32_t* rows);

// When provided, history_prefixes stores count rows of ngram - 1 mapped IDs.
bool kernel_engram_lookup(const Tensor& tokens, Tensor& history,
                          const Tensor& position, const Tensor& count,
                          const Tensor& codes, const Tensor& scales,
                          const Tensor& token_map, const Tensor& layout,
                          int width, int heads, int ngram, int padding_id, Tensor& output,
                          int32_t* history_prefixes = nullptr);

// One reader per mapped package. The scope drains pending reads on every
// graph exit, including partial execution and failures.
struct EngramIO;
std::shared_ptr<EngramIO> open_engram_io(const std::string& path, const void* base, bool early,
                                         bool batches = false);
void register_engram_table(EngramIO* io, const Tensor& codes, const Tensor& scales,
                           const Tensor& token_map, const Tensor& layout,
                           int width, int heads, int ngram, int padding_id);

class EngramScope {
public:
    explicit EngramScope(EngramIO* io, int token = -1, int position = 0);
    EngramScope(EngramIO* io, const int32_t* tokens, size_t count, int position);
    ~EngramScope();
    // Paired prefill can defer later tables while the MoE stage reads experts.
    void set_expert_busy(bool busy);
    size_t prefetch_hits() const;
    EngramScope(const EngramScope&) = delete;
    EngramScope& operator=(const EngramScope&) = delete;
private:
    EngramIO* io_;
    EngramIO* previous_;
};

bool read_engram_row(RangeTransport& codes, uint64_t codes_offset,
                     RangeTransport& scales, uint64_t scales_offset,
                     size_t rows, size_t width, size_t row, float* output);

// Projection stores one key per HC copy followed by the shared value.
void engram_residual(const float* residual, const float* projection,
                     const float* q_weight, const float* k_weight,
                     size_t copies, size_t width, float epsilon, float* output);

// V4.1 source compressor keeps the pre-RoPE latent for the index-key
// projection. The caller applies the separate KV and index-key transforms.
class V41CompressorState {
public:
    bool configure(size_t width, size_t ratio);

    // Projected rows are consecutive from position. position=0 resets state.
    // Returns one normalized latent per completed group in position order.
    bool append(size_t position, size_t count, const float* kv, const float* scores,
                const float* norm, float epsilon, std::vector<float>& latent);

private:
    size_t width_ = 0, ratio_ = 0, next_position_ = 0;
    std::vector<float> kv_, scores_;
};

bool v41_compress_kv(const Tensor& projected, const Tensor& gates, const Tensor& norm,
                     Tensor& partial, Tensor& cache, Tensor& latent,
                     int position, int tokens, int ratio, float epsilon,
                     const Dsv4RopeConfig& rope);

// A producing index layer supplies new projected keys. Candidate source mode
// publishes a mask, consumer mode reads it, and mode zero ranks all keys.
bool v41_index(const Tensor& query, const Tensor& weights, const Tensor* new_keys,
               Tensor& key_cache, Tensor* candidates, Tensor& output,
               int position, int tokens, int ratio, int heads, int width,
               int candidate_mode, int block_size, int keep_blocks, const Dsv4RopeConfig& rope,
               ThreadPool* thread_pool = nullptr);

struct V41AttentionSources {
    int kv = -1;
    int index = -1;
    int candidate = -1;
};

bool plan_v41_attention(const std::vector<int>& ratios,
                        const std::vector<int>& kv_layers,
                        const std::vector<int>& index_layers,
                        int candidate_layer,
                        std::vector<V41AttentionSources>& sources);

// The newest reachable block is always retained. The mask uses compressed
// position coordinates, before adding the sliding-window offset.
std::vector<uint8_t> v41_candidate_mask(const float* scores, size_t width,
                                        size_t visible, size_t block_size,
                                        size_t keep_blocks);
// Query and key rows already carry RoPE and the indexer's FP4 rounding.
bool v41_index_scores(const float* query, const float* keys, const float* weights,
                      size_t heads, size_t width, size_t visible, float* scores);

std::vector<int32_t> v41_select_index_positions(const float* scores, size_t visible,
                                               size_t top_k, const uint8_t* candidates,
                                               int32_t kv_offset);
}  // namespace mollm
