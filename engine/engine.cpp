#include "engine/engine.h"
#include "kernels/cpu/models/deepseek_v41.h"
#include "engine/logical_prefill.h"
#include "runtime/cuda_host_memory_budget.h"
#include "engine/input_prep.h"
#include "engine/recurrent_checkpoint.h"
#include "engine/mtp_draft_policy.h"
#include "engine/sampler.h"
#include "core/bf16.h"
#include "core/fp16.h"
#include "runtime/host_compute.h"
#include "runtime/trace.h"
#include "kernels/cpu/matmul/gguf_k.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

int metal_ssd_prefill_min_tokens() {
    static int threshold = [] {
        // On M5 Pro the crossover is noisy at 32 tokens because each MoE
        // layer still introduces a GPU→CPU boundary; 64 is consistently on
        // the Metal-favorable side while protecting short interactive prompts.
        constexpr int kDefault = 64;
        const char* value = std::getenv("MOLLM_METAL_SSD_PREFILL_MIN_TOKENS");
        if (!value || !*value) return kDefault;
        char* end = nullptr;
        long parsed = std::strtol(value, &end, 10);
        return end != value && *end == '\0' && parsed >= 1 &&
                       parsed <= INT32_MAX
                   ? static_cast<int>(parsed)
                   : kDefault;
    }();
    return threshold;
}

bool metal_ssd_reload_weights() {
    static bool enabled = [] {
        const char* value = std::getenv("MOLLM_METAL_SSD_RELOAD_WEIGHTS");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void release_pool_tensor(BufferPool& pool, Tensor& t) {
    if (t.data && t.mem_type == MemoryType::POOLED && t.nbytes() > 0) {
        if (t.owner_id != 0 && t.owner_id != pool.id()) {
            std::fprintf(stderr,
                         "release_pool_tensor: owner mismatch for %p (tensor "
                         "owner=%u, pool=%u)\n",
                         t.data, t.owner_id, pool.id());
            assert(false && "release_pool_tensor owner mismatch");
            return;
        }
        pool.release(t.data, t.nbytes());
    }
    t.data = nullptr;
    t.mem_type = MemoryType::NONE;
    t.owner_id = 0;
    t.storage_id = 0;
}

bool is_view_op(OpType op) {
    return op == OpType::PERMUTE || op == OpType::SLICE;
}

void clear_tensor_storage(Tensor& tensor) {
    tensor.data = nullptr;
    tensor.device.buffer = nullptr;
    tensor.device.offset = 0;
    tensor.mem_type = MemoryType::NONE;
    tensor.owner_id = 0;
    tensor.storage_id = 0;
}

std::vector<uint8_t> find_borrowed_views(const Graph& graph) {
    const auto& tensors = graph.runtime.tensors;
    std::vector<uint8_t> borrowed(graph.nodes.size(), 0);

    for (const auto& node : graph.nodes) {
        if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT)
            continue;

        bool is_borrowed = is_view_op(node.op_type);
        if (node.op_type == OpType::RESHAPE && !node.inputs.empty()) {
            is_borrowed =
                tensors[node.id].shares_storage_with(tensors[node.inputs[0]]);
        } else if (node.op_type == OpType::CONTIGUOUS &&
                   !node.inputs.empty()) {
            is_borrowed =
                tensors[node.id].shares_storage_with(tensors[node.inputs[0]]);
        }
        borrowed[node.id] = is_borrowed ? 1 : 0;
    }
    return borrowed;
}

void release_graph_temporaries(Graph& graph, Backend* backend) {
    auto& pool = graph.runtime.pool;
    auto& tensors = graph.runtime.tensors;
    const auto borrowed_view = find_borrowed_views(graph);

    for (auto& node : graph.nodes) {
        if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT)
            continue;
        if (!borrowed_view[node.id])
            continue;
        clear_tensor_storage(tensors[node.id]);
    }

    for (auto& node : graph.nodes) {
        if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT)
            continue;
        if (borrowed_view[node.id])
            continue;
        Tensor& t = tensors[node.id];
        if (t.data && t.mem_type == MemoryType::POOLED && t.nbytes() > 0) {
            if (backend)
                backend->free_output(t, &pool);
            else
                release_pool_tensor(pool, t);
        }
        clear_tensor_storage(t);
    }
}

void clear_graph_borrowed_views(Graph& graph) {
    auto& tensors = graph.runtime.tensors;
    const auto borrowed_view = find_borrowed_views(graph);

    for (auto& node : graph.nodes) {
        if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT)
            continue;
        if (!borrowed_view[node.id])
            continue;
        clear_tensor_storage(tensors[node.id]);
    }
}

void invalidate_workspace_key(ExecContext& ctx) {
    ctx.workspace_shape_valid = false;
    ctx.workspace_runtime_seq_len = -1;
    ctx.workspace_runtime_batch = -1;
    ctx.workspace_static_padded = false;
    ctx.workspace_padded_seq_len = -1;
}

// True when ctx's retained workspace was built for exactly `rows` dynamic
// tokens at the current runtime batch, so its outputs can be reused in place.
bool workspace_key_matches(const ExecContext& ctx, int rows) {
    return ctx.workspace_shape_valid && ctx.workspace_runtime_seq_len == rows &&
        ctx.workspace_runtime_batch == ctx.runtime_batch &&
        !ctx.workspace_static_padded && ctx.workspace_padded_seq_len == -1;
}

// Captured verification keeps owned outputs until shape/phase changes.
// Backend admission also requires its bounded, immutable prefix bank.
class VerifyWorkspaceScope {
public:
    VerifyWorkspaceScope(Graph& graph, ExecContext& ctx, bool enabled, int rows)
        : ctx_(ctx), previous_(ctx.reuse_same_shape_workspace) {
        if (!enabled || !ctx.backend) return;
        const bool reusable = workspace_key_matches(ctx, rows);
        if (!ctx.backend->set_retained_verification(true, reusable)) return;
        entered_ = true;
        if (!reusable) {
            release_graph_temporaries(graph, ctx.backend);
            invalidate_workspace_key(ctx);
            // No materialized or borrowed outputs remain. Seed the key so the
            // first execution also suppresses per-node release queues.
            ctx.workspace_shape_valid = true;
            ctx.workspace_runtime_seq_len = rows;
            ctx.workspace_runtime_batch = ctx.runtime_batch;
            ctx.workspace_static_padded = false;
            ctx.workspace_padded_seq_len = -1;
        }
        ctx.reuse_same_shape_workspace = true;
    }
    ~VerifyWorkspaceScope() {
        ctx_.reuse_same_shape_workspace = previous_;
        if (entered_) ctx_.backend->set_retained_verification(false, false);
    }
    VerifyWorkspaceScope(const VerifyWorkspaceScope&) = delete;
    VerifyWorkspaceScope& operator=(const VerifyWorkspaceScope&) = delete;
    bool entered() const { return entered_; }

private:
    ExecContext& ctx_;
    bool previous_;
    bool entered_ = false;
};

bool prepare_prefill_phase(Graph& graph, ExecContext& ctx) {
    return ctx.backend && ctx.backend->prepare_prefill_phase([&] {
        release_graph_temporaries(graph, ctx.backend);
        invalidate_workspace_key(ctx);
    }, &graph, &ctx);
}

void finish_graph_temporaries(Graph& graph, ExecContext& ctx) {
    if (ctx.reuse_static_workspace || ctx.reuse_same_shape_workspace) {
        clear_graph_borrowed_views(graph);
    } else {
        release_graph_temporaries(graph, ctx.backend);
        invalidate_workspace_key(ctx);
    }
}

Tensor copy_tensor_contiguous(const Tensor& src,
                              std::vector<uint8_t>& storage,
                              Backend* backend) {
    size_t es = src.element_size();
    size_t bytes = (size_t)src.nelements() * es;
    storage.resize(bytes);

    Tensor dst = Tensor::create(src.prec, MemoryType::EXTERNAL, src.shape[0],
                                src.shape[1], src.shape[2], src.shape[3],
                                storage.data());

    if ((!src.data && !src.device.buffer) || bytes == 0)
        return dst;

    if (src.is_contiguous()) {
        if (backend) {
            if (!backend->copy_to_host(src, dst.data, bytes))
                return Tensor();
        } else {
            std::memcpy(dst.data, src.data, bytes);
        }
        return dst;
    }

    std::vector<uint8_t> source_storage(src.view_span_bytes());
    if (backend) {
        if (!backend->copy_to_host(
                src, source_storage.data(), source_storage.size()))
            return Tensor();
    } else {
        std::memcpy(source_storage.data(), src.data, source_storage.size());
    }
    char* dp = static_cast<char*>(dst.data);
    const char* sp_base =
        reinterpret_cast<const char*>(source_storage.data());
    size_t flat = 0;
    for (int64_t i3 = 0; i3 < src.shape[3]; i3++) {
        for (int64_t i2 = 0; i2 < src.shape[2]; i2++) {
            for (int64_t i1 = 0; i1 < src.shape[1]; i1++) {
                const char* sp = sp_base + i1 * src.stride[1] +
                                 i2 * src.stride[2] + i3 * src.stride[3];
                std::memcpy(dp + flat * es, sp, (size_t)src.shape[0] * es);
                flat += (size_t)src.shape[0];
            }
        }
    }
    return dst;
}

// A retained output may be wider than the ordinary lm_head hidden state.
bool copy_declared_mtp_state(Graph& graph, Backend* backend, int tokens,
                             std::vector<uint8_t>& storage, Tensor& result) {
    result = Tensor{};
    const auto found = graph.metadata.find("mtp_state_output_node");
    if (found == graph.metadata.end()) return true;
    uint32_t id = 0;
    const auto& value = found->second;
    auto parsed = std::from_chars(value.data(), value.data() + value.size(), id);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        id >= graph.runtime.tensors.size() ||
        std::find(graph.graph_outputs.begin(), graph.graph_outputs.end(), id) ==
            graph.graph_outputs.end()) {
        fprintf(stderr, "MTP: invalid retained-state output metadata\n");
        return false;
    }
    const Tensor& state = graph.runtime.tensors[id];
    if ((!state.data && !state.device.buffer) || state.prec != Precision::FP32 ||
        state.shape[0] <= 0 || state.shape[1] < tokens ||
        state.shape[2] != 1 || state.shape[3] != 1) {
        fprintf(stderr, "MTP: invalid retained-state tensor\n");
        return false;
    }
    Tensor real_state = state;
    real_state.shape[1] = tokens;
    result = copy_tensor_contiguous(real_state, storage, backend);
    return result.data != nullptr;
}

bool copy_dspark_target_state(Graph& graph, Backend* backend, int tokens, int hidden,
                             std::vector<float>& storage, Tensor& result) {
    result = {};
    const auto positions = graph.metadata.find("dspark_target_state_nodes");
    const auto multiplicity = graph.metadata.find("dspark_target_state_copies");
    if (positions == graph.metadata.end() || multiplicity == graph.metadata.end()) {
        std::fprintf(stderr, "DSpark: target graph does not expose the draft inputs\n");
        return false;
    }
    const auto parse = [](std::string_view text, unsigned& value) {
        const auto* end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, value);
        return parsed.ec == std::errc{} && parsed.ptr == end;
    };
    unsigned copies;
    if (tokens <= 0 || hidden <= 0 || !parse(multiplicity->second, copies) || !copies)
        return false;
    std::vector<Tensor> residuals;
    const size_t residual_width = size_t(hidden) * copies;
    std::string_view list = positions->second;
    for (;;) {
        const auto separator = list.find(',');
        unsigned id;
        if (!parse(list.substr(0, separator), id) || id >= graph.runtime.tensors.size() ||
            std::find(graph.graph_outputs.begin(), graph.graph_outputs.end(), id) == graph.graph_outputs.end())
            return false;
        const Tensor& residual = graph.runtime.tensors[id];
        if (residual.prec != Precision::FP32 || residual.shape[0] != int64_t(residual_width) ||
            residual.shape[1] < tokens || residual.shape[2] != 1 || residual.shape[3] != 1)
            return false;
        residuals.push_back(residual);
        if (separator == std::string_view::npos) break;
        list.remove_prefix(separator + 1);
    }
    const size_t layer_stride = size_t(hidden) * residuals.size();
    storage.resize(size_t(tokens) * layer_stride);
    const auto device_read = backend
        ? backend->read_hc_means(residuals, tokens, hidden, copies, storage.data()) : std::nullopt;
    if (device_read) {
        if (!*device_read) return false;
    } else {
        std::vector<uint8_t> raw;
        for (size_t layer = 0; layer < residuals.size(); ++layer) {
            Tensor residual = residuals[layer];
            residual.shape[1] = tokens;
            const Tensor copied = copy_tensor_contiguous(residual, raw, backend);
            if (!copied.data) return false;
            for (int token = 0; token < tokens; ++token) {
                const float* src = copied.ptr<float>() + size_t(token) * residual_width;
                float* dst = storage.data() + size_t(token) * layer_stride + layer * hidden;
                for (int channel = 0; channel < hidden; ++channel) {
                    float sum = 0.f;
                    for (unsigned copy = 0; copy < copies; ++copy)
                        sum += src[size_t(copy) * hidden + channel];
                    dst[channel] = mollm_round_to_bf16(sum / float(copies));
                }
            }
        }
    }
    result = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                            int64_t(layer_stride), tokens, 1, 1, storage.data());
    return true;
}

} // namespace

void LLMEngine::set_profile_enabled(bool enabled) {
    exec_ctx_prefill_.profile_enabled = enabled;
    exec_ctx_decode_.profile_enabled = enabled;
    exec_ctx_mtp_.profile_enabled = enabled;
}

void LLMEngine::reset_profiles() {
    reset_profile_stats(exec_ctx_prefill_);
    reset_profile_stats(exec_ctx_decode_);
    reset_profile_stats(exec_ctx_mtp_);
}

Backend* LLMEngine::persistent_backend() const {
    return accelerator_backend_
        ? static_cast<Backend*>(accelerator_backend_.get())
        : exec_ctx_prefill_.backend;
}

bool LLMEngine::set_cache_lengths(
    std::vector<CachePair>& caches, uint64_t length) {
    Backend* backend = persistent_backend();
    if (!backend)
        return false;
    for (auto& cache : caches) {
        for (Tensor* tensor : {cache.k, cache.v, cache.latent}) {
            if (tensor && !backend->copy_from_host(
                    &length, *tensor, sizeof(length),
                    offsetof(CacheMetadata, current_seq_len)))
                return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// reset
// ---------------------------------------------------------------------------

void LLMEngine::reset() {
    // A failed workspace release must not leave KV lengths or recurrent state
    // from the previous request behind; report it and reset the rest anyway.
    if (exec_ctx_prefill_.backend &&
        !exec_ctx_prefill_.backend->release_verification_workspaces(graph_prefill_, exec_ctx_prefill_))
        std::fprintf(stderr, "Engine: failed to release verification workspaces\n");

    release_graph_temporaries(graph_decode_, exec_ctx_decode_.backend);
    invalidate_workspace_key(exec_ctx_decode_);
    release_graph_temporaries(graph_mtp_, exec_ctx_mtp_.backend);
    invalidate_workspace_key(exec_ctx_mtp_);
    clear_graph_borrowed_views(graph_prefill_);
    past_len_ = 0;
    mtp_past_len_ = 0;
    mtp_stats_ = MtpStats{};
    target_mtp_state_ = Tensor{};
    draft_mtp_state_ = Tensor{};
    std::fill(mtp_pending_hidden_.begin(), mtp_pending_hidden_.end(), 0.0f);
    rope_position_delta_ = 0;
    multimodal_position_ids_.clear();
    active_vision_ = nullptr;
    active_image_token_id_ = -1;
    active_vision_cursor_ = 0;
    sampler_.reset();
    // KV cache: only clear metadata header (current_seq_len = 0).
    // GDN state: zero the entire recurrent state buffer (it's small, ~256KB
    // per layer, and GDN reads stale state without causal mask protection).
    // GDN conv state: also zero (short conv uses conv_state for continuity).
    Backend* backend = persistent_backend();
    bool storage_reset = backend
        ? set_cache_lengths(caches_, 0) && set_cache_lengths(mtp_caches_, 0)
        : caches_.empty() && mtp_caches_.empty() && auxiliary_states_.empty() && mtp_auxiliary_states_.empty();
    for (auto& cp : caches_) {
        if (cp.gdn_state) {
            size_t sz = (size_t)cp.gdn_v_dim * cp.gdn_k_dim * cp.gdn_num_heads *
                        sizeof(float);
            if (!backend || !backend->zero_tensor(*cp.gdn_state, sz))
                storage_reset = false;
        }
        if (cp.gdn_conv) {
            size_t sz = (size_t)cp.gdn_conv_groups * (cp.gdn_conv_kernel - 1) *
                        sizeof(float);
            if (!backend || !backend->zero_tensor(*cp.gdn_conv, sz))
                storage_reset = false;
        }
        for (Tensor* state : {
                 cp.rwkv_state, cp.rwkv_att_shift, cp.rwkv_ffn_shift}) {
            if (state &&
                (!backend || !backend->zero_tensor(*state, state->nbytes())))
                storage_reset = false;
        }
    }
    for (const auto* states : {&auxiliary_states_, &mtp_auxiliary_states_}) {
        for (const auto& entry : *states) {
            Tensor* state = entry.second;
            if (state && state->data &&
                (!backend || !backend->zero_tensor(*state, state->nbytes())))
                storage_reset = false;
        }
    }
    if (!storage_reset)
        std::fprintf(stderr, "Engine: failed to reset persistent state\n");
}

// ---------------------------------------------------------------------------
// embed
// ---------------------------------------------------------------------------

Tensor LLMEngine::embed(const std::vector<int>& token_ids, int pad_to) {
    int n = (int)token_ids.size();
    int seq_len = (pad_to > n) ? pad_to : n;

    if (embed_weight_ && embed_weight_->data) {
        int vocab_size = (int)embed_weight_->shape[0];
        int hidden_dim = (int)embed_weight_->shape[1];

        // Allocate from the prefill graph's pool so the buffer is tracked and
        // reused. Previously this used `new float[]` with MemoryType::OWNED,
        // but Tensor has no destructor — the buffer leaked every call.
        size_t nbytes = (size_t)hidden_dim * seq_len * sizeof(float);
        void* buf = graph_prefill_.runtime.pool.acquire(nbytes);
        Tensor t = Tensor::create(Precision::FP32, MemoryType::POOLED,
                                  hidden_dim, seq_len, 1, 1, buf);
        t.owner_id = graph_prefill_.runtime.pool.id();
        t.storage_id = graph_prefill_.runtime.pool.storage_id(buf);
        // Zero-init so padding positions (if any) are well-defined zeros.
        std::memset(t.data, 0, nbytes);

        if (embed_weight_->prec == Precision::GGUF_Q4_K ||
            embed_weight_->prec == Precision::GGUF_Q5_K ||
            embed_weight_->prec == Precision::GGUF_Q6_K ||
            embed_weight_->prec == Precision::GGUF_Q8_0) {
            const size_t block_bytes = gguf_k_block_bytes(embed_weight_->prec);
            const size_t block_values = gguf_k_block_values(embed_weight_->prec);
            const size_t row_bytes = size_t(hidden_dim / block_values) * block_bytes;
            const auto* encoded = static_cast<const uint8_t*>(embed_weight_->data);
            for (int s = 0; s < n; ++s) {
                int tid = token_ids[s];
                if (tid < 0 || tid >= vocab_size) tid = 0;
                float* dst = t.ptr<float>() + s * hidden_dim;
                const uint8_t* row = encoded + size_t(tid) * row_bytes;
                for (size_t b = 0; b < size_t(hidden_dim) / block_values; ++b)
                    gguf_k_dequantize_block(embed_weight_->prec,
                                            row + b * block_bytes,
                                            dst + b * block_values);
            }
        } else if (embed_weight_->prec == Precision::FP16) {
            // Row-major FP16 — simple direct access
            const __fp16* embed_data =
                reinterpret_cast<const __fp16*>(embed_weight_->data);
            for (int s = 0; s < n; s++) {
                int tid = token_ids[s];
                if (tid < 0 || tid >= vocab_size)
                    tid = 0;
                float* dst = t.ptr<float>() + s * hidden_dim;
                if (embed_weight_->bf16_values) {
                    const auto* bits = reinterpret_cast<const uint16_t*>(embed_weight_->data) +
                                       static_cast<size_t>(tid) * hidden_dim;
                    for (int d = 0; d < hidden_dim; d++) {
                        const uint32_t widened = static_cast<uint32_t>(bits[d]) << 16;
                        std::memcpy(dst + d, &widened, sizeof(float));
                    }
                    continue;
                }
                for (int d = 0; d < hidden_dim; d++) {
                    dst[d] = (float)embed_data[tid * hidden_dim + d];
                }
            }
        } else {
            // Row-major FP32
            const float* embed_data = embed_weight_->ptr<float>();
            for (int s = 0; s < n; s++) {
                int tid = token_ids[s];
                if (tid < 0 || tid >= vocab_size)
                    tid = 0;
                float* dst = t.ptr<float>() + s * hidden_dim;
                for (int d = 0; d < hidden_dim; d++) {
                    dst[d] = embed_data[tid * hidden_dim + d];
                }
            }
        }
        if (active_vision_) {
            if (active_vision_->hidden_size != hidden_dim) {
                fprintf(stderr,
                        "embed: vision hidden size %d does not match text "
                        "hidden size %d\n",
                        active_vision_->hidden_size, hidden_dim);
            } else {
                for (int s = 0; s < n; ++s) {
                    if (token_ids[s] != active_image_token_id_) continue;
                    if (active_vision_cursor_ >= active_vision_->tokens) {
                        fprintf(stderr,
                                "embed: more image placeholder tokens than "
                                "vision embeddings\n");
                        break;
                    }
                    const float* src =
                        active_vision_->values.data() +
                        static_cast<size_t>(active_vision_cursor_) * hidden_dim;
                    std::memcpy(t.ptr<float>() +
                                    static_cast<size_t>(s) * hidden_dim,
                                src,
                                static_cast<size_t>(hidden_dim) *
                                    sizeof(float));
                    ++active_vision_cursor_;
                }
            }
        }
        return t;
    }

    int hidden_dim = 2048;
    void* buf = graph_prefill_.runtime.pool.acquire(hidden_dim * seq_len *
                                                    sizeof(float));
    Tensor t = Tensor::create(Precision::FP32, MemoryType::POOLED, hidden_dim,
                              seq_len, 1, 1, buf);
    t.owner_id = graph_prefill_.runtime.pool.id();
    t.storage_id = graph_prefill_.runtime.pool.storage_id(buf);
    std::memset(t.data, 0, t.nbytes());
    return t;
}

// ---------------------------------------------------------------------------
// run_lmhead
// ---------------------------------------------------------------------------

int LLMEngine::run_lmhead(const Tensor& hidden, int n_tokens,
                          bool finish_accelerator_graph) {
    if (!lm_head_weight_ || !lm_head_weight_->data)
        return 0;

    int vocab_size = (int)lm_head_weight_->shape[0];
    int hidden_dim = (int)lm_head_weight_->shape[1];
    int seq_len = (int)hidden.shape[1];

    // Read the last real token, not necessarily the last position
    // (which may be padded when graph seq_len > n_tokens).
    int last_pos =
        (n_tokens > 0 && n_tokens <= seq_len) ? n_tokens - 1 : seq_len - 1;

    // hidden is [hidden_dim, seq_len], we want [hidden_dim, 1] for matmul
    // lm_head_weight is [vocab_size, hidden_dim] — we use it as weight B
    // output will be [vocab_size, 1] — we take argmax

    if (finish_accelerator_graph && sampler_.uses_plain_argmax() &&
        accelerator_backend_->supports_lm_head_argmax(*lm_head_weight_)) {
        const int token =
            accelerator_backend_->lm_head_argmax_device_and_end_graph(
                hidden, static_cast<size_t>(last_pos) * hidden_dim,
                *lm_head_weight_, vocab_size, hidden_dim);
        return accelerator_backend_->dispatch_failed() ? -1 : token;
    }

    // Create a view of the last hidden row as A: [hidden_dim, 1]
    Tensor A = hidden;
    A.shape[1] = 1;
    A.data = static_cast<char*>(hidden.data) +
             last_pos * hidden_dim * sizeof(float);
    A.compute_strides();

    // Output: [vocab_size, 1]
    void* c_buf =
        graph_prefill_.runtime.pool.acquire(vocab_size * sizeof(float));
    Tensor C = Tensor::create(Precision::FP32, MemoryType::POOLED, vocab_size,
                              1, 1, 1, c_buf);
    C.owner_id = graph_prefill_.runtime.pool.id();
    C.storage_id = graph_prefill_.runtime.pool.storage_id(c_buf);

    if (finish_accelerator_graph) {
        assert(accelerator_backend_ && hidden.device.buffer &&
               lm_head_weight_->device.buffer);
        accelerator_backend_->lm_head_gemv_device_and_end_graph(
                hidden, (size_t)last_pos*(size_t)hidden_dim,
                *lm_head_weight_, C.ptr<float>(), vocab_size, hidden_dim);
    } else if (accelerator_backend_ &&
               accelerator_backend_->supports_lm_head(*lm_head_weight_)) {
        std::vector<float> host_activation;
        const float* activation = A.ptr<float>();
        if (hidden.device.buffer) {
            host_activation.resize(static_cast<size_t>(hidden_dim));
            if (!accelerator_backend_->copy_to_host(
                    hidden, host_activation.data(),
                    host_activation.size() * sizeof(float),
                    static_cast<size_t>(last_pos) * hidden_dim *
                        sizeof(float))) {
                release_pool_tensor(graph_prefill_.runtime.pool, C);
                return -1;
            }
            activation = host_activation.data();
        }
        accelerator_backend_->lm_head_gemv(
            activation, *lm_head_weight_, C.ptr<float>(), vocab_size,
            hidden_dim);
    } else {
        host_matmul_fp32(A, *lm_head_weight_, C,
                           exec_ctx_decode_.thread_pool, lm_head_fp32_acc_);
    }

    if (accelerator_backend_ && accelerator_backend_->dispatch_failed()) {
        release_pool_tensor(graph_prefill_.runtime.pool, C);
        return -1;
    }

    float* scores = C.ptr<float>();
    int token = 0;
    {
        // Keep sampling separate from the enclosing decode span.  In a Chrome
        // trace this forms a clear token boundary: decode N -> sampler ->
        // decode N+1.
        mollm_trace::ScopedEvent trace_sampler("inference", "sampler", {},
                                               "rail_response");
        token = sampler_.sample(scores, vocab_size);
    }

    release_pool_tensor(graph_prefill_.runtime.pool, C);

    return token;
}

std::vector<float> LLMEngine::run_lmhead_raw(const Tensor& hidden, int n_tokens,
                                             bool all_positions) {
    if (!lm_head_weight_ || !lm_head_weight_->data)
        return {};

    int vocab_size = (int)lm_head_weight_->shape[0];
    int hidden_dim = (int)lm_head_weight_->shape[1];
    int seq_len = (int)hidden.shape[1];

    int n_pos = all_positions ? n_tokens : 1;
    std::vector<float> logits(n_pos * vocab_size);

    // Speculative verification needs logits for every position in a tiny
    // incremental-prefill batch.  Submit one shared-weight small-M W4
    // projection instead of M standalone GEMVs (and M command-buffer waits).
    if (all_positions && n_pos >= 2 && n_pos <= 4 && hidden.is_contiguous() &&
        cfg_.device == Device::METAL && accelerator_backend_ &&
        accelerator_backend_->supports_lm_head_small_batch(
            *lm_head_weight_)) {
        if (accelerator_backend_->lm_head_small_batch(
                static_cast<const float*>(hidden.data), *lm_head_weight_,
                logits.data(), n_pos, vocab_size, hidden_dim))
            return logits;
    }

    for (int p = 0; p < n_pos; p++) {
        int pos = all_positions
                      ? p
                      : ((n_tokens > 0 && n_tokens <= seq_len) ? n_tokens - 1
                                                               : seq_len - 1);

        Tensor A = hidden;
        A.shape[1] = 1;
        A.data =
            static_cast<char*>(hidden.data) + pos * hidden_dim * sizeof(float);
        A.compute_strides();

        Tensor C =
            Tensor::create(Precision::FP32, MemoryType::EXTERNAL, vocab_size, 1,
                           1, 1, logits.data() + p * vocab_size);

        if (accelerator_backend_ &&
            accelerator_backend_->supports_lm_head(*lm_head_weight_)) {
            std::vector<float> host_activation;
            const float* activation = A.ptr<float>();
            if (hidden.device.buffer) {
                host_activation.resize(static_cast<size_t>(hidden_dim));
                if (!accelerator_backend_->copy_to_host(
                        hidden, host_activation.data(),
                        host_activation.size() * sizeof(float),
                        static_cast<size_t>(pos) * hidden_dim *
                            sizeof(float)))
                    return {};
                activation = host_activation.data();
            }
            accelerator_backend_->lm_head_gemv(
                activation, *lm_head_weight_, C.ptr<float>(), vocab_size,
                hidden_dim);
        } else {
            host_matmul_fp32(A, *lm_head_weight_, C,
                               exec_ctx_decode_.thread_pool, lm_head_fp32_acc_);
        }
    }

    return logits;
}

// ---------------------------------------------------------------------------
// rope / mask helpers
// ---------------------------------------------------------------------------

Tensor LLMEngine::build_causal_mask(int seq_len, int past_len,
                                    bool initialize) {
    int total = past_len + seq_len;
    void* buf =
        graph_prefill_.runtime.pool.acquire(total * seq_len * sizeof(float));
    Tensor mask = Tensor::create(Precision::FP32, MemoryType::POOLED, total,
                                 seq_len, 1, 1, buf);
    mask.owner_id = graph_prefill_.runtime.pool.id();
    mask.storage_id = graph_prefill_.runtime.pool.storage_id(buf);
    if (initialize)
        mollm::detail::fill_causal_mask(mask.ptr<float>(), seq_len, past_len);
    return mask;
}

void LLMEngine::generate_rope_cache(int seq_len, int start_pos, Tensor& cos,
                                    Tensor& sin) {
    int half = cfg_.rope_dim / 2;

    void* cb =
        graph_prefill_.runtime.pool.acquire(half * seq_len * sizeof(float));
    void* sb =
        graph_prefill_.runtime.pool.acquire(half * seq_len * sizeof(float));
    cos = Tensor::create(Precision::FP32, MemoryType::POOLED, half, seq_len, 1,
                         1, cb);
    sin = Tensor::create(Precision::FP32, MemoryType::POOLED, half, seq_len, 1,
                         1, sb);
    cos.owner_id = graph_prefill_.runtime.pool.id();
    sin.owner_id = graph_prefill_.runtime.pool.id();
    cos.storage_id = graph_prefill_.runtime.pool.storage_id(cb);
    sin.storage_id = graph_prefill_.runtime.pool.storage_id(sb);

    mollm::detail::fill_rope_cache(
        cos.ptr<float>(), sin.ptr<float>(), seq_len,
        start_pos + rope_position_delta_, cfg_.rope_dim, cfg_.rope_theta);
}

// ---------------------------------------------------------------------------
// run_graph — feed inputs and execute a graph
// ---------------------------------------------------------------------------

Tensor LLMEngine::run_graph(Graph& graph, ExecContext& exec_ctx,
                            const Tensor& hidden, const Tensor& mask,
                            const Tensor& cos, const Tensor& sin,
                            const Tensor* token_ids,
                            bool defer_accelerator_end,
                            const Tensor* target_hidden,
                            int position,
                            int stop_after_node_index) {
    if (expert_cache_)
        expert_cache_->begin_forward_pass(exec_ctx.moe_cross_layer_prefetch);
    auto& tensors = graph.runtime.tensors;
    int32_t graph_position = static_cast<int32_t>(
        position >= 0 ? position : past_len_);
    Tensor position_tensor = Tensor::create(
        Precision::INT32, MemoryType::EXTERNAL,
        1, 1, 1, 1, &graph_position);
    int32_t graph_n_tokens = exec_ctx.runtime_seq_len > 0
        ? static_cast<int32_t>(exec_ctx.runtime_seq_len)
        : static_cast<int32_t>(hidden.shape[1]);
    const bool lookup = engram_io_ && (&graph == &graph_decode_ || &graph == &graph_prefill_) &&
        token_ids && token_ids->prec == Precision::INT32 && token_ids->data &&
        graph_n_tokens > 0 && graph_n_tokens <= token_ids->nelements();
    mollm::EngramScope engram(engram_io_.get(), lookup ? token_ids->ptr<int32_t>() : nullptr,
                              graph_n_tokens, graph_position);
    Tensor n_tokens_tensor = Tensor::create(
        Precision::INT32, MemoryType::EXTERNAL,
        1, 1, 1, 1, &graph_n_tokens);

    // Feed graph inputs by borrowing the caller-owned/helper tensors directly.
    // hidden/mask/cos/sin lifetime is managed by the caller; cache/state INPUTs
    // point at engine persistent storage and are set up at load time.
    for (auto& node : graph.nodes) {
        if (node.op_type != OpType::INPUT)
            continue;
        if (node.params.str.empty())
            continue;

        const std::string& name = node.params.str[0];
        Tensor* t = &tensors[node.id];

        bool is_boundary = false;
        if (name == "hidden") {
            *t = hidden;
            is_boundary = true;
        } else if (name == "target_hidden" && target_hidden) {
            *t = *target_hidden;
            is_boundary = true;
        } else if (name == "mask") {
            *t = mask;
            is_boundary = true;
        } else if (name == "cos") {
            *t = cos;
            is_boundary = true;
        } else if (name == "sin") {
            *t = sin;
            is_boundary = true;
        } else if (name == "token_ids" && token_ids) {
            *t = *token_ids;
            is_boundary = true;
        } else if (name == "position") {
            *t = position_tensor;
            is_boundary = true;
        } else if (name == "n_tokens") {
            *t = n_tokens_tensor;
            is_boundary = true;
        }
        // cache_k/cache_v/gdn state are persistent INPUT tensors.

        // Boundary inputs are produced on the host (embed/rope/mask); upload
        // their bytes into a device buffer so GPU kernels can read them.
        // Cache/state INPUTs are already device-resident (allocate_caches).
        if (accelerator_backend_ &&
            exec_ctx.backend == accelerator_backend_.get() &&
            is_boundary && t->data) {
            accelerator_backend_->upload_input(
                *t, name, t->data, t->nbytes());
        }
    }

    if (accelerator_backend_ &&
        exec_ctx.backend == accelerator_backend_.get())
        accelerator_backend_->begin_graph();
    execute_graph(exec_ctx, stop_after_node_index);
    if (accelerator_backend_ &&
        exec_ctx.backend == accelerator_backend_.get() &&
        !defer_accelerator_end)
        accelerator_backend_->end_graph();

    if (exec_ctx.backend->dispatch_failed())
        exec_ctx.execution_failed = true;

    if (exec_ctx.execution_failed)
        return Tensor();

    if (stop_after_node_index >= 0 &&
        stop_after_node_index < static_cast<int>(graph.nodes.size())) {
        return tensors[graph.nodes[stop_after_node_index].id];
    }
    if (!graph.graph_outputs.empty()) {
        uint32_t out_id = graph.graph_outputs.back();
        return tensors[out_id];
    }

    fprintf(stderr, "Engine: no graph output found\n");
    return Tensor();
}

void LLMEngine::set_cache_length(std::vector<CachePair>& caches, int length) {
    if (!set_cache_lengths(caches, static_cast<uint64_t>(length)))
        std::fprintf(stderr, "Engine: failed to update cache length\n");
}

Tensor LLMEngine::run_mtp_tokens(const std::vector<int>& token_ids,
                                  const Tensor& target_hidden,
                                  int position,
                                  int* draft_token, float* draft_probability) {
    Tensor output;
    if (!execute_mtp_tokens(token_ids, target_hidden, position, false,
                            &output, draft_token, draft_probability))
        return Tensor();
    return output;
}

bool LLMEngine::update_mtp_cache(const std::vector<int>& token_ids,
                                  const Tensor& target_hidden,
                                  int position) {
    return execute_mtp_tokens(token_ids, target_hidden, position, true,
                              nullptr, nullptr);
}

bool LLMEngine::execute_mtp_tokens(
    const std::vector<int>& token_ids, const Tensor& target_hidden,
    int position, bool cache_only, Tensor* hidden_output,
    int* draft_token, float* draft_probability) {
    if (draft_probability) *draft_probability = -1.0f;
    if (!has_mtp() || token_ids.empty() || !target_hidden.data ||
        target_hidden.shape[1] != static_cast<int64_t>(token_ids.size())) {
        return false;
    }
    for (const auto& node : graph_mtp_.nodes) {
        if (node.op_type == OpType::INPUT && !node.params.str.empty() &&
            node.params.str[0] == "target_hidden" &&
            (target_hidden.prec != Precision::FP32 ||
             target_hidden.shape[0] != node.out_shape[0] ||
             target_hidden.shape[2] != 1 || target_hidden.shape[3] != 1)) {
            fprintf(stderr, "MTP: target state does not match draft input width\n");
            return false;
        }
    }
    if (draft_token)
        *draft_token = -1;

    int stop_after_node_index = -1;
    if (cache_only) {
        for (size_t i = 0; i < graph_mtp_.nodes.size(); ++i) {
            if (graph_mtp_.nodes[i].op_type == OpType::SDPA ||
                graph_mtp_.nodes[i].op_type == OpType::QSA_SDPA) {
                stop_after_node_index = static_cast<int>(i);
                break;
            }
        }
        if (stop_after_node_index < 0)
            return false;
    }

    const int n = static_cast<int>(token_ids.size());
    exec_ctx_mtp_.runtime_seq_len = n;
    exec_ctx_mtp_.static_padded = false;
    exec_ctx_mtp_.padded_seq_len = -1;
    inject_runtime_shapes(exec_ctx_mtp_);

    Tensor token_hidden = embed(token_ids);
    token_hidden.shape[1] = n;
    token_hidden.compute_strides();
    Tensor cos, sin;
    generate_rope_cache(n, position, cos, sin);
    Tensor mask = build_causal_mask(n, position);
    set_cache_length(mtp_caches_, position);

    // Draft heads only propose tokens; target verification stays exact, so
    // accelerators may pick the draft token on device.
    const bool fuse_accelerator_lm_head =
        !cache_only && draft_token &&
        (cfg_.device == Device::METAL || cfg_.device == Device::CUDA) && accelerator_backend_ &&
        exec_ctx_mtp_.backend == accelerator_backend_.get() &&
        lm_head_weight_ &&
        accelerator_backend_->supports_lm_head_argmax(*lm_head_weight_);
    Tensor* device_hidden_copy = nullptr;
    if (fuse_accelerator_lm_head) {
        const int hidden = static_cast<int>(lm_head_weight_->shape[1]);
        if (!mtp_draft_hidden_device_.device.buffer) {
            mtp_draft_hidden_device_ = Tensor::create(
                Precision::FP32, MemoryType::EXTERNAL,
                hidden, 1, 1, 1, nullptr);
            accelerator_backend_->alloc_persistent(
                mtp_draft_hidden_device_,
                static_cast<size_t>(hidden) * sizeof(float));
        }
        device_hidden_copy = &mtp_draft_hidden_device_;
    }
    struct AttentionCacheScope {
        Backend* backend=nullptr;
        ~AttentionCacheScope() { if(backend)backend->set_attention_cache_only(false); }
    } cache_scope;
    if(cache_only && exec_ctx_mtp_.backend->set_attention_cache_only(true))
        cache_scope.backend=exec_ctx_mtp_.backend;
    Tensor out = run_graph(
        graph_mtp_, exec_ctx_mtp_, token_hidden, mask, cos, sin,
        nullptr, fuse_accelerator_lm_head, &target_hidden, position,
        stop_after_node_index);

    if (fuse_accelerator_lm_head) {
        if (out.data && out.device.buffer) {
            const int vocab = static_cast<int>(lm_head_weight_->shape[0]);
            const int hidden = static_cast<int>(lm_head_weight_->shape[1]);
            // Keep projection and top-1 in the graph command stream.  MTP uses
            // greedy top-k=1 drafts, so copying the full vocabulary to CPU
            // would add a host transfer, allocation, and scan every depth.
            *draft_token =
                accelerator_backend_->lm_head_draft_argmax_device_and_end_graph(
                out, static_cast<size_t>(n - 1) * hidden,
                *lm_head_weight_, vocab, hidden, 0, device_hidden_copy, draft_probability);
        } else {
            // run_graph() deliberately left the accelerator graph open for the
            // fused tail; close it even on a malformed/failed graph output.
            accelerator_backend_->end_graph();
        }
    }
    Tensor copied;
    bool retained_state_ok = true;
    if (!cache_only && out.data &&
        !exec_ctx_mtp_.backend->dispatch_failed()) {
        retained_state_ok = copy_declared_mtp_state(
                graph_mtp_, exec_ctx_mtp_.backend, n,
                draft_mtp_state_copy_, draft_mtp_state_);
        if (fuse_accelerator_lm_head && device_hidden_copy &&
            device_hidden_copy->device.buffer)
            copied = *device_hidden_copy;
        else
            copied = copy_tensor_contiguous(
                out, mtp_hidden_output_copy_, exec_ctx_mtp_.backend);
    }
    const bool succeeded = out.data && retained_state_ok &&
        !exec_ctx_mtp_.backend->dispatch_failed() &&
        (cache_only || copied.data);

    release_pool_tensor(graph_prefill_.runtime.pool, token_hidden);
    release_pool_tensor(graph_prefill_.runtime.pool, mask);
    release_pool_tensor(graph_prefill_.runtime.pool, cos);
    release_pool_tensor(graph_prefill_.runtime.pool, sin);
    finish_graph_temporaries(graph_mtp_, exec_ctx_mtp_);
    if (!succeeded)
        return false;

    mtp_past_len_ = position + n;
    set_cache_length(mtp_caches_, mtp_past_len_);
    if (hidden_output)
        *hidden_output = copied;
    return true;
}

bool LLMEngine::sync_mtp(const std::vector<int>& token_ids,
                          const Tensor& verified_hidden, int position,
                          int preserved_prefix) {
    if (!has_mtp() || cfg_.mtp_draft_tokens <= 0)
        return true;
    mollm_trace::ScopedEvent trace_sync("inference", "mtp.sync");
    const int n = static_cast<int>(token_ids.size());
    if (n <= 0 || preserved_prefix < 0 || preserved_prefix > n ||
        !verified_hidden.data ||
        verified_hidden.prec != Precision::FP32 ||
        verified_hidden.shape[0] <= 0 || verified_hidden.shape[1] < n) {
        return false;
    }

    const int hidden = static_cast<int>(verified_hidden.shape[0]);
    if (mtp_pending_hidden_.empty())
        mtp_pending_hidden_.assign(static_cast<size_t>(hidden), 0.0f);
    if (static_cast<int>(mtp_pending_hidden_.size()) != hidden)
        return false;

    // The trained NextN stream is shifted left relative to the target:
    //
    //   MTP position t = (embedding of target token t + 1, target hidden t)
    //
    // There is therefore no MTP entry for the target's first token, and the
    // MTP cache is always one position shorter than the verified target
    // prefix. Do not insert a synthetic (token 0, zero hidden) KV entry: that
    // pair was not present during MTP training.
    int first_index = preserved_prefix;
    if (position + first_index == 0)
        ++first_index;
    const int remaining = n - first_index;
    const int resume_position = std::max(0, position + first_index - 1);

    // Drafting may have written a longer tail. The first drafted input uses
    // the exact pending target hidden state, so callers may preserve that KV
    // entry and overwrite only the recursively predicted suffix. QSA raw
    // rows and completed pools follow the same causal length: future groups
    // are invisible and are rebuilt when their completion is reached again.
    if (preserved_prefix > 0 && mtp_past_len_ < resume_position)
        return false;
    mtp_past_len_ = resume_position;
    set_cache_length(mtp_caches_, resume_position);

    if (remaining > 0) {
        std::vector<int> suffix(
            token_ids.begin() + first_index, token_ids.end());
        std::vector<float> shifted(
            static_cast<size_t>(hidden) * remaining);
        for (int j = 0; j < remaining; ++j) {
            const int original_index = first_index + j;
            float* destination = shifted.data() +
                static_cast<size_t>(j) * hidden;
            if (original_index == 0) {
                std::copy(mtp_pending_hidden_.begin(),
                          mtp_pending_hidden_.end(), destination);
            } else {
                const float* source =
                    static_cast<const float*>(verified_hidden.data) +
                    static_cast<size_t>(original_index - 1) * hidden;
                std::copy(source, source + hidden, destination);
            }
        }
        Tensor shifted_tensor = Tensor::create(
            Precision::FP32, MemoryType::EXTERNAL,
            hidden, remaining, 1, 1, shifted.data());
        if (!update_mtp_cache(suffix, shifted_tensor, resume_position))
            return false;
    }

    const float* last = static_cast<const float*>(verified_hidden.data) +
                        static_cast<size_t>(n - 1) * hidden;
    std::copy(last, last + hidden, mtp_pending_hidden_.begin());
    return true;
}

// ---------------------------------------------------------------------------
// prefill / decode
// ---------------------------------------------------------------------------

void LLMEngine::prepare_accelerator_prefill_weights() {
    if (!expert_cache_ || !accelerator_backend_ ||
        !accelerator_backend_->supports_expert_prefill_switching() ||
        exec_ctx_prefill_.backend != accelerator_backend_.get())
        return;
    if (accelerator_backend_->has_weight_copies()) return;

    for (auto& node : graph_prefill_.nodes) {
        if (node.op_type != OpType::CONSTANT || node.params.str.empty())
            continue;
        Tensor& t = graph_prefill_.runtime.tensors[node.id];
        // SSD expert aggregates deliberately have no resident source pointer.
        if (!t.rowmajor_data) continue;
        // CPU fallback kernels may use a packed/interleaved t.data. Temporarily
        // expose the original mmap bytes only while recreating the Metal copy.
        void* cpu_data = t.data;
        t.data = const_cast<void*>(t.rowmajor_data);
        t.device.buffer = nullptr;
        t.device.offset = 0;
        accelerator_backend_->wrap_weight(t);
        t.data = cpu_data;
        const bool aggregate_expert =
            mollm::detail::is_routed_expert_aggregate_ref(
                node.params.str[0]);
        accelerator_backend_->wrap_weight_int4(t, aggregate_expert);
    }
}

void LLMEngine::release_prefill_buffers() {
    if (exec_ctx_prefill_.backend &&
        !exec_ctx_prefill_.backend->release_verification_workspaces(graph_prefill_, exec_ctx_prefill_)) {
        // Cached verification graphs may still reference these buffers.
        std::fprintf(stderr, "Engine: failed to release verification workspaces; keeping prefill buffers\n");
        return;
    }

    release_graph_temporaries(graph_prefill_, exec_ctx_prefill_.backend);
    invalidate_workspace_key(exec_ctx_prefill_);
}

bool LLMEngine::decode_uses_metal_expert_cache() const {
    return (!native_expert_provider_ && cfg_.metal_ssd_full) ||
           (cfg_.device == Device::METAL && accelerator_backend_ &&
            exec_ctx_decode_.moe_backend == accelerator_backend_.get());
}

void LLMEngine::release_vision_buffers() {
    release_graph_temporaries(graph_vision_, exec_ctx_vision_.backend);
    graph_vision_.runtime.pool.clear();
    invalidate_workspace_key(exec_ctx_vision_);
}

int LLMEngine::prefill(const std::vector<int>& token_ids) {
    mollm_trace::ScopedEvent trace_prefill("inference", "prefill");
    int n = (int)token_ids.size();
    if (n == 0)
        return -1;
    if (!prepare_prefill_phase(graph_prefill_, exec_ctx_prefill_)) return -1;
    if(cfg_.cuda_prefill_logical_batch&&
        (!mollm_prefill::logical_length_supported(n,past_len_,cfg_.n_ctx)||active_vision_||
         exec_ctx_prefill_.profile_enabled||
         !mollm_memory::cuda_host_allocation_allowed(mollm_prefill::logical_transient_margin(n),"logical prefill extra transient admission"))) {
        std::fprintf(stderr,"prefill: logical batch requires inputs fitting remaining context, no vision/profile, and batch-sized transient headroom above the host guard\n");
        return -1;
    }
    mollm_prefill::LogicalBatchScope logical_scope(exec_ctx_prefill_.backend,cfg_.cuda_prefill_logical_batch);
    if(!logical_scope.entered){std::fprintf(stderr,"prefill: backend rejected logical batch admission\n");return -1;}
    if (past_len_ > cfg_.n_ctx || n > cfg_.n_ctx - past_len_) {
        fprintf(
            stderr,
            "prefill: %d tokens do not fit in remaining context "
            "(past=%d, n_ctx=%d). Use /reset or a shorter prompt.\n",
            n, past_len_, cfg_.n_ctx);
        return -1;
    }
    int graph_seq_len = 1;
    bool dynamic_sequence = false;
    for (const auto& node : graph_prefill_.nodes) {
        if (node.op_type == OpType::INPUT && !node.params.str.empty() &&
            node.params.str[0] == "hidden") {
            graph_seq_len = static_cast<int>(node.out_shape[1]);
            dynamic_sequence = node.dim_expr[1].kind == DIM_SEQ;
            break;
        }
    }
    const int chunk_limit = cfg_.cuda_prefill_logical_batch
        ? mollm_prefill::logical_chunk_limit(cfg_) : cfg_.prefill_chunk_size > 0
        ? cfg_.prefill_chunk_size : graph_seq_len;
    if (cfg_.prefill_chunk_size < 0 || chunk_limit <= 0 ||
        (chunk_limit > graph_seq_len &&
         (cfg_.static_padded || !dynamic_sequence))) {
        std::fprintf(stderr,
                     "prefill: invalid chunk size %d (package=%d); larger "
                     "batches require a symbolic sequence dimension and "
                     "dynamic execution\n",
                     cfg_.prefill_chunk_size, graph_seq_len);
        return -1;
    }
    sampler_.accept(token_ids);

    Backend* saved_prefill_backend = exec_ctx_prefill_.backend;
    bool short_offload_cpu_prefill = false;
    const bool switchable_offload_accelerator =
        expert_cache_ && accelerator_backend_ &&
        accelerator_backend_->supports_expert_prefill_switching() &&
        saved_prefill_backend == accelerator_backend_.get();
    const bool metal_weights_ready =
        switchable_offload_accelerator &&
        accelerator_backend_->has_weight_copies();
    short_offload_cpu_prefill =
        switchable_offload_accelerator && !native_expert_provider_ &&
        (n < metal_ssd_prefill_min_tokens() ||
         (!metal_weights_ready && !metal_ssd_reload_weights()));
    if (short_offload_cpu_prefill) {
        // Small-M GPU kernels plus one GPU→CPU synchronization per MoE layer
        // lose to the CPU path. Retain any existing dense Metal copies so a
        // later long prompt can reuse them without VM/allocation churn.
        release_graph_temporaries(graph_prefill_, saved_prefill_backend);
        invalidate_workspace_key(exec_ctx_prefill_);
        exec_ctx_prefill_.backend = cpu_backend_.get();
    } else {
        prepare_accelerator_prefill_weights();
    }
    auto finish_prefill_phase = [&] {
        // Hybrid decode is CPU-only, so no prefill workspace is useful after
        // the last chunk. Dense Metal weights remain cached for later prompts.
        if (expert_cache_) {
            release_graph_temporaries(graph_prefill_,
                                      exec_ctx_prefill_.backend);
            invalidate_workspace_key(exec_ctx_prefill_);
        }
        if (decode_uses_metal_expert_cache() && expert_cache_ &&
            !expert_cache_->clear_resident()) {
            fprintf(stderr,
                    "Engine: warning: CPU expert cache was still busy after "
                    "prefill\n");
        }
        exec_ctx_prefill_.backend = saved_prefill_backend;
    };

    // Chunked prefill: default to the package length unless explicitly overridden.
    // Each chunk is processed independently, appending to the KV cache.
    // past_len_ can exceed graph_seq_len (cache supports n_ctx); only each
    // chunk's token count must be <= chunk_limit.
    int offset = 0;
    int last_token = -1;
    while (offset < n) {
        int remaining = n - offset;
        if (past_len_ >= cfg_.n_ctx) {
            fprintf(
                stderr,
                "prefill: context full (past=%d >= n_ctx=%d). Use /reset.\n",
                past_len_, cfg_.n_ctx);
            finish_prefill_phase();
            return -1;
        }
        int chunk_size =
            std::min({remaining, chunk_limit, cfg_.n_ctx - past_len_});
        std::vector<int> chunk(token_ids.begin() + offset,
                               token_ids.begin() + offset + chunk_size);
        last_token = prefill_chunk(chunk, past_len_);
        if (last_token < 0) {
            finish_prefill_phase();
            return -1;
        }
        offset += chunk_size;
    }
    finish_prefill_phase();
    return last_token;
}

Tensor LLMEngine::prefill_hidden_paired(const std::vector<int>& token_ids, int first_tile) {
    const auto variant = package_metadata_.find("model_variant");
    // Match the frame executor's supported tile size before touching state.
    if (token_ids.size() > 2048) return {};
    const int rows = static_cast<int>(token_ids.size());
    if (variant == package_metadata_.end() || variant->second != "deepseek-v4.1" ||
        cfg_.device != Device::CUDA || !accelerator_backend_ || !expert_cache_ ||
        !cfg_.expert_cache_bytes ||
        cfg_.static_padded || cfg_.cuda_prefill_logical_batch || cfg_.mtp_draft_tokens > 0 ||
        exec_ctx_prefill_.profile_enabled || active_vision_ || !caches_.empty() ||
        first_tile < 1 || first_tile >= rows || first_tile > 1024 || rows - first_tile > 1024 ||
        rows < 7 || rows > cfg_.n_ctx - past_len_ ||
        graph_prefill_.graph_outputs.empty()) {
        std::fprintf(stderr, "prefill pair: requires two tiles in the V4.1 CUDA text offload graph\n");
        return {};
    }
    auto* backend = accelerator_backend_.get();
    backend->clear_dispatch_error();
    if (!prepare_prefill_phase(graph_prefill_, exec_ctx_prefill_)) return {};
    prepare_accelerator_prefill_weights();
    if (backend->dispatch_failed()) return {};

    std::vector<uint32_t> boundaries;
    std::vector<int> moe_nodes;
    uint32_t hidden_id = UINT32_MAX, token_id = UINT32_MAX;
    uint32_t position_id = UINT32_MAX, count_id = UINT32_MAX;
    for (size_t i = 0; i < graph_prefill_.nodes.size(); ++i) {
        const auto& node = graph_prefill_.nodes[i];
        if (node.op_type == OpType::MOE) moe_nodes.push_back(static_cast<int>(i));
        if (node.op_type != OpType::INPUT || node.params.str.empty()) continue;
        const auto& name = node.params.str[0];
        uint32_t* id = name == "hidden" ? &hidden_id : name == "token_ids" ? &token_id :
            name == "position" ? &position_id : name == "n_tokens" ? &count_id : nullptr;
        if (id) {
            *id = node.id;
            boundaries.push_back(node.id);
        }
    }
    if (boundaries.size() != 4 || hidden_id == UINT32_MAX || token_id == UINT32_MAX ||
        position_id == UINT32_MAX || count_id == UINT32_MAX || moe_nodes.empty()) return {};

    struct Tile {
        Graph graph;
        ExecContext ctx;
        AcceleratorBackend& backend;
        uint32_t hidden_id, token_id;
        int32_t position, count;
        ~Tile() {
            if (graph.nodes.empty()) return;
            backend.release_graph_plan(graph);
            release_graph_temporaries(graph, &backend);
            for (uint32_t id : {hidden_id, token_id}) {
                auto& input = graph.runtime.tensors[id];
                if (input.device.buffer) backend.free_output(input, &graph.runtime.pool);
            }
        }
    };
    Tile a{{}, {}, *backend, hidden_id, token_id, past_len_, first_tile};
    Tile b{{}, {}, *backend, hidden_id, token_id, past_len_ + first_tile, rows - first_tile};
    const auto initialize = [&](Tile& tile, int offset) {
        if (!initialize_execution_frame(graph_prefill_, tile.graph, boundaries)) return false;
        tile.ctx.graph = &tile.graph;
        tile.ctx.pool = &tile.graph.runtime.pool;
        tile.ctx.backend = backend;
        tile.ctx.thread_pool = &thread_pool_;
        tile.ctx.runtime_seq_len = tile.count;
        configure_prefill_liveness(tile.ctx);
        tile.ctx.segment_fusions_enabled = true;
        prepare_execution(tile.ctx);
        inject_runtime_shapes(tile.ctx);
        const auto bind = [&](uint32_t id, const Tensor& source) {
            auto& out = tile.graph.runtime.tensors[id];
            out = Tensor::create(source.prec, MemoryType::NONE,
                source.shape[0], source.shape[1], source.shape[2], source.shape[3]);
            return source.data && backend->alloc_output(out, source.nbytes(), tile.ctx.pool) &&
                backend->copy_from_host(source.data, out, source.nbytes());
        };
        const std::vector<int> ids(token_ids.begin() + offset, token_ids.begin() + offset + tile.count);
        std::vector<int32_t> tokens(ids.begin(), ids.end());
        Tensor hidden = embed(ids);
        const Tensor token = Tensor::create(Precision::INT32, MemoryType::EXTERNAL,
            tile.count, 1, 1, 1, tokens.data());
        const bool bound = bind(hidden_id, hidden) && bind(token_id, token);
        release_pool_tensor(graph_prefill_.runtime.pool, hidden);
        return bound;
    };
    if (!initialize(a, 0) || !initialize(b, first_tile)) return {};
    mollm::EngramScope engram(engram_io_.get(), token_ids.data(), token_ids.size(), past_len_);

    // Only token-position scalars are rebound when switching tiles. V4.1
    // recurrent state uses explicit positions and causal prefix lengths;
    // candidate buffers and intermediate cross-layer indices live per tile.
    const auto segment = [&](Tile& tile, int first, int end) {
        for (auto [id, value] : {std::pair{position_id, &tile.position},
                                std::pair{count_id, &tile.count}}) {
            auto& scalar = tile.graph.runtime.tensors[id];
            scalar = Tensor::create(Precision::INT32, MemoryType::EXTERNAL, 1, 1, 1, 1, value);
            backend->upload_input(scalar, id == position_id ? "position" : "n_tokens",
                value, sizeof(*value));
        }
        if (backend->dispatch_failed()) return false;
        execute_graph_segment(tile.ctx, first, end);
        return !tile.ctx.execution_failed && !backend->dispatch_failed();
    };
    expert_cache_->begin_forward_pass(false);
    backend->begin_graph();
    const bool completed = [&] {
        int first = 0;
        for (int moe : moe_nodes) {
            if (!segment(a, first, moe) || !segment(b, first, moe)) return false;
            engram.set_expert_busy(true);
            const int result = execute_graph_moe_pair(a.ctx, b.ctx, moe);
            engram.set_expert_busy(false);
            if (result != 1) return false;
            first = moe + 1;
        }
        const int end = static_cast<int>(graph_prefill_.nodes.size());
        return segment(a, first, end) && segment(b, first, end);
    }();
    backend->end_graph();
    if (!completed || backend->dispatch_failed()) {
        std::fprintf(stderr, "prefill pair: layer schedule did not complete\n");
        return {};
    }
    const uint32_t output = graph_prefill_.graph_outputs.back();
    const auto& left = a.graph.runtime.tensors[output];
    const auto& right = b.graph.runtime.tensors[output];
    if (!left.data || !right.data || !left.is_contiguous() || !right.is_contiguous() ||
        left.prec != right.prec || left.shape[0] != right.shape[0] ||
        left.shape[1] != first_tile || right.shape[1] != rows - first_tile ||
        left.shape[2] != 1 || left.shape[3] != 1 || right.shape[2] != 1 || right.shape[3] != 1)
        return {};
    hidden_output_copy_.resize(left.nbytes() + right.nbytes());
    if (!backend->copy_to_host(left, hidden_output_copy_.data(), left.nbytes()) ||
        !backend->copy_to_host(right, hidden_output_copy_.data() + left.nbytes(), right.nbytes()))
        return {};
    past_len_ += rows;
    return Tensor::create(left.prec, MemoryType::EXTERNAL, left.shape[0], rows, 1, 1,
        hidden_output_copy_.data());
}

Tensor LLMEngine::prefill_hidden(const std::vector<int>& token_ids,
                                 std::vector<float>* all_logits,
                                 std::vector<int>* all_top1,
                                 Tensor* dspark_target_state) {
    mollm_trace::ScopedEvent trace_prefill("inference", "prefill_hidden");
    if (dspark_target_state) {
        *dspark_target_state = {};
        if (!graph_prefill_.metadata.count("dspark_target_state_nodes")) {
            std::fprintf(stderr, "DSpark: prefill graph does not expose target states\n");
            return {};
        }
    }
    int n = (int)token_ids.size();
    if (n == 0)
        return Tensor();
    if (!prepare_prefill_phase(graph_prefill_, exec_ctx_prefill_)) return Tensor();
    if(cfg_.cuda_prefill_logical_batch&&
        (!mollm_prefill::logical_length_supported(n,past_len_,cfg_.n_ctx)||n>mollm_prefill::logical_chunk_limit(cfg_)||active_vision_||
         exec_ctx_prefill_.profile_enabled||
         !mollm_memory::cuda_host_allocation_allowed(mollm_prefill::logical_transient_margin(n),"logical hidden prefill extra transient admission"))) {
        std::fprintf(stderr,"prefill_hidden: logical batch length/mode/headroom admission rejected\n");return Tensor();
    }
    VerifyWorkspaceScope verify_workspace(graph_prefill_, exec_ctx_prefill_,
        cfg_.device == Device::CUDA && cfg_.cuda_prefill_logical_batch && all_top1 &&
        exec_ctx_prefill_.backend && n >= 2 &&
        n <= exec_ctx_prefill_.backend->verification_workspace_max_rows(), n);

    mollm_prefill::LogicalBatchScope logical_scope(exec_ctx_prefill_.backend,cfg_.cuda_prefill_logical_batch);
    if(!logical_scope.entered){std::fprintf(stderr,"prefill_hidden: backend rejected logical batch admission\n");return Tensor();}
    if (past_len_ > cfg_.n_ctx || n > cfg_.n_ctx - past_len_) {
        fprintf(
            stderr,
            "prefill_hidden: %d tokens do not fit in remaining context "
            "(past=%d, n_ctx=%d).\n",
            n, past_len_, cfg_.n_ctx);
        return Tensor();
    }

    Backend* saved_prefill_backend = exec_ctx_prefill_.backend;
    bool short_offload_cpu_prefill = false;
    const bool switchable_offload_accelerator =
        expert_cache_ && accelerator_backend_ &&
        accelerator_backend_->supports_expert_prefill_switching() &&
        saved_prefill_backend == accelerator_backend_.get();
    const bool metal_weights_ready =
        switchable_offload_accelerator &&
        accelerator_backend_->has_weight_copies();
    short_offload_cpu_prefill =
        switchable_offload_accelerator && !native_expert_provider_ &&
        (n < metal_ssd_prefill_min_tokens() ||
         (!metal_weights_ready && !metal_ssd_reload_weights()));
    if (short_offload_cpu_prefill) {
        release_graph_temporaries(graph_prefill_, saved_prefill_backend);
        invalidate_workspace_key(exec_ctx_prefill_);
        exec_ctx_prefill_.backend = cpu_backend_.get();
    } else {
        prepare_accelerator_prefill_weights();
    }

    int graph_seq_len = 1;
    for (auto& node : graph_prefill_.nodes) {
        if (node.op_type == OpType::INPUT && !node.params.str.empty() &&
            node.params.str[0] == "hidden") {
            graph_seq_len = (int)node.out_shape[1];
            break;
        }
    }

    // Dynamic shape mode: chunked prefill is supported via repeated calls to
    // prefill_hidden (each chunk appends to KV cache). No padding — the
    // graph's SEQ dims are filled with the actual chunk size n at runtime.

    // DYNAMIC mode: no padding, runtime fills SEQ/MUL/ADD dims via DimExpr.
    // STATIC_PADDED mode: pad short prompts to graph_seq_len (A/B comparison).
    const bool use_padding = cfg_.static_padded && n < graph_seq_len;
    Tensor h;
    Tensor cos, sin;
    Tensor mask;

    if (use_padding) {
        exec_ctx_prefill_.runtime_seq_len = n;
        exec_ctx_prefill_.static_padded = true;
        exec_ctx_prefill_.padded_seq_len = graph_seq_len;
        inject_runtime_shapes(exec_ctx_prefill_);
        h = embed(token_ids, graph_seq_len); // zero-padded to graph_seq_len
        h.shape[1] = graph_seq_len;
        h.compute_strides();
        generate_rope_cache(graph_seq_len, past_len_, cos, sin);
        mask = build_causal_mask(graph_seq_len, past_len_);
    } else {
        exec_ctx_prefill_.runtime_seq_len = n;
        exec_ctx_prefill_.static_padded = false;
        exec_ctx_prefill_.padded_seq_len = -1;
        inject_runtime_shapes(exec_ctx_prefill_);
        h = embed(token_ids);
        h.shape[1] = n;
        h.compute_strides();
        generate_rope_cache(n, past_len_, cos, sin);
        mask = build_causal_mask(n, past_len_);
    }

    // n_real_tokens injection is done by inject_runtime_shapes() above.

    // Set cache metadata through the persistent-storage backend so device-only
    // caches do not need a host-addressable payload.
    if (!set_cache_lengths(caches_, static_cast<uint64_t>(past_len_))) {
        release_pool_tensor(graph_prefill_.runtime.pool, h);
        release_pool_tensor(graph_prefill_.runtime.pool, mask);
        release_pool_tensor(graph_prefill_.runtime.pool, cos);
        release_pool_tensor(graph_prefill_.runtime.pool, sin);
        exec_ctx_prefill_.backend = saved_prefill_backend;
        return Tensor();
    }

    host_set_matmul_profile_phase("prefill_graph");
    std::vector<int32_t> graph_token_ids(
        static_cast<size_t>(h.shape[1]), 0);
    std::copy(token_ids.begin(), token_ids.end(), graph_token_ids.begin());
    Tensor token_tensor = Tensor::create(
        Precision::INT32, MemoryType::EXTERNAL,
        h.shape[1], 1, 1, 1, graph_token_ids.data());
    if (all_logits)
        all_logits->clear();
    if (all_top1)
        all_top1->clear();
    const bool fuse_accelerator_lm_head = (all_logits || all_top1) &&
        !use_padding && n >= 2 &&
        ((cfg_.device == Device::METAL && n <= 4) ||
         (cfg_.device == Device::CUDA && all_top1 && n <= 8)) && accelerator_backend_ &&
        exec_ctx_prefill_.backend == accelerator_backend_.get() &&
        lm_head_weight_ &&
        accelerator_backend_->supports_lm_head_small_batch(
            *lm_head_weight_);
    Tensor out = run_graph(
        graph_prefill_, exec_ctx_prefill_, h, mask, cos, sin,
        &token_tensor, fuse_accelerator_lm_head);
    if (fuse_accelerator_lm_head) {
        if (out.data && out.device.buffer) {
            const int vocab = static_cast<int>(lm_head_weight_->shape[0]);
            const int hidden = static_cast<int>(lm_head_weight_->shape[1]);
            if (all_top1) {
                all_top1->resize(static_cast<size_t>(n), -1);
                const bool top1_ok = accelerator_backend_
                    ->lm_head_small_batch_argmax_device_and_end_graph(
                        out, *lm_head_weight_, all_top1->data(),
                        n, vocab, hidden);
                if (!top1_ok ||
                    !std::all_of(
                        all_top1->begin(), all_top1->end(),
                        [vocab](int token) {
                            return token >= 0 && token < vocab;
                        })) {
                    all_top1->clear();
                }
            } else {
                all_logits->resize(static_cast<size_t>(n) * vocab);
                if (!accelerator_backend_
                         ->lm_head_small_batch_device_and_end_graph(
                             out, *lm_head_weight_, all_logits->data(),
                             n, vocab, hidden)) {
                    all_logits->clear();
                }
            }
        } else {
            accelerator_backend_->end_graph();
        }
    }
    host_set_matmul_profile_phase("unscoped");
    Tensor copied;
    if (out.data && !exec_ctx_prefill_.backend->dispatch_failed()) {
        copied = copy_tensor_contiguous(
            out, hidden_output_copy_, exec_ctx_prefill_.backend);
        if (has_mtp() && cfg_.mtp_draft_tokens > 0 &&
            !copy_declared_mtp_state(graph_prefill_, exec_ctx_prefill_.backend,
                                     n, target_mtp_state_copy_, target_mtp_state_))
            copied = Tensor{};
        if (copied.data && dspark_target_state &&
            !copy_dspark_target_state(graph_prefill_, exec_ctx_prefill_.backend, n,
                                      int(out.shape[0]), dspark_target_state_copy_, *dspark_target_state))
            copied = Tensor{};
    }
    release_pool_tensor(graph_prefill_.runtime.pool, h);
    release_pool_tensor(graph_prefill_.runtime.pool, mask);
    release_pool_tensor(graph_prefill_.runtime.pool, cos);
    release_pool_tensor(graph_prefill_.runtime.pool, sin);

    if (copied.data) {
        const int next_past = past_len_ + n;
        if (set_cache_lengths(caches_, static_cast<uint64_t>(next_past)))
            past_len_ = next_past;
        else
            copied = Tensor();
    }

    finish_graph_temporaries(graph_prefill_, exec_ctx_prefill_);
    // A resident expert provider also uses this cache object. The admitted
    // verification scope owns retained CUDA outputs; its next shape/phase
    // transition retires graphs before those outputs can be recycled.
    if (expert_cache_ && !verify_workspace.entered()) {
        release_graph_temporaries(graph_prefill_,
                                  exec_ctx_prefill_.backend);
        invalidate_workspace_key(exec_ctx_prefill_);
    }
    if (decode_uses_metal_expert_cache() && expert_cache_ &&
        !expert_cache_->clear_resident()) {
        fprintf(stderr,
                "Engine: warning: CPU expert cache was still busy after "
                "prefill\n");
    }
    exec_ctx_prefill_.backend = saved_prefill_backend;
    return copied;
}

int LLMEngine::prefill_chunk(const std::vector<int>& token_ids, int past) {
    int n = (int)token_ids.size();
    if (n == 0)
        return -1;
    if(cfg_.cuda_prefill_logical_batch&&
       (!mollm_prefill::logical_length_supported(n,past,cfg_.n_ctx)||
        n>mollm_prefill::logical_chunk_limit(cfg_)||
        !mollm_memory::cuda_host_allocation_allowed(mollm_prefill::logical_transient_margin(n),"logical prefill chunk transient admission"))) {
        std::fprintf(stderr,"prefill_chunk: logical batch length/headroom admission rejected\n");
        return -1;
    }

    // Determine the graph's expected seq_len from its hidden input shape.
    int graph_seq_len = 1;
    for (auto& node : graph_prefill_.nodes) {
        if (node.op_type == OpType::INPUT && !node.params.str.empty() &&
            node.params.str[0] == "hidden") {
            graph_seq_len = (int)node.out_shape[1];
            break;
        }
    }

    // prefill() validates larger overrides against the graph's dynamic SEQ.
    // Past length is independently bounded by the cache context capacity.
    const int chunk_limit = cfg_.cuda_prefill_logical_batch?mollm_prefill::logical_chunk_limit(cfg_):cfg_.prefill_chunk_size > 0
        ? cfg_.prefill_chunk_size : graph_seq_len;
    if (n > chunk_limit) {
        fprintf(stderr, "prefill_chunk: n=%d > chunk_limit=%d\n", n,
                chunk_limit);
        return -1;
    }

    // DYNAMIC mode: no padding. runtime fills SEQ/MUL/ADD dims via DimExpr
    // evaluation against runtime_seq_len. Symbolic reshape handles N*seq.
    //
    // STATIC_PADDED mode: pad short chunks (n < graph_seq_len) to
    // graph_seq_len. Stateful ops (GDN/SHORTCONV) receive n_real via params to
    // skip padding positions. Full chunks (n == graph_seq_len) skip padding
    // (identical work).
    const bool use_padding = cfg_.static_padded && n < graph_seq_len;
    Tensor h;
    Tensor cos, sin;
    Tensor mask;

    if (use_padding) {
        exec_ctx_prefill_.runtime_seq_len = n; // real token count
        exec_ctx_prefill_.static_padded = true;
        exec_ctx_prefill_.padded_seq_len = graph_seq_len;
        inject_runtime_shapes(exec_ctx_prefill_);
        h = embed(token_ids, graph_seq_len); // zero-padded to graph_seq_len
        h.shape[1] = graph_seq_len;
        h.compute_strides();
        if (active_vision_)
            generate_multimodal_rope_cache(
                graph_seq_len, past - multimodal_base_past_, cos, sin);
        else
            generate_rope_cache(graph_seq_len, past, cos, sin);
        mask = build_causal_mask(graph_seq_len, past);
    } else {
        exec_ctx_prefill_.runtime_seq_len = n;
        exec_ctx_prefill_.static_padded = false;
        exec_ctx_prefill_.padded_seq_len = -1;
        inject_runtime_shapes(exec_ctx_prefill_);
        h = embed(token_ids);
        h.shape[1] = n;
        h.compute_strides();
        if (active_vision_)
            generate_multimodal_rope_cache(
                n, past - multimodal_base_past_, cos, sin);
        else
            generate_rope_cache(n, past, cos, sin);
        mask = build_causal_mask(n, past);
    }

    // n_real_tokens injection is now done by inject_runtime_shapes() above.

    // Set cache metadata so SDPA knows the existing context length.
    if (!set_cache_lengths(caches_, static_cast<uint64_t>(past))) {
        release_pool_tensor(graph_prefill_.runtime.pool, h);
        release_pool_tensor(graph_prefill_.runtime.pool, mask);
        release_pool_tensor(graph_prefill_.runtime.pool, cos);
        release_pool_tensor(graph_prefill_.runtime.pool, sin);
        return -1;
    }

    host_set_matmul_profile_phase("prefill_graph");
    std::vector<int32_t> graph_token_ids(
        static_cast<size_t>(h.shape[1]), 0);
    std::copy(token_ids.begin(), token_ids.end(), graph_token_ids.begin());
    Tensor token_tensor = Tensor::create(
        Precision::INT32, MemoryType::EXTERNAL,
        h.shape[1], 1, 1, 1, graph_token_ids.data());
    Tensor out = run_graph(
        graph_prefill_, exec_ctx_prefill_, h, mask, cos, sin,
        &token_tensor);
    if (!out.data) {
        release_pool_tensor(graph_prefill_.runtime.pool, h);
        release_pool_tensor(graph_prefill_.runtime.pool, mask);
        release_pool_tensor(graph_prefill_.runtime.pool, cos);
        release_pool_tensor(graph_prefill_.runtime.pool, sin);
        finish_graph_temporaries(graph_prefill_, exec_ctx_prefill_);
        return -1;
    }

    if (has_mtp() && cfg_.mtp_draft_tokens > 0) {
        Tensor verified = copy_tensor_contiguous(
            out, hidden_output_copy_, exec_ctx_prefill_.backend);
        if (!copy_declared_mtp_state(graph_prefill_, exec_ctx_prefill_.backend,
                                    n, target_mtp_state_copy_, target_mtp_state_))
            verified = Tensor{};
        else if (target_mtp_state_.data)
            verified = target_mtp_state_;
        if (!verified.data || !sync_mtp(token_ids, verified, past)) {
            fprintf(stderr, "prefill_chunk: failed to synchronize MTP state\n");
            release_pool_tensor(graph_prefill_.runtime.pool, h);
            release_pool_tensor(graph_prefill_.runtime.pool, mask);
            release_pool_tensor(graph_prefill_.runtime.pool, cos);
            release_pool_tensor(graph_prefill_.runtime.pool, sin);
            finish_graph_temporaries(graph_prefill_, exec_ctx_prefill_);
            return -1;
        }
    }

    const int next_past = past + n;
    if (!set_cache_lengths(caches_, static_cast<uint64_t>(next_past))) {
        release_pool_tensor(graph_prefill_.runtime.pool, h);
        release_pool_tensor(graph_prefill_.runtime.pool, mask);
        release_pool_tensor(graph_prefill_.runtime.pool, cos);
        release_pool_tensor(graph_prefill_.runtime.pool, sin);
        finish_graph_temporaries(graph_prefill_, exec_ctx_prefill_);
        return -1;
    }
    past_len_ = next_past;

    // Cache migration (prefill→decode graph) is done once at load time.
    // Both graphs share the same physical cache buffers.

    host_set_matmul_profile_phase("prefill_lmhead");
    int token = run_lmhead(out, n);
    host_set_matmul_profile_phase("unscoped");
    release_pool_tensor(graph_prefill_.runtime.pool, h);
    release_pool_tensor(graph_prefill_.runtime.pool, mask);
    release_pool_tensor(graph_prefill_.runtime.pool, cos);
    release_pool_tensor(graph_prefill_.runtime.pool, sin);
    finish_graph_temporaries(graph_prefill_, exec_ctx_prefill_);
    return token;
}

int LLMEngine::decode(int token_id) {
    mollm_trace::ScopedEvent trace_decode("inference", "decode");
    auto expert_decode = scoped_expert_decode();
    if (past_len_ >= cfg_.n_ctx) {
        fprintf(stderr,
                "decode: context full (past=%d >= n_ctx=%d). Use /reset.\n",
                past_len_, cfg_.n_ctx);
        return -1;
    }
    Tensor h = embed({token_id});
    h.shape[1] = 1;
    h.compute_strides();

    Tensor cos, sin;
    generate_rope_cache(1, past_len_, cos, sin);

    Tensor mask = build_causal_mask(1, past_len_);

    const bool defer_accelerator_lmhead =
        accelerator_backend_ &&
        accelerator_backend_->is_device_resident() &&
        exec_ctx_decode_.backend == accelerator_backend_.get() &&
        lm_head_weight_ &&
        accelerator_backend_->supports_lm_head(*lm_head_weight_);

    host_set_matmul_profile_phase("decode_graph");
    int32_t graph_token_id = token_id;
    Tensor token_tensor = Tensor::create(
        Precision::INT32, MemoryType::EXTERNAL,
        1, 1, 1, 1, &graph_token_id);
    Tensor out = run_graph(
        graph_decode_, exec_ctx_decode_, h, mask, cos, sin,
        &token_tensor, defer_accelerator_lmhead);
    if (!out.data) {
        release_pool_tensor(graph_prefill_.runtime.pool, h);
        release_pool_tensor(graph_prefill_.runtime.pool, mask);
        release_pool_tensor(graph_prefill_.runtime.pool, cos);
        release_pool_tensor(graph_prefill_.runtime.pool, sin);
        finish_graph_temporaries(graph_decode_, exec_ctx_decode_);
        return -1;
    }

    if (has_mtp() && cfg_.mtp_draft_tokens > 0) {
        Tensor verified = copy_tensor_contiguous(
            out, hidden_output_copy_, exec_ctx_decode_.backend);
        if (!copy_declared_mtp_state(graph_decode_, exec_ctx_decode_.backend,
                                    1, target_mtp_state_copy_, target_mtp_state_))
            verified = Tensor{};
        else if (target_mtp_state_.data)
            verified = target_mtp_state_;
        if (!verified.data ||
            !sync_mtp(std::vector<int>{token_id}, verified, past_len_)) {
            fprintf(stderr, "decode: failed to synchronize MTP state\n");
            release_pool_tensor(graph_prefill_.runtime.pool, h);
            release_pool_tensor(graph_prefill_.runtime.pool, mask);
            release_pool_tensor(graph_prefill_.runtime.pool, cos);
            release_pool_tensor(graph_prefill_.runtime.pool, sin);
            finish_graph_temporaries(graph_decode_, exec_ctx_decode_);
            return -1;
        }
    }

    const int next_past = past_len_ + 1;
    if (!set_cache_lengths(caches_, static_cast<uint64_t>(next_past))) {
        release_pool_tensor(graph_prefill_.runtime.pool, h);
        release_pool_tensor(graph_prefill_.runtime.pool, mask);
        release_pool_tensor(graph_prefill_.runtime.pool, cos);
        release_pool_tensor(graph_prefill_.runtime.pool, sin);
        finish_graph_temporaries(graph_decode_, exec_ctx_decode_);
        return -1;
    }
    past_len_ = next_past;

    host_set_matmul_profile_phase("decode_lmhead");
    sampler_.accept(token_id);
    int token = run_lmhead(out, 1, defer_accelerator_lmhead);
    host_set_matmul_profile_phase("unscoped");
    release_pool_tensor(graph_prefill_.runtime.pool, h);
    release_pool_tensor(graph_prefill_.runtime.pool, mask);
    release_pool_tensor(graph_prefill_.runtime.pool, cos);
    release_pool_tensor(graph_prefill_.runtime.pool, sin);
    finish_graph_temporaries(graph_decode_, exec_ctx_decode_);
    return token;
}

bool LLMEngine::speculative_decode(int token_id,
                                   std::vector<int>& output_tokens,
                                   int max_output_tokens,
                                   int stop_token_id) {
    output_tokens.clear();
    if (max_output_tokens <= 0)
        return false;
    if (!has_mtp() || cfg_.mtp_draft_tokens <= 0) {
        const int token = decode(token_id);
        if (token < 0) return false;
        output_tokens.push_back(token);
        return true;
    }
    const int expected_mtp_len = std::max(0, past_len_ - 1);
    if (past_len_ >= cfg_.n_ctx || mtp_past_len_ != expected_mtp_len ||
        mtp_pending_hidden_.empty()) {
        fprintf(stderr,
                "speculative_decode: MTP state is not synchronized with target\n");
        return false;
    }

    const int max_drafts = std::min({
        cfg_.mtp_draft_tokens, cfg_.n_ctx - past_len_ - 1,
        std::max(0, max_output_tokens - 1)});
    mollm_trace::ScopedEvent trace_mtp("inference", "mtp_speculative_step");
    auto expert_decode = scoped_expert_decode();
    using MtpClock = std::chrono::steady_clock;
    const auto step_start = MtpClock::now();
    ++mtp_stats_.steps;
    const int target_start = past_len_;
    const int mtp_start = expected_mtp_len;
    const int hidden = static_cast<int>(mtp_pending_hidden_.size());
    const int vocab = static_cast<int>(lm_head_weight_->shape[0]);
    const bool plain_argmax = sampler_.uses_plain_argmax();
    // Confidence scheduling needs per-draft probabilities, which only the
    // CUDA draft head reports; elsewhere the policy keeps the fixed depth.
    const bool confidence_drafts = plain_argmax && cfg_.device == Device::CUDA;
    mollm::detail::MtpDraftPolicy draft_policy(
        confidence_drafts ? mollm::detail::mtp_draft_confidence_floor : 0.0,
        confidence_drafts ? mollm::detail::mtp_draft_continuation_floor : 0.0);
    Tensor state_tensor = Tensor::create(
        Precision::FP32, MemoryType::EXTERNAL, hidden, 1, 1, 1,
        mtp_pending_hidden_.data());
    std::vector<float> cpu_state;
    std::vector<int> drafts;
    drafts.reserve(max_drafts);
    std::vector<std::vector<float>> draft_probabilities;
    if (!plain_argmax)
        draft_probabilities.reserve(max_drafts);
    std::vector<int> draft_history{token_id};
    std::vector<int> draft_input(1);
    int current = token_id;
    bool mtp_current_cached = false;

    const auto draft_start = MtpClock::now();
    for (int i = 0; i < max_drafts; ++i) {
        ++mtp_stats_.draft_calls;
        ++mtp_stats_.attempts_by_depth[static_cast<size_t>(i)];
        mollm_trace::ScopedEvent trace_draft("inference", "mtp.draft");
        int draft = -1;
        float draft_probability = -1.0f;
        draft_input[0] = current;
        const auto draft_model_start = MtpClock::now();
        Tensor mtp_hidden = run_mtp_tokens(
            draft_input, state_tensor, mtp_start + i,
            plain_argmax ? &draft : nullptr,
            draft_policy.needs_probability() ? &draft_probability : nullptr);
        if (!mtp_hidden.data)
            return false;
        mtp_current_cached = true;
        if (plain_argmax && draft < 0) {
            std::vector<float> logits = run_lmhead_raw(mtp_hidden, 1, false);
            if (logits.empty())
                return false;
            draft = static_cast<int>(
                std::max_element(logits.begin(), logits.end()) -
                logits.begin());
        } else if (!plain_argmax) {
            std::vector<float> logits = run_lmhead_raw(mtp_hidden, 1, false);
            if (logits.size() != static_cast<size_t>(vocab))
                return false;
            draft_probabilities.emplace_back();
            sampler_.probabilities(
                logits.data(), vocab, draft_history,
                draft_probabilities.back());
            draft = sampler_.sample_probabilities(
                draft_probabilities.back());
        }
        mtp_stats_.draft_model_ms +=
            std::chrono::duration<double, std::milli>(
                MtpClock::now() - draft_model_start).count();

        const auto decision = draft_policy.take(i, draft_probability);
        if (!decision.propose) break;
        drafts.push_back(draft);
        ++mtp_stats_.drafted_by_depth[static_cast<size_t>(i)];
        if (!decision.more) break;
        current = draft;
        draft_history.push_back(draft);
        const Tensor& next_state = draft_mtp_state_.data
            ? draft_mtp_state_ : mtp_hidden;
        if (next_state.shape[0] != hidden || next_state.shape[1] != 1)
            return false;
        if (next_state.device.buffer) {
            state_tensor = next_state;
        } else {
            const float* mtp_data =
                static_cast<const float*>(next_state.data);
            if (cpu_state.empty())
                cpu_state.resize(static_cast<size_t>(hidden));
            std::copy(mtp_data, mtp_data + hidden, cpu_state.begin());
            state_tensor = Tensor::create(
                Precision::FP32, MemoryType::EXTERNAL,
                hidden, 1, 1, 1, cpu_state.data());
        }
    }
    mtp_stats_.draft_ms +=
        std::chrono::duration<double, std::milli>(
            MtpClock::now() - draft_start).count();

    if (drafts.empty()) {
        ++mtp_stats_.fallback_steps;
    }

    std::vector<int> inputs;
    inputs.reserve(drafts.size() + 1);
    inputs.push_back(token_id);
    inputs.insert(inputs.end(), drafts.begin(), drafts.end());
    mtp_stats_.drafted += drafts.size();
    mtp_stats_.verify_tokens += inputs.size();

    // Select a cached workspace only when the configured draft depth fits the
    // backend's widest qualified verification batch.
    if (cfg_.device == Device::CUDA && cfg_.cuda_prefill_logical_batch &&
        plain_argmax && exec_ctx_prefill_.backend &&
        exec_ctx_prefill_.backend->verification_workspace_max_rows() >= cfg_.mtp_draft_tokens + 1 &&
        !exec_ctx_prefill_.backend->select_verification_workspace(
            graph_prefill_, exec_ctx_prefill_, static_cast<int>(inputs.size()))) return false;

    // KV payload can be rewound by length, but GDN/conv/RWKV/plain auxiliary
    // buffers contain the state after the entire verification batch. Keep the
    // pre-verification state unless a complete prefix plan proves that every
    // possible accepted prefix can be restored directly.
    mollm::detail::RecurrentCheckpoint recurrent_checkpoint;
    Backend* state_backend = persistent_backend();
    struct PrefixStateScope {
        Backend* backend=nullptr;
        ~PrefixStateScope(){if(backend)backend->end_state_prefixes();}
    } prefix_scope;
    bool prefix_only = false;
    if (inputs.size() > 1) {
        const auto checkpoint_start = MtpClock::now();
        std::vector<Tensor*> states;
        for (const auto& cache : caches_) {
            for (Tensor* state : {cache.gdn_state, cache.gdn_conv,
                                 cache.rwkv_state, cache.rwkv_att_shift,
                                 cache.rwkv_ffn_shift})
                if (state) states.push_back(state);
        }
        // QSA only appends raw rows and newly completed pooled groups.
        // A rewind hides future rows/groups; completing a rejected partial
        // group overwrites its pooled row before it can become visible again.
        // Snapshotting these buffers would copy O(context) bytes every step
        // and also prevent recurrent prefix restoration from being used.
        for (const auto& state : auxiliary_states_)
            if (state.second && !qsa_append_states_.count(state.first))
                states.push_back(state.second);
        const bool request_prefix_only = cfg_.device == Device::CUDA &&
            cfg_.cuda_prefill_logical_batch && !cfg_.static_padded && plain_argmax &&
            inputs.size() >= 2 && inputs.size() <= 8;
        // Only a completed same-width retained workspace is a valid graph
        // preflight. First use and every shape/phase change keep the backup.
        const auto& workspace = exec_ctx_prefill_;
        const bool prepared =
            (workspace.runtime_batch == -1 || workspace.runtime_batch == 1) &&
            workspace_key_matches(workspace, static_cast<int>(inputs.size()));
        if (request_prefix_only && prepared && state_backend &&
            state_backend->begin_state_prefixes(states,static_cast<int>(inputs.size()))) {
            prefix_scope.backend = state_backend;
            prefix_only = state_backend->state_prefixes_cover_graph(
                graph_prefill_,states,static_cast<int>(inputs.size()));
        }
        if (request_prefix_only) {
            if (prefix_only) ++mtp_stats_.recurrent_prefix_only_steps;
            else ++mtp_stats_.recurrent_prefix_plan_fallbacks;
        }
        if (!states.empty() && !prefix_only &&
            (!state_backend ||
             !recurrent_checkpoint.capture(*state_backend, states))) {
            fprintf(stderr, "speculative_decode: recurrent checkpoint failed\n");
            return false;
        }
        mtp_stats_.recurrent_checkpoint_bytes += recurrent_checkpoint.bytes();
        if (recurrent_checkpoint.device_resident())
            mtp_stats_.recurrent_device_checkpoint_bytes += recurrent_checkpoint.bytes();
        mtp_stats_.recurrent_checkpoint_ms +=
            std::chrono::duration<double, std::milli>(
                MtpClock::now() - checkpoint_start).count();
        if(!prefix_scope.backend && state_backend &&
           state_backend->begin_state_prefixes(states,static_cast<int>(inputs.size())))
            prefix_scope.backend=state_backend;
    }

    Tensor verified_hidden;
    std::vector<float> logits;
    std::vector<int> verified_top1;
    const auto verify_start = MtpClock::now();
    {
        mollm_trace::ScopedEvent trace_verify("inference", "mtp.verify");
        verified_hidden = prefill_hidden(
            inputs, plain_argmax ? nullptr : &logits,
            plain_argmax ? &verified_top1 : nullptr);
        if (!verified_hidden.data)
            return false;
        if (verified_top1.size() != inputs.size() && logits.empty())
            logits = run_lmhead_raw(
                verified_hidden, static_cast<int>(inputs.size()), true);
    }
    mtp_stats_.verify_ms +=
        std::chrono::duration<double, std::milli>(
            MtpClock::now() - verify_start).count();
    const bool gpu_top1 = verified_top1.size() == inputs.size();
    if (!gpu_top1 &&
        logits.size() != inputs.size() * static_cast<size_t>(vocab))
        return false;
    if (prefix_only && !state_backend->state_prefixes_complete()) {
        // A proven plan failing its postcondition is an execution error.
        // Reject before touching sampler/output; there is no stale backup.
        fprintf(stderr,"speculative_decode: incomplete recurrent prefix plan\n");
        return false;
    }


    int kept = 0;
    std::vector<float> target_probabilities;
    const auto sample_start = MtpClock::now();
    for (size_t i = 0; i < inputs.size(); ++i) {
        sampler_.accept(inputs[i]);
        ++kept;
        int sampled = -1;
        bool accepted_draft = false;
        if (plain_argmax) {
            sampled = gpu_top1
                ? verified_top1[i]
                : sampler_.sample(
                      logits.data() + i * static_cast<size_t>(vocab), vocab);
            accepted_draft = i < drafts.size() && sampled == drafts[i];
        } else {
            sampler_.probabilities(
                logits.data() + i * static_cast<size_t>(vocab), vocab, {},
                target_probabilities);
            if (i < drafts.size()) {
                if (i >= draft_probabilities.size())
                    return false;
                const auto& proposal = draft_probabilities[i];
                const int proposed = drafts[i];
                sampled = sampler_.speculative_sample(
                    target_probabilities, proposal, proposed,
                    &accepted_draft);
            } else {
                sampled = sampler_.sample_probabilities(
                    target_probabilities);
            }
        }
        output_tokens.push_back(sampled);
        if (sampled == stop_token_id)
            break;
        if (i < drafts.size()) {
            if (!accepted_draft)
                break;
            ++mtp_stats_.accepted;
            ++mtp_stats_.accepted_by_depth[i];
        }
    }
    mtp_stats_.sample_ms +=
        std::chrono::duration<double, std::milli>(
            MtpClock::now() - sample_start).count();

    std::vector<int> verified_inputs(inputs.begin(), inputs.begin() + kept);
    if (kept < static_cast<int>(inputs.size()) &&
        (!recurrent_checkpoint.empty() || prefix_only)) {
        const auto rollback_start = MtpClock::now();
        const bool restored_prefix=prefix_scope.backend && state_backend->restore_state_prefix(kept);
        if (!restored_prefix && (prefix_only || !recurrent_checkpoint.restore(*state_backend))) {
            fprintf(stderr, "speculative_decode: recurrent restore failed\n");
            return false;
        }
        past_len_ = restored_prefix ? target_start+kept : target_start;
        if (!set_cache_lengths(caches_, past_len_)) return false;
        // Replay only the accepted inputs. prefill_hidden does not mutate the
        // sampler or synchronize MTP. Its hidden copy replaces (and may
        // invalidate) the original verification output.
        if(restored_prefix) {
            verified_hidden.shape[1]=kept;verified_hidden.compute_strides();
            if(target_mtp_state_.data) {
                target_mtp_state_.shape[1]=kept;target_mtp_state_.compute_strides();
            }
        } else {
            // Prefix capture is no longer needed and must not intercept replay.
            if(prefix_scope.backend){prefix_scope.backend->end_state_prefixes();prefix_scope.backend=nullptr;}
            verified_hidden = prefill_hidden(verified_inputs);
            if (!verified_hidden.data) return false;
        }
        ++mtp_stats_.recurrent_rollbacks;
        if(!restored_prefix)mtp_stats_.recurrent_replay_tokens += kept;
        mtp_stats_.recurrent_rollback_ms +=
            std::chrono::duration<double, std::milli>(
                MtpClock::now() - rollback_start).count();
    } else {
        past_len_ = target_start + kept;
        if (!set_cache_lengths(caches_, past_len_)) return false;
        verified_hidden.shape[1] = kept;
        verified_hidden.compute_strides();
    }
    const int preserved_prefix = mtp_current_cached ? 1 : 0;
    mtp_stats_.sync_tokens += static_cast<uint64_t>(
        std::max(0, kept - preserved_prefix));
    const auto sync_start = MtpClock::now();
    Tensor synchronized_hidden = target_mtp_state_.data
        ? target_mtp_state_ : verified_hidden;
    synchronized_hidden.shape[1] = kept;
    synchronized_hidden.compute_strides();
    if (!sync_mtp(
            verified_inputs, synchronized_hidden, target_start,
            preserved_prefix))
        return false;
    mtp_stats_.sync_ms +=
        std::chrono::duration<double, std::milli>(
            MtpClock::now() - sync_start).count();
    mtp_stats_.total_ms +=
        std::chrono::duration<double, std::milli>(
            MtpClock::now() - step_start).count();
    return true;
}

bool LLMEngine::verify_dspark_greedy(const std::vector<int>& block, DsparkVerification& result,
                                    bool batch, bool restore_prefix, V41MoeVerification moe, bool device_top1) {
    result = {};
    if (!lm_head_weight_ || block.empty() || past_len_ < 0 || past_len_ >= cfg_.n_ctx ||
        block.size() > size_t(cfg_.n_ctx - past_len_) ||
        !graph_prefill_.metadata.count("dspark_target_state_nodes") ||
        !graph_decode_.metadata.count("dspark_target_state_nodes")) return false;
    const size_t vocab = lm_head_weight_->shape[0];
    if (!vocab || std::any_of(block.begin(), block.end(), [vocab](int id) {
            return id < 0 || size_t(id) >= vocab;
        })) return false;

    using Clock = std::chrono::steady_clock;
    const auto milliseconds = [](auto start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    const auto verify_start = Clock::now();
    const int start_position = past_len_;
    auto* backend = persistent_backend();
    mollm::detail::RecurrentCheckpoint checkpoint;
    struct PrefixScope {
        Backend* backend = nullptr;
        ~PrefixScope() { if (backend) backend->end_state_prefixes(); }
    } prefixes;
    if (batch && block.size() > 1) {
        // V4.1 overwrites its sliding windows and partial compression state.
        // Rewinding only the logical length cannot undo these writes.
        std::vector<Tensor*> states;
        for (const auto& state : auxiliary_states_)
            if (state.second) states.push_back(state.second);
        for (const auto& cache : caches_)
            for (auto* state : {cache.k, cache.v, cache.latent, cache.gdn_state, cache.gdn_conv,
                                cache.rwkv_state, cache.rwkv_att_shift, cache.rwkv_ffn_shift})
                if (state) states.push_back(state);
        if (!backend || !checkpoint.capture(*backend, states)) return false;
        result.checkpoint_bytes = checkpoint.bytes();
        if (restore_prefix && backend == exec_ctx_prefill_.backend &&
            backend->begin_state_prefixes(states, int(block.size())))
            prefixes.backend = backend;
    }
    const auto restore = [&] {
        if (!backend || !checkpoint.restore(*backend)) return false;
        past_len_ = start_position;
        return set_cache_lengths(caches_, past_len_);
    };
    const auto predict = [&](const std::vector<int>& inputs, bool all_positions,
                             std::vector<int>& predictions) {
        if (inputs.size() == 1) {
            int token = -1;
            if (!decode_outputs(inputs.front(), nullptr, &result.target_state, &token, device_top1))
                return false;
            predictions.assign(1, token);
            return true;
        }
        struct VerificationScope {
            Backend* backend;
            ~VerificationScope() { if (backend) backend->set_v41_verification(false); }
        } scope{batch ? exec_ctx_prefill_.backend : nullptr};
        if (scope.backend) scope.backend->set_v41_verification(true, moe);
        Tensor hidden = prefill_hidden(inputs, nullptr, all_positions ? &predictions : nullptr, &result.target_state);
        if (!hidden.data) return false;
        const size_t count = all_positions ? inputs.size() : 1;
        if (predictions.size() == count) return true;
        const auto logits = run_lmhead_raw(hidden, int(inputs.size()), all_positions);
        if (logits.size() != count * vocab) return false;
        predictions.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const auto row = logits.begin() + i * vocab;
            predictions[i] = int(std::max_element(row, row + vocab) - row);
        }
        return true;
    };

    std::vector<int> predictions;
    const auto commit_serial = [&](const std::vector<int>& inputs) {
        dspark_verified_state_copy_.clear();
        int next = inputs.front();
        int committed = 0;
        for (const int id : inputs) {
            if (id != next) break;
            predictions.clear();
            if (!predict({id}, false, predictions)) {
                return false;
            }
            const auto* row = result.target_state.ptr<float>();
            dspark_verified_state_copy_.insert(dspark_verified_state_copy_.end(), row,
                                               row + result.target_state.shape[0]);
            ++committed;
            next = predictions.front();
        }
        result.target_state = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
            result.target_state.shape[0], committed, 1, 1, dspark_verified_state_copy_.data());
        result.committed = committed;
        result.next_token = next;
        return true;
    };
    if (!batch) {
        if (!commit_serial(block)) {
            result = {};
            return false;
        }
        result.verify_ms = milliseconds(verify_start);
        return true;
    }
    if (!predict(block, true, predictions)) {
        if (block.size() > 1) restore();
        result = {};
        return false;
    }
    size_t kept = 1;
    while (kept < block.size() && block[kept] == predictions[kept - 1]) ++kept;
    result.verify_ms = milliseconds(verify_start);
    if (kept < block.size()) {
        const auto rollback_start = Clock::now();
        if (prefixes.backend && backend->state_prefixes_complete() &&
            backend->restore_state_prefix(int(kept)) &&
            set_cache_lengths(caches_, start_position + int(kept))) {
            past_len_ = start_position + int(kept);
            result.target_state.shape[1] = int(kept);
            result.target_state.compute_strides();
            result.committed = int(kept);
            result.next_token = predictions[kept - 1];
            result.restored_prefix = true;
            result.rollback_ms = milliseconds(rollback_start);
            return true;
        }
        if (!restore()) return false;
        const std::vector<int> prefix(block.begin(), block.begin() + kept);
        // Rebuild the accepted prefix with ordinary decode. The replay can
        // shorten it if the short-block path predicted a different token.
        if (!commit_serial(prefix)) {
            restore();
            result = {};
            return false;
        }
        result.rollback_ms = milliseconds(rollback_start);
        return true;
    }
    result.committed = int(kept);
    result.next_token = predictions[kept - 1];
    return true;
}

Tensor LLMEngine::decode_hidden(int token_id, Tensor* dspark_target_state) {
    mollm_trace::ScopedEvent trace_decode("inference", "decode_hidden");
    Tensor hidden;
    if (!decode_outputs(token_id, &hidden, dspark_target_state, nullptr, false)) return {};
    return hidden;
}

bool LLMEngine::decode_outputs(int token_id, Tensor* hidden, Tensor* dspark_target_state,
                               int* greedy_top1, bool device_top1) {
    if (dspark_target_state) {
        *dspark_target_state = {};
        if (!graph_decode_.metadata.count("dspark_target_state_nodes")) {
            std::fprintf(stderr, "DSpark: decode graph does not expose target states\n");
            return false;
        }
    }
    auto expert_decode = scoped_expert_decode();
    if (past_len_ >= cfg_.n_ctx) {
        fprintf(stderr,
                "decode_hidden: context full (past=%d >= n_ctx=%d). "
                "Use /reset.\n",
                past_len_, cfg_.n_ctx);
        return false;
    }
    Tensor h = embed({token_id});
    h.shape[1] = 1;
    h.compute_strides();

    // Decode graph is all-STATIC (seq=1); no dynamic shape injection needed.
    exec_ctx_decode_.runtime_seq_len = -1;
    exec_ctx_decode_.static_padded = false;
    exec_ctx_decode_.padded_seq_len = -1;

    Tensor cos, sin;
    generate_rope_cache(1, past_len_, cos, sin);

    Tensor mask = build_causal_mask(1, past_len_);

    host_set_matmul_profile_phase("decode_graph");
    int32_t graph_token_id = token_id;
    Tensor token_tensor = Tensor::create(
        Precision::INT32, MemoryType::EXTERNAL,
        1, 1, 1, 1, &graph_token_id);
    const bool defer_head = device_top1 && greedy_top1 && cfg_.device == Device::CUDA &&
        accelerator_backend_ && accelerator_backend_->is_device_resident() &&
        exec_ctx_decode_.backend == accelerator_backend_.get() &&
        lm_head_weight_ && (lm_head_weight_->prec == Precision::FP32 ||
                           (lm_head_weight_->prec == Precision::FP16 && lm_head_weight_->bf16_values)) &&
        accelerator_backend_->supports_lm_head_argmax(*lm_head_weight_);
    Tensor out = run_graph(
        graph_decode_, exec_ctx_decode_, h, mask, cos, sin,
        &token_tensor, defer_head);
    host_set_matmul_profile_phase("unscoped");
    bool ok = out.data;
    Tensor copied;
    if (defer_head) {
        if (ok && out.device.buffer) {
            *greedy_top1 = accelerator_backend_->lm_head_argmax_device_and_end_graph(
                out, 0, *lm_head_weight_, int(lm_head_weight_->shape[0]), int(lm_head_weight_->shape[1]));
            ok = *greedy_top1 >= 0 && !accelerator_backend_->dispatch_failed();
        } else {
            accelerator_backend_->end_graph();
            ok = false;
        }
    }
    if (ok && (hidden || !defer_head)) {
        copied = copy_tensor_contiguous(
            out, hidden_output_copy_, exec_ctx_decode_.backend);
        ok = copied.data;
    }
    if (ok && greedy_top1 && !defer_head) {
        const auto logits = run_lmhead_raw(copied);
        ok = !logits.empty() && !exec_ctx_decode_.backend->dispatch_failed();
        if (ok) *greedy_top1 = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (ok && dspark_target_state &&
        !copy_dspark_target_state(graph_decode_, exec_ctx_decode_.backend, 1,
                                  int(out.shape[0]), dspark_target_state_copy_, *dspark_target_state))
        ok = false;
    release_pool_tensor(graph_prefill_.runtime.pool, h);
    release_pool_tensor(graph_prefill_.runtime.pool, mask);
    release_pool_tensor(graph_prefill_.runtime.pool, cos);
    release_pool_tensor(graph_prefill_.runtime.pool, sin);

    if (ok) {
        const int next_past = past_len_ + 1;
        if (set_cache_lengths(caches_, static_cast<uint64_t>(next_past)))
            past_len_ = next_past;
        else
            ok = false;
    }

    finish_graph_temporaries(graph_decode_, exec_ctx_decode_);
    if (ok && hidden) *hidden = copied;
    return ok;
}
