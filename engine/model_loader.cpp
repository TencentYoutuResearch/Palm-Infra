#include "engine/engine.h"
#include "engine/deepseek_v41_context.h"
#include "kernels/cpu/models/deepseek_v41.h"
#include "engine/logical_prefill.h"
#include "engine/routed_expert_weight.h"
#include "engine/qsa_companion.h"
#include "backends/factory.h"
#include "storage/byte_ranges.h"
#include "engine/weight_metadata.h"
#include "kernels/cpu/matmul/gguf_k.h"

#include "runtime/host_compute.h"
#include "storage/moe_expert_cache/cache.h"
#include "runtime/trace.h"
#include "runtime/cuda_host_memory_budget.h"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>
#include <filesystem>
#include <fstream>
#include <json.hpp>

#include <sys/mman.h>
#include <unistd.h>

namespace {

bool attach_dspark_target_states(Graph& graph, const std::vector<int>& layers) {
    if (layers.empty() || layers.front() < 0 || graph.graph_outputs.empty() ||
        std::adjacent_find(layers.begin(), layers.end(), std::greater_equal<int>()) != layers.end() ||
        std::none_of(graph.nodes.begin(), graph.nodes.end(), [](const GraphNode& node) {
            return node.op_type == OpType::DSV41_INDEX;
        })) return false;
    std::vector<uint32_t> residuals;
    int copies = 0;
    int hidden = 0;
    for (const int layer : layers) {
        const std::string weight_ref = "./layer_" + std::to_string(layer) + "_hc_attn_fn.weights";
        const GraphNode* match = nullptr;
        for (const auto& node : graph.nodes) {
            if (node.op_type != OpType::HC_PRE || node.inputs.size() < 4) continue;
            const auto& weight = graph.nodes[node.inputs[1]];
            if (weight.op_type != OpType::CONSTANT || weight.params.str.empty() ||
                weight.params.str[0] != weight_ref) continue;
            if (match) return false;
            match = &node;
        }
        if (!match || match->params.i32.size() < 2 || match->params.i32[0] <= 0 ||
            match->params.i32[1] <= 0) return false;
        if (residuals.empty()) {
            hidden = match->params.i32[0];
            copies = match->params.i32[1];
        }
        const auto& residual = graph.nodes[match->inputs[0]];
        if (match->params.i32[0] != hidden || match->params.i32[1] != copies ||
            residual.out_prec != Precision::FP32 || residual.out_shape[0] != int64_t(hidden) * copies ||
            residual.out_shape[2] != 1 || residual.out_shape[3] != 1 ||
            (!residuals.empty() && residual.id <= residuals.back())) return false;
        residuals.push_back(residual.id);
    }

    constexpr auto nodes_key = "dspark_target_state_nodes";
    constexpr auto copies_key = "dspark_target_state_copies";
    std::string capture_ids;
    const auto append_id = [&](uint32_t id) {
        if (!capture_ids.empty()) capture_ids += ',';
        capture_ids += std::to_string(id);
    };
    if (graph.metadata.count(nodes_key) || graph.metadata.count(copies_key)) {
        // A package may already export the draft inputs. Verify that they
        // are the taps requested by the checkpoint before using it.
        for (uint32_t residual : residuals) {
            const auto tap = std::find_if(graph.graph_outputs.begin(), graph.graph_outputs.end(), [&](uint32_t id) {
                const auto& node = graph.nodes[id];
                return node.op_type == OpType::CONTIGUOUS && node.inputs.size() == 1 && node.inputs[0] == residual;
            });
            if (tap == graph.graph_outputs.end()) return false;
            append_id(*tap);
        }
        const auto node_meta = graph.metadata.find(nodes_key);
        const auto copy_meta = graph.metadata.find(copies_key);
        return node_meta != graph.metadata.end() && copy_meta != graph.metadata.end() &&
               node_meta->second == capture_ids && copy_meta->second == std::to_string(copies);
    }

    // Match the converter: materialize each incoming residual in place in
    // the node order so its lifetime does not extend to the final layer.
    std::vector<uint32_t> remapped(graph.nodes.size());
    size_t next_tap = 0;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        remapped[i] = uint32_t(i + next_tap);
        if (next_tap < residuals.size() && i == residuals[next_tap]) ++next_tap;
    }
    std::vector<GraphNode> nodes;
    std::vector<uint32_t> taps;
    nodes.reserve(graph.nodes.size() + residuals.size());
    next_tap = 0;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        auto node = std::move(graph.nodes[i]);
        node.id = remapped[i];
        for (auto& input : node.inputs) input = remapped[input];
        nodes.push_back(std::move(node));
        if (next_tap == residuals.size() || i != residuals[next_tap]) continue;
        const auto& source = nodes.back();
        GraphNode tap;
        tap.id = uint32_t(nodes.size());
        tap.op_type = OpType::CONTIGUOUS;
        tap.inputs = {source.id};
        tap.out_prec = source.out_prec;
        std::copy_n(source.out_shape, 4, tap.out_shape);
        std::copy_n(source.dim_expr, 4, tap.dim_expr);
        taps.push_back(tap.id);
        append_id(tap.id);
        nodes.push_back(std::move(tap));
        ++next_tap;
    }
    for (auto& id : graph.graph_inputs) id = remapped[id];
    for (auto& id : graph.graph_outputs) id = remapped[id];
    graph.graph_outputs.insert(graph.graph_outputs.end() - 1, taps.begin(), taps.end());
    graph.nodes = std::move(nodes);
    graph.runtime.tensors.resize(graph.nodes.size());
    graph.metadata.emplace(nodes_key, std::move(capture_ids));
    graph.metadata.emplace(copies_key, std::to_string(copies));
    return true;
}

enum class PersistentInputKind {
    NONE,
    KV_KEY,
    KV_VALUE,
    LATENT_CACHE,
    GDN_STATE,
    GDN_CONV,
    STATE,
    ATT_SHIFT,
    FFN_SHIFT,
    AUX_STATE,
};

struct PersistentInput {
    PersistentInputKind kind = PersistentInputKind::NONE;
    int layer = -1;
};

bool parse_indexed_input_name(const std::string& name, const char* prefix,
                              int& layer) {
    const size_t prefix_len = std::strlen(prefix);
    if (name.compare(0, prefix_len, prefix) != 0)
        return false;

    const char* suffix = name.c_str() + prefix_len;
    char* end = nullptr;
    const long value = std::strtol(suffix, &end, 10);
    if (*suffix == '\0' || *end != '\0' || value < 0 ||
        value > std::numeric_limits<int>::max()) {
        return false;
    }
    layer = static_cast<int>(value);
    return true;
}

PersistentInput parse_persistent_input(const std::string& name) {
    PersistentInput input;
    if (parse_indexed_input_name(name, "cache_k", input.layer)) {
        input.kind = PersistentInputKind::KV_KEY;
    } else if (parse_indexed_input_name(name, "cache_v", input.layer)) {
        input.kind = PersistentInputKind::KV_VALUE;
    } else if (parse_indexed_input_name(name, "latent_cache", input.layer)) {
        input.kind = PersistentInputKind::LATENT_CACHE;
    } else if (parse_indexed_input_name(name, "gdn_state", input.layer)) {
        input.kind = PersistentInputKind::GDN_STATE;
    } else if (parse_indexed_input_name(name, "gdn_conv", input.layer)) {
        input.kind = PersistentInputKind::GDN_CONV;
    } else if (parse_indexed_input_name(name, "rwkv_state", input.layer)) {
        input.kind = PersistentInputKind::STATE;
    } else if (parse_indexed_input_name(name, "rwkv_att_shift", input.layer)) {
        input.kind = PersistentInputKind::ATT_SHIFT;
    } else if (parse_indexed_input_name(name, "rwkv_ffn_shift", input.layer)) {
        input.kind = PersistentInputKind::FFN_SHIFT;
    } else if (parse_indexed_input_name(name, "aux_state", input.layer)) {
        input.kind = PersistentInputKind::AUX_STATE;
    } else if (parse_indexed_input_name(name, "index_state", input.layer)) {
        // The DSA indexer's key cache (Hy4). Shares the auxiliary-state
        // storage path but keeps its own name so it cannot collide with
        // DeepSeek-V4's aux_state numbering.
        input.kind = PersistentInputKind::AUX_STATE;
    }
    return input;
}

void initialize_input_tensor(Tensor& tensor, const GraphNode& node) {
    tensor.prec = node.out_prec;
    for (int dim = 0; dim < 4; ++dim)
        tensor.shape[dim] = node.out_shape[dim];
    tensor.compute_strides();
}

volatile uint8_t g_package_warmup_sink = 0;

}  // namespace

LLMEngine::LLMEngine() : cpu_backend_(create_cpu_backend()) {}

LLMEngine::~LLMEngine() {
    clear_model_state();
}

void LLMEngine::clear_model_state() {
    engram_io_.reset();
    thread_pool_.park();

    // Graph tensors borrow package/shared-weight storage and backend buffers.
    // Drop the graphs and their execution pools before either owner.
    graph_prefill_ = Graph{};
    graph_decode_ = Graph{};
    graph_vision_ = Graph{};
    graph_mtp_ = Graph{};
    exec_ctx_prefill_ = ExecContext{};
    exec_ctx_decode_ = ExecContext{};
    exec_ctx_vision_ = ExecContext{};
    exec_ctx_mtp_ = ExecContext{};
    host_matmul_backend_.reset();
    metal_host_moe_backend_.reset();
    accelerator_backend_.reset();
    // Backends may hold long-lived resident expert leases. Drain device work
    // and release those leases before stopping/destroying their provider.
    // Readers still stop before invalidating the package mapping below.
    expert_cache_.reset();
    if (!cfg_.trace_path.empty())
        mollm_trace::write();

    caches_.clear();
    mtp_caches_.clear();
    auxiliary_states_.clear();
    mtp_auxiliary_states_.clear();
    qsa_append_states_.clear();
    embed_weight_ = nullptr;
    lm_head_weight_ = nullptr;
    vision_pos_embed_ = nullptr;
    persistent_pool_.clear();
    hidden_output_copy_.clear();
    mtp_hidden_output_copy_.clear();
    target_mtp_state_copy_.clear();
    draft_mtp_state_copy_.clear();
    target_mtp_state_ = Tensor{};
    draft_mtp_state_ = Tensor{};
    mtp_draft_hidden_device_ = Tensor{};
    mtp_pending_hidden_.clear();
    mtp_stats_ = MtpStats{};

    for (const auto& range : locked_dense_ranges_) {
        munlock(range.first, range.second);
    }
    locked_dense_ranges_.clear();

    // Standalone graph weights own their mappings. Package graph tensors point
    // into package_mmap_ or package_weights_storage_ instead.
    weight_map_.clear();
    shared_weights_.clear();
    packed_weights_.clear();
    prepared_weights_.clear();
    package_weight_map_.clear();
    mmap_weight_exclusion_ranges_.clear();

    if (package_mmap_) {
        munmap(package_mmap_, package_mmap_size_);
    }
    package_mmap_ = nullptr;
    package_mmap_size_ = 0;
    package_weights_base_ = nullptr;
    package_weights_size_ = 0;
    package_weights_storage_.clear();
    package_weights_resident_ = false;

    for (const auto& path : temp_files_) {
        std::remove(path.c_str());
    }
    temp_files_.clear();

    package_metadata_.clear();
    lm_head_fp32_acc_ = false;
    past_len_ = 0;
    mtp_past_len_ = 0;
    rope_position_delta_ = 0;
    multimodal_position_ids_.clear();
    active_vision_ = nullptr;
    active_image_token_id_ = -1;
    active_vision_cursor_ = 0;
    cfg_ = EngineConfig{};
    sampler_.configure(cfg_.sampling, nullptr, true);
    sampler_.reset();
}

size_t LLMEngine::warmup_package_weights() {
    if (!package_weights_base_ || package_weights_size_ == 0)
        return 0;
    if (package_weights_resident_)
        return 0;

    long page_size_long = sysconf(_SC_PAGESIZE);
    size_t page_size = page_size_long > 0 ? (size_t)page_size_long : 4096;

    const uint8_t* p = package_weights_base_;
    const size_t len = package_weights_size_;

    const auto expert_ranges =
        mollm::detail::normalize_byte_ranges(
            mmap_weight_exclusion_ranges_, len);

#if defined(MADV_WILLNEED)
    // Read ahead only the dense spans. Advising the entire package in SSD
    // mode would also pull the much larger expert aggregates into RAM.
    auto advise_dense = [&](size_t begin, size_t end) {
        if (begin >= end) return;
        const uintptr_t start = reinterpret_cast<uintptr_t>(p) + begin;
        const uintptr_t aligned_start = (start / page_size) * page_size;
        madvise(reinterpret_cast<void*>(aligned_start),
                end - begin + (start - aligned_start), MADV_WILLNEED);
    };
    size_t cursor = 0;
    for (const auto& range : expert_ranges) {
        advise_dense(cursor, range.begin);
        cursor = range.end;
    }
    advise_dense(cursor, len);
#endif

    uint8_t sink = 0;
    size_t warmed = 0;
    for (size_t off = 0; off < len; off += page_size) {
        if (mollm::detail::range_contains(expert_ranges, off))
            continue;
        sink ^= p[off];
        warmed += page_size;
    }
    if (len > 0 &&
        !mollm::detail::range_contains(expert_ranges, len - 1)) {
        sink ^= p[len - 1];
        warmed = std::min(len, warmed + 1);
    }
    g_package_warmup_sink ^= sink;
    return std::min(len, warmed);
}

size_t LLMEngine::lock_dense_package_weights() {
    if (!package_weights_mmap_backed() ||
        (!expert_cache_ && !cfg_.pin_gguf_dense_weights && !cfg_.offload_ple) ||
        !locked_dense_ranges_.empty()) {
        return 0;
    }

    // Touch first: mlock guarantees residency of mapped pages but does not
    // turn absent file pages into useful cache content by itself.
    const size_t warmed = warmup_package_weights();
    const size_t len = package_weights_size_;
    const uint8_t* base = package_weights_base_;
    const long system_page = sysconf(_SC_PAGESIZE);
    const size_t page_size =
        system_page > 0 ? static_cast<size_t>(system_page) : 4096;

    const auto expert_ranges =
        mollm::detail::normalize_byte_ranges(
            mmap_weight_exclusion_ranges_, len);

#if defined(MADV_DONTNEED)
    // Expert aggregates and dense weights with complete CPU sidecars are no
    // longer read through this mapping. Graph loading touched the latter to
    // build their packed representation, so proactively release those clean
    // file pages before locking the real dense working set and expert cache.
    for (const auto& range : expert_ranges) {
        if (range.begin >= range.end)
            continue;
        const uintptr_t raw_begin =
            reinterpret_cast<uintptr_t>(base) + range.begin;
        const uintptr_t raw_end =
            reinterpret_cast<uintptr_t>(base) + range.end;
        const uintptr_t aligned_begin =
            raw_begin / page_size * page_size;
        const uintptr_t aligned_end =
            (raw_end + page_size - 1) / page_size * page_size;
        madvise(
            reinterpret_cast<void*>(aligned_begin),
            aligned_end - aligned_begin, MADV_DONTNEED);
    }
#endif

    auto lock_range = [&](uint64_t begin, uint64_t end) -> bool {
        if (begin >= end)
            return true;
        const uintptr_t raw_begin = reinterpret_cast<uintptr_t>(base) + begin;
        const uintptr_t raw_end = reinterpret_cast<uintptr_t>(base) + end;
        const uintptr_t aligned_begin = raw_begin / page_size * page_size;
        const uintptr_t aligned_end =
            (raw_end + page_size - 1) / page_size * page_size;
        const size_t bytes = aligned_end - aligned_begin;
        void* address = reinterpret_cast<void*>(aligned_begin);
        if (mlock(address, bytes) != 0)
            return false;
        locked_dense_ranges_.push_back({address, bytes});
        return true;
    };

    uint64_t cursor = 0;
    bool complete = true;
    for (const auto& range : expert_ranges) {
        if (!lock_range(cursor, range.begin)) {
            complete = false;
            break;
        }
        cursor = std::max(cursor, range.end);
    }
    if (complete)
        complete = lock_range(cursor, len);
    size_t locked_sidecar_bytes = 0;
    size_t fp8_q8_sidecar_bytes = 0;
    size_t fp8_bf16_sidecar_bytes = 0;
    size_t other_sidecar_bytes = 0;
    if (complete) {
        // Matmul sidecars are the actual CPU working set for repacked
        // FP8/W8/W4/FP16 weights. Locking only their now-unused mmap sources
        // lets macOS compress or page these heap buffers under a large expert
        // cache, which makes the same GEMV several times slower in a full
        // layer rotation than in isolation.
        for (auto& [key, buffer] : packed_weights_) {
            (void)key;
            if (buffer.empty())
                continue;
            if (mlock(buffer.data(), buffer.size()) != 0) {
                complete = false;
                break;
            }
            locked_dense_ranges_.push_back(
                {buffer.data(), buffer.size()});
            locked_sidecar_bytes += buffer.size();
            constexpr char q8_suffix[] = "#fp8_q8dot";
            constexpr char bf16_suffix[] = "#fp8_bf16_fp16";
            const bool is_fp8_q8 =
                key.size() >= sizeof(q8_suffix) - 1 &&
                key.compare(key.size() - (sizeof(q8_suffix) - 1),
                            sizeof(q8_suffix) - 1, q8_suffix) == 0;
            const bool is_fp8_bf16 =
                key.size() >= sizeof(bf16_suffix) - 1 &&
                key.compare(key.size() - (sizeof(bf16_suffix) - 1),
                            sizeof(bf16_suffix) - 1, bf16_suffix) == 0;
            if (is_fp8_q8)
                fp8_q8_sidecar_bytes += buffer.size();
            else if (is_fp8_bf16)
                fp8_bf16_sidecar_bytes += buffer.size();
            else
                other_sidecar_bytes += buffer.size();
        }
        for (auto& [key, prepared] : prepared_weights_) {
            (void)key;
            if (!complete)
                break;
            for (auto& buffer : prepared.layouts) {
                if (buffer.empty())
                    continue;
                if (mlock(buffer.data(), buffer.size()) != 0) {
                    complete = false;
                    break;
                }
                locked_dense_ranges_.push_back(
                    {buffer.data(), buffer.size()});
                locked_sidecar_bytes += buffer.size();
                other_sidecar_bytes += buffer.size();
            }
        }
    }
    if (!complete) {
        const int err = errno;
        for (const auto& range : locked_dense_ranges_)
            munlock(range.first, range.second);
        locked_dense_ranges_.clear();
        std::fprintf(stderr, "Engine: could not lock package working set: %s\n",
                     std::strerror(err));
        return 0;
    }
    std::fprintf(
        stderr,
        "Engine: locked %.1f MB of mapped weights and %.1f MB of CPU "
        "sidecars (FP8-Q8 %.1f MB, FP8-BF16 %.1f MB, other %.1f MB)\n",
        warmed / 1e6, locked_sidecar_bytes / 1e6,
        fp8_q8_sidecar_bytes / 1e6, fp8_bf16_sidecar_bytes / 1e6,
        other_sidecar_bytes / 1e6);
    return warmed + locked_sidecar_bytes;
}

// ---------------------------------------------------------------------------
// load_graph — load one graph and set up CONSTANT nodes from shared weights
// ---------------------------------------------------------------------------

bool LLMEngine::load_mtp_companion() {
    namespace fs = std::filesystem;
    using json = nlohmann::json;
    auto fail = [](const std::string& reason) {
        std::fprintf(stderr, "Engine: invalid MTP companion: %s\n", reason.c_str());
        return false;
    };
    try {
        const fs::path directory = fs::canonical(cfg_.mtp_companion_dir);
        std::ifstream input(directory / "manifest.json");
        if (!input) return fail("missing completion manifest");
        const json manifest = json::parse(input);
        if (manifest.at("format") != "mollm-mtp-weight-bundle-v1" ||
            manifest.at("standalone_model") != false ||
            manifest.at("graph") != "model_mtp.graph" ||
            manifest.at("shared_target_weights") != json::array({"./embed_tokens.weights", "./lm_head.weights"}) ||
            !manifest.at("weights").is_object()) return fail("unsupported manifest contract");
        const int context = manifest.at("n_ctx").get<int>();
        const int sequence = manifest.at("seq_len").get<int>();
        if (context <= 0 || sequence <= 0) return fail("invalid context or sequence length");
        const fs::path graph_file = fs::canonical(directory / "model_mtp.graph");
        if (graph_file.parent_path() != directory) return fail("graph escapes bundle directory");
        const std::string graph_path = graph_file.string();
        if (!graph_load(graph_mtp_, graph_path.c_str())) return fail("invalid graph");
        const auto has_qsa = [](const Graph& graph) {
            return std::any_of(graph.nodes.begin(), graph.nodes.end(),
                [](const auto& node) { return node.op_type == OpType::QSA_INDEXER; });
        };
        // QSA state capacity is allocated from runtime n_ctx just like target
        // KV. Its exported capacity is not an additional context ceiling.
        // Dense drafts retain the export-time attention-budget restriction.
        if (context < cfg_.n_ctx && !has_qsa(graph_mtp_))
            return fail("insufficient dense draft context");
        if (has_qsa(graph_mtp_) != manifest.value("qsa", false))
            return fail("draft QSA graph/manifest mismatch");
        if (has_qsa(graph_prefill_) != has_qsa(graph_mtp_))
            return fail("target and draft must both enable QSA or both use dense attention");
        int64_t target_width = 0;
        for (uint32_t id : graph_mtp_.graph_inputs) {
            const auto& node = graph_mtp_.nodes[id];
            if (!node.params.str.empty() && node.params.str[0] == "target_hidden") {
                if (node.out_prec != Precision::FP32 || node.out_shape[1] != sequence ||
                    node.out_shape[2] != 1 || node.out_shape[3] != 1) return fail("invalid target state input");
                target_width = node.out_shape[0];
            }
        }
        if (target_width <= 0) return fail("missing target state input");
        if (graph_mtp_.graph_outputs.empty() || !lm_head_weight_) return fail("missing draft logits hidden/shared head");
        const auto& logits_hidden = graph_mtp_.nodes[graph_mtp_.graph_outputs.back()];
        if (logits_hidden.out_prec != Precision::FP32 || logits_hidden.out_shape[0] != lm_head_weight_->shape[1] ||
            logits_hidden.out_shape[2] != 1 || logits_hidden.out_shape[3] != 1)
            return fail("draft logits hidden width mismatch");
        auto draft_tap = graph_mtp_.metadata.find("mtp_state_output_node");
        if (draft_tap == graph_mtp_.metadata.end()) {
            if (logits_hidden.out_shape[0] != target_width) return fail("missing wide recursive draft state");
        } else {
            size_t end = 0;
            const auto id = std::stoul(draft_tap->second, &end);
            if (end != draft_tap->second.size() || id >= graph_mtp_.nodes.size() ||
                std::find(graph_mtp_.graph_outputs.begin(), graph_mtp_.graph_outputs.end(), id) == graph_mtp_.graph_outputs.end())
                return fail("invalid retained draft state tap");
            const auto& state = graph_mtp_.nodes[id];
            if (state.out_prec != Precision::FP32 || state.out_shape[0] != target_width ||
                state.out_shape[2] != 1 || state.out_shape[3] != 1) return fail("recursive draft state width mismatch");
        }
        for (const Graph* graph : {&graph_prefill_, &graph_decode_}) {
            if (graph->graph_outputs.empty()) return fail("missing target output");
            uint32_t id = graph->graph_outputs.back();
            auto tap = graph->metadata.find("mtp_state_output_node");
            if (tap != graph->metadata.end()) {
                size_t end = 0;
                const auto value = std::stoul(tap->second, &end);
                if (end != tap->second.size() || value >= graph->nodes.size()) return fail("invalid target state tap");
                id = static_cast<uint32_t>(value);
                if (std::find(graph->graph_outputs.begin(), graph->graph_outputs.end(), id) == graph->graph_outputs.end())
                    return fail("target state is not retained");
            }
            const auto& state = graph->nodes[id];
            if (state.out_prec != Precision::FP32 || state.out_shape[0] != target_width ||
                state.out_shape[2] != 1 || state.out_shape[3] != 1) return fail("target state width mismatch");
        }
        std::unordered_set<std::string> used;
        for (auto& node : graph_mtp_.nodes) {
            if (node.op_type != OpType::CONSTANT || node.params.str.empty()) continue;
            const std::string reference = node.params.str[0];
            if (reference == "./embed_tokens.weights" || reference == "./lm_head.weights") continue;
            auto entry = manifest.at("weights").find(reference);
            std::string filename;
            const bool dedicated = entry != manifest.at("weights").end();
            if (dedicated) {
                filename = entry->at("file").get<std::string>();
                if (reference != "./" + filename || package_weight_map_.count(reference))
                    return fail("dedicated weight collides with target package");
            } else {
                // GraphBuilder materializes inline constants outside the
                // streamed-weight manifest. Accept only its exact node-local
                // scalar or QSA frequency filename/FP32 shape, never an arbitrary file.
                filename = "model_mtp_const_" + std::to_string(node.id) + ".weights";
                const bool qsa_frequency = std::any_of(graph_mtp_.nodes.begin(), graph_mtp_.nodes.end(),
                    [&](const auto& user) {
                        return user.op_type == OpType::QSA_INDEXER && user.inputs.size() == 8 &&
                            user.inputs[3] == node.id && user.params.i32.size() == 5 &&
                            user.params.i32[2] >= 2 && user.params.i32[2] <= 256 &&
                            node.out_shape[0] == user.params.i32[2] / 2;
                    });
                if (reference != filename || node.out_prec != Precision::FP32 ||
                    (node.out_shape[0] != 1 && !qsa_frequency) || node.out_shape[1] != 1 || node.out_shape[2] != 1 || node.out_shape[3] != 1)
                    return fail("unlisted weight reference");
            }
            if (filename.empty() || fs::path(filename).filename() != filename || filename == "." || filename == "..")
                return fail("non-local weight path");
            const fs::path file = fs::canonical(directory / filename);
            if (file.parent_path() != directory) return fail("weight escapes bundle directory");
            MappedFile weight;
            if (!weight.open(file.c_str())) return fail("invalid weight header: " + filename);
            const auto& header = weight.header();
            if (header.precision != static_cast<uint32_t>(node.out_prec)) return fail("weight precision mismatch: " + filename);
            for (int d = 0; d < 4; ++d)
                if (node.out_shape[d] <= 0 || header.shape[d] != static_cast<uint64_t>(node.out_shape[d]))
                    return fail("weight shape mismatch: " + filename);
            if (dedicated) {
                if (fs::file_size(file) != entry->at("bytes").get<uint64_t>()) return fail("weight size mismatch: " + filename);
                const auto& shape = entry->at("shape");
                if (!shape.is_array() || shape.empty() || shape.size() > 4) return fail("invalid manifest shape");
                for (size_t d = 0; d < shape.size(); ++d)
                    if (shape[d].get<uint64_t>() != header.shape[d]) return fail("manifest shape mismatch");
                const std::string precision = header.precision == static_cast<uint32_t>(Precision::FP16) ? "FP16" :
                    header.precision == static_cast<uint32_t>(Precision::FP32) ? "FP32" : "";
                if (precision.empty() || entry->at("precision") != precision) return fail("unsupported manifest precision");
                used.insert(reference);
            }
            node.params.str[0] = file.string();
        }
        if (used.size() != manifest.at("weights").size()) return fail("unused manifest weights");
        if (!load_graph(graph_mtp_, exec_ctx_mtp_, graph_path.c_str(), true)) return false;
        std::fprintf(stderr, "Engine: loaded MTP companion %s (%zu dedicated weights)\n", directory.c_str(), used.size());
        return true;
    } catch (const std::exception& exception) {
        return fail(exception.what());
    }
}

bool LLMEngine::load_graph(Graph& g, ExecContext& exec_ctx, const char* path,
                           bool already_loaded) {
    if (!already_loaded && !graph_load(g, path)) {
        fprintf(stderr, "Engine: failed to load graph %s\n", path);
        return false;
    }

    // Older V4.1 packages declared the candidate mask as persistent
    // input storage sized for the build-time prefill. All its readers
    // are in the same forward pass as the producer.
    for (const auto& node : g.nodes) {
        if (node.op_type != OpType::DSV41_INDEX ||
            graph_params::get_i32(node.params, 4, 0) != 1)
            continue;
        if (node.inputs.size() < 7 || node.inputs[4] >= g.nodes.size())
            return false;
        auto& workspace = g.nodes[node.inputs[4]];
        if (workspace.op_type == OpType::DSV41_CANDIDATE_BUFFER)
            continue;
        if (workspace.op_type != OpType::INPUT || workspace.out_prec != Precision::RAW_U8 ||
            workspace.params.str.empty() ||
            parse_persistent_input(workspace.params.str[0]).kind != PersistentInputKind::AUX_STATE)
            return false;
        workspace.op_type = OpType::DSV41_CANDIDATE_BUFFER;
        workspace.params = {};
        workspace.dim_expr[1] = {DIM_SEQ, 0};
        g.graph_inputs.erase(std::remove(g.graph_inputs.begin(), g.graph_inputs.end(), workspace.id),
                             g.graph_inputs.end());
    }

    const auto model_variant = package_metadata_.find("model_variant");
    const bool v41_package = model_variant != package_metadata_.end() &&
                             model_variant->second == "deepseek-v4.1";
    if (v41_package && (&g == &graph_prefill_ || &g == &graph_decode_)) {
        const auto ctx = package_metadata_.find("n_ctx");
        if (ctx == package_metadata_.end() ||
            !mollm::grow_v41_context(g, std::atoi(ctx->second.c_str()), cfg_.n_ctx)) {
            std::fprintf(stderr, "Engine: invalid DeepSeek-V4.1 context or auxiliary state layout\n");
            return false;
        }
    }

    // Repair legacy Hy4 graph conventions in memory, without rewriting the
    // weight package: GGUF rotary pairing and the shared-expert clamp.
    const auto architecture = package_metadata_.find("architecture");
    if (architecture != package_metadata_.end() && architecture->second == "hy-v4") {
        // Older Hy4 exports recorded RoPE settings only in the package JSON.
        // Input preparation reads graph metadata; retain explicit graph values
        // and recover missing settings before configuring the runtime.
        for (const char* key : {"rope_dim", "rope_theta"}) {
            const auto value = package_metadata_.find(key);
            if (value != package_metadata_.end())
                g.metadata.emplace(key, value->second);
        }
        const auto quantization = package_metadata_.find("quantization");
        // Earlier GGUF exports used the Transformers rotate_half convention,
        // but their weights follow the GGUF reference's consecutive pairs.
        // New exports record the convention explicitly and need no repair.
        const bool hy4_gguf = quantization != package_metadata_.end() &&
            (quantization->second == "gguf-native-blocks" ||
             quantization->second == "gguf-dequant-fp16");
        const bool legacy_gguf_rope = hy4_gguf &&
            package_metadata_.find("rope_interleave") == package_metadata_.end();
        if (hy4_gguf) g.metadata.emplace("lm_head_fp32_acc", "1");
        for (auto& node : g.nodes) {
            // GGUF reference MLA retains its latent K/V in FP32. Rounding
            // this shared state to FP16 perturbs subsequent expert routing.
            if (hy4_gguf && node.op_type == OpType::INPUT &&
                !node.params.str.empty() &&
                parse_persistent_input(node.params.str[0]).kind ==
                    PersistentInputKind::LATENT_CACHE) {
                node.out_prec = Precision::FP32;
            }
            if (hy4_gguf && node.op_type == OpType::HY4_INDEXER &&
                node.params.i32.size() == 8) {
                node.params.i32.push_back(0); // FP32 projections, cache, scores
            }
            // GGUF residual streams stay FP32; only older graphs omitted the
            // explicit HF BF16-emulation flag. Preserve explicit new settings.
            if (hy4_gguf && node.params.i32.size() == 2 &&
                (node.op_type == OpType::HC_PRE_ID ||
                 node.op_type == OpType::HC_POST_ID ||
                 node.op_type == OpType::HC_HEAD_ID)) {
                node.params.i32.push_back(0);
            }
            if (legacy_gguf_rope && node.op_type == OpType::ROTARY_EMBED &&
                node.params.i32.size() >= 2) {
                node.params.i32[1] = 1;
            }
            if (node.op_type == OpType::MOE && node.params.f32.size() < 3) {
                node.params.f32 = {graph_params::get_f32(node.params, 0, 1.0f),
                                   graph_params::get_f32(node.params, 1, 0.0f), 0.0f};
            }
        }
    }
    if (!cfg_.qsa_companion_dir.empty() && (&g == &graph_prefill_ || &g == &graph_decode_)) {
        std::string error;
        if (cfg_.device != Device::CUDA || cfg_.static_padded ||
            package_metadata_["architecture"] != "qwen4-exp" ||
            !attach_qsa_companion(g, cfg_.qsa_companion_dir, cfg_.n_ctx, error)) {
            std::fprintf(stderr, "Engine: cannot attach CUDA text QSA companion: %s\n", error.c_str());
            return false;
        }
        std::fprintf(stderr, "Engine: attached QSA companion to %s graph (context=%d)\n",
                     &g == &graph_prefill_ ? "prefill" : "decode", cfg_.n_ctx);
    }
    if (!cfg_.dspark_target_layers.empty() && (&g == &graph_prefill_ || &g == &graph_decode_) &&
        !attach_dspark_target_states(g, cfg_.dspark_target_layers)) {
        std::fprintf(stderr, "Engine: cannot bind DSpark target layers in %s\n", path);
        return false;
    }

    // Old Qwen4 packages already contain the pre-collapse HC tensor. Retain
    // that exact producer in memory, without rewriting weights or adding math.
    if (!cfg_.mtp_companion_dir.empty() && (&g == &graph_prefill_ || &g == &graph_decode_) &&
        !g.metadata.count("mtp_state_output_node") &&
        package_metadata_["architecture"] == "qwen4-exp") {
        if (g.graph_outputs.empty()) return false;
        const auto& last = g.nodes[g.graph_outputs.back()];
        if (last.op_type != OpType::GR_REDUCE || last.inputs.size() != 2) return false;
        const auto& norm = g.nodes[last.inputs[0]];
        if (norm.op_type != OpType::GROUP_RMS_NORM || norm.inputs.size() != 2) return false;
        const auto& gamma = g.nodes[norm.inputs[1]];
        if (gamma.op_type != OpType::CONSTANT || gamma.params.str.empty() ||
            gamma.params.str[0] != "./model_language_model_hyper_connection_mixer_hc_norm_weight.weights") return false;
        const auto& state = g.nodes[norm.inputs[0]];
        if (state.op_type != OpType::GR_INJECT || state.out_prec != Precision::FP32 ||
            state.out_shape[0] != norm.out_shape[0] || state.out_shape[2] != 1 || state.out_shape[3] != 1)
            return false;
        g.graph_outputs.insert(g.graph_outputs.end() - 1, state.id);
        g.metadata["mtp_state_output_node"] = std::to_string(state.id);
    }

    // Resolve graph directory for relative weight paths
    std::string graph_dir = path;
    size_t slash = graph_dir.find_last_of("/\\");
    if (slash != std::string::npos)
        graph_dir = graph_dir.substr(0, slash + 1);
    else
        graph_dir = "./";

    // DSV4_GROUPED_LINEAR consumes the checkpoint's native FP8 bytes
    // directly. Its specialized kernel deliberately emulates the reference
    // BF16 materialization and does not use the generic Q8-dot sidecar.
    std::unordered_set<uint32_t> native_fp8_weight_nodes;
    for (const auto& node : g.nodes) {
        if (node.op_type == OpType::DSV4_GROUPED_LINEAR &&
            node.inputs.size() >= 2) {
            native_fp8_weight_nodes.insert(node.inputs[1]);
        }
    }

    const auto routed_expert_rows = mollm::routed_fp16_expert_rows(g);
    const bool build_cpu_weight_sidecars =
        !(already_loaded && &g == &graph_mtp_ && cfg_.device == Device::CUDA) &&
        (!accelerator_backend_ ||
        exec_ctx.backend != accelerator_backend_.get() ||
        accelerator_backend_->wants_cpu_weight_sidecars());
    // Validated CUDA companions contain only canonical FP16/FP32 weights.
    // GPU preparation consumes those directly; optional CPU fallback can also
    // read the original row-major mapping. Do not create/lock another ~5 GiB
    // of unused CPU expert layouts alongside the resident GPU draft.

    for (auto& node : g.nodes) {
        if (node.op_type != OpType::CONSTANT || node.params.str.empty())
            continue;

        std::string wref = node.params.str[0];
        const bool v41_lm_head = v41_package && (wref == "./lm_head.weights" || wref == "lm_head.weights");
        std::string wpath = wref;
        if (wpath[0] != '/' && (wpath.size() < 2 || wpath[1] != ':')) {
            wpath = graph_dir + wpath;
        }

        auto& t = g.runtime.tensors[node.id];
        if (already_loaded && &g == &graph_mtp_ &&
            (wref == "./embed_tokens.weights" || wref == "./lm_head.weights")) {
            const Tensor* shared = wref == "./embed_tokens.weights" ? embed_weight_ : lm_head_weight_;
            if (!shared) return false;
            for (int dim = 0; dim < 4; ++dim)
                if (shared->shape[dim] != node.out_shape[dim]) return false;
            t = *shared;
            continue;
        }

        // Helper: set up weight tensor.
        auto setup_weight = [&](void* data, Precision file_prec, bool bf16_values = false) {
            t.prec = file_prec;
            t.bf16_values = bf16_values;
            int64_t dim0 = node.out_shape[0]; // N
            int64_t dim1 = node.out_shape[1]; // K
            t.shape[0] = dim0;
            t.shape[1] = dim1;
            t.shape[2] = node.out_shape[2];
            t.shape[3] = node.out_shape[3];
            t.compute_strides();
            t.data = data;
            t.rowmajor_data = data;
            t.device.buffer = nullptr;
            t.device.offset = 0;
            t.device.scales_buffer = nullptr;
            t.device.scales_offset = 0;
            t.mem_type = MemoryType::EXTERNAL;
            t.is_interleaved = false;
            t.is_q4_repacked = false;
            t.is_q4_g32_packed = false;
            t.is_q4_g128_packed = false;
            t.q8_repack_data = nullptr;
            t.fp8_bf16_fp16_data = nullptr;
            t.fp32_bf16_data = nullptr;
            t.q4_repack_data = nullptr;
            t.q4_g32_data = nullptr;
            t.q4_g128_data = nullptr;
            t.prepared = {};
            // Prepare accelerator storage while t.data still points at the raw
            // package bytes. CPU load-time packing may replace t.data later.
            if (accelerator_backend_ &&
                exec_ctx.backend == accelerator_backend_.get() &&
                t.prec != Precision::INT4 &&
                t.prec != Precision::INT8) {
                const auto expert = routed_expert_rows.find(node.id);
                if (t.prec == Precision::FP16 && expert != routed_expert_rows.end())
                    accelerator_backend_->wrap_routed_expert_weight(t, expert->second);
                else if (v41_lm_head)
                    accelerator_backend_->wrap_lm_head_weight(t);
                else
                    accelerator_backend_->wrap_weight(t);
            }
        };

        // Quantized layout metadata is only known after parsing the weight
        // header, so let the accelerator perform its second preparation pass.
        auto finalize_accelerator_weight = [&]() {
            if (accelerator_backend_ &&
                exec_ctx.backend == accelerator_backend_.get()) {
                if (t.prec == Precision::INT8)
                    accelerator_backend_->wrap_weight(t);
                const bool is_aggregate_expert =
                    mollm::detail::is_routed_expert_aggregate_ref(wref);
                accelerator_backend_->wrap_weight_int4(
                    t, is_aggregate_expert);
            }
        };

        bool accelerator_fp8 = false;
        auto prepare_layouts = [&](const std::string& key, const void* data, bool lookup) {
            const bool grouped = native_fp8_weight_nodes.count(node.id) != 0;
            if (t.prec == Precision::FP8_E4M3 && accelerator_backend_ &&
                exec_ctx.backend == accelerator_backend_.get() &&
                !accelerator_backend_->prepare_fp8_weight(t, grouped, accelerator_fp8))
                return false;
            if (build_cpu_weight_sidecars && !accelerator_fp8) {
                host_prepare_matmul_weight(t, key, data, packed_weights_, prepared_weights_,
                                           !lookup, !grouped);
                if (grouped) host_prepare_fp8_bf16_fp16_weight(t, key, data, packed_weights_);
            }
            return true;
        };

        if (wref == "__qsa_frequency__") {
            if (node.out_prec != Precision::FP32 || node.out_shape[0] <= 0 ||
                node.out_shape[1] != 1 || node.params.f32.size() != size_t(node.out_shape[0]))
                return false;
            const std::string key = "#qsa_frequency_" + std::to_string(node.out_shape[0]);
            auto& storage = packed_weights_[key];
            const size_t bytes = node.params.f32.size() * sizeof(float);
            if (storage.empty()) {
                storage.resize(bytes);
                std::memcpy(storage.data(), node.params.f32.data(), bytes);
            } else if (storage.size() != bytes || std::memcmp(storage.data(), node.params.f32.data(), bytes)) {
                return false;
            }
            setup_weight(storage.data(), Precision::FP32);
            continue;
        }

        // Package mode: resolve weight from package mmap via offset map.
        // The weight path (e.g. "./foo.weights") is looked up in
        // package_weight_map_ to find (offset, size) within the weights region.
        if (package_weights_base_ != nullptr) {
            auto pit = package_weight_map_.find(wref);
            if (pit == package_weight_map_.end())
                pit = package_weight_map_.find(wpath);
            const MoeExpertTensorSource* expert_source = nullptr;
            if (expert_cache_) {
                expert_source = expert_cache_->find_source(wref);
                if (!expert_source)
                    expert_source = expert_cache_->find_source(wpath);
            }
            if (expert_source) {
                if (node.out_shape[0] != (int64_t)expert_source->spec.rows *
                                             expert_source->spec.num_experts ||
                    node.out_shape[1] != expert_source->spec.cols) {
                    fprintf(stderr,
                            "Engine: MoE expert shape mismatch for %s\n",
                            wref.c_str());
                    return false;
                }
                setup_weight(nullptr, expert_source->spec.precision);
                t.expert_source = expert_source;
                t.group_size = expert_source->spec.group_size;
                t.groups_per_row = expert_source->spec.groups_per_row;
                t.num_groups = static_cast<uint32_t>(node.out_shape[0]) *
                               expert_source->spec.groups_per_row;
                // Do not set data/scales or invoke load-time packing: that
                // would fault or duplicate every routed expert tensor.
                continue;
            }
            if (pit != package_weight_map_.end()) {
                const uint8_t* blob =
                    package_weights_base_ + pit->second.first;
                MappedFile::Header weight_header;
                if (!MappedFile::parse_header(
                        blob, static_cast<size_t>(pit->second.second),
                        weight_header)) {
                    fprintf(stderr,
                            "Engine: package weight %s has an invalid header "
                            "or range\n",
                            wref.c_str());
                    return false;
                }
                void* data = const_cast<uint8_t*>(
                    blob + weight_header.data_offset);
                const void* scales = weight_header.scales_size
                    ? blob + weight_header.scales_offset : nullptr;
                const Precision precision =
                    static_cast<Precision>(weight_header.precision);
                if (gguf_k_block_bytes(precision) && accelerator_backend_ &&
                    exec_ctx.backend == accelerator_backend_.get()) {
                    fprintf(stderr,
                            "Engine: GGUF quantized weight %s currently requires CPU execution\n",
                            wref.c_str());
                    return false;
                }
                const bool cpu_weight = build_cpu_weight_sidecars;
                auto align_package_region =
                    [&](const void* source, uint64_t size, size_t alignment,
                        const char* suffix) -> void* {
                    if (!source || alignment <= 1 ||
                        reinterpret_cast<uintptr_t>(source) % alignment == 0) {
                        return const_cast<void*>(source);
                    }
                    if (size > SIZE_MAX - (alignment - 1))
                        return nullptr;
                    auto& storage = packed_weights_[wref + suffix];
                    if (storage.empty()) {
                        storage.resize(static_cast<size_t>(size) +
                                       alignment - 1);
                        const uintptr_t base =
                            reinterpret_cast<uintptr_t>(storage.data());
                        const uintptr_t aligned =
                            (base + alignment - 1) & ~(alignment - 1);
                        std::memcpy(reinterpret_cast<void*>(aligned), source,
                                    static_cast<size_t>(size));
                    }
                    const uintptr_t base =
                        reinterpret_cast<uintptr_t>(storage.data());
                    return reinterpret_cast<void*>(
                        (base + alignment - 1) & ~(alignment - 1));
                };
                if (cpu_weight) {
                    size_t data_alignment = 1;
                    if (precision == Precision::FP32 ||
                        precision == Precision::INT32 ||
                        (precision == Precision::INT4 &&
                         (weight_header.flags &
                          (MappedFile::FLAG_INT4_BG32 |
                           MappedFile::FLAG_INT4_BG128)))) {
                        data_alignment = alignof(float);
                    } else if (precision == Precision::FP16) {
                        data_alignment = alignof(uint16_t);
                    }
                    data = align_package_region(
                        data, weight_header.data_size, data_alignment,
                        "#aligned_data");
                    if (scales &&
                        (precision == Precision::INT8 ||
                         precision == Precision::INT4)) {
                        scales = align_package_region(
                            scales, weight_header.scales_size, alignof(float),
                            "#aligned_scales");
                    }
                    if (!data || (weight_header.scales_size && !scales)) {
                        fprintf(stderr,
                                "Engine: failed to align package weight %s\n",
                                wref.c_str());
                        return false;
                    }
                }
                if ((weight_header.flags &
                     MappedFile::FLAG_EXPERT_INTERLEAVED) != 0) {
                    const auto experts_it =
                        package_metadata_.find("num_experts");
                    const int experts = experts_it != package_metadata_.end()
                        ? std::atoi(experts_it->second.c_str()) : 0;
                    const uint64_t rows = weight_header.shape[0];
                    const uint64_t cols = weight_header.shape[1];
                    if (weight_header.precision !=
                            static_cast<uint32_t>(Precision::MXFP4) ||
                        experts <= 0 || rows % experts != 0 ||
                        cols == 0 || cols % 32 != 0 ||
                        rows > std::numeric_limits<uint64_t>::max() / cols) {
                        fprintf(stderr,
                                "Engine: unsupported expert-interleaved "
                                "weight %s\n", wref.c_str());
                        return false;
                    }
                    const uint64_t elements = rows * cols;
                    const uint64_t data_bytes = elements / 2;
                    const uint64_t scale_bytes = elements / 32;
                    const bool compact = weight_header.flags & MappedFile::FLAG_MXFP4_COMPACT_SCALES;
                    if (compact && !((rows / experts == 4608 && cols == 5120) ||
                                     (rows / experts == 5120 && cols == 2304)))
                        return false;
                    const uint64_t compact_bytes = compact ? 4 * rows * (1 + ((cols / 32 + 31) / 32)) : 0;
                    if (data_bytes > SIZE_MAX || scale_bytes > SIZE_MAX ||
                        data_bytes + scale_bytes + compact_bytes != weight_header.data_size) {
                        fprintf(stderr,
                                "Engine: invalid expert-interleaved payload "
                                "for %s\n", wref.c_str());
                        return false;
                    }
                    auto [storage_it, inserted] = packed_weights_.try_emplace(
                        wref + "#expert_native");
                    std::vector<uint8_t>& storage = storage_it->second;
                    if (inserted || storage.empty()) {
                        storage.resize(static_cast<size_t>(
                            data_bytes + scale_bytes));
                        const size_t expert_data =
                            static_cast<size_t>(data_bytes / experts);
                        const size_t expert_scales =
                            static_cast<size_t>(scale_bytes / experts);
                        const size_t expert_stride =
                            expert_data + expert_scales + compact_bytes / experts;
                        const uint8_t* source =
                            blob + weight_header.data_offset;
                        uint8_t* data_out = storage.data();
                        uint8_t* scales_out =
                            storage.data() + data_bytes;
                        for (int expert = 0; expert < experts; ++expert) {
                            std::memcpy(
                                data_out + expert * expert_data,
                                source + expert * expert_stride,
                                expert_data);
                            std::memcpy(
                                scales_out + expert * expert_scales,
                                source + expert * expert_stride + expert_data,
                                expert_scales);
                        }
                    }
                    data = storage.data();
                    scales = storage.data() + data_bytes;
                    weight_header.flags &=
                        ~(MappedFile::FLAG_EXPERT_INTERLEAVED | MappedFile::FLAG_MXFP4_COMPACT_SCALES);
                    weight_header.data_size = data_bytes;
                    weight_header.scales_size = scale_bytes;
                }
                const bool bf16_bits = precision == Precision::FP16 &&
                    (weight_header.flags & MappedFile::FLAG_FP16_BF16_BITS) != 0;
                weight_header.flags &= ~MappedFile::FLAG_FP16_BF16_BITS;
                Precision loaded_precision = precision;
                const bool native_cuda_head = v41_lm_head && cfg_.device == Device::CUDA &&
                    accelerator_backend_ && exec_ctx.backend == accelerator_backend_.get() &&
                    node.out_shape[0] == 129280 && node.out_shape[1] == 5120;
                if (bf16_bits && native_cuda_head &&
                    weight_header.data_size != size_t(node.out_shape[0]) * node.out_shape[1] * sizeof(uint16_t)) {
                    std::fprintf(stderr, "Engine: BF16 LM head has an invalid payload size\n");
                    return false;
                }
                if (bf16_bits && !native_cuda_head && wref.find("embed_tokens") == std::string::npos) {
                    // A linear layer: widen to FP32, which holds every BF16
                    // value, and keep the mark for backends that reproduce
                    // the reference's BF16 matmul.
                    const size_t elements = static_cast<size_t>(weight_header.data_size) / 2;
                    auto& widened = packed_weights_[wref + "#bf16_fp32"];
                    widened.resize(elements * sizeof(float));
                    const auto* bits = static_cast<const uint16_t*>(data);
                    auto* values = reinterpret_cast<uint32_t*>(widened.data());
                    for (size_t i = 0; i < elements; ++i) values[i] = static_cast<uint32_t>(bits[i]) << 16;
                    data = widened.data();
                    loaded_precision = Precision::FP32;
                    weight_header.precision = static_cast<uint32_t>(Precision::FP32);
                    weight_header.data_size = elements * sizeof(float);
                }
                setup_weight(data, loaded_precision, bf16_bits);
                if (bf16_bits && native_cuda_head && !t.device.buffer)
                    return false;
                if (!mollm::detail::configure_weight_metadata(
                        t, weight_header, scales, wref.c_str())) {
                    return false;
                }

                const bool lookup_table =
                    wref.find("embed_tokens") != std::string::npos ||
                    wref.find(
                        "ple_embedding_ngram_embedding_weight") !=
                        std::string::npos ||
                    wref.find("vision_pos_embed.weights") !=
                        std::string::npos;
                // Resident accelerators consume package-native weights or
                // their own prepared layouts. Avoid duplicating CPU sidecars
                // unless the selected backend still needs reference fallback.
                if (!(bf16_bits && native_cuda_head) && !prepare_layouts(wref, data, lookup_table)) return false;
                // Sidecar-backed weights no longer need their original pages.
                // Native GGUF expert blocks stay pageable. The optional dense
                // pinning mode keeps only the always-used GGUF blocks resident.
                const bool complete_cpu_sidecar =
                    (t.prec == Precision::FP8_E4M3 &&
                     (t.q8_repack_data || t.fp8_bf16_fp16_data)) ||
                    (t.prec == Precision::INT8 && t.q8_repack_data &&
                     t.scales) ||
                    (t.prec == Precision::FP32 && t.fp32_bf16_data) ||
                    (t.prec == Precision::FP16 && t.is_interleaved &&
                     t.data != data);
                const bool gguf_source_to_skip =
                    gguf_k_block_bytes(t.prec) &&
                    (!(cfg_.pin_gguf_dense_weights || expert_cache_) ||
                     mollm::detail::is_routed_expert_aggregate_ref(wref));
                // Offloaded decode only looks up a few embedding rows. Keep
                // the table mapped, but avoid warming and wiring every row at
                // the expense of memory available for expert reads. Explicit
                // dense pinning still requests the original resident policy.
                const bool pageable_lookup =
                    expert_cache_ && lookup_table &&
                    !cfg_.pin_gguf_dense_weights;
                if (accelerator_fp8 || complete_cpu_sidecar || gguf_source_to_skip ||
                    pageable_lookup) {
                    mmap_weight_exclusion_ranges_.push_back(
                        {pit->second.first, pit->second.second});
                }
                // PLE is a 47+ GiB random-access embedding table. Keep its
                // package mapping available for lookup, but do not fault and
                // mlock every page during dense-weight warmup.
                if (wref.find("ple_embedding_ngram_embedding_weight") != std::string::npos ||
                    wref.compare(0, sizeof("./engram_table_") - 1, "./engram_table_") == 0) {
                    mmap_weight_exclusion_ranges_.push_back(
                        {pit->second.first, pit->second.second});
                    // The lookup reads a few scattered rows at a time; through
                    // the mapping those are 39 serial page faults. The pointer
                    // minus its file offset locates the table in the package.
                    // Offsets in the weight map are relative to the weights
                    // section; the transport needs them relative to the file.
                    if (!engram_io_ && wref.find("./engram_table_") == 0) {
                        const char* prefetch = std::getenv("MOLLM_ENGRAM_PREFETCH");
                        const bool early = cfg_.device == Device::CUDA &&
                            (!prefetch || std::strcmp(prefetch, "0") != 0);
                        const char* batch = std::getenv("MOLLM_ENGRAM_BATCH_PREFETCH");
                        engram_io_ = mollm::open_engram_io(cfg_.package_path, package_mmap_, early,
                                                           batch && std::strcmp(batch, "1") == 0);
                    }
                }
                finalize_accelerator_weight();
                continue;
            }
        }

        // File mode: resolve the shared mapping once, then configure the
        // graph tensor identically for cache hits and newly opened files.
        auto it = weight_map_.find(wpath);
        size_t weight_index = 0;
        if (it != weight_map_.end()) {
            weight_index = it->second;
        } else {
            MappedFile mf;
            if (!mf.open(wpath.c_str())) {
                fprintf(stderr, "Engine: failed to load weight %s\n",
                        wpath.c_str());
                return false;
            }
            weight_index = shared_weights_.size();
            weight_map_[wpath] = weight_index;
            shared_weights_.push_back(std::move(mf));
        }

        const MappedFile& mapped = shared_weights_[weight_index];
        if (gguf_k_block_bytes(
                static_cast<Precision>(mapped.header().precision)) &&
            accelerator_backend_ &&
            exec_ctx.backend == accelerator_backend_.get()) {
            fprintf(stderr,
                    "Engine: GGUF quantized weight %s currently requires CPU execution\n",
                    wref.c_str());
            return false;
        }
        setup_weight(
            const_cast<void*>(mapped.data()),
            static_cast<Precision>(mapped.header().precision));
        if (!mollm::detail::configure_weight_metadata(
                t, mapped.header(), mapped.scales(), wpath.c_str())) {
            return false;
        }

        // Lookup tables stay row-major; linear weights, including lm_head,
        // receive their CPU matmul layouts at load time.
        const bool lookup_table =
            t.prec == Precision::INT32 ||
            node.params.str[0].find("embed_tokens") != std::string::npos ||
            node.params.str[0].find("vision_pos_embed.weights") !=
                std::string::npos;
        if (!prepare_layouts(wpath, t.data, lookup_table)) return false;
        finalize_accelerator_weight();
    }

    // Register immutable host metadata before the first prompt. The CPU
    // fallback also discovers tables lazily if a graph lacks host constants.
    if (engram_io_ && &g == &graph_prefill_) {
        const auto& tensors = g.runtime.tensors;
        for (const auto& node : g.nodes) {
            if (node.op_type != OpType::ENGRAM_LOOKUP || node.inputs.size() != 8 ||
                std::any_of(node.inputs.begin(), node.inputs.end(),
                            [&](uint32_t id) { return id >= tensors.size(); })) continue;
            const auto& ids = node.inputs;
            const auto& params = node.params;
            mollm::register_engram_table(engram_io_.get(), tensors[ids[4]], tensors[ids[5]],
                tensors[ids[6]], tensors[ids[7]], graph_params::get_i32(params, 0, 0),
                graph_params::get_i32(params, 1, 0), graph_params::get_i32(params, 2, 0),
                graph_params::get_i32(params, 3, -1));
        }
    }

    // Find special externally-driven weights. lm_head is stored explicitly in
    // the package and is treated as a normal matmul weight.
    for (auto& node : g.nodes) {
        if (already_loaded && &g == &graph_mtp_) break;
        if (node.op_type == OpType::CONSTANT && !node.params.str.empty()) {
            const std::string& wref = node.params.str[0];
            if (wref.find("embed_tokens") != std::string::npos) {
                embed_weight_ = &g.runtime.tensors[node.id];
            } else if (wref.find("lm_head") != std::string::npos) {
                lm_head_weight_ = &g.runtime.tensors[node.id];
            } else if (wref.find("vision_pos_embed.weights") !=
                       std::string::npos) {
                vision_pos_embed_ = &g.runtime.tensors[node.id];
            }
        }
    }

    exec_ctx.graph = &g;
    exec_ctx.pool = &g.runtime.pool;
    exec_ctx.thread_pool = &thread_pool_;
    // Prepare liveness and reshape-view contracts under the same policy used
    // by execution. Decode plans retain their conservative captured lifetimes.
    mollm_prefill::LogicalBatchScope logical_scope(exec_ctx.backend,
        cfg_.cuda_prefill_logical_batch && &g == &graph_prefill_);
    if (!logical_scope.entered) {
        std::fprintf(stderr, "Engine: backend rejected logical prefill batching\n");
        return false;
    }
    prepare_execution(exec_ctx);
    if (&g == &graph_decode_ && cfg_.expert_cache_bytes && cfg_.mtp_draft_tokens == 0 &&
        accelerator_backend_ && exec_ctx.backend == accelerator_backend_.get())
        accelerator_backend_->prepare_expert_offload_decode(g);

    return true;
}

// ---------------------------------------------------------------------------
// allocate_caches — allocate KV cache buffers with metadata header
// ---------------------------------------------------------------------------

bool LLMEngine::allocate_caches(Graph& g, ExecContext& exec_ctx,
                                std::vector<CachePair>& caches, int n_ctx) {
    auto& auxiliary_states = &g == &graph_mtp_ ? mtp_auxiliary_states_ : auxiliary_states_;
    // QSA auxiliary capacities follow runtime context, just like main KV.
    // Package graph capacity is not a second hidden --n-ctx limit. The two
    // graphs later share these buffers via the existing aux_state migration.
    std::unordered_map<uint32_t,std::pair<int,int>> qsa_state_shapes;
    for(const auto& node:g.nodes)if(node.op_type==OpType::QSA_INDEXER) {
        const auto reject=[](){std::fprintf(stderr,"Engine: QSA requires CUDA text, ctx<=262144, no padding, valid independent auxiliary states\n");return false;};
        if(cfg_.device!=Device::CUDA||n_ctx<1||n_ctx>mollm_qsa::max_context||cfg_.static_padded||node.inputs.size()!=8||
           node.params.i32.size()!=5||node.params.i32[0]<1||node.params.i32[0]>16||
           node.params.i32[1]<2||node.params.i32[1]>256||node.params.i32[2]<2||
           node.params.i32[2]>node.params.i32[1]||node.params.i32[2]%2||
           node.params.i32[3]<1||node.params.i32[3]>16||node.params.i32[4]<1||
           node.params.i32[4]>4096-node.params.i32[3]+1||node.params.i32[4]%node.params.i32[3]||
           node.out_prec!=Precision::INT32||node.out_shape[0]!=node.params.i32[4]+node.params.i32[3]-1)return reject();
        const int dimension=node.params.i32[1],ratio=node.params.i32[3];
        for(int operand:{4,5}) {
            const uint32_t id=node.inputs[operand];
            if(id>=g.nodes.size())return reject();
            const auto& state=g.nodes[id];
            if(state.op_type!=OpType::INPUT||state.params.str.empty()||state.out_prec!=Precision::FP32||
               parse_persistent_input(state.params.str[0]).kind!=PersistentInputKind::AUX_STATE||
               state.out_shape[0]!=dimension||state.out_shape[2]!=1||state.out_shape[3]!=1||
               !qsa_state_shapes.emplace(id,std::make_pair(dimension,operand==4?n_ctx:std::max(1,n_ctx/ratio))).second)return reject();
        }
    }
    // Find persistent INPUT nodes and initialise their tensor shapes.
    // All recurrent state follows this path: KV cache, GDN state, and RWKV
    // state.
    for (auto& node : g.nodes) {
        if (node.op_type != OpType::INPUT || node.params.str.empty())
            continue;
        const std::string& name = node.params.str[0];
        const PersistentInput input = parse_persistent_input(name);
        if (input.kind == PersistentInputKind::NONE)
            continue;

        Tensor& tensor = g.runtime.tensors[node.id];
        initialize_input_tensor(tensor, node);
        if (input.kind == PersistentInputKind::AUX_STATE) {
            const auto qsa=qsa_state_shapes.find(node.id);
            if(qsa!=qsa_state_shapes.end()) {
                tensor.shape[0]=qsa->second.first;tensor.shape[1]=qsa->second.second;
                tensor.compute_strides();
                if (&g != &graph_mtp_) qsa_append_states_.insert(input.layer);
            }
            auxiliary_states[input.layer] = &tensor;
            continue;
        }
        // Cache storage is selected by the active execution backend. This
        // keeps device policy out of the loader and lets correctness backends
        // request FP32 while their native attention path is incomplete.
        if (input.kind == PersistentInputKind::KV_KEY ||
            input.kind == PersistentInputKind::KV_VALUE) {
            tensor.prec = exec_ctx.backend->kv_cache_precision(
                tensor.prec);
            tensor.compute_strides();
        }
        if (input.layer >= (int)caches.size())
            caches.resize(input.layer + 1);
        CachePair& cache = caches[input.layer];

        switch (input.kind) {
        case PersistentInputKind::KV_KEY:
            cache.k = &tensor;
            cache.k_head_dim = (int)node.out_shape[0];
            cache.k_num_heads = (int)node.out_shape[2];
            break;
        case PersistentInputKind::KV_VALUE:
            cache.v = &tensor;
            cache.v_head_dim = (int)node.out_shape[0];
            cache.v_num_heads = (int)node.out_shape[2];
            break;
        case PersistentInputKind::LATENT_CACHE:
            cache.latent = &tensor;
            cache.latent_width = (int)node.out_shape[0];
            if (node.out_shape[2] != 1 || node.out_shape[3] != 1)
                return false;
            break;
        case PersistentInputKind::GDN_STATE:
            cache.gdn_state = &tensor;
            cache.gdn_v_dim = (int)node.out_shape[0];
            cache.gdn_k_dim = (int)node.out_shape[1];
            cache.gdn_num_heads = (int)node.out_shape[2];
            cache.is_linear_attn = true;
            break;
        case PersistentInputKind::GDN_CONV:
            cache.gdn_conv = &tensor;
            // Serialized Qwen3.5 graphs historically label the convolution
            // state FP16, but every current short-convolution kernel
            // reads and updates it as float. Make the physical contract
            // explicit before sizing backend storage.
            tensor.prec = Precision::FP32;
            tensor.compute_strides();
            cache.gdn_conv_groups = (int)node.out_shape[0];
            cache.gdn_conv_kernel = (int)node.out_shape[1] + 1;
            break;
        case PersistentInputKind::STATE:
            cache.rwkv_state = &tensor;
            break;
        case PersistentInputKind::ATT_SHIFT:
            cache.rwkv_att_shift = &tensor;
            break;
        case PersistentInputKind::FFN_SHIFT:
            cache.rwkv_ffn_shift = &tensor;
            break;
        case PersistentInputKind::AUX_STATE:
            break; // handled before indexing caches_
        case PersistentInputKind::NONE:
            break;
        }
    }

    // Allocate cache/state data buffers from engine-owned persistent storage
    // (once, at load time). Graph runtime pools are execution-temporary only.
    // Backends may keep only the KV metadata prefix mirrored on the host;
    // Metal Shared storage satisfies all three modes.
    Backend* storage_backend = accelerator_backend_
        ? static_cast<Backend*>(accelerator_backend_.get())
        : exec_ctx.backend;
    if (!storage_backend)
        return false;
    auto alloc_cache_buf = [&](
        Tensor* t, size_t total, PersistentHostAccess host_access,
        size_t host_prefix_bytes = 0) -> bool {
        if (accelerator_backend_) {
            accelerator_backend_->alloc_persistent(
                *t, total, host_access, host_prefix_bytes);
            return t->data && t->device.buffer;
        }
        void* buf = persistent_pool_.acquire(total);
        t->data = buf;
        t->owner_id = persistent_pool_.id();
        t->storage_id = persistent_pool_.storage_id(buf);
        return buf != nullptr;
    };

    for (auto& cp : caches) {
        if (cp.latent) {
            const size_t es = cp.latent->element_size();
            const size_t data_bytes = (size_t)cp.latent_width * n_ctx * es;
            const size_t total = CacheMetadata::SIZE + data_bytes;
            cp.latent->mem_type = MemoryType::POOLED;
            cp.latent->shape[0] = (int64_t)total / (int64_t)es;
            cp.latent->shape[1] = cp.latent->shape[2] = cp.latent->shape[3] = 1;
            cp.latent->compute_strides();
            if (!alloc_cache_buf(
                    cp.latent, total,
                    PersistentHostAccess::HOST_AUTHORITATIVE_PREFIX,
                    CacheMetadata::SIZE))
                return false;
            CacheMetadata metadata;
            metadata.max_seq_len = (uint64_t)n_ctx;
            metadata.num_kv_heads = 1;
            metadata.head_dim = (uint64_t)cp.latent_width;
            if (!storage_backend->copy_from_host(
                    &metadata, *cp.latent, sizeof(metadata)))
                return false;
        }
        // Standard KV cache
        if (cp.k) {
            int hd = cp.k_head_dim;
            int nkv = cp.k_num_heads;
            size_t es = cp.k->element_size();
            size_t data_bytes = (size_t)hd * n_ctx * nkv * es;
            size_t total = CacheMetadata::SIZE + data_bytes;

            cp.k->mem_type = MemoryType::POOLED;
            cp.k->shape[0] = (int64_t)total / (int64_t)es;
            cp.k->shape[1] = 1;
            cp.k->shape[2] = 1;
            cp.k->shape[3] = 1;
            cp.k->compute_strides();
            if (!alloc_cache_buf(
                    cp.k, total,
                    PersistentHostAccess::HOST_AUTHORITATIVE_PREFIX,
                    CacheMetadata::SIZE))
                return false;
            CacheMetadata metadata;
            metadata.max_seq_len = static_cast<uint64_t>(n_ctx);
            metadata.num_kv_heads = static_cast<uint64_t>(nkv);
            metadata.head_dim = static_cast<uint64_t>(hd);
            if (!storage_backend->copy_from_host(
                    &metadata, *cp.k, sizeof(metadata)))
                return false;
        }
        if (cp.v) {
            int vd = cp.v_head_dim;
            int nkv = cp.v_num_heads;
            size_t es = cp.v->element_size();
            size_t data_bytes = (size_t)vd * n_ctx * nkv * es;
            size_t total = CacheMetadata::SIZE + data_bytes;

            cp.v->mem_type = MemoryType::POOLED;
            cp.v->shape[0] = (int64_t)total / (int64_t)es;
            cp.v->shape[1] = 1;
            cp.v->shape[2] = 1;
            cp.v->shape[3] = 1;
            cp.v->compute_strides();
            if (!alloc_cache_buf(
                    cp.v, total,
                    PersistentHostAccess::HOST_AUTHORITATIVE_PREFIX,
                    CacheMetadata::SIZE))
                return false;
            CacheMetadata metadata;
            metadata.max_seq_len = static_cast<uint64_t>(n_ctx);
            metadata.num_kv_heads = static_cast<uint64_t>(nkv);
            metadata.v_head_dim = static_cast<uint64_t>(vd);
            if (!storage_backend->copy_from_host(
                    &metadata, *cp.v, sizeof(metadata)))
                return false;
        }

        // GDN recurrent state: [v_dim, k_dim, num_heads] FP32
        // No CacheMetadata header — GDN state is a plain FP32 buffer.
        if (cp.gdn_state) {
            size_t data_bytes = (size_t)cp.gdn_v_dim * cp.gdn_k_dim *
                                cp.gdn_num_heads * sizeof(float);
            cp.gdn_state->mem_type = MemoryType::POOLED;
            cp.gdn_state->shape[0] = (int64_t)cp.gdn_v_dim;
            cp.gdn_state->shape[1] = (int64_t)cp.gdn_k_dim;
            cp.gdn_state->shape[2] = (int64_t)cp.gdn_num_heads;
            cp.gdn_state->shape[3] = 1;
            cp.gdn_state->compute_strides();
            if (!alloc_cache_buf(
                    cp.gdn_state, data_bytes,
                    PersistentHostAccess::NONE) ||
                !storage_backend->zero_tensor(*cp.gdn_state, data_bytes))
                return false;
        }
        // GDN conv state: [groups, kernel-1] FP32
        if (cp.gdn_conv) {
            int kernel_m1 = cp.gdn_conv_kernel - 1;
            size_t data_bytes =
                (size_t)cp.gdn_conv_groups * kernel_m1 * sizeof(float);
            cp.gdn_conv->mem_type = MemoryType::POOLED;
            cp.gdn_conv->shape[0] = (int64_t)cp.gdn_conv_groups;
            cp.gdn_conv->shape[1] = (int64_t)kernel_m1;
            cp.gdn_conv->shape[2] = 1;
            cp.gdn_conv->shape[3] = 1;
            cp.gdn_conv->compute_strides();
            if (!alloc_cache_buf(
                    cp.gdn_conv, data_bytes,
                    PersistentHostAccess::NONE) ||
                !storage_backend->zero_tensor(*cp.gdn_conv, data_bytes))
                return false;
        }
        if (cp.rwkv_state) {
            size_t bytes = cp.rwkv_state->nbytes();
            cp.rwkv_state->mem_type = MemoryType::POOLED;
            if (!alloc_cache_buf(
                    cp.rwkv_state, bytes, PersistentHostAccess::NONE) ||
                !storage_backend->zero_tensor(*cp.rwkv_state, bytes))
                return false;
        }
        for (Tensor* shift : {cp.rwkv_att_shift, cp.rwkv_ffn_shift})
            if (shift) {
                size_t bytes = shift->nbytes();
                shift->mem_type = MemoryType::POOLED;
                if (!alloc_cache_buf(
                        shift, bytes, PersistentHostAccess::NONE) ||
                    !storage_backend->zero_tensor(*shift, bytes))
                    return false;
            }
    }
    for (const auto& entry : auxiliary_states) {
        Tensor* state = entry.second;
        if (!state || state->data)
            continue;
        const size_t bytes = state->nbytes();
        state->mem_type = MemoryType::POOLED;
        if (!alloc_cache_buf(
                state, bytes, PersistentHostAccess::NONE) ||
            !storage_backend->zero_tensor(*state, bytes))
            return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// load — load both graphs, set up shared weights and caches
// ---------------------------------------------------------------------------

bool LLMEngine::load(const EngineConfig& cfg) {
    clear_model_state();
    if (load_impl(cfg))
        return true;

    // A failed load must leave the engine in the same empty, reusable state
    // as a freshly constructed instance.
    clear_model_state();
    return false;
}

bool LLMEngine::load_impl(const EngineConfig& cfg) {
    cfg_ = cfg;
    native_expert_provider_ = false;
    if (cfg_.moe_expert_transport &&
        ((!cfg_.expert_cache_bytes && !cfg_.offload_ple) || cfg_.metal_ssd_full)) {
        std::fprintf(stderr, "Engine: an expert transport requires host expert offload\n");
        return false;
    }
    if (!cfg_.qsa_companion_dir.empty() &&
        (cfg_.device != Device::CUDA || cfg_.n_ctx < 1 || cfg_.n_ctx > mollm_qsa::max_context ||
         cfg_.static_padded)) {
        std::fprintf(stderr, "Engine: --qsa-companion requires CUDA text, ctx1..262144, no padding\n");
        return false;
    }
    if(cfg_.cuda_prefill_logical_batch&&!mollm_prefill::logical_config_supported(cfg_)) {
        std::fprintf(stderr,"Engine: logical prefill requires bounded CUDA resident+offload-PLE+reclaim, positive context, chunk0..2048, no padding/decode-as-prefill\n");
        return false;
    }
    const bool readonly_last_use=cfg_.cuda_prefill_logical_batch;
    constexpr int readonly_sequence_cap=2048;
    if (readonly_last_use) {
        size_t headroom=0,pool_limit=0;
        const char* arena=std::getenv("MOLLM_RESIDENT_EXPERT_ARENA");
        const bool valid_headroom=mollm_memory::parse_cuda_host_headroom(
            std::getenv("MOLLM_CUDA_HOST_HEADROOM_MB"),headroom);
        const bool valid_pool=mollm_memory::parse_cuda_host_headroom(
            std::getenv("MOLLM_CUDA_OUTPUT_POOL_MB"),pool_limit);
        if (!cfg_.cuda_prefill_reclaim || cfg_.device!=Device::CUDA || !cfg_.offload_ple ||
            cfg_.weight_loading!=WeightLoadingMode::RESIDENT || cfg_.expert_cache_bytes ||
            cfg_.n_ctx<1 || cfg_.prefill_chunk_size<0 ||
            cfg_.use_decode_as_prefill || cfg_.static_padded ||
            !arena || std::strcmp(arena,"cuda-device") ||
            !valid_headroom || headroom<size_t(24576)*1024*1024 ||
            !valid_pool || pool_limit==0 || pool_limit>size_t(4096)*1024*1024) {
            std::fprintf(stderr,"Engine: --cuda-prefill-logical-batch requires CUDA resident+offload-PLE+reclaim, no padding/decode-as-prefill, CUDA-device arena, >=24576 MiB headroom, output pool1..4096 MiB, with decode segments suspended during prefill\n");
            return false;
        }
    }
    if (cfg_.cuda_prefill_reclaim &&
        (cfg_.device != Device::CUDA || !cfg_.offload_ple ||
         cfg_.weight_loading != WeightLoadingMode::RESIDENT || cfg_.expert_cache_bytes != 0 ||
         cfg_.n_ctx < 1 || (!cfg_.cuda_prefill_logical_batch&&cfg_.n_ctx > 4096) || cfg_.prefill_chunk_size > (cfg_.cuda_prefill_logical_batch?2048:1024))) {
        std::fprintf(stderr, "Engine: CUDA prefill reclamation requires resident+offload-PLE, context<=4096, chunk<=1024\n");
        return false;
    }
    if (cfg_.cuda_prefill_reclaim) {
        const char* arena = std::getenv("MOLLM_RESIDENT_EXPERT_ARENA");
        if (!arena || std::strcmp(arena, "cuda-device") != 0) {
            std::fprintf(stderr, "Engine: CUDA prefill reclamation requires MOLLM_RESIDENT_EXPERT_ARENA=cuda-device\n");
            return false;
        }
    }
    if (cfg_.prefill_chunk_size < 0) {
        std::fprintf(stderr, "Engine: prefill_chunk_size must be nonnegative\n");
        return false;
    }
    cfg_.num_threads = std::max(cfg_.num_threads, 1);
    if (!cfg_.mtp_companion_dir.empty() && cfg_.mtp_draft_tokens <= 0) {
        std::fprintf(stderr, "Engine: --mtp-companion requires --mtp-draft-tokens > 0\n");
        return false;
    }
    if (cfg_.offload_ple &&
        (cfg_.weight_loading != WeightLoadingMode::RESIDENT ||
         cfg_.expert_cache_bytes != 0)) {
        std::fprintf(stderr, "Engine: PLE offload requires resident mode "
                             "without an expert cache\n");
        return false;
    }
    if (cfg_.image_max_pixels < EngineConfig::kMinImageMaxPixels ||
        cfg_.image_max_pixels > EngineConfig::kAbsoluteImageMaxPixels) {
        std::fprintf(
            stderr, "Engine: image_max_pixels must be in [%d, %d]\n",
            EngineConfig::kMinImageMaxPixels,
            EngineConfig::kAbsoluteImageMaxPixels);
        return false;
    }
    std::string sampling_error;
    if (!sampler_.configure(cfg_.sampling, &sampling_error, true)) {
        fprintf(stderr, "Engine: invalid sampling parameters: %s\n",
                sampling_error.c_str());
        return false;
    }
    sampler_.reset();
    if (cfg_.metal_ssd_full &&
        (cfg_.device != Device::METAL || cfg_.expert_cache_bytes == 0)) {
        fprintf(stderr,
                "Engine: --metal-ssd-full requires --device metal and "
                "--expert-cache-mb\n");
        return false;
    }
    if (cfg_.metal_dense) {
        if (cfg_.device != Device::CPU) {
            std::fprintf(stderr, "Engine: --metal-dense requires --device cpu\n");
            return false;
        }
        std::string reason;
        host_matmul_backend_ = create_metal_host_matmul_backend(reason);
        if (!host_matmul_backend_) {
            std::fprintf(stderr, "Engine: --metal-dense unavailable: %s\n", reason.c_str());
            return false;
        }
        cfg_.weight_loading = WeightLoadingMode::MMAP;
    }
    if (cfg_.metal_moe_ffn) {
        if (cfg_.device != Device::CPU || cfg_.expert_cache_bytes == 0) {
            std::fprintf(stderr,
                         "Engine: --metal-moe-ffn requires --device cpu and --expert-cache-mb\n");
            return false;
        }
        std::string reason;
        metal_host_moe_backend_ = create_metal_host_moe_ffn_backend(reason);
        if (!metal_host_moe_backend_) {
            std::fprintf(stderr, "Engine: --metal-moe-ffn unavailable: %s\n",
                         reason.c_str());
            return false;
        }
    }
    mollm_trace::start(cfg_.trace_path);
    mollm_trace::set_thread_name("main");
    if (cfg_.expert_cache_bytes != 0) {
        // Expert tensors must remain unmaterialized; resident package loading
        // would copy the complete aggregate tensors before the cache can help.
        cfg_.weight_loading = WeightLoadingMode::MMAP;
    }
    thread_pool_.resize(cfg_.num_threads);
    exec_ctx_prefill_.thread_pool = &thread_pool_;
    exec_ctx_decode_.thread_pool = &thread_pool_;
    exec_ctx_vision_.thread_pool = &thread_pool_;
    exec_ctx_mtp_.thread_pool = &thread_pool_;
    exec_ctx_prefill_.trace_label = "prefill";
    exec_ctx_decode_.trace_label = "decode";
    exec_ctx_vision_.trace_label = "vision";
    exec_ctx_mtp_.trace_label = "mtp";
    exec_ctx_prefill_.moe_cross_layer_prefetch = false;
    exec_ctx_prefill_.moe_hash_cross_layer_prefetch = false;
    exec_ctx_mtp_.moe_cross_layer_prefetch = false;
    exec_ctx_mtp_.moe_hash_cross_layer_prefetch = false;
    exec_ctx_decode_.moe_cross_layer_prefetch =
        cfg_.expert_cache_bytes != 0 &&
        !cfg_.metal_ssd_full && cfg_.expert_cache_global_pool &&
        cfg_.expert_cache_cross_layer_prefetch;
    exec_ctx_decode_.moe_hash_cross_layer_prefetch =
        exec_ctx_decode_.moe_cross_layer_prefetch;
    exec_ctx_prefill_.backend = cpu_backend_.get();
    exec_ctx_decode_.backend = cpu_backend_.get();
    exec_ctx_vision_.backend = cpu_backend_.get();
    exec_ctx_mtp_.backend = cpu_backend_.get();
    exec_ctx_prefill_.moe_backend = nullptr;
    exec_ctx_decode_.moe_backend = nullptr;
    if (metal_host_moe_backend_)
        exec_ctx_decode_.moe_backend = metal_host_moe_backend_.get();
    exec_ctx_vision_.moe_backend = nullptr;
    exec_ctx_mtp_.moe_backend = nullptr;
    accelerator_backend_.reset();
    auto fallback_to_cpu = [&](const char* reason) {
        if (cfg_.cuda_prefill_reclaim || cfg_.device_fallback ==
            DeviceFallbackPolicy::REQUIRE_REQUESTED) {
            std::fprintf(
                stderr, "Engine: %s; requested device is required\n",
                reason);
            return false;
        }
        std::fprintf(stderr, "Engine: %s; falling back to CPU\n", reason);
        accelerator_backend_.reset();
        cfg_.device = Device::CPU;
        return true;
    };
    if (cfg_.device == Device::METAL) {
        std::string factory_error;
        accelerator_backend_ = create_accelerator_backend(
            AcceleratorBackendKind::METAL, factory_error);
        if (!accelerator_backend_) {
            if (!fallback_to_cpu(factory_error.c_str()))
                return false;
        } else if (!accelerator_backend_->available()) {
            if (!fallback_to_cpu("Metal backend unavailable"))
                return false;
        } else {
            exec_ctx_prefill_.backend = accelerator_backend_.get();
            // SSD expert compute remains much faster when decode stays wholly
            // on CPU: alternating a GPU dense segment with every CPU expert
            // layer throttles the routed matmuls on UMA. Keep Metal for the
            // large prefill matrices and use the established CPU SSD pipeline
            // (including cross-layer prefetch) for token generation.
            exec_ctx_decode_.backend =
                cfg_.expert_cache_bytes != 0 && !cfg_.metal_ssd_full
                ? cpu_backend_.get()
                : accelerator_backend_.get();
            exec_ctx_mtp_.backend = exec_ctx_decode_.backend;
        }
    } else if (cfg_.device == Device::CUDA) {
        std::string factory_error;
        accelerator_backend_ = create_accelerator_backend(
            AcceleratorBackendKind::CUDA, factory_error);
        if (!accelerator_backend_) {
            if (!fallback_to_cpu(factory_error.c_str()))
                return false;
        } else if (!accelerator_backend_->available()) {
            if (!fallback_to_cpu("CUDA backend unavailable"))
                return false;
        } else {
            exec_ctx_prefill_.backend = accelerator_backend_.get();
            exec_ctx_decode_.backend = accelerator_backend_.get();
            exec_ctx_mtp_.backend = accelerator_backend_.get();
            exec_ctx_vision_.backend = accelerator_backend_.get();
        }
    }
    if (accelerator_backend_ &&
        !accelerator_backend_->set_operator_fallback_policy(
            cfg_.operator_fallback)) {
        std::fprintf(
            stderr,
            "Engine: selected accelerator does not support the requested "
            "operator fallback policy\n");
        return false;
    }
    exec_ctx_prefill_.reuse_static_workspace = false;
    configure_prefill_liveness(exec_ctx_prefill_);
    // Keep the explicit diagnostic admission bounds and support the legacy
    // retained-workspace mode for CUDA comparisons. Ordinary prefill returns
    // temporary buffers to the backend pool according to the graph plan.
    if (cfg_.device == Device::CUDA) {
        if (cfg_.cuda_prefill_reclaim) {
            // Bounded reclamation: do not allow arbitrary large sequences
            // after the whole-host OOM incidents.
            const int sequence_cap = readonly_last_use ? readonly_sequence_cap : 1024;
            const char* headroom = std::getenv("MOLLM_CUDA_HOST_HEADROOM_MB");
            char* end = nullptr;
            errno = 0;
            const unsigned long long mb = headroom ? std::strtoull(headroom, &end, 10) : 0;
            if (!headroom || *headroom == '-' || errno || !end || *end || mb < 24576 ||
                (!cfg_.cuda_prefill_logical_batch&&cfg_.n_ctx > 4096) || cfg_.prefill_chunk_size > sequence_cap) {
                std::fprintf(stderr, "Engine: CUDA prefill reclamation requires >=24576 MiB headroom, context<=4096, chunk<=%d\n",
                    sequence_cap);
                return false;
            }
            exec_ctx_prefill_.conservative_stateful_liveness = true;
            exec_ctx_prefill_.stateful_readonly_last_use = readonly_last_use;
            exec_ctx_prefill_.conservative_liveness_seq_limit = sequence_cap;
            exec_ctx_prefill_.reuse_same_shape_workspace = false;
            std::fprintf(stderr, "Engine: CUDA prefill intermediate reclamation enabled, sequence cap%d\n",
                sequence_cap);
            if (readonly_last_use)
                std::fprintf(stderr,"Engine: prefill stateful read-only last-use contracts enabled; captured decode segments suspended during prefill\n");
        }
        const char* reuse = std::getenv("MOLLM_CUDA_PREFILL_REUSE_WORKSPACE");
        if (reuse && std::strcmp(reuse, "0") == 0) {
            exec_ctx_prefill_.reuse_same_shape_workspace = false;
            std::fprintf(stderr,
                "Engine: CUDA prefill cross-call workspace retention disabled\n");
        } else if (reuse && std::strcmp(reuse, "1") == 0 && !cfg_.cuda_prefill_reclaim) {
            exec_ctx_prefill_.reuse_same_shape_workspace = true;
            exec_ctx_prefill_.conservative_stateful_liveness = false;
            exec_ctx_prefill_.stateful_readonly_last_use = false;
        }
    }
    exec_ctx_decode_.reuse_static_workspace = true;
    exec_ctx_decode_.reuse_same_shape_workspace = false;
    exec_ctx_mtp_.reuse_static_workspace = false;
    exec_ctx_mtp_.reuse_same_shape_workspace = true;

    // Load the .mollm package (sets up weights mmap, extracts graphs to temp
    // files, parses metadata for weight offset map).
    if (cfg.package_path.empty()) {
        fprintf(stderr,
                "Engine: package_path is required (use .mollm package)\n");
        return false;
    }
    std::string pf_path, dc_path, vi_path, mtp_path;
    {
        std::string tok_tmp, jinja_tmp;
        if (!load_package(cfg.package_path, pf_path, dc_path, vi_path,
                          mtp_path,
                          tok_tmp, jinja_tmp)) {
            return false;
        }
        if (!tok_tmp.empty()) {
            cfg_.tokenizer_path = tok_tmp;
        }
        if (!jinja_tmp.empty()) {
            cfg_.chat_template_path = jinja_tmp;
        }
    }
    if(cfg.device==Device::METAL && cfg_.offload_ple && !native_expert_provider_) {
        std::fprintf(stderr,"Engine: Metal PLE offload requires native provider-supported experts\n");
        return false;
    }
    if (!cfg_.mtp_companion_dir.empty() && !mtp_path.empty()) {
        std::fprintf(stderr, "Engine: cannot combine packaged MTP and an MTP companion\n");
        return false;
    }
    if (cfg_.mtp_draft_tokens > 0 && mtp_path.empty() && cfg_.mtp_companion_dir.empty()) {
        fprintf(stderr,
                "Engine: --mtp-draft-tokens requires a package with an MTP graph\n");
        return false;
    }
    if(native_expert_provider_) {
        exec_ctx_prefill_.backend=accelerator_backend_.get();
        exec_ctx_decode_.backend=accelerator_backend_.get();
        exec_ctx_mtp_.backend=accelerator_backend_.get();
        exec_ctx_decode_.moe_cross_layer_prefetch=cfg_.expert_cache_global_pool && cfg_.expert_cache_cross_layer_prefetch;
        exec_ctx_decode_.moe_hash_cross_layer_prefetch=exec_ctx_decode_.moe_cross_layer_prefetch;
    }
    const auto quantization_it = package_metadata_.find("quantization");
    if (cfg_.pin_gguf_dense_weights &&
        (cfg_.weight_loading != WeightLoadingMode::MMAP ||
         !cfg_.lock_dense_weights ||
         quantization_it == package_metadata_.end() ||
         quantization_it->second != "gguf-native-blocks")) {
        std::fprintf(stderr,
                     "Engine: --pin-gguf-dense requires a native GGUF mmap package\n");
        return false;
    }

    const auto architecture_it = package_metadata_.find("architecture");
    const std::string architecture =
        architecture_it != package_metadata_.end()
            ? architecture_it->second
            : std::string();
    if (cfg_.metal_dense && (architecture != "hy-v4" || !package_mmap_)) {
        std::fprintf(stderr, "Engine: --metal-dense requires a Hy4 mmap package\n");
        return false;
    }
    if (architecture == "deepseek-v4" || architecture == "hy-v4") {
        const bool hy4 = architecture == "hy-v4";
        const auto context_it = package_metadata_.find("n_ctx");
        if (context_it == package_metadata_.end()) {
            fprintf(stderr,
                    "Engine: %s package is missing n_ctx metadata\n",
                    hy4 ? "Hy4" : "DeepSeek-V4");
            return false;
        }
        char* context_end = nullptr;
        const long package_context =
            std::strtol(context_it->second.c_str(), &context_end, 10);
        if (!context_end || *context_end != '\0' || package_context <= 0 ||
            package_context > std::numeric_limits<int>::max()) {
            fprintf(stderr,
                    "Engine: %s package has invalid n_ctx metadata\n",
                    hy4 ? "Hy4" : "DeepSeek-V4");
            return false;
        }
        const auto variant = package_metadata_.find("model_variant");
        const bool runtime_capacity = !hy4 && variant != package_metadata_.end() &&
                                      variant->second == "deepseek-v4.1";
        if (cfg_.n_ctx > package_context && !runtime_capacity) {
            fprintf(
                stderr,
                "Engine: requested n_ctx=%d exceeds this %s "
                "package's auxiliary-cache capacity (%ld); reconvert with "
                "a larger --n-ctx or lower --n-ctx\n",
                cfg_.n_ctx, hy4 ? "Hy4" : "DeepSeek-V4", package_context);
            return false;
        }
    }

    if (architecture == "deepseek-v4") {
        // Metal uses a CPU graph, but may delegate routed MXFP4 experts
        // through its dedicated SSD cache.
        const bool unsupported_accelerator = cfg_.device == Device::METAL;
        if (unsupported_accelerator) {
            if (cfg_.metal_ssd_full) {
                fprintf(stderr,
                        "Engine: DeepSeek-V4 does not yet support "
                        "--metal-ssd-full\n");
                return false;
            }
            exec_ctx_prefill_.backend = cpu_backend_.get();
            exec_ctx_decode_.backend = cpu_backend_.get();
            exec_ctx_vision_.backend = cpu_backend_.get();
            exec_ctx_mtp_.backend = cpu_backend_.get();
            const bool metal_hybrid =
                cfg_.device == Device::METAL &&
                cfg_.expert_cache_bytes != 0;
            if (!metal_hybrid) {
                if (!fallback_to_cpu(
                        "DeepSeek-V4 is unsupported by the Metal backend"))
                    return false;
            }
        }
    }

    // Give the accelerator the package region before constants are loaded.
    if (accelerator_backend_ && package_weights_base_ &&
        package_weights_size_) {
        if (expert_cache_) {
            accelerator_backend_->enable_weight_copy_mode();
            const bool dsv4_hybrid =
                architecture == "deepseek-v4" &&
                cfg_.device == Device::METAL;
            if (native_expert_provider_) {
                fprintf(stderr,"Engine: native GPU expert compute uses shared provider/cache transport\n");
            } else if (cfg_.metal_ssd_full || dsv4_hybrid) {
                if (!accelerator_backend_->configure_expert_cache_io(
                             cfg_.package_path, cfg_.expert_cache_bytes,
                             cfg_.expert_cache_io_workers,
                             cfg_.expert_cache_cross_layer_prefetch)) {
                    return false;
                }
                if (dsv4_hybrid) {
                    exec_ctx_decode_.moe_backend = accelerator_backend_.get();
                    // The Metal cache owns routed-expert demand traffic on
                    // this path. CPU cross-layer prediction would populate a
                    // second cache with the same tensors and contend for both
                    // SSD bandwidth and UMA pages without serving compute.
                    exec_ctx_decode_.moe_cross_layer_prefetch = false;
                    exec_ctx_decode_.moe_hash_cross_layer_prefetch = false;
                    fprintf(stderr,
                            "Engine: DeepSeek-V4 hybrid SSD decode enabled; "
                            "routed MXFP4 experts use Metal I/O and GPU compute\n");
                } else {
                    fprintf(stderr,
                            "Engine: full-Metal SSD decode enabled; experts "
                            "load directly into Shared Metal buffers\n");
                }
            } else if (cfg_.device == Device::METAL) {
                fprintf(
                    stderr,
                    "Engine: Metal/SSD hybrid adaptively selects CPU/Metal "
                    "prefill and uses CPU decode; experts remain mmap-backed\n");
            }
        } else {
            if (!accelerator_backend_->register_weight_region(
                         const_cast<uint8_t*>(package_weights_base_),
                         package_weights_size_)) {
                fprintf(stderr,
                        "Engine: failed to prepare accelerator weight region\n");
            }
        }
    }

    // Load prefill graph first (establishes shared weights)
    const std::string& pf_path_load =
        cfg_.use_decode_as_prefill ? dc_path : pf_path;
    if (!load_graph(graph_prefill_, exec_ctx_prefill_, pf_path_load.c_str())) {
        return false;
    }
    if(cfg_.cuda_prefill_logical_batch&&!mollm_prefill::logical_graph_supported(graph_prefill_)) {
        std::fprintf(stderr,"Engine: logical prefill requires dynamic Qwen3.8 geometry:48 MoE2560/512/10/640 and12 D256 attention layers\n");
        return false;
    }
    if (!vi_path.empty() &&
        !load_graph(graph_vision_, exec_ctx_vision_, vi_path.c_str())) {
        return false;
    }
    // RWKV state and verified CPU absorbed-MLA caches are persistent INPUTs,
    // so the release queue can manage materialized prefill intermediates.
    // Keeping every same-shape node output resident defeats that liveness and
    // costs multiple gigabytes for a 256-token prefill graph.
    for (const auto& node : graph_prefill_.nodes) {
        if (node.op_type == OpType::RWKV7 ||
            node.op_type == OpType::RWKV_TOKEN_SHIFT ||
            (node.op_type == OpType::SDPA_MLA_ABSORB &&
             std::any_of(exec_ctx_prefill_.release_queue.begin(),
                         exec_ctx_prefill_.release_queue.end(),
                         [](const auto& batch) { return !batch.empty(); }))) {
            exec_ctx_prefill_.reuse_same_shape_workspace = false;
            break;
        }
    }

    // Override config from graph metadata (takes precedence over CLI defaults)
    auto get_meta = [&](const char* key, const char* def) -> const char* {
        auto it = graph_prefill_.metadata.find(key);
        return it != graph_prefill_.metadata.end() ? it->second.c_str() : def;
    };
    auto get_meta_int = [&](const char* key, int def) -> int {
        const char* v = get_meta(key, nullptr);
        return v ? std::atoi(v) : def;
    };
    auto get_meta_float = [&](const char* key, float def) -> float {
        const char* v = get_meta(key, nullptr);
        return v ? (float)std::atof(v) : def;
    };
    cfg_.rope_dim = get_meta_int("rope_dim", cfg_.rope_dim);
    cfg_.rope_theta = get_meta_float("rope_theta", cfg_.rope_theta);
    lm_head_fp32_acc_ = get_meta_int("lm_head_fp32_acc", 0) != 0;

    if (!allocate_caches(
            graph_prefill_, exec_ctx_prefill_, caches_, cfg.n_ctx)) {
        fprintf(stderr, "Engine: failed to allocate persistent state\n");
        return false;
    }

    // Load decode graph (reuses shared weights via weight_map_)
    if (!load_graph(graph_decode_, exec_ctx_decode_, dc_path.c_str())) {
        return false;
    }
    if (cfg_.mtp_draft_tokens > 0) {
        if ((!cfg_.mtp_companion_dir.empty() && !load_mtp_companion()) ||
            (cfg_.mtp_companion_dir.empty() && !load_graph(graph_mtp_, exec_ctx_mtp_, mtp_path.c_str()))) {
            return false;
        }
        if (!allocate_caches(
                graph_mtp_, exec_ctx_mtp_, mtp_caches_, cfg.n_ctx)) {
            fprintf(stderr, "Engine: failed to allocate MTP persistent state\n");
            return false;
        }
    }
    if (host_matmul_backend_) {
        size_t registered = 0;
        for (const auto& node : graph_decode_.nodes) {
            if (node.op_type != OpType::CONSTANT || node.params.str.empty()) continue;
            std::string key = node.params.str[0];
            const auto slash = key.find_last_of("/\\");
            if (slash != std::string::npos) key.erase(0, slash + 1);
            if (key.size() > 4 && key.compare(key.size()-4, 4, ".xmm") == 0)
                key.resize(key.size()-4);
            if (key.compare(0, 6, "layer_") != 0) continue;
            const auto suffix = key.find('_', 6);
            if (suffix == std::string::npos || suffix == 6 ||
                key.find_first_not_of("0123456789", 6) != suffix) continue;
            const std::string family = key.substr(suffix);
            if (family != "_attn_o_proj_weight" &&
                family != "_attn_linear_gate_weight") continue;
            const auto& weight = graph_decode_.runtime.tensors[node.id];
            if (weight.prec != Precision::GGUF_Q5_K) continue;
            if (!host_matmul_backend_->register_weight(
                    weight, package_mmap_, package_mmap_size_)) {
                std::fprintf(stderr, "Engine: cannot register Metal dense weight %s\n", key.c_str());
                return false;
            }
            ++registered;
        }
        if (!registered) {
            std::fprintf(stderr, "Engine: --metal-dense found no eligible Hy4 Q5 projections\n");
            return false;
        }
        exec_ctx_decode_.matmul_backend = host_matmul_backend_.get();
        std::fprintf(stderr,
            "Engine: Metal dense decode enabled for %zu Q5 projections; KV and MoE remain CPU\n",
            registered);
    }
    // Graph loading builds the CPU sidecars used by FP8 dense weights and
    // records their source blobs as exclusions. Lock only after both graphs
    // have been prepared so those now-unused raw package pages are not pulled
    // into RAM and pinned alongside their sidecars.
    if (cfg_.offload_ple) {
        // This mode promises a resident non-PLE working set. A failed mlock
        // must fail the load rather than silently degrade to pageable mmap.
        if (lock_dense_package_weights() == 0) {
            std::fprintf(stderr, "Engine: --offload-ple needs enough RAM and "
                                 "locked-memory allowance for all non-PLE weights\n");
            return false;
        }
    } else if (cfg_.lock_dense_weights &&
               (expert_cache_ || cfg_.pin_gguf_dense_weights)) {
        const size_t locked = lock_dense_package_weights();
        if (cfg_.pin_gguf_dense_weights && locked == 0)
            return false;
    }

    if (!embed_weight_ || !embed_weight_->data) {
        fprintf(stderr,
                "Engine: package missing explicit embed_tokens weight\n");
        return false;
    }
    if (!lm_head_weight_ || !lm_head_weight_->data) {
        fprintf(stderr, "Engine: package missing explicit lm_head weight; "
                        "reconvert with current converter\n");
        return false;
    }

    // Migrate cache tensor pointers from prefill graph to decode graph.
    // Done once at load time — the physical cache buffers are shared across
    // both graphs for the engine's entire lifetime.
    for (auto& node : graph_decode_.nodes) {
        if (node.op_type != OpType::INPUT || node.params.str.empty())
            continue;
        const std::string& name = node.params.str[0];
        const PersistentInput input = parse_persistent_input(name);
        if (input.kind == PersistentInputKind::NONE) {
            continue;
        }

        const Tensor* source = nullptr;
        if (input.kind == PersistentInputKind::AUX_STATE) {
            auto state = auxiliary_states_.find(input.layer);
            source = state != auxiliary_states_.end()
                ? state->second : nullptr;
            if (source)
                graph_decode_.runtime.tensors[node.id] = *source;
            continue;
        }
        if (input.layer >= (int)caches_.size())
            continue;
        const CachePair& cache = caches_[input.layer];
        switch (input.kind) {
        case PersistentInputKind::KV_KEY:
            source = cache.k;
            break;
        case PersistentInputKind::KV_VALUE:
            source = cache.v;
            break;
        case PersistentInputKind::LATENT_CACHE:
            source = cache.latent;
            break;
        case PersistentInputKind::GDN_STATE:
            source = cache.gdn_state;
            break;
        case PersistentInputKind::GDN_CONV:
            source = cache.gdn_conv;
            break;
        case PersistentInputKind::STATE:
            source = cache.rwkv_state;
            break;
        case PersistentInputKind::ATT_SHIFT:
            source = cache.rwkv_att_shift;
            break;
        case PersistentInputKind::FFN_SHIFT:
            source = cache.rwkv_ffn_shift;
            break;
        case PersistentInputKind::AUX_STATE:
            break;
        case PersistentInputKind::NONE:
            break;
        }
        if (source)
            graph_decode_.runtime.tensors[node.id] = *source;
    }

    reset();
    return true;
}
