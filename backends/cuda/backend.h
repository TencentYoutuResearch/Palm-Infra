#pragma once

#include "runtime/accelerator_backend.h"

#include <memory>

namespace mollm_cuda { struct HcBranchNorm; }

// CUDA graph backend with device-resident graph storage. CUDA owns prepared linear
// weights and cudaMalloc-backed intermediate/persistent buffers. KV metadata
// may retain a small coherent host prefix. Operators not yet implemented
// natively use an explicit D2H -> CPU reference -> H2D bridge.
class CudaBackend final : public AcceleratorBackend {
public:
    // QUALIFIED selects the measured fusion policy. REFERENCE keeps the
    // unfused node-by-node path for backend differential tests.
    enum class FusionPolicy { QUALIFIED, REFERENCE };
    explicit CudaBackend(FusionPolicy policy = FusionPolicy::QUALIFIED);
    ~CudaBackend() override;

    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    bool available() const override;
    ShapeMode shape_mode() const override { return ShapeMode::DYNAMIC; }

    void dispatch(const GraphNode& node,
                  const std::vector<const Tensor*>& inputs,
                  Tensor* output, ThreadPool* thread_pool) override;
    void clear_dispatch_error() override;
    void begin_execution() override;
    bool set_logical_prefill_batch(bool enabled) override;
    bool set_retained_verification(bool enabled, bool reusable) override;
    bool set_attention_cache_only(bool enabled) override;
    bool logical_prefill_batch_enabled() const override { return logical_prefill_batch_active_; }
    void prepare_graph(const Graph& graph) override;
    void prepare_expert_offload_decode(const Graph& graph) override;
    void release_graph_plan(const Graph& graph) override;
    bool dispatch_moe_pair(const GraphNode& node,
        const std::vector<const Tensor*>& a, const std::vector<const Tensor*>& b,
        Tensor* output_a, Tensor* output_b, ThreadPool* pool) override;
    bool set_graph_output_recycling(bool enabled) override;
    int independent_stateful_mutable_input(const GraphNode& node) const override;
    uint64_t independent_stateful_mutable_inputs(const GraphNode& node) const override;
    bool supports_sigmoid_gr_reduce_fusion() const override;
    bool supports_hc_up_reduce_fusion() const override;
    bool supports_hc_pre_norm_fusion() const override;
    bool dispatch_hc_pre_norm(const GraphNode&, const GraphNode&,
        const std::vector<const Tensor*>&, const Tensor&, Tensor&, Tensor&) override;
    bool supports_moe_hc_post_fusion() const override;
    bool dispatch_moe_hc_post(const GraphNode&, const GraphNode&,
        const std::vector<const Tensor*>&, const std::vector<const Tensor*>&,
        Tensor&, Tensor&, ThreadPool*) override;
    int hc_up_reduce_max_rows() const override;
    bool dispatch_hc_up_reduce(const GraphNode& up,const GraphNode& reduce,
        const std::vector<const Tensor*>& inputs,Tensor* output,ThreadPool*) override;
    bool dispatch_sigmoid_gr_reduce(const GraphNode& node,
        const std::vector<const Tensor*>& inputs, Tensor* output,
        ThreadPool* thread_pool) override;
    bool dispatch_failed() const override;
    bool supports_gr_inject_rms_fusion() const override;
    bool supports_moe_gr_inject_rms_fusion() const override;
    bool dispatch_moe_gr_inject_rms(const GraphNode&,const GraphNode&,const GraphNode&,
        const std::vector<const Tensor*>&,const std::vector<const Tensor*>&,
        Tensor*,Tensor*,Tensor*,ThreadPool*) override;
    size_t moe_gr_inject_rms_fused_calls() const;
    size_t gr_inject_rms_fused_calls() const;
    size_t deferred_rms_producer_calls() const;
    size_t deferred_rms_materializations() const;
    size_t compact_carry_producer_calls() const;
    size_t compact_carry_consumer_calls() const;
    size_t compact_carry_residual_reads() const;
    size_t compact_carry_restorations() const;
    size_t compact_carry_allocation_registrations() const;
    size_t attention_head_group_calls() const;
    size_t attention_native_pv_calls() const;
    size_t attention_head_lane_calls() const;
    size_t attention_score_workspace_bytes() const;
    size_t attention_query_group_calls() const;
    size_t demand_decode_batches_submitted() const;
    size_t nvfp4_activation_fused_calls() const;
    size_t nvfp4_gate_scale_cache_bytes() const;
    size_t nvfp4_input_kmajor_calls() const;
    size_t nvfp4_token_pair_word_calls() const;
    size_t nvfp4_token_code_kmajor_calls() const;
    bool dispatch_gr_inject_rms(const GraphNode& inject, const GraphNode& rms,
        const std::vector<const Tensor*>& inputs, Tensor* carry, Tensor* output,
        ThreadPool* thread_pool) override;
    bool set_operator_fallback_policy(
        OperatorFallbackPolicy policy) override;

    void* alloc_output(Tensor& output, size_t nbytes,
                       BufferPool* pool) override;
    void free_output(Tensor& tensor, BufferPool* pool) override;
    bool is_device_resident() const override { return true; }
    bool supports_residual_prediction_readback() const override { return true; }
    bool reshape_view_strides(const Tensor& source, const Tensor& target,
                              size_t strides[4]) const override;
    size_t strided_reshape_view_calls() const;
    // Includes live checkpoints and dormant prefix banks owned by this backend.
    size_t state_snapshot_pool_reserved_bytes() const;
    // True on qualified devices unless MOLLM_CUDA_DISABLE_QUALIFIED_VERIFICATION
    // was set when the backend was created.
    bool qualified_verification_enabled() const;
    size_t prefill_shared_cache_bytes() const;
    size_t prefill_shared_cache_hits() const;
    bool supports_state_snapshot(const std::vector<Tensor*>& states) const override;
    bool begin_state_prefixes(const std::vector<Tensor*>& states, int tokens) override;
    void set_v41_verification(bool enabled, V41MoeVerification moe = V41MoeVerification::PerToken) override;
    bool state_prefixes_cover_graph(const Graph& graph, const std::vector<Tensor*>& states,
                                    int tokens) const override;
    bool state_prefixes_complete() const override;
    bool restore_state_prefix(int kept) override;
    void end_state_prefixes() override;
    bool prepare_prefill_phase(const std::function<void()>& release_workspace,
                              Graph* graph, ExecContext* ctx) override;
    int verification_workspace_max_rows() const override;
    bool select_verification_workspace(Graph& graph, ExecContext& ctx, int rows) override;
    bool release_verification_workspaces(Graph& graph, ExecContext& ctx) override;
    std::unique_ptr<BackendStateSnapshot> capture_state_snapshot(
        const std::vector<Tensor*>& states) override;
    bool copy_to_host(const Tensor& source, void* destination,
                      size_t nbytes, size_t source_offset = 0) override;
    std::optional<bool> read_hc_means(const std::vector<Tensor>& residuals, int tokens,
                                     int hidden, unsigned copies, float* destination) override;
    bool copy_from_host(const void* source, Tensor& destination,
                        size_t nbytes,
                        size_t destination_offset = 0) override;
    bool zero_tensor(Tensor& tensor, size_t nbytes,
                     size_t destination_offset = 0) override;
    bool round_to_bf16(Tensor& tensor) override;
    bool dispatch_bf16(const GraphNode&, const std::vector<const Tensor*>&, Tensor&, ThreadPool*) override;
    void synchronize_for_host_read() override;
    void begin_graph() override;
    void end_graph() override;
    // Between-call reclamation, also used by the bounded verification policy.
    // Rejects active segment/capture, synchronizes work, invalidates owned
    // graph caches, then frees only returned output-pool blocks.
    bool trim_cached_outputs(size_t* reclaimed_bytes, size_t* invalidated_graphs);
    Precision kv_cache_precision(Precision requested) const override {
        return requested == Precision::FP16 || requested == Precision::FP32
            ? requested : Precision::FP32;
    }

    bool register_weight_region(void* base, size_t size) override;
    void wrap_weight(Tensor& tensor) override;
    void wrap_lm_head_weight(Tensor& tensor) override;
    ExpertCacheMemory expert_cache_memory(Precision) const override;
    bool prepare_fp8_weight(const Tensor&, bool grouped, bool& handled) override;
    void wrap_routed_expert_weight(Tensor& tensor, int rows_per_expert) override;
    size_t fp16_expert_palette_bytes() const;
    void wrap_weight_int4(Tensor& tensor,
                          bool keep_native_experts = false) override;
    void alloc_persistent(
        Tensor& tensor, size_t nbytes,
        PersistentHostAccess host_access = PersistentHostAccess::FULL,
        size_t host_prefix_bytes = 0) override;
    void upload_input(Tensor& tensor, const std::string& key,
                      const void* host_src, size_t nbytes) override;

    bool supports_lm_head(const Tensor& weight) const override;
    bool supports_lm_head_argmax(const Tensor& weight) const override;
    bool supports_lm_head_small_batch(const Tensor& weight) const override;
    bool lm_head_small_batch_argmax_device_and_end_graph(
        const Tensor& activation, const Tensor& weight, int* output,
        int tokens, int columns, int inner, int activation_kind = 0) override;
    void lm_head_gemv(const float* activation_host, const Tensor& weight,
                      float* output_host, int n, int k,
                      int activation = 0) override;
    void lm_head_gemv_device_and_end_graph(
        const Tensor& activation, size_t activation_element_offset,
        const Tensor& weight, float* output_host, int n, int k,
        int activation_kind = 0) override;
    int lm_head_draft_argmax_device_and_end_graph(
        const Tensor& activation, size_t activation_element_offset,
        const Tensor& weight, int n, int k, int activation_kind = 0,
        Tensor* hidden_copy = nullptr, float* probability = nullptr) override;
    int lm_head_argmax_device_and_end_graph(
        const Tensor& activation, size_t activation_element_offset,
        const Tensor& weight, int n, int k, int activation_kind = 0,
        Tensor* hidden_copy = nullptr) override;

private:
    bool retire_cached_output_graphs(size_t* invalidated_graphs);
    bool retire_verify_prefix_bank();
    bool clear_verification_workspaces(Graph*, ExecContext*);
    bool try_decode_segment(const GraphNode& node,
        const std::vector<const Tensor*>& inputs, Tensor* output, ThreadPool* thread_pool,
        uint64_t fusion_tag = 0, const void* fusion_weight = nullptr,
        const void* fusion_cache = nullptr);
    void finish_decode_segment();
    void abandon_decode_segment();
    void update_decode_segment_scope(const GraphNode&);
    bool try_indexer_decode(const GraphNode&, const std::vector<const Tensor*>&, Tensor*);
    bool try_v41_index_decode(const GraphNode&, const std::vector<const Tensor*>&, Tensor*);
    bool try_v41_compressor_decode(const GraphNode&, const std::vector<const Tensor*>&, Tensor*);
    bool read_decode_scalars(const Tensor& position, const Tensor& length, int& pos, int& valid);
    bool try_fp8_decode_projection(const GraphNode&, const std::vector<const Tensor*>&, Tensor*);
    bool try_engram_inject(const GraphNode&, const std::vector<const Tensor*>&, Tensor*);
    bool try_hc_decode(const GraphNode&, const std::vector<const Tensor*>&, Tensor*,
                       mollm_cuda::HcBranchNorm* = nullptr);
    bool try_compressor_decode(const GraphNode&, const std::vector<const Tensor*>&, Tensor*);
    bool try_dsv4_sparse_decode(const GraphNode&, const std::vector<const Tensor*>&, Tensor*);
    bool try_mxfp4_decode_moe(const GraphNode&, const std::vector<const Tensor*>&, Tensor*, ThreadPool*);
    bool try_nvfp4_moe(const GraphNode& node,
                       const std::vector<const Tensor*>& inputs, Tensor* output);
    bool try_dense_moe(const GraphNode& node,
                     const std::vector<const Tensor*>& inputs, Tensor* output);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool moe_window_merge_active_ = false;
    bool logical_prefill_batch_active_ = false;
    bool attention_cache_only_ = false;
};
