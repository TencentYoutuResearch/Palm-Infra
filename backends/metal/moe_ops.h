#pragma once

#include "graph/graph.h"

#import <Metal/Metal.h>

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

class MetalBufferPool;
class MetalCommandContext;
class MetalPipelineCache;
class MetalSsdExpertCache;
class MetalSsdSharedExpert;
class ThreadPool;
class MetalMatmulOps;
class ExpertLease;
class ExpertReadySnapshot;
class BackendExpertTransaction;
struct ExpertSource;
struct MoeExpertTensorSource;
namespace mollm::detail {
struct MoeRoutingParams;
}

// Owns Metal MoE dispatch, SSD expert streams, and cross-layer prefetch state.
class MetalMoeOps {
public:
    MetalMoeOps(void* device, MetalPipelineCache* pipelines,
                MetalBufferPool* pool, MetalCommandContext* commands,
                bool& dispatch_failed, MetalMatmulOps* matmul);
    ~MetalMoeOps();

    bool configure_ssd_io(const std::string& package_path,
                          size_t capacity_bytes,
                          int max_commands_in_flight,
                          bool cross_layer_prefetch);

    bool dispatch(const GraphNode& node,
                  const std::vector<const Tensor*>& inputs, Tensor* output,
                  id<MTLComputeCommandEncoder> encoder, ThreadPool* thread_pool,
                  bool has_tensor, std::string& profile_label,
                  bool& abort_dispatch);

    std::unique_ptr<BackendExpertTransaction> prepare_ready_decode(const Graph&);

    void set_native_only(bool value) { native_only_ = value; }

    bool dispatch_host(const GraphNode& node,
                       const std::vector<const Tensor*>& inputs,
                       Tensor* output, ThreadPool* thread_pool, bool& success);

private:
    struct ReadyDecode;
    ReadyDecode* ready_decode_ = nullptr;
    struct Nvfp4ExpertBatch;
    struct Nvfp4ExpertDescriptor;
    std::unordered_map<const ExpertSource*,std::shared_ptr<Nvfp4ExpertDescriptor>> nvfp4_ready_descriptors_;
    std::unordered_map<const ExpertSource*,std::shared_ptr<Nvfp4ExpertBatch>> nvfp4_resident_layers_;
    std::shared_ptr<Nvfp4ExpertBatch> nvfp4_resident_layer(const ExpertSource*,const ExpertSource*,int);
    std::shared_ptr<Nvfp4ExpertBatch> make_nvfp4_expert_batch(const ExpertSource*,
        std::vector<ExpertLease>,const std::vector<int>&,int,bool temporary=false,std::shared_ptr<const ExpertReadySnapshot> snapshot={},const ExpertSource* gate_source=nullptr);
    bool nvfp4_reduce_scales_normal(Nvfp4ExpertBatch&);
    bool prepare_nvfp4_reduce_scales(Nvfp4ExpertBatch&);
    bool dispatch_nvfp4(const GraphNode&, const std::vector<const Tensor*>&, Tensor&, bool);
    id<MTLDevice> device_ = nil;
    MetalMatmulOps* matmul_ = nullptr;
    bool native_only_ = false;
    struct ExpertCacheLayerInfo {
        const Tensor* router = nullptr;
        const Tensor* bias = nullptr;
        const MoeExpertTensorSource* gate_up = nullptr;
        const MoeExpertTensorSource* down = nullptr;
        int hidden = 0;
        int experts = 0;
        int top_k = 0;
        int intermediate = 0;
        int score_func = 0;
        int n_group = 1;
        int topk_group = 1;
        bool norm_topk = true;
        float routed_scale = 1.0f;
        const Tensor* token_to_experts = nullptr;
    };

    bool finish_ssd_prefix(int layer, const char* error_context);
    bool route_moe_on_cpu(const Tensor& input, const Tensor& router,
                          const Tensor* bias,
                          const mollm::detail::MoeRoutingParams& routing,
                          ThreadPool* thread_pool, void* indices_handle,
                          void* weights_handle);

    MetalPipelineCache* pipelines_ = nullptr;
    MetalBufferPool* pool_ = nullptr;
    MetalCommandContext* commands_ = nullptr;
    bool& dispatch_failed_;
    std::unique_ptr<MetalSsdExpertCache> ssd_cache_;
    std::unique_ptr<MetalSsdSharedExpert> ssd_shared_expert_;
    bool expert_cross_layer_prefetch_ = true;
    std::unordered_map<int, ExpertCacheLayerInfo> expert_cache_layers_;
};
