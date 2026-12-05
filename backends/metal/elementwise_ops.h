#pragma once

#include "graph/graph.h"

#import <Metal/Metal.h>

#include <vector>

class MetalPipelineCache;

// Encodes binary, unary, and fused pointwise operators.
class MetalElementwiseOps {
public:
    explicit MetalElementwiseOps(MetalPipelineCache* pipelines);

    bool dispatch(const GraphNode& node,
                  const std::vector<const Tensor*>& inputs, Tensor* output,
                  id<MTLComputeCommandEncoder> encoder) const;

    bool dispatch_mul_activation(const GraphNode&,const std::vector<const Tensor*>&,
        Tensor*,id<MTLComputeCommandEncoder>,const Tensor* scale=nullptr) const;

    bool dispatch_sigmoid_gr_reduce(const GraphNode&,const std::vector<const Tensor*>&,
        Tensor*,id<MTLComputeCommandEncoder>) const;

private:
    bool dispatch_binary(const std::vector<const Tensor*>&,Tensor*,
        id<MTLComputeCommandEncoder>,const char*,int activation=-1,const Tensor* scale=nullptr) const;
    MetalPipelineCache* pipelines_ = nullptr;
};
