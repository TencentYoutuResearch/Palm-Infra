#pragma once
#include "graph/graph.h"
#import <Metal/Metal.h>
#include <vector>
class MetalPipelineCache;
class MetalBufferPool;
class MetalCommandContext;

// Encodes PLE hashing, embedding gather, gating and stateful convolution.
// Large lookup tables remain pageable; only selected rows are staged on device.
class MetalPleOps {
public:
    MetalPleOps(MetalPipelineCache* pipelines, MetalBufferPool* pool,
                MetalCommandContext* commands, bool& failed)
        : pipelines_(pipelines), pool_(pool), commands_(commands), failed_(failed) {}
    bool dispatch(const GraphNode&, const std::vector<const Tensor*>&, Tensor*);
private:
    Tensor temporary(int width, int rows, Precision precision);
    MetalPipelineCache* pipelines_;
    MetalBufferPool* pool_;
    MetalCommandContext* commands_;
    bool& failed_;
};
