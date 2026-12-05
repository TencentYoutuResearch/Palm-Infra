#include "backends/metal/elementwise_ops.h"

#include "backends/metal/pipeline_cache.h"
#include "kernels/metal/metal_common.h"

#include <algorithm>

namespace {

id<MTLBuffer> buffer_of(const Tensor* tensor) {
    return tensor && tensor->device.buffer
        ? (__bridge id<MTLBuffer>)tensor->device.buffer
        : nil;
}

int element_stride(const Tensor& tensor, int dimension) {
    return static_cast<int>(tensor.stride[dimension] / tensor.element_size());
}

uint element_offset(const Tensor& tensor) {
    return static_cast<uint>(tensor.device.offset / tensor.element_size());
}

void dispatch_1d(id<MTLComputeCommandEncoder> encoder,
                 id<MTLComputePipelineState> pipeline, int elements) {
    NSUInteger threads = pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256)
        threads = 256;
    const MTLSize group_size = MTLSizeMake(threads, 1, 1);
    const MTLSize group_count = MTLSizeMake(
        (static_cast<NSUInteger>(elements) + threads - 1) / threads, 1, 1);
    [encoder dispatchThreadgroups:group_count threadsPerThreadgroup:group_size];
}

}  // namespace

MetalElementwiseOps::MetalElementwiseOps(MetalPipelineCache* pipelines)
    : pipelines_(pipelines) {}

bool MetalElementwiseOps::dispatch_binary(const std::vector<const Tensor*>& inputs,
    Tensor* output,id<MTLComputeCommandEncoder> encoder,const char* kernel,int activation,const Tensor* scale) const {
    const Tensor& left = *inputs[0];
    const Tensor& right = *inputs[1];
    EwiseParams params{};
    params.n = static_cast<int>(output->nelements());
    const bool scalar_a = left.nelements() == 1;
    const bool scalar_b = right.nelements() == 1;
    params.index_flags = scalar_b ? EWISE_SCALAR_B : 0;
    const auto flat_input = [&](const Tensor& t, bool scalar) {
        return scalar || (t.is_contiguous() &&
            std::equal(t.shape, t.shape + 4, output->shape));
    };
    if (output->is_contiguous() && flat_input(left, scalar_a) &&
        flat_input(right, scalar_b))
        params.index_flags |= EWISE_FLAT | (scalar_a ? EWISE_SCALAR_A : 0);
    params.shape0 = static_cast<int>(output->shape[0]);
    params.a_row_stride = element_stride(left, 1);
    params.b_row_stride = element_stride(right, 1);
    params.out_row_stride = element_stride(*output, 1);
    params.a_offset = element_offset(left);
    params.b_offset = element_offset(right);
    params.out_offset = element_offset(*output);
    for (int dimension = 0; dimension < 4; ++dimension) {
        params.shape[dimension] =
            static_cast<int>(output->shape[dimension]);
        params.a_stride[dimension] =
            left.shape[dimension] == 1 && output->shape[dimension] != 1
                ? 0
                : element_stride(left, dimension);
        params.b_stride[dimension] =
            right.shape[dimension] == 1 && output->shape[dimension] != 1
                ? 0
                : element_stride(right, dimension);
        params.out_stride[dimension] =
            element_stride(*output, dimension);
    }
    id<MTLComputePipelineState> pipeline = pipelines_->pipeline(kernel);
    if(!pipeline)return false;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer_of(&left) offset:0 atIndex:0];
    [encoder setBuffer:buffer_of(&right) offset:0 atIndex:1];
    [encoder setBuffer:buffer_of(output) offset:0 atIndex:2];
    [encoder setBytes:&params length:sizeof(params) atIndex:3];
    if(activation>=0)[encoder setBytes:&activation length:sizeof(activation) atIndex:4];
    if(scale)[encoder setBuffer:buffer_of(scale) offset:scale->device.offset atIndex:5];
    dispatch_1d(encoder, pipeline, params.n);
    return true;
}

bool MetalElementwiseOps::dispatch_mul_activation(const GraphNode& activation,
    const std::vector<const Tensor*>& inputs,Tensor* output,id<MTLComputeCommandEncoder> encoder,const Tensor* scale) const {
    if((activation.op_type!=OpType::SILU && activation.op_type!=OpType::SIGMOID &&
        activation.op_type!=OpType::SIGMOID_EXACT) || inputs.size()!=2 || !inputs[0] || !inputs[1] ||
        !output || output->prec!=Precision::FP32 || !output->device.buffer || !output->is_contiguous())return false;
    for(const Tensor* x:inputs) {
        if(x->prec!=Precision::FP32 || !x->device.buffer || x->device.buffer==output->device.buffer)return false;
        for(int d=0;d<4;++d)if(x->shape[d]!=1 && x->shape[d]!=output->shape[d])return false;
    }
    if(scale && (scale->prec!=Precision::FP32 || scale->nelements()!=1 ||
        !scale->device.buffer || scale->device.buffer==output->device.buffer))return false;
    return dispatch_binary(inputs,output,encoder,scale?"mul_activation_scale_f32":"mul_activation_f32",
        activation.op_type==OpType::SILU?1:0,scale);
}

bool MetalElementwiseOps::dispatch(
        const GraphNode& node, const std::vector<const Tensor*>& inputs,
        Tensor* output, id<MTLComputeCommandEncoder> encoder) const {
    switch (node.op_type) {
    case OpType::GR_REDUCE:
    case OpType::GR_INJECT: {
        const bool inject=node.op_type==OpType::GR_INJECT;
        if(!output || inputs.size()!=size_t(inject?3:2) || output->prec!=Precision::FP32)return false;
        for(const Tensor* t:inputs)if(!t || t->prec!=Precision::FP32 || !t->device.buffer || t->stride[0]!=sizeof(float))return false;
        GatedResidualParams p{};p.rows=output->shape[1];
        p.hidden=node.params.i32.empty()?output->shape[0]:node.params.i32[0];
        p.streams=node.params.i32.size()>1?node.params.i32[1]:4;
        if(p.hidden<=0 || p.streams<=0 || inputs[0]->shape[0]!=(inject?p.hidden:p.hidden*p.streams) ||
            output->shape[0]!=(inject?p.hidden*p.streams:p.hidden))return false;
        p.x_row_stride=element_stride(*inputs[0],1);
        p.residual_row_stride=element_stride(*inputs[1],1);
        p.gate_row_stride=inject?element_stride(*inputs[2],1):p.residual_row_stride;
        p.out_row_stride=element_stride(*output,1);
        auto pipeline=pipelines_->pipeline(inject?"gr_inject_f32":"gr_reduce_f32");
        [encoder setComputePipelineState:pipeline];
        for(int i=0;i<(inject?3:2);++i)
            [encoder setBuffer:buffer_of(inputs[i]) offset:inputs[i]->device.offset atIndex:i];
        [encoder setBuffer:buffer_of(output) offset:output->device.offset atIndex:inject?3:2];
        [encoder setBytes:&p length:sizeof(p) atIndex:7];
        dispatch_1d(encoder,pipeline,p.rows*p.hidden*(inject?p.streams:1));
        return true;
    }

    case OpType::ADD:
    case OpType::MUL:
    case OpType::SIGMOID_MUL: {
        const char* kernel = node.op_type == OpType::ADD
            ? "add_f32"
            : node.op_type == OpType::MUL
                ? "mul_f32"
                : "sigmoid_mul_f32";
        return dispatch_binary(inputs,output,encoder,kernel);
    }

    case OpType::SILU: {
        const Tensor& input = *inputs[0];
        EwiseParams params{};
        params.n = static_cast<int>(output->nelements());
        params.a_offset = element_offset(input);
        params.out_offset = element_offset(*output);
        id<MTLComputePipelineState> pipeline =
            pipelines_->pipeline("silu_f32");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_of(&input) offset:0 atIndex:0];
        [encoder setBuffer:buffer_of(output) offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        dispatch_1d(encoder, pipeline, params.n);
        return true;
    }

    case OpType::SIGMOID:
    case OpType::SIGMOID_EXACT:
    case OpType::GELU:
    case OpType::TANH:
    case OpType::EXP:
    case OpType::EXP_EXACT:
    case OpType::SOFTPLUS: {
        const Tensor& input = *inputs[0];
        EwiseParams params{};
        params.n = static_cast<int>(output->nelements());
        params.shape0 = static_cast<int>(output->shape[0]);
        params.a_row_stride = element_stride(input, 1);
        params.out_row_stride = element_stride(*output, 1);
        params.a_offset = element_offset(input);
        params.out_offset = element_offset(*output);
        const char* kernel = node.op_type == OpType::GELU
            ? "gelu_f32"
            : node.op_type == OpType::TANH
                ? "tanh_f32"
                : node.op_type == OpType::EXP ||
                        node.op_type == OpType::EXP_EXACT
                    ? "exp_f32"
                    : node.op_type == OpType::SOFTPLUS
                        ? "softplus_f32"
                        : "sigmoid_f32";
        id<MTLComputePipelineState> pipeline = pipelines_->pipeline(kernel);
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_of(&input) offset:0 atIndex:0];
        [encoder setBuffer:buffer_of(output) offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        dispatch_1d(encoder, pipeline, params.n);
        return true;
    }

    case OpType::SWIGLU: {
        const Tensor& merged = *inputs[0];
        SwigluParams params{};
        params.I = static_cast<int>(merged.shape[0]) / 2;
        params.n = static_cast<int>(output->nelements());
        params.merged_offset = element_offset(merged);
        params.out_offset = element_offset(*output);
        params.merged_row_stride = element_stride(merged, 1);
        id<MTLComputePipelineState> pipeline =
            pipelines_->pipeline("swiglu_f32");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_of(&merged) offset:0 atIndex:0];
        [encoder setBuffer:buffer_of(output) offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        dispatch_1d(encoder, pipeline, params.n);
        return true;
    }

    default:
        return false;
    }
}

bool MetalElementwiseOps::dispatch_sigmoid_gr_reduce(const GraphNode& node,
    const std::vector<const Tensor*>& inputs,Tensor* output,id<MTLComputeCommandEncoder> encoder) const {
    if(node.op_type!=OpType::GR_REDUCE || inputs.size()!=2 || !output)return false;
    for(const Tensor* t:{inputs[0],inputs[1],static_cast<const Tensor*>(output)})
        if(!t || t->prec!=Precision::FP32 || !t->device.buffer || t->stride[0]!=sizeof(float) ||
           t->shape[2]!=1 || t->shape[3]!=1)return false;
    const auto& x=*inputs[0];const auto& logits=*inputs[1];
    GatedResidualParams p{};p.hidden=node.params.i32.empty()?output->shape[0]:node.params.i32[0];
    p.streams=node.params.i32.size()>1?node.params.i32[1]:4;p.rows=output->shape[1];
    if(p.hidden<=0 || p.streams<=0 || p.rows<=0 || x.shape[0]!=int64_t(p.hidden)*p.streams ||
       logits.shape[0]!=x.shape[0] || logits.shape[1]!=p.rows || x.shape[1]!=p.rows ||
       output->shape[0]!=p.hidden)return false;
    p.x_row_stride=element_stride(x,1);p.residual_row_stride=element_stride(logits,1);
    p.out_row_stride=element_stride(*output,1);
    if(p.x_row_stride<x.shape[0] || p.residual_row_stride<logits.shape[0] || p.out_row_stride<p.hidden)return false;
    auto pipeline=pipelines_->pipeline("gr_reduce_sigmoid_f32");if(!pipeline)return false;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer_of(&x) offset:x.device.offset atIndex:0];
    [encoder setBuffer:buffer_of(&logits) offset:logits.device.offset atIndex:1];
    [encoder setBuffer:buffer_of(output) offset:output->device.offset atIndex:2];
    [encoder setBytes:&p length:sizeof(p) atIndex:7];
    const NSUInteger threads=std::min(NSUInteger(64),pipeline.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreadgroups:MTLSizeMake((NSUInteger(p.rows)*p.hidden+threads-1)/threads,1,1)
        threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    return true;
}
