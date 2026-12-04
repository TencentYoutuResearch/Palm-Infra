#include "backends/metal/normalization_ops.h"

#include "backends/metal/pipeline_cache.h"
#include "kernels/metal/metal_common.h"

#include <algorithm>
#include <cstdlib>
#include <limits>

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

NSUInteger reduction_threads(id<MTLComputePipelineState> pipeline) {
    return std::min<NSUInteger>(
        256, pipeline.maxTotalThreadsPerThreadgroup);
}

}  // namespace

MetalNormalizationOps::MetalNormalizationOps(MetalPipelineCache* pipelines)
    : pipelines_(pipelines), group_rms_single_simd_(
        std::getenv("MOLLM_METAL_GROUP_RMS_SINGLE_SIMD")!=nullptr) {}

bool MetalNormalizationOps::dispatch(
        const GraphNode& node, const std::vector<const Tensor*>& inputs,
        Tensor* output, id<MTLComputeCommandEncoder> encoder) const {
    const OpParams& op_params = node.params;
    switch (node.op_type) {
    case OpType::GROUP_RMS_NORM: {
        if(!output || inputs.size()!=2 || inputs[0]->prec!=Precision::FP32 ||
           inputs[1]->prec!=Precision::FP32 || output->prec!=Precision::FP32 ||
           !inputs[0]->device.buffer || !inputs[1]->device.buffer || !output->device.buffer)return false;
        const Tensor& x=*inputs[0];const Tensor& w=*inputs[1];
        GroupRmsNormParams p{};p.width=x.shape[0];p.rows=x.shape[1];
        p.group_size=op_params.i32.empty()?p.width:op_params.i32[0];
        if(p.group_size<=0 || p.width%p.group_size)return false;
        p.x_row_stride=element_stride(x,1);p.out_row_stride=element_stride(*output,1);
        p.eps=op_params.f32.empty()?1e-6f:op_params.f32[0];
        [encoder setComputePipelineState:pipelines_->pipeline("group_rms_norm_f32")];
        [encoder setBuffer:buffer_of(&x) offset:x.device.offset atIndex:0];
        [encoder setBuffer:buffer_of(&w) offset:w.device.offset atIndex:1];
        [encoder setBuffer:buffer_of(output) offset:output->device.offset atIndex:2];
        [encoder setBytes:&p length:sizeof(p) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(p.rows*(p.width/p.group_size),1,1)
            threadsPerThreadgroup:MTLSizeMake(p.group_size>=1024 && !group_rms_single_simd_?256:32,1,1)];
        return true;
    }

    case OpType::RMS_NORM: {
        const Tensor& input = *inputs[0];
        const Tensor& weight = *inputs[1];
        RmsNormParams params{};
        params.dim0 = static_cast<int>(input.shape[0]);
        params.rows = static_cast<int>(
            input.shape[1] * input.shape[2] * input.shape[3]);
        params.x_offset = element_offset(input);
        // Bind package weights using the full 64-bit byte offset. Encoding it
        // as the shader's uint element offset wraps beyond 16 GiB.
        params.w_offset = 0;
        params.out_offset = element_offset(*output);
        params.x_row_stride = element_stride(input, 1);
        params.out_row_stride = element_stride(*output, 1);
        params.eps = op_params.f32.empty() ? 1e-6f : op_params.f32[0];
        id<MTLComputePipelineState> pipeline =
            pipelines_->pipeline("rms_norm_f32");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_of(&input) offset:0 atIndex:0];
        [encoder setBuffer:buffer_of(&weight)
                offset:weight.device.offset atIndex:1];
        [encoder setBuffer:buffer_of(output) offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        [encoder dispatchThreadgroups:
                    MTLSizeMake(static_cast<NSUInteger>(params.rows), 1, 1)
                threadsPerThreadgroup:
                    MTLSizeMake(reduction_threads(pipeline), 1, 1)];
        return true;
    }

    case OpType::RMS_NORM_ROPE: {
        const Tensor& input = *inputs[0];
        const Tensor& weight = *inputs[1];
        const Tensor& cos = *inputs[2];
        const Tensor& sin = *inputs[3];
        RmsNormRopeParams params{};
        params.dim0 = static_cast<int>(output->shape[0]);
        params.seq_len = static_cast<int>(output->shape[1]);
        params.heads = static_cast<int>(output->shape[2]);
        params.rows = params.seq_len * params.heads;
        params.rope_dim = op_params.i32.empty()
            ? params.dim0
            : op_params.i32[0];
        params.interleave = op_params.i32.size() > 1
            ? op_params.i32[1]
            : 1;
        params.x_offset = element_offset(input);
        params.w_offset = 0;
        params.cos_offset = element_offset(cos);
        params.sin_offset = element_offset(sin);
        params.out_offset = element_offset(*output);
        params.x_row_stride = element_stride(input, 1);
        params.out_row_stride = element_stride(*output, 1);
        params.eps = op_params.f32.empty() ? 1e-6f : op_params.f32[0];
        id<MTLComputePipelineState> pipeline =
            pipelines_->pipeline("rms_norm_rope_f32");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_of(&input) offset:0 atIndex:0];
        [encoder setBuffer:buffer_of(&weight)
                offset:weight.device.offset atIndex:1];
        [encoder setBuffer:buffer_of(output) offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        [encoder setBuffer:buffer_of(&cos) offset:0 atIndex:4];
        [encoder setBuffer:buffer_of(&sin) offset:0 atIndex:5];
        const NSUInteger rope_threads =
            params.seq_len > 1 && params.dim0 == 128 &&
                    params.rope_dim == 128
                ? 32
                : static_cast<NSUInteger>(
                      std::max(32, (params.rope_dim + 1) / 2));
        NSUInteger threads = std::min<NSUInteger>(
            256, ((rope_threads + 31) / 32) * 32);
        threads = std::min(
            threads, pipeline.maxTotalThreadsPerThreadgroup);
        [encoder dispatchThreadgroups:
                    MTLSizeMake(static_cast<NSUInteger>(params.rows), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return true;
    }

    case OpType::QK_RMS_NORM_ROPE: {
        const Tensor& query = *inputs[0];
        const Tensor& key = *inputs[1];
        const Tensor& query_weight = *inputs[2];
        const Tensor& key_weight = *inputs[3];
        const Tensor& cos = *inputs[4];
        const Tensor& sin = *inputs[5];
        QkRmsNormRopeParams params{};
        params.dim0 = static_cast<int>(output->shape[0]);
        params.seq_len = static_cast<int>(output->shape[1]);
        params.query_heads = op_params.i32.size() > 2
            ? op_params.i32[2]
            : static_cast<int>(output->shape[2]);
        params.rows = params.seq_len * static_cast<int>(output->shape[2]);
        params.rope_dim = op_params.i32.empty()
            ? params.dim0
            : op_params.i32[0];
        params.interleave = op_params.i32.size() > 1
            ? op_params.i32[1]
            : 1;
        params.query_x_offset = element_offset(query);
        params.key_x_offset = element_offset(key);
        params.query_w_offset = 0;
        params.key_w_offset = 0;
        params.cos_offset = element_offset(cos);
        params.sin_offset = element_offset(sin);
        params.out_offset = element_offset(*output);
        params.query_x_row_stride = element_stride(query, 1);
        params.key_x_row_stride = element_stride(key, 1);
        params.out_row_stride = element_stride(*output, 1);
        params.eps = op_params.f32.empty() ? 1e-6f : op_params.f32[0];
        id<MTLComputePipelineState> pipeline =
            pipelines_->pipeline("qk_rms_norm_rope_f32");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_of(&query) offset:0 atIndex:0];
        [encoder setBuffer:buffer_of(&key) offset:0 atIndex:1];
        [encoder setBuffer:buffer_of(&query_weight)
                offset:query_weight.device.offset atIndex:2];
        [encoder setBuffer:buffer_of(&key_weight)
                offset:key_weight.device.offset atIndex:3];
        [encoder setBuffer:buffer_of(output) offset:0 atIndex:4];
        [encoder setBytes:&params length:sizeof(params) atIndex:5];
        [encoder setBuffer:buffer_of(&cos) offset:0 atIndex:6];
        [encoder setBuffer:buffer_of(&sin) offset:0 atIndex:7];
        const NSUInteger rope_threads = static_cast<NSUInteger>(
            std::max(32, (params.rope_dim + 1) / 2));
        NSUInteger threads = std::min<NSUInteger>(
            256, ((rope_threads + 31) / 32) * 32);
        threads = std::min(
            threads, pipeline.maxTotalThreadsPerThreadgroup);
        [encoder dispatchThreadgroups:
                    MTLSizeMake(static_cast<NSUInteger>(params.rows), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return true;
    }

    case OpType::ADD_RMS_NORM: {
        Tensor& residual = *const_cast<Tensor*>(inputs[0]);
        const Tensor& update = *inputs[1];
        const Tensor& weight = *inputs[2];
        AddRmsNormParams params{};
        params.dim0 = static_cast<int>(residual.shape[0]);
        params.rows = static_cast<int>(
            residual.shape[1] * residual.shape[2] * residual.shape[3]);
        params.residual_offset = element_offset(residual);
        params.update_offset = element_offset(update);
        params.out_offset = element_offset(*output);
        params.residual_row_stride = element_stride(residual, 1);
        params.update_row_stride = element_stride(update, 1);
        params.out_row_stride = element_stride(*output, 1);
        params.eps = op_params.f32.empty() ? 1e-6f : op_params.f32[0];
        id<MTLComputePipelineState> pipeline =
            pipelines_->pipeline("add_rms_norm_f32");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_of(&residual) offset:0 atIndex:0];
        [encoder setBuffer:buffer_of(&update) offset:0 atIndex:1];
        [encoder setBuffer:buffer_of(output) offset:0 atIndex:2];
        [encoder setBuffer:buffer_of(&weight)
                offset:weight.device.offset atIndex:4];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        [encoder dispatchThreadgroups:
                    MTLSizeMake(static_cast<NSUInteger>(params.rows), 1, 1)
                threadsPerThreadgroup:
                    MTLSizeMake(reduction_threads(pipeline), 1, 1)];
        return true;
    }

    case OpType::LAYER_NORM: {
        const Tensor& input = *inputs[0];
        const Tensor& weight = *inputs[1];
        const Tensor& bias = *inputs[2];
        LayerNormParams params{};
        params.dim0 = static_cast<int>(input.shape[0]);
        params.rows = static_cast<int>(
            input.shape[1] * input.shape[2] * input.shape[3]);
        params.x_offset = element_offset(input);
        params.out_offset = element_offset(*output);
        params.x_row_stride = element_stride(input, 1);
        params.out_row_stride = element_stride(*output, 1);
        params.eps = op_params.f32.empty() ? 1e-5f : op_params.f32[0];
        id<MTLComputePipelineState> pipeline =
            pipelines_->pipeline("layer_norm_f32");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_of(&input) offset:0 atIndex:0];
        [encoder setBuffer:buffer_of(&weight)
                offset:weight.device.offset atIndex:1];
        [encoder setBuffer:buffer_of(output) offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        [encoder setBuffer:buffer_of(&bias)
                offset:bias.device.offset atIndex:4];
        [encoder dispatchThreadgroups:
                    MTLSizeMake(static_cast<NSUInteger>(params.rows), 1, 1)
                threadsPerThreadgroup:
                    MTLSizeMake(reduction_threads(pipeline), 1, 1)];
        return true;
    }

    default:
        return false;
    }
}

bool MetalNormalizationOps::dispatch_gr_inject_rms(const GraphNode& inject,const GraphNode& rms,
    const std::vector<const Tensor*>& inputs,Tensor* carry,Tensor* output,id<MTLComputeCommandEncoder> encoder) const {
    if(inject.op_type!=OpType::GR_INJECT || rms.op_type!=OpType::GROUP_RMS_NORM || inputs.size()!=4 || !carry || !output)return false;
    auto valid=[](const Tensor* t) {
        if(!t || t->prec!=Precision::FP32 || !t->device.buffer || t->device.offset%4 ||
           t->shape[0]<=0 || t->shape[1]<=0 || t->shape[0]>std::numeric_limits<int>::max() ||
           t->shape[1]>std::numeric_limits<int>::max() || t->shape[2]!=1 || t->shape[3]!=1 ||
           t->stride[0]!=4 || t->stride[1]%4 || t->stride[1]/4>size_t(std::numeric_limits<int>::max()) ||
           t->stride[1]<size_t(t->shape[0])*4 || t->view_span_bytes()/4>size_t(std::numeric_limits<int>::max()))return false;
        id<MTLBuffer> buffer=buffer_of(t);
        return t->device.offset<=buffer.length && t->view_span_bytes()<=buffer.length-t->device.offset;
    };
    if(!valid(carry) || !valid(output) || !std::all_of(inputs.begin(),inputs.end(),valid))return false;
    GrInjectRmsParams p{};
    p.inject.hidden=inject.params.i32.empty()?inputs[0]->shape[0]:inject.params.i32[0];
    p.inject.streams=inject.params.i32.size()>1?inject.params.i32[1]:4;p.inject.rows=carry->shape[1];
    p.norm.width=carry->shape[0];p.norm.rows=p.inject.rows;
    p.norm.group_size=rms.params.i32.empty()?p.norm.width:rms.params.i32[0];
    p.norm.eps=rms.params.f32.empty()?1e-6f:rms.params.f32[0];
    if(p.inject.hidden<=0 || p.inject.streams<=0 || p.norm.group_size<=0 ||
       int64_t(p.inject.hidden)*p.inject.streams!=p.norm.width || p.norm.width%p.norm.group_size ||
       inputs[0]->shape[0]!=p.inject.hidden || inputs[1]->shape[0]!=p.norm.width ||
       inputs[2]->shape[0]!=p.inject.streams || inputs[3]->shape[0]!=p.norm.width || inputs[3]->shape[1]!=1 ||
       inputs[0]->shape[1]!=p.norm.rows || inputs[1]->shape[1]!=p.norm.rows || inputs[2]->shape[1]!=p.norm.rows ||
       output->shape[0]!=p.norm.width || output->shape[1]!=p.norm.rows)return false;
    auto overlap=[](const Tensor& a,const Tensor& b) {
        if(a.device.buffer!=b.device.buffer)return false;
        return a.device.offset<b.device.offset+b.view_span_bytes() && b.device.offset<a.device.offset+a.view_span_bytes();
    };
    if(overlap(*carry,*output))return false;
    for(const Tensor* t:inputs)if(overlap(*carry,*t) || overlap(*output,*t))return false;
    p.inject.x_row_stride=element_stride(*inputs[0],1);p.inject.residual_row_stride=element_stride(*inputs[1],1);
    p.inject.gate_row_stride=element_stride(*inputs[2],1);p.inject.out_row_stride=element_stride(*carry,1);
    p.norm.x_row_stride=p.inject.out_row_stride;p.norm.out_row_stride=element_stride(*output,1);
    auto pipeline=pipelines_->pipeline("gr_inject_rms_f32");if(!pipeline)return false;
    [encoder setComputePipelineState:pipeline];
    for(size_t i=0;i<inputs.size();++i)[encoder setBuffer:buffer_of(inputs[i]) offset:inputs[i]->device.offset atIndex:i];
    [encoder setBuffer:buffer_of(carry) offset:carry->device.offset atIndex:4];
    [encoder setBuffer:buffer_of(output) offset:output->device.offset atIndex:5];
    [encoder setBytes:&p length:sizeof(p) atIndex:7];
    [encoder dispatchThreadgroups:MTLSizeMake(p.norm.rows*(p.norm.width/p.norm.group_size),1,1)
        threadsPerThreadgroup:MTLSizeMake(p.norm.group_size>=1024 && !group_rms_single_simd_?256:32,1,1)];
    return true;
}
