#include "backends/metal/ple_ops.h"
#include "backends/metal/buffer_pool.h"
#include "backends/metal/command_context.h"
#include "backends/metal/pipeline_cache.h"
#include "kernels/metal/metal_common.h"
#include <algorithm>
#include <cstring>

Tensor MetalPleOps::temporary(int width, int rows, Precision precision) {
    Tensor t=Tensor::create(precision,MemoryType::EXTERNAL,width,rows);
    t.device.buffer=commands_->acquire_graph_scratch(t.nbytes());
    t.data=MetalBufferPool::contents(t.device.buffer);
    if(!t.data)failed_=true;
    return t;
}

bool MetalPleOps::dispatch(const GraphNode& node,const std::vector<const Tensor*>& in,Tensor* out) {
    const auto op=node.op_type;
    if(op!=OpType::PLE_GATE && op!=OpType::PLE_DILATED_CONV && op!=OpType::PLE_LOOKUP)return false;
    if(!out || out->prec!=Precision::FP32 || in.empty()){failed_=true;return true;}
    auto arg=[&](size_t i,int d){return i<node.params.i32.size()?node.params.i32[i]:d;};
    auto bind=[&](id<MTLComputeCommandEncoder> enc,const std::vector<const Tensor*>& ts) {
        for(size_t i=0;i<ts.size();++i) {
            if(!ts[i]->device.buffer){failed_=true;return;}
            [enc setBuffer:(__bridge id<MTLBuffer>)ts[i]->device.buffer offset:ts[i]->device.offset atIndex:i];
        }
    };
    auto launch=[&](id<MTLComputeCommandEncoder> enc,int groups,int threads) {
        if(failed_)return;
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    auto enc=commands_->ensure_encoder();
    if(op==OpType::PLE_GATE) {
        if(in.size()!=3){failed_=true;return true;}
        PleGateParams p{};p.hidden=arg(0,0);p.streams=arg(1,4);p.tokens=out->shape[1];
        if(p.hidden<=0 || p.streams<=0 || out->shape[0]!=p.hidden*p.streams){failed_=true;return true;}
        p.q_row_stride=in[0]->stride[1]/4;p.k_row_stride=in[1]->stride[1]/4;
        p.v_row_stride=in[2]->stride[1]/4;p.out_row_stride=out->stride[1]/4;
        [enc setComputePipelineState:pipelines_->pipeline("ple_gate_f32")];
        bind(enc,{in[0],in[1],in[2],out});[enc setBytes:&p length:sizeof(p) atIndex:7];
        launch(enc,p.tokens*p.streams,32);
    } else if(op==OpType::PLE_DILATED_CONV) {
        if(in.size()!=3){failed_=true;return true;}
        PleConvParams p{};p.channels=out->shape[0];p.tokens=out->shape[1];
        p.kernel_size=arg(0,4);p.dilation=arg(1,3);p.real_tokens=arg(2,p.tokens);
        if(p.real_tokens<0 || p.real_tokens>p.tokens)p.real_tokens=p.tokens;
        p.x_row_stride=in[0]->stride[1]/4;p.out_row_stride=out->stride[1]/4;
        if(p.kernel_size<1 || p.dilation<1 || p.real_tokens<0){failed_=true;return true;}
        [enc setComputePipelineState:pipelines_->pipeline("ple_dilated_conv_f32")];
        bind(enc,{in[0],in[1],in[2],out});[enc setBytes:&p length:sizeof(p) atIndex:7];
        launch(enc,(p.channels+127)/128,128);
    } else {
        if(in.size()!=6 || !in[2]->data || in[0]->prec!=Precision::INT32 ||
           in[1]->prec!=Precision::INT32 || in[2]->prec!=Precision::RAW_U8 ||
           in[3]->prec!=Precision::FP32 || !in[3]->data || in[4]->prec!=Precision::INT32 ||
           in[5]->prec!=Precision::INT32 || !in[4]->data || !in[5]->data){failed_=true;return true;}
        PleLookupParams p{};p.tokens=out->shape[1];p.ngram_size=arg(0,3);p.heads_per_ngram=arg(1,8);
        p.real_tokens=arg(7,p.tokens);
        if(p.real_tokens<0 || p.real_tokens>p.tokens)p.real_tokens=p.tokens;p.eos_token_id=arg(2,0);p.vocab_size=arg(3,0);
        p.layer_index=arg(4,0);p.seed_low=arg(5,1234);p.seed_high=arg(6,0);
        int heads=(p.ngram_size-1)*p.heads_per_ngram;
        p.row_bytes=in[2]->shape[0];p.table_bf16=arg(8,0);p.row_dim=p.row_bytes/(p.table_bf16?2:1);
        if(p.ngram_size<2 || p.ngram_size>8 || heads<=0 || p.vocab_size<=0 || p.real_tokens<0 ||
           p.row_dim<=0 || p.row_dim*heads!=out->shape[0]){failed_=true;return true;}
        if(in[1]->nelements()!=p.ngram_size || in[4]->nelements()!=heads || in[5]->nelements()!=heads ||
            (p.table_bf16 && p.row_bytes%2)) {failed_=true;return true;}
        for(int head=0;head<heads;++head)
            if(in[4]->ptr<int32_t>()[head]<=0 || in[5]->ptr<int32_t>()[head]<0){failed_=true;return true;}
        Tensor indices=temporary(heads,p.tokens,Precision::INT32);
        [enc setComputePipelineState:pipelines_->pipeline("ple_hash_indices")];
        bind(enc,{in[0],in[1],in[4],in[5],&indices});[enc setBytes:&p length:sizeof(p) atIndex:7];
        // One workgroup reads incoming history before its sole owner updates it.
        launch(enc,1,std::max(1,std::min(128,p.real_tokens*heads)));
        commands_->synchronize_for_host_read(failed_);
        if(failed_)return true;
        Tensor rows=temporary(p.row_bytes*heads,p.tokens,Precision::RAW_U8);
        for(int i=0;i<p.real_tokens*heads;++i) {
            int row=indices.ptr<int32_t>()[i];
            if(row<0 || row>=in[2]->shape[1]){failed_=true;return true;}
            // This is storage transfer, not a CPU implementation of the operator.
            std::memcpy(rows.ptr<uint8_t>()+size_t(i)*p.row_bytes,
                in[2]->ptr<uint8_t>()+size_t(row)*p.row_bytes,p.row_bytes);
        }
        p.table_scale=in[3]->ptr<float>()[0];
        enc=commands_->ensure_encoder();
        [enc setComputePipelineState:pipelines_->pipeline("ple_decode_rows")];
        bind(enc,{&rows,out});[enc setBytes:&p length:sizeof(p) atIndex:7];
        launch(enc,(p.tokens*heads*p.row_dim+127)/128,128);
    }
    return true;
}
