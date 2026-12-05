#include "backends/metal/moe_ops.h"
#include "backends/metal/matmul_ops.h"
#include "backends/metal/command_context.h"
#include "backends/metal/buffer_pool.h"
#include "backends/metal/pipeline_cache.h"
#include "kernels/metal/metal_common.h"
#include "runtime/expert_provider.h"
#include "kernels/cpu/matmul/matmul.h"
#include <array>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

struct MetalMoeOps::Nvfp4ResidentLayer {
    const ExpertSource* down_source=nullptr;
    std::vector<ExpertLease> leases;
    id<MTLBuffer> gate_args=nil,down_args=nil,reduce_args=nil,reduce_scales=nil;
    bool reduce_scales_attempted=false,reduce_scales_checked=false,reduce_scales_normal=false;
    bool down_validation_attempted=false;
    id<MTLCommandBuffer> down_validation_command=nil;
    std::vector<id<MTLResource>> resources;
    bool gate_packed=false,down_packed=false,gate_adaptive_supported=true;
    NSUInteger scale_class_offset=0;
    bool fused_reduce=std::getenv("MOLLM_METAL_NVFP4_UNFUSED_REDUCE")==nullptr;
};

std::shared_ptr<MetalMoeOps::Nvfp4ResidentLayer> MetalMoeOps::nvfp4_resident_layer(
        const ExpertSource* gate,const ExpertSource* down,int experts) {
    if(!gate || !down || !gate->provider || gate->provider!=down->provider || experts>1024)return {};
    auto found=nvfp4_resident_layers_.find(gate);
    if(found!=nvfp4_resident_layers_.end())return found->second;
    nvfp4_resident_layers_[gate]={};
    auto layer=std::make_shared<Nvfp4ResidentLayer>();layer->down_source=down;
    if(!gate->provider->borrow_resident_layer(gate,down,layer->leases) ||
       layer->leases.size()!=size_t(experts))return {};
    auto arguments=pipelines_->argument_encoder("matmul_selected_nvfp4_f32",0);
    if(!arguments)return {};
    std::unordered_set<void*> resource_handles;
    for(int projection=0;projection<2;++projection) {
        const size_t property_bytes=size_t(experts)*sizeof(uint32_t);
        id<MTLBuffer> table=[device_ newBufferWithLength:arguments.encodedLength+property_bytes options:MTLResourceStorageModeShared];
        if(!table)return {};
        layer->scale_class_offset=arguments.encodedLength;
        // GPU-owned classification: 0=unknown, 1=positive normal, 2=other.
        std::memset(static_cast<uint8_t*>(table.contents)+arguments.encodedLength,0,property_bytes);
        if(commands_->schedule_profile)
            commands_->schedule_stats[projection?"moe.resident_down_scale_class_bytes":
                "moe.resident_gate_scale_class_bytes"].calls+=property_bytes;
        [arguments setArgumentBuffer:table offset:0];
        bool& pair=projection?layer->down_packed:layer->gate_packed;
        for(int e=0;e<experts;++e) {
            const Tensor& t=projection?layer->leases[e].down:layer->leases[e].gate_up;
            const Tensor& first=projection?layer->leases.front().down:layer->leases.front().gate_up;
            const size_t scale_bytes=size_t(t.shape[0])*(t.shape[1]/16);
            if(t.prec!=Precision::NVFP4 || !t.device.buffer || !t.device.scales_buffer ||
               !t.data || !t.nvfp4_scales || !t.nvfp4_row_scales || t.shape[1]%16 ||
               t.shape[0]!=first.shape[0] || t.shape[1]!=first.shape[1] ||
               reinterpret_cast<const uint8_t*>(t.nvfp4_row_scales)!=t.nvfp4_scales+scale_bytes)return {};
            if(e==0)pair=t.nvfp4_q8_pair_data!=nullptr;
            if(pair!=(t.nvfp4_q8_pair_data!=nullptr))return {};
            id<MTLBuffer> data=(__bridge id<MTLBuffer>)t.device.buffer;
            id<MTLBuffer> scales=(__bridge id<MTLBuffer>)t.device.scales_buffer;
            [arguments setBuffer:data offset:t.device.offset atIndex:e];
            [arguments setBuffer:scales offset:t.device.scales_offset atIndex:1024+e];
            [arguments setBuffer:scales offset:t.device.scales_offset+scale_bytes atIndex:2048+e];
            for(id<MTLBuffer> resource:{data,scales})
                if(resource_handles.insert((__bridge void*)resource).second)layer->resources.push_back(resource);
        }
        if(projection)layer->down_args=table;else layer->gate_args=table;
    }
    if(commands_->schedule_profile)
        commands_->schedule_stats["moe.resident_unique_resource"].calls+=layer->resources.size();
    nvfp4_resident_layers_[gate]=layer;return layer;
}

bool MetalMoeOps::nvfp4_reduce_scales_normal(Nvfp4ResidentLayer& layer) {
    if(layer.reduce_scales_checked)return layer.reduce_scales_normal;
    // Shared-memory flags become CPU-readable only after their command has
    // completed. An unknown or failed validation never admits the normal path.
    if(!layer.down_validation_command ||
       layer.down_validation_command.status!=MTLCommandBufferStatusCompleted)return false;
    const auto* flags=reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(layer.down_args.contents)+layer.scale_class_offset);
    bool normal=!layer.leases.empty();
    for(size_t e=0;e<layer.leases.size();++e)normal&=flags[e]==1u;
    layer.reduce_scales_checked=true;layer.reduce_scales_normal=normal;
    layer.down_validation_command=nil;
    return normal;
}

bool MetalMoeOps::prepare_nvfp4_reduce_scales(Nvfp4ResidentLayer& layer) {
    if(layer.reduce_scales_attempted)return layer.reduce_args!=nil;
    layer.reduce_scales_attempted=true;
    MetalCommandContext::ScheduleScope timing(commands_,"moe.prepare_reduce_scales");
    auto arguments=pipelines_->argument_encoder("nvfp4_selected_reduce_f16_scales_bf16",0);
    if(!arguments || layer.leases.empty())return false;
    const auto& first=layer.leases.front().down;
    const size_t count=size_t(first.shape[0])*(first.shape[1]/16);
    if(count>SIZE_MAX/sizeof(uint16_t)/layer.leases.size())return false;
    const size_t bytes=count*sizeof(uint16_t)*layer.leases.size();
    id<MTLBuffer> decoded=[device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> table=[device_ newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
    if(!decoded || !table)return false; // Raw selected projections remain available.
    static const auto lookup=[] {
        std::array<uint16_t,256> bits{};
        for(int i=0;i<256;++i){__fp16 value=__fp16(decode_fp8_e4m3fn(uint8_t(i)));std::memcpy(&bits[i],&value,2);}
        return bits;
    }();
    auto* dest=static_cast<uint16_t*>(decoded.contents);
    [arguments setArgumentBuffer:table offset:0];
    for(size_t e=0;e<layer.leases.size();++e) {
        const auto& t=layer.leases[e].down;
        for(size_t i=0;i<count;++i)dest[e*count+i]=lookup[t.nvfp4_scales[i]];
        [arguments setBuffer:(__bridge id<MTLBuffer>)t.device.buffer offset:t.device.offset atIndex:e];
        [arguments setBuffer:decoded offset:e*count*2 atIndex:1024+e];
        [arguments setBuffer:(__bridge id<MTLBuffer>)t.device.scales_buffer
            offset:t.device.scales_offset+count atIndex:2048+e];
    }
    layer.reduce_scales=decoded;layer.reduce_args=table;layer.resources.push_back(decoded);
    if(commands_->schedule_profile) {
        commands_->schedule_stats["moe.resident_reduce_scale_bytes"].calls+=bytes;
        ++commands_->schedule_stats["moe.resident_unique_resource"].calls;
    }
    return true;
}

// A correctness-first NVFP4 path shared by resident tensors and provider leases.
// Routing/projections/activation/scatter execute on device. Host work only
// schedules storage and groups route metadata; no CPU MoE kernel is called.
bool MetalMoeOps::dispatch_nvfp4(const GraphNode& node,
        const std::vector<const Tensor*>& in,Tensor& out,bool has_tensor) {
    auto arg=[&](size_t i,int d){return i<node.params.i32.size()?node.params.i32[i]:d;};
    auto farg=[&](size_t i,float d){return i<node.params.f32.size()?node.params.f32[i]:d;};
    const int hidden=arg(0,out.shape[0]),experts=arg(1,0),top=arg(2,0),inter=arg(3,0);
    const int shared_inter=arg(4,inter),tokens=in[0]->shape[1];
    const bool shared=arg(7,1),shared_gate=arg(10,1);
    if(hidden<1 || experts<1 || top<1 || top>experts || inter<1 || tokens<1 ||
       arg(5,0)!=0 || arg(8,1)!=1 || arg(11,-1)>=0 || arg(12,-1)>=0 ||
       in[3]->prec!=Precision::NVFP4 || (shared && in.size()<size_t(shared_gate?8:7))) {
        std::fprintf(stderr,"MetalBackend: unsupported NVFP4 MoE geometry/routing\n");return false;
    }
    const ExpertSource* gate_source=in[2]->moe_ssd_source;
    const ExpertSource* down_source=in[3]->moe_ssd_source;
    ExpertProvider* provider=gate_source?gate_source->provider:nullptr;
    if((gate_source || down_source) && (!provider || !down_source || down_source->provider!=provider))return false;
    MetalCommandContext::ScheduleScope total_timing(commands_,tokens==1?"moe.decode.total":"moe.prefill.total");
    auto wait_for_device=[&]() {
        MetalCommandContext::ScheduleScope timing(commands_,tokens==1?"moe.decode.wait_device":"moe.prefill.wait_device");
        commands_->synchronize_for_host_read(dispatch_failed_);
    };
    std::vector<id<MTLBuffer>> buffers;
    struct NativeLeaseWave {
        MetalCommandContext* commands;
        bool& failed;
        std::vector<ExpertLease> leases;
        void release(){for(auto& l:leases)l.finish_use();leases.clear();}
        ~NativeLeaseWave(){if(!leases.empty()){commands->synchronize_for_host_read(failed);release();}}
    } native_wave{commands_,dispatch_failed_,{}};
    auto temporary=[&](int width,int rows,Precision precision=Precision::FP32) {
        MetalCommandContext::ScheduleScope timing(commands_,tokens==1?"moe.decode.allocate_scratch":"moe.prefill.allocate_scratch");
        Tensor t=Tensor::create(precision,MemoryType::EXTERNAL,width,rows);
        t.device.buffer=commands_->acquire_graph_scratch(t.nbytes());
        t.data=MetalBufferPool::contents(t.device.buffer);
        if(!t.data)dispatch_failed_=true;
        return t;
    };
    auto launch=[&](const char* name,const std::vector<const Tensor*>& args,const void* params,size_t bytes,int n) {
        MetalCommandContext::ScheduleScope timing(commands_,tokens==1?"moe.decode.encode_auxiliary":"moe.prefill.encode_auxiliary");
        if(dispatch_failed_)return;
        auto enc=commands_->ensure_encoder();
        [enc setComputePipelineState:pipelines_->pipeline(name)];
        for(size_t i=0;i<args.size();++i) {
            if(!args[i]->device.buffer){dispatch_failed_=true;return;}
            [enc setBuffer:(__bridge id<MTLBuffer>)args[i]->device.buffer offset:args[i]->device.offset atIndex:i];
        }
        [enc setBytes:params length:bytes atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((n+127)/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    auto linear=[&](const Tensor& x,const Tensor& w,Tensor& y) {
        MetalCommandContext::ScheduleScope timing(commands_,tokens==1?"moe.decode.encode_matmul":"moe.prefill.encode_matmul");
        if(dispatch_failed_)return false;
        GraphNode n;n.op_type=OpType::MATMUL;std::string label;
        if(!matmul_->dispatch(n,{&x,&w},&y,commands_->ensure_encoder(),has_tensor,label)) {
            dispatch_failed_=true;return false;
        }
        return true;
    };
    Tensor logits=temporary(experts,tokens),ids=temporary(top,tokens,Precision::INT32);
    Tensor weights=temporary(top,tokens);
    if(!linear(*in[0],*in[1],logits))return false;
    auto resident=tokens<=512 && (tokens==1 || top<=4096/tokens)?
        nvfp4_resident_layer(gate_source,down_source,experts):nullptr;
    MoeRouteParams route{};route.tokens=tokens;route.experts=experts;route.top_k=top;
    route.normalize=arg(6,1);route.scaling=farg(0,1);route.sort_by_expert=resident!=nullptr;
    // One 32-lane SIMD group per token, four tokens per threadgroup.
    launch(experts<=256?"moe_route_softmax_cached_f32":"moe_route_softmax_f32",{&logits,&ids,&weights},&route,sizeof(route),tokens*32);
    MoeFfnParams p{};p.rows=tokens;p.hidden=hidden;p.intermediate=inter;p.top_k=top;
    p.x_row_stride=in[0]->stride[1]/4;p.out_row_stride=out.stride[1]/4;
    Tensor shared_down,shared_scale;
    auto prepare_shared=[&]() {
      if(shared) {
        Tensor g=temporary(shared_inter,tokens),u=temporary(shared_inter,tokens),mid=temporary(shared_inter,tokens);
        shared_down=temporary(hidden,tokens);
        if(shared_gate)shared_scale=temporary(1,tokens);
        bool paired_gate=false;
        if(tokens==1 && shared_gate) {
            MetalCommandContext::ScheduleScope timing(commands_,"moe.decode.encode_matmul");
            GraphNode n;n.op_type=OpType::MATMUL;
            paired_gate=matmul_->dispatch_pair(n,n,{in[0],in[4]},{in[0],in[7]},
                &g,&shared_scale,commands_->ensure_encoder());
            if(paired_gate)commands_->record_schedule("moe.decode.shared_projection_pair",0);
        }
        if((!paired_gate && !linear(*in[0],*in[4],g)) || !linear(*in[0],*in[5],u))return false;
        MoeFfnParams a=p;a.intermediate=shared_inter;a.x_row_stride=shared_inter;
        a.limit=farg(2,-1)<0?farg(1,0):farg(2,0);
        launch("moe_swiglu_bf16",{&g,&u,&weights,&ids,&mid},&a,sizeof(a),tokens*shared_inter);
        if(!linear(mid,*in[6],shared_down))return false;
        if(shared_gate && !paired_gate && !linear(*in[0],*in[7],shared_scale))return false;
      }
      return true;
    };
    if(resident) {
        const auto& gu=resident->leases.front().gate_up;
        const auto& dw=resident->leases.front().down;
        if(resident->down_source!=down_source || gu.shape[0]!=2*inter || gu.shape[1]!=hidden ||
           dw.shape[0]!=hidden || dw.shape[1]!=inter)return false;
        id<MTLComputePipelineState> reduce_pipeline=nil;
        id<MTLBuffer> reduce_arguments=nil;
        if(tokens==1 && resident->fused_reduce && inter<1024 && hidden>=128 && top<=16 &&
           (resident->reduce_scales_checked || (resident->down_validation_command &&
            resident->down_validation_command.status==MTLCommandBufferStatusCompleted))) {
            bool normal=nvfp4_reduce_scales_normal(*resident);
            auto candidate=pipelines_->pipeline(normal?"nvfp4_selected_reduce_normal_scales_bf16":
                "nvfp4_selected_reduce_f16_scales_bf16");
            if(candidate && NSUInteger(32*top)<=candidate.maxTotalThreadsPerThreadgroup &&
               (normal || prepare_nvfp4_reduce_scales(*resident))) {
                reduce_pipeline=candidate;reduce_arguments=normal?resident->down_args:resident->reduce_args;
            }
        }
        if(!prepare_shared())return false;
        // Indirect resource usage is encoder-scoped. Both projections and the
        // reduction below stay in this encoder, so declare the layer once.
        auto resident_encoder=commands_->ensure_encoder();
        [resident_encoder useResources:resident->resources.data()
            count:resident->resources.size() usage:MTLResourceUsageRead];
        if(!resident->down_validation_attempted && resident->fused_reduce &&
           inter<1024 && hidden>=128 && top<=16) {
            resident->down_validation_attempted=true;
            auto validation=pipelines_->pipeline("nvfp4_validate_scale_class");
            if(validation && validation.maxTotalThreadsPerThreadgroup>=128) {
                [resident_encoder setComputePipelineState:validation];
                [resident_encoder setBuffer:resident->down_args offset:0 atIndex:0];
                [resident_encoder setBuffer:resident->down_args offset:resident->scale_class_offset atIndex:5];
                const uint32_t shape[]={uint32_t(hidden),uint32_t(inter/16)};
                [resident_encoder setBytes:shape length:sizeof(shape) atIndex:7];
                [resident_encoder dispatchThreadgroups:MTLSizeMake(experts,1,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [resident_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                resident->down_validation_command=commands_->cmd;
            }
        }
        const int selections=top*tokens;
        // Prefill routes carry original indices and within-expert ordinals.
        Tensor mid=temporary(inter,selections),routes=temporary(selections*(tokens>1?2:1),1,Precision::INT32);
        Tensor sorted_ids,inverse;
        const Tensor* projection_ids=&ids;
        if(tokens>1) {
            sorted_ids=temporary(top,tokens,Precision::INT32);
            inverse=temporary(selections,1,Precision::INT32);
            const bool expert_bucket=selections>=1024 && experts<=selections/4;
            launch(expert_bucket?"moe_bucket_routes_by_expert":"moe_bucket_routes_small",
                {&ids,&sorted_ids,&routes,&inverse},&p,sizeof(p),expert_bucket?experts*128:selections*32);
            projection_ids=&sorted_ids;
        } else for(int rank=0;rank<selections;++rank)routes.ptr<int>()[rank]=rank;
        // Compact once on device and reuse the stable owner map for both projections.
        const bool compact_routes=tokens>1 && selections>=64 && hidden>=1024;
        Tensor owners,indirect;
        if(compact_routes) {
            owners=temporary(selections,1,Precision::INT32);
            indirect=temporary(6,1,Precision::INT32);
            const uint32_t shape[]={uint32_t(selections),uint32_t((2*inter+15)/16),uint32_t((hidden+15)/16),0};
            launch("moe_compact_route_groups",{projection_ids,&routes,&owners,&indirect},shape,sizeof(shape),128);
        }
        auto selected=[&](id<MTLBuffer> table,const Tensor& x,Tensor& y,int n,int k,bool packed,int repeat,bool gather_input,bool short_vectors,bool adaptive=false) {
            auto enc=commands_->ensure_encoder();
            const bool vector_rows=k>=1024 || short_vectors;
            const NSUInteger threads=vector_rows?128:32;
            bool use_adaptive=adaptive && resident->gate_adaptive_supported;
            const bool paired_routes=tokens>1 && vector_rows;
            bool grouped_routes=compact_routes && paired_routes;
            const bool full_rows=vector_rows && n%16==0;
            auto pipeline=pipelines_->nvfp4_selected(paired_routes,use_adaptive,full_rows,grouped_routes);
            if(use_adaptive && (!pipeline || threads>pipeline.maxTotalThreadsPerThreadgroup)) {
                resident->gate_adaptive_supported=false;use_adaptive=false;
                pipeline=pipelines_->nvfp4_selected(paired_routes,false,full_rows,grouped_routes);
            }
            if(paired_routes && (!pipeline || threads>pipeline.maxTotalThreadsPerThreadgroup)) {
                grouped_routes=false;
                pipeline=pipelines_->nvfp4_selected(false,false,full_rows);
            }
            if(!pipeline || threads>pipeline.maxTotalThreadsPerThreadgroup){dispatch_failed_=true;return;}
            [enc setComputePipelineState:pipeline];
            if(use_adaptive) {
                [enc setBuffer:table offset:resident->scale_class_offset atIndex:5];
                if(commands_->schedule_profile)++commands_->schedule_stats["moe.resident_gate_adaptive"].calls;
            }
            [enc setBuffer:table offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)x.device.buffer offset:x.device.offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)projection_ids->device.buffer offset:projection_ids->device.offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)y.device.buffer offset:y.device.offset atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)routes.device.buffer offset:routes.device.offset atIndex:4];
            Nvfp4SelectedParams a{};a.N=n;a.K=k;a.selections=selections;a.pair_packed=packed;
            a.input_repeat=repeat;a.input_stride=x.stride[1]/4;
            a.gather_route_input=gather_input;a.vector_short_dots=short_vectors;
            [enc setBytes:&a length:sizeof(a) atIndex:7];
            if(grouped_routes) {
                [enc setBuffer:(__bridge id<MTLBuffer>)owners.device.buffer offset:owners.device.offset atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>)indirect.device.buffer
                    indirectBufferOffset:indirect.device.offset+(gather_input?0:3*sizeof(uint32_t))
                    threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
            } else [enc dispatchThreadgroups:MTLSizeMake(vector_rows?(n+15)/16:n,selections,1)
                threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        Tensor merged=temporary(2*inter,selections);
        selected(resident->gate_args,*in[0],merged,2*inter,hidden,resident->gate_packed,top,tokens>1,false,true);
        Tensor up=merged;up.device.offset+=size_t(inter)*4;
        MoeFfnParams a=p;a.rows=selections;a.x_row_stride=2*inter;a.apply_route_weights=1;a.limit=farg(1,0);
        launch("moe_swiglu_bf16",{&merged,&up,&weights,&routes,&mid},&a,sizeof(a),selections*inter);
        const bool reduce=reduce_pipeline!=nil;
        if(reduce) {
            auto enc=commands_->ensure_encoder();
            [enc setComputePipelineState:reduce_pipeline];
            [enc setBuffer:reduce_arguments offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)mid.device.buffer offset:mid.device.offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)ids.device.buffer offset:ids.device.offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)out.device.buffer offset:out.device.offset atIndex:3];
            Nvfp4SelectedParams d{};d.N=hidden;d.K=inter;d.selections=top;d.pair_packed=resident->down_packed;
            d.input_repeat=1;d.input_stride=mid.stride[1]/4;
            [enc setBytes:&d length:sizeof(d) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(hidden,1,1) threadsPerThreadgroup:MTLSizeMake(32*top,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            commands_->record_schedule("moe.decode.fused_down_reduce",0);
        } else {
            Tensor y=temporary(hidden,selections);
            selected(resident->down_args,mid,y,hidden,inter,resident->down_packed,1,false,tokens>1);
            if(tokens>1)launch("moe_reduce_bucketed_bf16",{&y,&inverse,&out},&p,sizeof(p),tokens*hidden);
            else launch("moe_reduce_selected_bf16",{&y,&out},&p,sizeof(p),hidden);
        }
        if(shared) {
            p.has_shared_gate=shared_gate;
            launch("moe_add_shared_bf16",{&shared_down,shared_gate?&shared_scale:&weights,&out},&p,sizeof(p),tokens*hidden);
        }
        commands_->record_schedule(tokens==1?"moe.decode.device_routing":"moe.prefill.device_routing",0);
        return !dispatch_failed_;
    }
    wait_for_device();
    if(dispatch_failed_)return false;
    std::vector<std::vector<int>> slots(experts);
    std::vector<int> selected;
    for(int i=0;i<tokens*top;++i) {
        int expert=ids.ptr<int>()[i];if(expert<0 || expert>=experts)return false;
        slots[expert].push_back(i);
    }
    for(int e=0;e<experts;++e)if(!slots[e].empty())selected.push_back(e);
    bool streaming=false;
    if(provider) {
        if(tokens==1) {
            std::vector<int> ranked(ids.ptr<int>(),ids.ptr<int>()+top);
            provider->retain_for_next_forward(gate_source,down_source,ranked,true);
        }
        if(!provider->request_many(gate_source,down_source,selected))return false;
        streaming=provider->resident_count(gate_source,down_source,selected)<selected.size();
    }
    launch("moe_zero_f32",{&out},&p,sizeof(p),tokens*hidden);
    if(!prepare_shared())return false;
    auto slice=[&](const Tensor& aggregate,int e,int rows) {
        Tensor t=aggregate;const size_t groups=aggregate.shape[1]/16;
        t.shape[0]=rows;t.compute_strides();
        t.data=static_cast<uint8_t*>(aggregate.data)+size_t(e)*rows*aggregate.shape[1]/2;
        t.nvfp4_q8_pair_data=aggregate.nvfp4_q8_pair_data?
            aggregate.nvfp4_q8_pair_data+size_t(e)*rows*aggregate.shape[1]/2:nullptr;
        t.nvfp4_scales=aggregate.nvfp4_scales+size_t(e)*rows*groups;
        t.nvfp4_row_scales=aggregate.nvfp4_row_scales+size_t(e)*rows;
        // Aggregate scale/global layout differs from a standalone projection.
        t.device={};
        return t;
    };
    auto upload_weight=[&](Tensor& t) {
        MetalCommandContext::ScheduleScope timing(commands_,tokens==1?"moe.decode.copy_weight":"moe.prefill.copy_weight");
        if(!t.data || !t.nvfp4_scales || !t.nvfp4_row_scales)return false;
        const size_t rows=t.shape[0],k=t.shape[1],codes=rows*k/2,scales=rows*(k/16);
        if(k%16)return false;
        const void* source=t.nvfp4_q8_pair_data?t.nvfp4_q8_pair_data:t.data;
        id<MTLBuffer> data=[device_ newBufferWithBytes:source length:codes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sf=[device_ newBufferWithLength:scales+rows*sizeof(float) options:MTLResourceStorageModeShared];
        if(!data || !sf)return false;
        std::memcpy(sf.contents,t.nvfp4_scales,scales);
        std::memcpy(static_cast<uint8_t*>(sf.contents)+scales,t.nvfp4_row_scales,rows*sizeof(float));
        buffers.push_back(data);buffers.push_back(sf);
        t.device.buffer=(__bridge void*)data;t.device.offset=0;
        t.device.scales_buffer=(__bridge void*)sf;t.device.scales_offset=0;return true;
    };
    // Like the CUDA wave scheduling path, bound transient weight residency
    // while submitting multiple experts together. These are synchronous host
    // copies, so provider leases can end before the independent GPU copies do.
    size_t max_rows=1;
    for(int e:selected)max_rows=std::max(max_rows,slots[e].size());
    Tensor expert_x=temporary(hidden,max_rows),expert_merged=temporary(2*inter,max_rows);
    Tensor expert_mid=temporary(inter,max_rows),expert_y=temporary(hidden,max_rows);
    const size_t wave_base=buffers.size();
    size_t wave_bytes=0,wave_experts=0;
    for(size_t index=0;index<selected.size();++index) {
        const int e=selected[index],count=slots[e].size();
        ExpertLease lease;Tensor gate,down;
        if(provider) {
            MetalCommandContext::ScheduleScope timing(commands_,tokens==1?"moe.decode.borrow_expert":"moe.prefill.borrow_expert");
            if(!provider->borrow(gate_source,down_source,e,lease,true))return false;
            gate=lease.gate_up;down=lease.down;
        } else {
            if(!in[2]->data || !in[3]->data)return false;
            gate=slice(*in[2],e,2*inter);down=slice(*in[3],e,hidden);
        }
        const size_t expert_buffer_begin=buffers.size();
        const bool native=gate.device.buffer && gate.device.scales_buffer &&
            down.device.buffer && down.device.scales_buffer;
        if(native) {
            commands_->record_schedule(tokens==1?"moe.decode.native_weight_pair":"moe.prefill.native_weight_pair",0);
            if(provider)native_wave.leases.push_back(std::move(lease));
        } else if(!upload_weight(gate) || !upload_weight(down))return false;
        if(provider && !native) {
            MetalCommandContext::ScheduleScope timing(commands_,tokens==1?"moe.decode.release_expert":"moe.prefill.release_expert");
            lease.finish_use();
        }
        Tensor routes=temporary(count,1,Precision::INT32);
        std::memcpy(routes.data,slots[e].data(),count*sizeof(int));
        // GPU buffer barriers between projections/scatter serialize scratch
        // reuse. Route IDs remain separate because the host writes them now.
        Tensor x=expert_x,merged=expert_merged,mid=expert_mid,y=expert_y;
        x.shape[1]=merged.shape[1]=mid.shape[1]=y.shape[1]=count;
        MoeFfnParams a=p;a.rows=count;
        launch("moe_gather_rows_f32",{in[0],&routes,&x},&a,sizeof(a),count*hidden);
        if(!linear(x,gate,merged))return false;
        Tensor up=merged;up.device.offset+=size_t(inter)*sizeof(float);
        a.x_row_stride=2*inter;a.apply_route_weights=1;a.limit=farg(1,0);
        launch("moe_swiglu_bf16",{&merged,&up,&weights,&routes,&mid},&a,sizeof(a),count*inter);
        if(!linear(mid,down,y))return false;
        launch("moe_scatter_add_bf16",{&y,&routes,&out},&a,sizeof(a),count*hidden);
        for(size_t i=expert_buffer_begin;i<buffers.size();++i)wave_bytes+=buffers[i].length;
        ++wave_experts;
        // Retain GPU copies and scratch through completion, independently of
        // host-cache eviction. A single oversized expert is still permitted.
        // The final wave completes together with shared-expert accumulation.
        if(index+1<selected.size() && ((native && streaming) || wave_experts>=8 || wave_bytes>=32*1024*1024)) {
            wait_for_device();
            if(dispatch_failed_)return false;
            native_wave.release();
            buffers.resize(wave_base);wave_bytes=0;wave_experts=0;
        }
        if(provider && streaming) {
            provider->evict(gate_source,down_source,e);
            for(size_t next=index+1;next<selected.size();++next)
                if(!provider->contains(gate_source,down_source,selected[next])) {
                    provider->request_many(gate_source,down_source,{selected[next]});break;
                }
        }
    }
    if(shared) {
        p.has_shared_gate=shared_gate;
        launch("moe_add_shared_bf16",{&shared_down,shared_gate?&shared_scale:&weights,&out},&p,sizeof(p),tokens*hidden);
    }
    wait_for_device();
    native_wave.release();
    return !dispatch_failed_;
}
