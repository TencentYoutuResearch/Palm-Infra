#include "backends/metal/command_context.h"
#include "backends/metal/buffer_pool.h"
#include "backends/metal/pipeline_cache.h"
#include "backends/metal/state_snapshot.h"
#include "backends/metal/backend.h"
#include "storage/moe_expert_cache/cache.h"
#include "graph/graph.h"
#import <Foundation/Foundation.h>
#include <vector>
#include <cstring>
#include <memory>
#include <cstdlib>
#include <cstdio>

int main(){@autoreleasepool {
    auto device=MTLCreateSystemDefaultDevice();if(!device)return 77;
    auto queue=[device newCommandQueue];
    int failures=0;
    auto check=[&](bool pass,const char* message){std::printf("%s %s\n",pass?"PASS":"FAIL",message);failures+=!pass;};
    auto retain=[](MetalCommandContext& commands){
        auto owner=std::make_shared<int>(42);std::weak_ptr<int> weak=owner;
        commands.retain_until_completed(owner);return weak;
    };
    {
        MetalBufferPool pool((__bridge void*)device);
        __weak id<MTLBuffer> released[10]={};
        for(int cycle=0;cycle<10;++cycle) {
            void* buffer=pool.acquire(1024*1024);
            released[cycle]=(__bridge id<MTLBuffer>)buffer;
            std::memset(MetalBufferPool::contents(buffer),0,64);
            pool.release(buffer,1024*1024);pool.clear();
        }
        int retained=0;for(auto buffer:released)retained+=buffer!=nil;
        std::printf("POOL_CONTENTS RETAINED_BUFFERS %d/10\n",retained);
        check(retained==0,"pool contents access does not postpone released buffer destruction");
    }
    bool failed=false;
    {
        const char* library_path=std::getenv("MOLLM_METAL_LIBRARY");
        if(!library_path || !*library_path)library_path=MOLLM_METALLIB_PATH;
        NSError* error=nil;
        auto library=[device newLibraryWithURL:[NSURL fileURLWithPath:@(library_path)] error:&error];
        check(library!=nil,"argument-encoder test library loads");if(!library)return 1;
        MetalPipelineCache pipelines((__bridge void*)device,(__bridge void*)library);
        auto encoder=pipelines.argument_encoder("matmul_selected_nvfp4_f32",0);
        auto other=pipelines.argument_encoder("nvfp4_selected_reduce_f16_scales_bf16",0);
        check(encoder && other,"argument encoders materialize optional constants");if(!encoder || !other)return 1;
        check(encoder==pipelines.argument_encoder("matmul_selected_nvfp4_f32",0),"same function/index reuses encoder");
        check(encoder!=other,"different functions retain independent encoder state");
        {
            auto guard=pipelines.pipeline("moe_guard_ready_routes");
            auto ids=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
            auto actual=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
            auto ready=[device newBufferWithLength:12 options:MTLResourceStorageModeShared];
            auto missed=[device newBufferWithLength:4 options:MTLResourceStorageModeShared];
            const int original[4]={-1,0,1,256},availability[3]={1,0,1};
            std::memcpy(ids.contents,original,16);std::memcpy(ready.contents,availability,12);
            *static_cast<uint32_t*>(missed.contents)=0;const uint32_t params[4]={3,2,4,0};
            auto command=[queue commandBuffer];auto enc=[command computeCommandEncoder];
            [enc setComputePipelineState:guard];[enc setBuffer:ids offset:0 atIndex:0];
            [enc setBuffer:actual offset:0 atIndex:1];[enc setBuffer:ready offset:0 atIndex:2];
            [enc setBuffer:missed offset:0 atIndex:3];[enc setBytes:params length:sizeof(params) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(4,1,1)];
            [enc endEncoding];[command commit];[command waitUntilCompleted];
            const int expected[4]={2,0,2,2};
            check(command.status==MTLCommandBufferStatusCompleted && std::memcmp(actual.contents,original,16)==0 &&
                  std::memcmp(ids.contents,expected,16)==0 && *static_cast<uint32_t*>(missed.contents)==1,
                "GPU ready guard preserves true routes and bounds invalid/missing execution IDs");
        }
        __weak id<MTLBuffer> weak_data=nil,weak_table=nil;
        @autoreleasepool {
            auto data=[device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            auto first=[device newBufferWithLength:encoder.encodedLength options:MTLResourceStorageModeShared];
            auto second=[device newBufferWithLength:encoder.encodedLength options:MTLResourceStorageModeShared];
            weak_data=data;weak_table=first;
            std::memset(first.contents,0,first.length);std::memset(second.contents,0,second.length);
            [encoder setArgumentBuffer:first offset:0];[encoder setBuffer:data offset:256 atIndex:0];
            std::vector<unsigned char> saved((unsigned char*)first.contents,(unsigned char*)first.contents+first.length);
            [encoder setArgumentBuffer:nil offset:0];
            check(std::memcmp(saved.data(),first.contents,first.length)==0,"unbinding preserves encoded GPU table bytes");
            [encoder setArgumentBuffer:second offset:0];[encoder setBuffer:data offset:512 atIndex:0];
            [encoder setArgumentBuffer:nil offset:0];
            check(std::memcmp(saved.data(),first.contents,first.length)==0,"rebinding cannot alter an earlier table");
            check(std::memcmp(first.contents,second.contents,first.length)!=0,"reused encoder writes the new buffer offset");
        }
        check(weak_data==nil && weak_table==nil,"unbound cached encoder retains neither weight nor table buffer");
        auto persistent=[device newBufferWithLength:encoder.encodedLength options:MTLResourceStorageModeShared];
        @autoreleasepool {
            auto data=[device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            weak_data=data;
            [encoder setArgumentBuffer:persistent offset:0];[encoder setBuffer:data offset:0 atIndex:0];
            [encoder setArgumentBuffer:nil offset:0];
        }
        check(persistent!=nil && weak_data==nil,"persistent encoded addresses do not retain expert weight buffers");
        for(auto lifetime:{WeightStorageLifetime::INDEPENDENT,WeightStorageLifetime::MODEL}) {
            MetalBackend storage_backend;
            auto allocate=storage_backend.weight_storage_allocator(lifetime);
            MetalCommandContext commands((__bridge void*)queue,nullptr);
            __weak id<MTLBuffer> released[50]={};
            auto guard=pipelines.pipeline("moe_guard_ready_routes");
            const uint32_t shape[4]={1,0,1,0};
            const int cycles=lifetime==WeightStorageLifetime::MODEL?2:50;
            for(int iteration=0;iteration<cycles;++iteration) {
                auto storage=allocate(1024*1024);
                if(!storage){check(false,"bounded native allocation succeeds");return 1;}
                auto data=(__bridge id<MTLBuffer>)storage.device_buffer;
                released[iteration]=data;std::memset(storage.data,0,64);
                static_cast<uint32_t*>(storage.data)[8]=1;
                commands.begin_graph();[commands.enc setComputePipelineState:guard];
                for(int binding=0;binding<4;++binding)[commands.enc setBuffer:data offset:16*binding atIndex:binding];
                [commands.enc setBytes:shape length:sizeof(shape) atIndex:7];
                [commands.enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
                commands.end_graph(failed);
            }
            int retained=0;for(auto buffer:released)retained+=buffer!=nil;
            std::printf("STORAGE_LIFETIME%d RETAINED_BUFFERS %d/%d (1 MiB views)\n",int(lifetime),retained,cycles);
            check(retained==0,"native storage releases GPU buffers before the caller autorelease pool drains");
        }



    }
    {
        struct Bytes final : mollm::RangeTransport {
            std::vector<uint8_t> bytes;
            uint64_t size() const override{return bytes.size();}
            const char* kind() const override{return "lifetime-memory";}
            ReadResult do_read(uint64_t at,void* dst,size_t n) override {
                if(at>bytes.size() || n>bytes.size()-at)return {false,0};
                std::memcpy(dst,bytes.data()+at,n);return {true,n};
            }
        };
        constexpr int h=1024,inter=512,e=8,top=2;
        auto transport=std::make_shared<Bytes>();
        MoeExpertTensorSpec g;g.weight_ref="g";g.layer=0;g.num_experts=e;g.rows=2*inter;g.cols=h;
        g.precision=Precision::NVFP4;g.group_size=16;g.groups_per_row=h/16;
        g.data_bytes=g.rows*h/2;g.scales_bytes=g.rows*(h/16+4);g.scales_offset=e*g.data_bytes;
        auto d=g;d.weight_ref="d";d.rows=h;d.cols=inter;d.groups_per_row=inter/16;
        d.data_bytes=h*inter/2;d.scales_bytes=h*(inter/16+4);d.data_offset=g.scales_offset+e*g.scales_bytes;d.scales_offset=d.data_offset+e*d.data_bytes;
        transport->bytes.resize(d.scales_offset+e*d.scales_bytes,0x11);
        for(const auto& spec:{g,d})for(int expert=0;expert<e;++expert) {
            auto scales=transport->bytes.data()+spec.scales_file_offset(expert);size_t blocks=spec.rows*spec.groups_per_row;
            std::memset(scales,0x38,blocks);float global=.01f;
            for(int row=0;row<spec.rows;++row)std::memcpy(scales+blocks+row*4,&global,4);
        }
        MetalBackend backend;backend.set_operator_fallback_policy(OperatorFallbackPolicy::REQUIRE_NATIVE);
        auto allocate=backend.weight_storage_allocator();
        struct Weak {__weak id<MTLBuffer> buffer=nil;};std::vector<Weak> weights;weights.reserve(4*e);
        MoeExpertCache cache;check(cache.open(transport,128*1024*1024,2) && cache.add_source(g) && cache.add_source(d),"bounded native cache fixture opens");
        check(cache.set_weight_storage_allocator([&](size_t bytes){auto result=allocate(bytes);Weak weak;weak.buffer=(__bridge id<MTLBuffer>)result.device_buffer;weights.push_back(weak);return result;}),"track actual Metal objects independently of C++ owners");
        auto gs=cache.find_source("g"),ds=cache.find_source("d");
        auto xs=allocate(h*4),rs=allocate(e*h*2),ys=allocate(h*4);
        Tensor x=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,h,1,1,1,xs.data);
        Tensor router=Tensor::create(Precision::FP16,MemoryType::EXTERNAL,e,h,1,1,rs.data);
        Tensor out=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,h,1,1,1,ys.data);
        x.device.buffer=xs.device_buffer;router.device.buffer=rs.device_buffer;out.device.buffer=ys.device_buffer;
        for(int n=0;n<h;++n)x.ptr<float>()[n]=.125f;std::memset(rs.data,0,e*h*2);
        Tensor gate=Tensor::create(Precision::NVFP4,MemoryType::EXTERNAL,e*2*inter,h),down=Tensor::create(Precision::NVFP4,MemoryType::EXTERNAL,e*h,inter);
        gate.expert_source=gs;down.expert_source=ds;std::vector<const Tensor*> inputs{&x,&router,&gate,&down};
        Graph graph;graph.nodes.resize(5);graph.runtime.tensors={x,router,gate,down,{}};
        auto& node=graph.nodes.back();node.op_type=OpType::MOE;node.inputs={0,1,2,3};
        node.params.i32={h,e,top,inter,inter,0,1,0,1,1,1,-1,-1,-1};node.params.f32={1,0,-1};
        std::vector<int> all;for(int id=0;id<e;++id)all.push_back(id);
        NSUInteger first_cycle_bytes=0;
        for(int cycle=0;cycle<50;++cycle) {
            for(int id:all){ExpertLease lease;check(cache.borrow_native(gs,ds,id,lease,true),"bounded fixture warms expert");lease.finish_use();}
            for(int pass=0;pass<2;++pass){cache.begin_forward_pass();check(cache.request_many(gs,ds,all),"bounded fixture establishes hot history");}
            auto transaction=backend.prepare_expert_transaction(graph);if(!transaction){check(false,"bounded ready transaction admitted");return 1;}
            cache.begin_forward_pass();check(transaction->start(),"bounded ready snapshot starts");
            backend.begin_execution();backend.begin_graph();backend.dispatch(node,inputs,&out,nullptr);backend.end_graph();
            check(!backend.dispatch_failed() && transaction->commit(),"bounded GPU decode transaction completes");transaction.reset();
            check(cache.clear_resident(),"bounded cache clears while backend/descriptors stay alive");
            int retained=0;for(const auto& weight:weights)retained+=weight.buffer!=nil;
            if(retained){std::printf("CACHE_CYCLE%d RETAINED_BUFFERS %d\n",cycle,retained);check(false,"cleared cache must release actual Metal weight objects");return 1;}
            weights.clear();
            if(cycle==0)first_cycle_bytes=device.currentAllocatedSize;
            if(cycle==49) {
                const auto final_bytes=device.currentAllocatedSize;
                std::printf("CACHE_TABLE_BYTES %llu -> %llu\n",(unsigned long long)first_cycle_bytes,(unsigned long long)final_bytes);
                check(final_bytes<=first_cycle_bytes+128*1024,"replaced ready tables do not accumulate across cache generations");
            }
        }
        check(true,"50 cache warm/GPU trial/clear cycles release all actual Metal weights without draining the caller pool");
    }
    {
        MetalCommandContext commands((__bridge void*)queue,nullptr);
        commands.begin_graph();auto first=retain(commands);
        commands.release_completed_owners();
        check(!first.expired(),"unsubmitted GPU work keeps its owner alive");
        commands.synchronize_for_host_read(failed);
        check(first.expired(),"host read completion releases its owner");
        commands.begin_graph();auto prefix=retain(commands);
        [commands.enc endEncoding];commands.enc=nil;
        auto submitted=commands.cmd;[submitted commit];commands.cmd=nil;
        commands.ensure_encoder();auto continuation=retain(commands);
        [submitted waitUntilCompleted];commands.release_completed_owners();
        check(prefix.expired(),"completed asynchronous prefix releases its owner");
        check(!continuation.expired(),"prefix completion cannot release a later command owner");
        commands.end_graph(failed);
        check(continuation.expired(),"graph completion releases continuation owners");
        commands.begin_graph();auto synced=retain(commands);
        const char* old=std::getenv("MOLLM_METAL_SYNC_EACH");
        std::string saved=old?old:"";bool had=old!=nullptr;
        setenv("MOLLM_METAL_SYNC_EACH","1",1);commands.sync_point(failed);
        if(had)setenv("MOLLM_METAL_SYNC_EACH",saved.c_str(),1);else unsetenv("MOLLM_METAL_SYNC_EACH");
        check(synced.expired(),"debug synchronization also completes owners");
        commands.end_graph(failed);
    }
    {
        MetalCommandContext commands((__bridge void*)queue,nullptr);
        MetalStateSnapshotPool snapshots((__bridge void*)queue,&commands);
        auto first_buffer=[device newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        auto second_buffer=[device newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        auto tensor=[](id<MTLBuffer> buffer,size_t offset,int width) {
            Tensor t=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,width,1,1,1,
                static_cast<uint8_t*>(buffer.contents)+offset);
            t.device.buffer=(__bridge void*)buffer;t.device.offset=offset;return t;
        };
        Tensor first=tensor(first_buffer,256,8),second=tensor(second_buffer,512,16);
        commands.begin_graph();[commands.enc endEncoding];commands.enc=nil;
        auto fill=[commands.cmd blitCommandEncoder];
        [fill fillBuffer:first_buffer range:NSMakeRange(256,32) value:0x3a];
        [fill fillBuffer:second_buffer range:NSMakeRange(512,64) value:0x7b];[fill endEncoding];
        auto saved=snapshots.capture({&first,&second,&first,nullptr});
        check(saved && saved->bytes()==96,"native capture deduplicates views and flushes pending producers");
        if(!saved)return 1;
        check(static_cast<uint8_t*>(first.data)[0]==0x3a && static_cast<uint8_t*>(second.data)[0]==0x7b,
            "capture waits for the graph producer");
        std::memset(first.data,0x11,32);std::memset(second.data,0x22,64);
        second.shape[0]=8;second.compute_strides();
        check(!saved->restore() && static_cast<uint8_t*>(first.data)[0]==0x11,
            "changed later span rejects restore before any earlier write");
        second.shape[0]=16;second.compute_strides();
        const auto original_offset=second.device.offset;second.device.offset+=4;
        check(!saved->restore() && static_cast<uint8_t*>(first.data)[0]==0x11,
            "changed device offset rejects the complete restore");second.device.offset=original_offset;
        void* original_buffer=second.device.buffer;second.device.buffer=(__bridge void*)first_buffer;
        check(!saved->restore(),"changed backing buffer rejects native restore");second.device.buffer=original_buffer;
        void* host=second.data;second.data=first.data;
        check(!saved->restore(),"changed host mapping rejects native restore");second.data=host;
        commands.begin_graph();[commands.enc endEncoding];commands.enc=nil;
        fill=[commands.cmd blitCommandEncoder];
        [fill fillBuffer:first_buffer range:NSMakeRange(256,32) value:0x55];[fill endEncoding];
        check(saved->restore() && static_cast<uint8_t*>(first.data)[0]==0x3a &&
            static_cast<uint8_t*>(second.data)[0]==0x7b,"restore flushes pending writes then restores all views");
        auto has_byte=[](const Tensor& t,size_t size,uint8_t value) {
            const auto* p=static_cast<const uint8_t*>(t.data);
            for(size_t i=0;i<size;++i)if(p[i]!=value)return false;return true;
        };
        check(has_byte(first,32,0x3a) && has_byte(second,64,0x7b),"native restore preserves every saved byte");
        auto another=snapshots.capture({&first,&second});
        std::memset(first.data,0x66,32);
        auto newer=snapshots.capture({&first});
        check(another && newer && another->restore() && has_byte(first,32,0x3a) &&
              newer->restore() && has_byte(first,32,0x66),"live snapshots have independent backing buffers");
        saved.reset();another.reset();newer.reset();
        auto reused=snapshots.capture({&second});std::memset(second.data,0,64);
        check(reused && reused->restore() && has_byte(second,64,0x7b),"reused backup captures fresh state");
        Tensor strided=tensor(first_buffer,512,4);strided.shape[1]=2;strided.stride[1]=32;
        const size_t span=strided.view_span_bytes();std::memset(strided.data,0x29,span);
        auto strided_copy=snapshots.capture({&strided});std::memset(strided.data,0,span);
        check(span==48 && strided_copy && strided_copy->bytes()==span && strided_copy->restore() &&
              has_byte(strided,span,0x29),"native snapshot copies the full strided state span including gaps");
        Tensor host_only=first;host_only.device.buffer=nullptr;
        Tensor mirrored=first;mirrored.data=second.data;
        Tensor unaligned=first;unaligned.device.offset=1;unaligned.data=static_cast<uint8_t*>(first_buffer.contents)+1;
        Tensor outside=first;outside.device.offset=first_buffer.length;
        Tensor byte_view=Tensor::create(Precision::INT8,MemoryType::EXTERNAL,3,1,1,1,first.data);
        byte_view.device=first.device;
        check(!snapshots.supports({&first,&host_only}) && !snapshots.capture({&first,&host_only}) &&
              !snapshots.supports({&mirrored}) && !snapshots.supports({&unaligned}) && !snapshots.supports({&outside}) &&
              !snapshots.supports({&byte_view}),
            "mixed host mirrors, unaligned and out-of-bounds views keep the fallback path");
        auto empty=snapshots.capture({nullptr});
        check(empty && empty->bytes()==0 && empty->restore(),"empty native snapshot requires no allocation");
        commands.end_graph(failed);snapshots.detach();
    }
    {
        MetalCommandContext commands((__bridge void*)queue,nullptr);
        MetalStateSnapshotPool snapshots((__bridge void*)queue,&commands);
        auto shared=[device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        auto hidden=[device newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
        auto staging=[device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        Tensor a=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,1024,1,1,1,shared.contents);
        Tensor b=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,1024,1,1,1,nullptr);
        a.device.buffer=(__bridge void*)shared;b.device.buffer=(__bridge void*)hidden;
        check(shared.hazardTrackingMode==MTLHazardTrackingModeTracked && hidden.hazardTrackingMode==MTLHazardTrackingModeTracked,
              "ordered backup test uses tracked shared and private states");
        auto fill=[&](uint8_t value) {
            auto command=[queue commandBuffer];auto enc=[command blitCommandEncoder];
            for(id<MTLBuffer> buffer:{shared,hidden})[enc fillBuffer:buffer range:NSMakeRange(0,4096) value:value];
            [enc endEncoding];[command commit];return command;
        };
        auto matches=[&](uint8_t value) {
            auto command=[queue commandBuffer];auto enc=[command blitCommandEncoder];
            [enc copyFromBuffer:hidden sourceOffset:0 toBuffer:staging destinationOffset:0 size:4096];
            [enc endEncoding];[command commit];[command waitUntilCompleted];
            bool pass=command.status==MTLCommandBufferStatusCompleted;
            for(size_t n=0;n<4096;++n)pass&=static_cast<uint8_t*>(shared.contents)[n]==value && static_cast<uint8_t*>(staging.contents)[n]==value;
            return pass;
        };
        fill(0x31);auto first=snapshots.capture({&a,&b},true);
        fill(0x52);auto second=snapshots.capture({&a,&b},true);
        auto last=fill(0x74);[last waitUntilCompleted];
        check(first && second && first->wait() && second->wait() && matches(0x74),
              "queued captures complete without changing later GPU state writes");
        check(first && first->restore() && matches(0x31) && second && second->restore() && matches(0x52),
              "same-queue backup ordering preserves distinct shared/private checkpoints");
        auto abandoned=snapshots.capture({&a,&b},true);abandoned.reset();
        std::memset(shared.contents,0x19,4096);
        auto reused=snapshots.capture({&a},true);
        check(reused && reused->wait(),"abandoned queued copy completes before its backing is recycled");
        std::memset(shared.contents,0,4096);
        check(reused && reused->restore() && static_cast<uint8_t*>(shared.contents)[0]==0x19,
              "queued snapshot can synchronize before coherent CPU state edits");
        auto untracked=[device newBufferWithLength:4096 options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeUntracked];
        Tensor u=a;u.data=untracked.contents;u.device.buffer=(__bridge void*)untracked;
        std::memset(u.data,0x48,4096);auto fallback=snapshots.capture({&u},true);
        std::memset(u.data,0,4096);
        check(fallback && fallback->wait() && fallback->restore() && static_cast<uint8_t*>(u.data)[0]==0x48,
              "untracked resources retain synchronous capture semantics");
        auto empty=snapshots.capture({},true);
        check(empty && empty->wait() && empty->restore() && !empty->bytes(),"empty queued snapshot is immediately complete");
    }
    for(bool queued:{false,true}) {
        Tensor state=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,8,1);
        std::unique_ptr<BackendStateSnapshot> saved;
        {
            MetalBackend backend;
            check(backend.available(),"snapshot backend loads");if(!backend.available())return 1;
            backend.alloc_persistent(state,state.nbytes());
            std::memset(state.data,0x42,state.nbytes());
            check(backend.supports_state_snapshot({&state}),"backend admits native persistent state");
            saved=queued?backend.capture_device_state_snapshot({&state}):backend.capture_state_snapshot({&state});
        }
        if(!saved)return 1;
        check(saved->wait(),"snapshot completes after backend teardown before host mutation");
        std::memset(state.data,0,state.nbytes());
        check(saved->restore() && static_cast<uint8_t*>(state.data)[0]==0x42,
            "snapshot owns its queue and state backing after backend teardown");
    }
    std::weak_ptr<int> teardown;
    {
        MetalCommandContext commands((__bridge void*)queue,nullptr);
        commands.begin_graph();teardown=retain(commands);
        check(!teardown.expired(),"pending owner survives until context teardown");
    }
    check(teardown.expired(),"context teardown drains pending work before release");
    check(!failed,"all command buffers completed successfully");
    return failures?1:0;
}}
