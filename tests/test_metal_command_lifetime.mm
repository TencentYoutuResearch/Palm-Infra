#include "backends/metal/command_context.h"
#include "backends/metal/pipeline_cache.h"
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
