#import <Metal/Metal.h>
#include "kernels/metal/metal_common.h"
#include "kernels/cpu/matmul/matmul.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

int main() {@autoreleasepool {
    auto device=MTLCreateSystemDefaultDevice();if(!device)return 77;
    NSError* error=nil;
    auto library=[device newLibraryWithURL:[NSURL fileURLWithPath:@(MOLLM_METALLIB_PATH)] error:&error];
    const char* names[2][3]={{"matmul_selected_nvfp4_f32","matmul_selected_nvfp4_paired_routes_f32","matmul_selected_nvfp4_grouped_routes_f32"},
        {"matmul_selected_nvfp4_adaptive_f32","matmul_selected_nvfp4_paired_routes_adaptive_f32","matmul_selected_nvfp4_grouped_routes_adaptive_f32"}};
    id<MTLComputePipelineState> pipelines[2][6];id<MTLArgumentEncoder> arguments=nil;
    for(int adaptive=0;adaptive<2;++adaptive)for(int v=0;v<6;++v) {
        auto constants=[MTLFunctionConstantValues new];bool full=v>=3;
        [constants setConstantValue:&full type:MTLDataTypeBool atIndex:13];
        auto function=[library newFunctionWithName:@(names[adaptive][v%3]) constantValues:constants error:&error];
        pipelines[adaptive][v]=[device newComputePipelineStateWithFunction:function error:&error];
        if(!pipelines[adaptive][v]){NSLog(@"%@",error);return 1;}
        if(pipelines[adaptive][v].maxTotalThreadsPerThreadgroup<128)return 77;
        if(!arguments)arguments=[function newArgumentEncoderWithBufferIndex:0];
    }
    auto compactFunction=[library newFunctionWithName:@"moe_compact_route_groups"];
    auto compactPipeline=[device newComputePipelineStateWithFunction:compactFunction error:&error];
    if(!compactPipeline){NSLog(@"%@",error);return 1;}
    auto queue=[device newCommandQueue];int cases=0;
    for(int n:{5,16})for(int k:{16,48,256,512,2048})for(int packed:{0,1})if(!packed || n%4==0)
    // Include complete four-route groups and tails of one, two and three.
    for(int pattern:{0,1,2,3,4,5,6,7,8,9})for(int gather:{0,1})for(int normal:{0,1}) {@autoreleasepool {
        const int experts=17,selections=pattern==9?4096:pattern==8?2048:pattern==2?512:pattern==3?1024:17,repeat=gather?3:1;
        const int rows=(selections+repeat-1)/repeat,stride=k+4;
        const size_t qb=size_t(n)*k/2,sb=size_t(n)*(k/16);
        auto codes=[device newBufferWithLength:64+experts*qb options:MTLResourceStorageModeShared];
        auto scales=[device newBufferWithLength:16+experts*sb options:MTLResourceStorageModeShared];
        auto globals=[device newBufferWithLength:(4+experts*n)*4 options:MTLResourceStorageModeShared];
        auto input=[device newBufferWithLength:(4+rows*stride)*4 options:MTLResourceStorageModeShared];
        auto ids=[device newBufferWithLength:(selections+4)*4 options:MTLResourceStorageModeShared];
        auto slots=[device newBufferWithLength:(2*selections+4)*4 options:MTLResourceStorageModeShared];
        auto table=[device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
        for(size_t i=0;i<experts*qb;++i)static_cast<uint8_t*>(codes.contents)[64+i]=uint8_t(i*37+11);
        constexpr uint8_t values[]={0,1,7,8,126,128,129,135,136,176,184};
        for(size_t i=0;i<experts*sb;++i)
            static_cast<uint8_t*>(scales.contents)[16+i]=normal?uint8_t(8+i%119):values[i%sizeof(values)];
        for(int i=0;i<experts*n;++i)static_cast<float*>(globals.contents)[4+i]=.001f+float(i%31)/32768;
        for(int i=0;i<rows*stride;++i)static_cast<float*>(input.contents)[4+i]=std::sin(i*.17f)*.2f;
        int group_start=0;
        for(int i=0;i<selections;++i) {
            int expert=pattern==0?i:pattern==1?i/3:(pattern==2 || pattern==3 || pattern==8 || pattern==9)?0:i/pattern;
            if(!i || static_cast<int*>(ids.contents)[3+i]!=expert)group_start=i;
            static_cast<int*>(ids.contents)[4+i]=expert;
            static_cast<int*>(slots.contents)[4+i]=selections-1-i;
            static_cast<int*>(slots.contents)[4+selections+i]=i-group_start;
        }
        [arguments setArgumentBuffer:table offset:0];
        for(int e=0;e<experts;++e) {
            [arguments setBuffer:codes offset:64+e*qb atIndex:e];
            [arguments setBuffer:scales offset:16+e*sb atIndex:1024+e];
            [arguments setBuffer:globals offset:16+e*n*4 atIndex:2048+e];
        }
        Nvfp4SelectedParams p{};p.N=n;p.K=k;p.selections=selections;p.pair_packed=packed;
        p.input_repeat=repeat;p.input_stride=stride;p.gather_route_input=gather;p.vector_short_dots=1;
        auto owners=[device newBufferWithLength:(selections+8)*4 options:MTLResourceStorageModeShared];
        auto indirect=[device newBufferWithLength:14*4 options:MTLResourceStorageModeShared];
        std::fill_n(static_cast<int*>(owners.contents),selections+8,-12345);
        std::fill_n(static_cast<uint32_t*>(indirect.contents),14,0xdeadbeef);
        auto compactCommand=[queue commandBuffer];auto compactEncoder=[compactCommand computeCommandEncoder];
        [compactEncoder setComputePipelineState:compactPipeline];
        [compactEncoder setBuffer:ids offset:16 atIndex:0];
        [compactEncoder setBuffer:slots offset:16 atIndex:1];
        [compactEncoder setBuffer:owners offset:16 atIndex:2];
        [compactEncoder setBuffer:indirect offset:16 atIndex:3];
        const uint32_t shape[]={uint32_t(selections),uint32_t((n+15)/16),11,0};
        [compactEncoder setBytes:shape length:sizeof(shape) atIndex:7];
        [compactEncoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [compactEncoder endEncoding];[compactCommand commit];[compactCommand waitUntilCompleted];
        if(compactCommand.error){NSLog(@"%@",compactCommand.error);return 1;}
        std::vector<int> expected;
        for(int i=0;i<selections;++i) {
            int ordinal=static_cast<int*>(slots.contents)[4+selections+i];
            bool last=i+1==selections || static_cast<int*>(ids.contents)[4+i]!=static_cast<int*>(ids.contents)[5+i];
            if(!(ordinal&3) || ((ordinal&3)==2 && last))expected.push_back(i);
        }
        for(int i=0;i<selections+8;++i) {
            int value=i>=4 && i<4+int(expected.size())?expected[i-4]:-12345;
            if(static_cast<int*>(owners.contents)[i]!=value)return 1;
        }
        const uint32_t expectedArgs[]={shape[1],uint32_t(expected.size()),1,11,uint32_t(expected.size()),1};
        for(int i=0;i<14;++i)
            if(static_cast<uint32_t*>(indirect.contents)[i]!=(i>=4 && i<10?expectedArgs[i-4]:0xdeadbeef))return 1;
        for(int adaptive:{0,1}) {
            id<MTLBuffer> outputs[6];
            const int variants=n%16==0?6:3;
            for(int v=0;v<variants;++v) {
                outputs[v]=[device newBufferWithLength:(8+n*selections)*4 options:MTLResourceStorageModeShared];
                std::fill_n(static_cast<float*>(outputs[v].contents),8+n*selections,12345.f);
                auto flags=[device newBufferWithLength:(8+experts)*4 options:MTLResourceStorageModeShared];
                auto state=static_cast<uint32_t*>(flags.contents);
                std::fill_n(state,8+experts,0xdeadbeef);std::fill_n(state+4,experts,0u);
                auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];
                [encoder setComputePipelineState:pipelines[adaptive][v]];
                for(id<MTLBuffer> buffer:{codes,scales,globals})[encoder useResource:buffer usage:MTLResourceUsageRead];
                [encoder setBuffer:table offset:0 atIndex:0];
                [encoder setBuffer:input offset:16 atIndex:1];
                [encoder setBuffer:ids offset:16 atIndex:2];
                [encoder setBuffer:outputs[v] offset:16 atIndex:3];
                [encoder setBuffer:slots offset:16 atIndex:4];
                if(adaptive)[encoder setBuffer:flags offset:16 atIndex:5];
                [encoder setBytes:&p length:sizeof(p) atIndex:7];
                if(v%3==2) {
                    [encoder setBuffer:owners offset:16 atIndex:6];
                    [encoder dispatchThreadgroupsWithIndirectBuffer:indirect indirectBufferOffset:16
                        threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                } else [encoder dispatchThreadgroups:MTLSizeMake((n+15)/16,selections,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [encoder endEncoding];[command commit];[command waitUntilCompleted];
                if(command.error){NSLog(@"%@",command.error);return 1;}
                if(adaptive)for(int e=0;e<experts;++e) {
                    bool used=false,valid=true;
                    for(int i=0;i<selections;++i)used|=static_cast<int*>(ids.contents)[4+i]==e;
                    for(size_t i=0;i<sb;++i) {
                        float value=decode_fp8_e4m3fn(static_cast<uint8_t*>(scales.contents)[16+e*sb+i]);
                        valid&=std::isfinite(value) && value>=0x1p-6f;
                    }
                    if(state[4+e]!=(used?(valid?1u:2u):0u))return 1;
                }
                for(int i=0;i<4;++i)
                    if(state[i]!=0xdeadbeef || state[experts+4+i]!=0xdeadbeef ||
                       static_cast<float*>(outputs[v].contents)[i]!=12345.f ||
                       static_cast<float*>(outputs[v].contents)[n*selections+4+i]!=12345.f)return 1;
            }
            for(int v=1;v<variants;++v) {
                if(std::memcmp(outputs[0].contents,outputs[v].contents,(n*selections+8)*4)) {
                    std::fprintf(stderr,"selected projection mismatch variant%d N%d K%d packed%d pattern%d gather%d normal%d adaptive%d\n",
                        v,n,k,packed,pattern,gather,normal,adaptive);return 1;
                }
                ++cases;
            }
        }
    }}
    std::printf("PASS %d exact generic/full-row/paired/grouped-route comparisons: layouts, gathers, odd/512/1024/2048/4096-route runs, scales and offset canaries\n",cases);
    return 0;
}}
