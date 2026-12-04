#import <Metal/Metal.h>
#include "kernels/cpu/matmul/matmul.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

int main() {@autoreleasepool {
    auto device=MTLCreateSystemDefaultDevice();if(!device)return 77;
    NSError* error=nil;
    auto library=[device newLibraryWithURL:[NSURL fileURLWithPath:@(MOLLM_METALLIB_PATH)] error:&error];
    auto function=[library newFunctionWithName:@"nvfp4_validate_scale_class"];
    auto pipeline=[device newComputePipelineStateWithFunction:function error:&error];
    if(!pipeline){NSLog(@"%@",error);return 1;}
    auto queue=[device newCommandQueue];
    auto arguments=[function newArgumentEncoderWithBufferIndex:0];
    int cases=0;
    for(unsigned count:{1u,15u,16u,17u,63u,64u,65u,65536u}) {@autoreleasepool {
        constexpr unsigned experts=256;
        auto scales=[device newBufferWithLength:16+experts*count options:MTLResourceStorageModeShared];
        auto table=[device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
        auto flags=[device newBufferWithLength:(experts+8)*4 options:MTLResourceStorageModeShared];
        auto bytes=static_cast<uint8_t*>(scales.contents)+16;
        [arguments setArgumentBuffer:table offset:0];
        for(unsigned e=0;e<experts;++e)
            [arguments setBuffer:scales offset:16+e*count atIndex:1024+e];
        auto check=[&]() {
            std::fill_n(static_cast<uint32_t*>(flags.contents),experts+8,0xdeadbeef);
            unsigned shape[]={count,1};auto command=[queue commandBuffer];
            auto encoder=[command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder useResource:scales usage:MTLResourceUsageRead];
            [encoder setBuffer:table offset:0 atIndex:0];
            [encoder setBuffer:flags offset:16 atIndex:5];
            [encoder setBytes:shape length:sizeof(shape) atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake(experts,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [encoder endEncoding];[command commit];[command waitUntilCompleted];
            if(command.error){NSLog(@"%@",command.error);return false;}
            auto result=static_cast<const uint32_t*>(flags.contents);
            for(unsigned e=0;e<experts;++e) {
                bool normal=true;
                for(unsigned i=0;i<count;++i) {
                    float value=decode_fp8_e4m3fn(bytes[e*count+i]);
                    normal&=std::isfinite(value) && value>=0x1p-6f;
                }
                if(result[4+e]!=(normal?1u:2u))return false;
            }
            for(unsigned i=0;i<4;++i)
                if(result[i]!=0xdeadbeef || result[experts+4+i]!=0xdeadbeef)return false;
            ++cases;return true;
        };
        // Every E4M3FN encoding, including negative zero, subnormals and NaNs.
        for(unsigned e=0;e<experts;++e)std::memset(bytes+e*count,e,count);
        if(!check())return 1;
        // A single invalid byte, including the last byte of the last expert,
        // must reject classification after an earlier all-normal validation.
        std::memset(bytes,0x38,experts*count);
        if(!check())return 1;
        for(uint8_t invalid:{uint8_t(0),uint8_t(7),uint8_t(127),uint8_t(128),uint8_t(129),uint8_t(255)})
        for(unsigned pos:{0u,count/2,count-1}) {
            bytes[(experts-1)*count+pos]=invalid;
            if(!check())return 1;
            bytes[(experts-1)*count+pos]=0x38;
        }
    }}
    std::printf("PASS %d NVFP4 scale classifications: all codes, late invalid bytes and offset canaries\n",cases);
    return 0;
}}
