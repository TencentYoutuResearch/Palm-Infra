// Microbenchmark for decode-time dense Metal W4 GEMV.
//
// Rotating through one weight tensor per layer avoids measuring an unreal
// cache-hot matrix. The layout matches decoded package W4G32/G64/G128 tensors:
// packed nibbles followed by per-row, per-group FP32 scales.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "kernels/metal/metal_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef MOLLM_METALLIB_PATH
#define MOLLM_METALLIB_PATH ""
#endif

namespace {

struct Case {
    const char* name;
    int n;
    int k;
};

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "bench_metal_w4_gemv: %s\n", message);
    std::exit(1);
}

id<MTLBuffer> make_buffer(id<MTLDevice> device, size_t bytes,
                          const char* label) {
    id<MTLBuffer> buffer = [device
        newBufferWithLength:bytes
                    options:MTLResourceStorageModeShared];
    if (!buffer) fail("Metal buffer allocation failed");
    buffer.label = [NSString stringWithUTF8String:label];
    return buffer;
}

void initialize_weights(id<MTLBuffer> weights, const Case& c, int layers,int group_size) {
    const int groups = c.k / group_size;
    const size_t qbytes = static_cast<size_t>(c.n) * c.k / 2;
    const size_t scale_bytes =
        static_cast<size_t>(c.n) * groups * sizeof(float);
    const size_t layer_bytes = qbytes + scale_bytes;
    auto* base = static_cast<uint8_t*>(weights.contents);
    for (int layer = 0; layer < layers; ++layer) {
        auto* layer_base =
            base + static_cast<size_t>(layer) * layer_bytes;
        for (size_t i = 0; i < qbytes; ++i)
            layer_base[i] =
                static_cast<uint8_t>((i * 17 + layer * 13) & 0xff);
        auto* scales =
            reinterpret_cast<float*>(layer_base + qbytes);
        for (size_t i = 0; i < scale_bytes / sizeof(float); ++i)
            scales[i] = 0.0025f * static_cast<float>(1 + i % 3);
    }
}

void run_case(id<MTLDevice> device, id<MTLCommandQueue> queue,
              id<MTLComputePipelineState> pipeline, const Case& c,
              int nr, int nsg, int layers, int warmup, int iterations,int group_size) {
    const int groups = c.k / group_size;
    const size_t qbytes = static_cast<size_t>(c.n) * c.k / 2;
    const size_t scale_bytes =
        static_cast<size_t>(c.n) * groups * sizeof(float);
    const size_t layer_bytes = qbytes + scale_bytes;

    id<MTLBuffer> activation =
        make_buffer(device, static_cast<size_t>(c.k) * sizeof(float),
                    "dense W4 activation");
    id<MTLBuffer> weights =
        make_buffer(device, layer_bytes * layers, "dense W4 weights");
    id<MTLBuffer> output =
        make_buffer(device, static_cast<size_t>(c.n) * sizeof(float),
                    "dense W4 output");

    auto* a = static_cast<float*>(activation.contents);
    for (int i = 0; i < c.k; ++i)
        a[i] = 0.001f * static_cast<float>((i * 29) % 101 - 50);
    initialize_weights(weights, c, layers,group_size);

    MatmulW8Params params{};
    params.M = 1;
    params.N = c.n;
    params.K = c.k;
    params.a_row_stride = c.k;
    params.c_row_stride = c.n;
    params.group_size = group_size;
    params.groups_per_row = groups;

    auto encode = ^(id<MTLCommandBuffer> command_buffer, int repeats) {
        id<MTLComputeCommandEncoder> encoder =
            [command_buffer computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:activation offset:0 atIndex:0];
        [encoder setBuffer:output offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];

        const int rows_per_tg = nr * nsg;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            const NSUInteger layer =
                static_cast<NSUInteger>(repeat % layers);
            const NSUInteger layer_offset = layer * layer_bytes;
            [encoder setBuffer:weights offset:layer_offset atIndex:1];
            [encoder setBuffer:weights
                        offset:layer_offset + qbytes
                       atIndex:4];
            [encoder dispatchThreadgroups:
                         MTLSizeMake(
                             (c.n + rows_per_tg - 1) / rows_per_tg,
                             1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        }
        [encoder endEncoding];
    };

    if (warmup > 0) {
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        encode(command_buffer, std::max(warmup, layers));
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted)
            fail("warmup failed");
    }

    id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
    encode(command_buffer, iterations);
    const auto wall_start = std::chrono::steady_clock::now();
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    const auto wall_end = std::chrono::steady_clock::now();
    if (command_buffer.status != MTLCommandBufferStatusCompleted)
        fail("benchmark failed");

    const double gpu_us =
        (command_buffer.GPUEndTime - command_buffer.GPUStartTime) *
        1.0e6 / iterations;
    const double wall_us =
        std::chrono::duration<double, std::micro>(
            wall_end - wall_start).count() / iterations;
    const double bandwidth =
        static_cast<double>(layer_bytes) / (gpu_us * 1.0e-6) / 1.0e9;
    // Independently reconstruct the final dispatch, outside timed work.
    const auto* final_weights=static_cast<const uint8_t*>(weights.contents)+
        size_t((iterations-1)%layers)*layer_bytes;
    const auto* final_scales=reinterpret_cast<const float*>(final_weights+qbytes);
    const auto* result=static_cast<const float*>(output.contents);
    for(int row=0;row<c.n;++row) {
        double expected=0,magnitude=0;
        for(int k=0;k<c.k;++k) {
            const int nibble=(final_weights[size_t(row)*c.k/2+k/2]>>((k&1)*4))&15;
            const double term=double(a[k])*(nibble-8)*final_scales[row*groups+k/group_size];
            expected+=term;magnitude+=std::fabs(term);
        }
        if(!std::isfinite(result[row]) || std::fabs(double(result[row])-expected)>1e-6+2e-6*magnitude)
            fail("GEMV differs from independent decoded-weight reference");
    }
    const volatile float checksum =
        static_cast<const float*>(output.contents)[c.n - 1];

    std::printf(
        "%-4s K=%-5d N=%-5d NR=%d NSG=%d weights=%5.1f MiB "
        "gpu=%7.1f us wall=%7.1f us effective=%6.1f GB/s checksum=%g\n",
        c.name, c.k, c.n, nr, nsg,
        static_cast<double>(layer_bytes) / (1024.0 * 1024.0),
        gpu_us, wall_us, bandwidth, static_cast<double>(checksum));
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const bool check_only=argc>1 && std::strcmp(argv[1],"--check-only")==0;
        const int iterations =
            argc > 1 ? std::max(1, std::atoi(argv[1])) : 300;
        const int warmup =
            argc > 2 ? std::max(0, std::atoi(argv[2])) : 48;
        const int nr = argc > 3 ? std::max(1, std::atoi(argv[3])) : 1;
        const int nsg = argc > 4 ? std::max(1, std::atoi(argv[4])) : 4;
        const int layers =
            argc > 5 ? std::max(1, std::atoi(argv[5])) : 48;
        if ((nr != 1 && nr != 2 && nr != 4 && nr != 8) ||
            (nsg != 1 && nsg != 2 && nsg != 4 && nsg != 8)) {
            fail("NR and NSG must be one of 1, 2, 4, or 8");
        }

        const int group_size=argc>6?std::atoi(argv[6]):128;
        if(group_size!=32 && group_size!=64 && group_size!=128)fail("group size must be 32, 64 or 128");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {if(check_only)return 77;fail("no Metal device");}
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) fail("could not create Metal command queue");

        NSError* error = nil;
        NSString* library_path =
            [NSString stringWithUTF8String:MOLLM_METALLIB_PATH];
        id<MTLLibrary> library =
            [device newLibraryWithURL:[NSURL fileURLWithPath:library_path]
                               error:&error];
        if (!library) fail("could not load metallib");

        if(check_only) {
            const Case tails[]={{"one",1,256},{"odd",3,256},{"tail",7,2048},{"tail",33,2048},{"unroll_tail",7,768},{"unroll_tail",33,1280}};
            for(int tile:{1,2,4,8}) {
                MTLFunctionConstantValues* values=[[MTLFunctionConstantValues alloc] init];
                [values setConstantValue:&tile type:MTLDataTypeInt atIndex:6];
                auto function=[library newFunctionWithName:@"gemv_w4_f32a_i4b_f32c" constantValues:values error:&error];
                if(!function)fail("could not specialize tail-check pipeline");
                auto pipeline=[device newComputePipelineStateWithFunction:function error:&error];
                if(!pipeline)fail("could not create tail-check pipeline");
                for(int gs:{32,64,128})for(int groups:{1,4,8})for(const Case& c:tails)
                    run_case(device,queue,pipeline,c,tile,groups,1,0,1,gs);
            }
            return 0;
        }
        MTLFunctionConstantValues* constants =
            [[MTLFunctionConstantValues alloc] init];
        [constants setConstantValue:&nr
                              type:MTLDataTypeInt
                           atIndex:6];
        id<MTLFunction> function =
            [library newFunctionWithName:@"gemv_w4_f32a_i4b_f32c"
                          constantValues:constants
                                   error:&error];
        if (!function) fail("could not specialize W4 GEMV");
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function
                                                   error:&error];
        if (!pipeline) fail("could not create W4 GEMV pipeline");

        std::printf(
            "device=%s iterations=%d warmup=%d layers=%d group_size=%d\n",
            device.name.UTF8String, iterations, warmup, layers,group_size);
        const Case cases[] = {
            {"qkv",6144,2048},
            {"proj",12352,2048},
            {"out", 2048, 4096},
            {"wide",8192,256},
            {"thin",256,8192},
        };
        for (const Case& c : cases)
            run_case(device, queue, pipeline, c, nr, nsg, layers,
                     warmup, iterations,group_size);
    }
    return 0;
}
