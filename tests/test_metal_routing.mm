// Compare SIMD routing with serial GPU arithmetic, including exact ties and
// exceptional logits. A CPU exp oracle cannot establish bitwise compatibility.
#import <Metal/Metal.h>
#include "kernels/metal/metal_common.h"
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static const char* reference_source=R"metal(
#include <metal_stdlib>
using namespace metal;
struct MoeRouteParams { int tokens,experts,top_k,normalize; float scaling; };
kernel void reference_route(device const float* logits [[buffer(0)]],
    device int* ids [[buffer(1)]], device float* weights [[buffer(2)]],
    constant MoeRouteParams& p [[buffer(7)]], uint token [[thread_position_in_grid]]) {
    if(token>=uint(p.tokens))return;
    device const float* x=logits+token*p.experts;
    float maximum=-INFINITY;for(int e=0;e<p.experts;++e)maximum=max(maximum,x[e]);
    float denominator=0;
    if(!p.normalize)for(int e=0;e<p.experts;++e)denominator+=exp(x[e]-maximum);
    for(int rank=0;rank<p.top_k;++rank) {
        int best=-1;float score=-INFINITY;
        for(int e=0;e<p.experts;++e) {
            bool used=false;for(int j=0;j<rank;++j)used|=ids[token*p.top_k+j]==e;
            if(!used && (best<0 || x[e]>score)){best=e;score=x[e];}
        }
        ids[token*p.top_k+rank]=best;
        float weight=exp(score-maximum);weights[token*p.top_k+rank]=weight;
        if(p.normalize)denominator+=weight;
    }
    for(int j=0;j<p.top_k;++j)weights[token*p.top_k+j]=weights[token*p.top_k+j]/denominator*p.scaling;
}
)metal";

int main() {@autoreleasepool {
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    if(!device)return 77;
    NSError* error=nil;
    id<MTLLibrary> libraries[2]={
        [device newLibraryWithSource:@(reference_source) options:nil error:&error],
        [device newLibraryWithURL:[NSURL fileURLWithPath:@(MOLLM_METALLIB_PATH)] error:&error]
    };
    if(!libraries[0] || !libraries[1]){NSLog(@"%@",error);return 1;}
    id<MTLComputePipelineState> pipelines[2];
    for(int v=0;v<2;++v) {
        pipelines[v]=[device newComputePipelineStateWithFunction:
            [libraries[v] newFunctionWithName:v?@"moe_route_softmax_f32":@"reference_route"] error:&error];
        if(!pipelines[v]){NSLog(@"%@",error);return 1;}
    }
    auto cached=[device newComputePipelineStateWithFunction:
        [libraries[1] newFunctionWithName:@"moe_route_softmax_cached_f32"] error:&error];
    if(!cached){NSLog(@"%@",error);return 1;}
    id<MTLCommandQueue> queue=[device newCommandQueue];
    int cases=0;
    for(int experts:{1,7,31,32,33,128,255,256,257,1024})
    for(int tokens:{1,3,32})
    for(int top:{1,4,8,32,33})if(top<=experts)
    for(int normalize:{0,1})for(int sorted:{0,1})for(int mode=0;mode<8;++mode) {@autoreleasepool {
        MoeRouteParams p{tokens,experts,top,normalize,0.73f,sorted};
        auto x=[device newBufferWithLength:tokens*experts*4 options:MTLResourceStorageModeShared];
        float* logits=(float*)x.contents;
        for(int i=0;i<tokens*experts;++i)
            logits[i]=mode==0?float((i*37)%211-105)/17:float(i%5-2);
        if(mode==2)logits[experts/2]=NAN;
        if(mode==3)logits[experts/2]=INFINITY;
        if(mode==4)logits[experts/2]=-INFINITY;
        if(mode==5)for(int i=0;i<tokens*experts;++i)logits[i]=i%2?-0.0f:0.0f;
        if(mode==6)for(int i=0;i<tokens*experts;++i)logits[i]=-INFINITY;
        // Exhaust one lane's cached candidates before choosing other lanes.
        if(mode==7)for(int i=0;i<tokens*experts;++i)
            logits[i]=(i%experts)%32==0?1000.0f-float((i%experts)/32):float(i%5-2);
        id<MTLBuffer> ids[2],weights[2];
        for(int v=0;v<2;++v) {
            ids[v]=[device newBufferWithLength:tokens*top*4 options:MTLResourceStorageModeShared];
            weights[v]=[device newBufferWithLength:tokens*top*4 options:MTLResourceStorageModeShared];
            auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];
            [encoder setComputePipelineState:v && experts<=256?cached:pipelines[v]];
            [encoder setBuffer:x offset:0 atIndex:0];
            [encoder setBuffer:ids[v] offset:0 atIndex:1];
            [encoder setBuffer:weights[v] offset:0 atIndex:2];
            [encoder setBytes:&p length:sizeof(p) atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake((tokens*(v?32:1)+127)/128,1,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [encoder endEncoding];[command commit];[command waitUntilCompleted];
            if(command.error){NSLog(@"%@",command.error);return 1;}
        }
        if(sorted)for(int token=0;token<tokens;++token) {
            auto reference_ids=static_cast<int*>(ids[0].contents)+token*top;
            auto reference_weights=static_cast<float*>(weights[0].contents)+token*top;
            std::vector<std::pair<int,float>> reference;
            for(int rank=0;rank<top;++rank)reference.emplace_back(reference_ids[rank],reference_weights[rank]);
            std::stable_sort(reference.begin(),reference.end(),[](auto a,auto b){return a.first<b.first;});
            for(int rank=0;rank<top;++rank){reference_ids[rank]=reference[rank].first;reference_weights[rank]=reference[rank].second;}
        }
        if(std::memcmp(ids[0].contents,ids[1].contents,tokens*top*4) ||
           std::memcmp(weights[0].contents,weights[1].contents,tokens*top*4)) {
            std::fprintf(stderr,"routing mismatch: experts=%d tokens=%d top=%d normalize=%d sorted=%d mode=%d\n",
                         experts,tokens,top,normalize,sorted,mode);return 1;
        }
        ++cases;
    }}
    std::printf("PASS %d routing cases: bit-identical IDs and weights\n",cases);
    auto bucket=[device newComputePipelineStateWithFunction:
        [libraries[1] newFunctionWithName:@"moe_bucket_routes_small"] error:&error];
    if(!bucket){NSLog(@"%@",error);return 1;}
    auto bucket_expert=[device newComputePipelineStateWithFunction:
        [libraries[1] newFunctionWithName:@"moe_bucket_routes_by_expert"] error:&error];
    if(!bucket_expert){NSLog(@"%@",error);return 1;}
    int bucket_cases=0;
    for(int rows:{1,3,16,32,64,128,256,512})for(int top:{1,2,8,10,16})if(rows*top<=4096)for(int pattern=0;pattern<5;++pattern)for(bool by_expert:{false,true}) {@autoreleasepool {
        if(pattern==4 && (rows!=512 || top!=8))continue;
        const int n=rows*top;MoeFfnParams p{};p.rows=rows;p.top_k=top;
        auto ids=[device newBufferWithLength:(n+8)*4 options:MTLResourceStorageModeShared];
        auto input=static_cast<int*>(ids.contents)+4;
        for(int i=0;i<n;++i)input[i]=pattern==0?(i*37+11)%256:pattern==1?7:pattern==2?i/8:pattern==3?(n-i)/8:(i*37+11)%1024;
        id<MTLBuffer> outputs[3];
        for(int j=0;j<3;++j){int size=(j==1?2*n:n)+8;
            outputs[j]=[device newBufferWithLength:size*4 options:MTLResourceStorageModeShared];
            std::fill_n(static_cast<int*>(outputs[j].contents),size,-12345);}
        auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];
        [encoder setComputePipelineState:by_expert?bucket_expert:bucket];[encoder setBuffer:ids offset:16 atIndex:0];
        for(int j=0;j<3;++j)[encoder setBuffer:outputs[j] offset:16 atIndex:j+1];
        [encoder setBytes:&p length:sizeof(p) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(by_expert?*std::max_element(input,input+n)+1:(n*32+127)/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [encoder endEncoding];[command commit];[command waitUntilCompleted];
        if(command.error){NSLog(@"%@",command.error);return 1;}
        std::vector<int> order(n);for(int i=0;i<n;++i)order[i]=i;
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return input[a]<input[b];});
        for(int j=0;j<3;++j) {
            int size=j==1?2*n:n;
            for(int i=0;i<size+8;++i) {
                int expected=-12345;
                if(i>=4 && i<size+4) {
                    const int rank=i-4;
                    if(rank<n)expected=j==0?input[order[rank]]:j==1?order[rank]:
                        int(std::find(order.begin(),order.end(),rank)-order.begin());
                    else {
                        int at=rank-n,first=at;
                        while(first>0 && input[order[first-1]]==input[order[at]])--first;
                        expected=at-first;
                    }
                }
                if(static_cast<int*>(outputs[j].contents)[i]!=expected) {
                    std::fprintf(stderr,"bucket mismatch: rows=%d top=%d pattern=%d output=%d index=%d\n",rows,top,pattern,j,i);return 1;
                }
            }
        }
        ++bucket_cases;
    }}
    std::printf("PASS %d bucket cases: CPU stable order, expert ordinals, inverse and offset canaries\n",bucket_cases);
    return 0;
}}
