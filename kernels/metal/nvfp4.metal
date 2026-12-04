#include <metal_stdlib>
#include "metal_common.h"
#include "numeric.h"
using namespace metal;

// General weight-only NVFP4 GEMM. Decode each weight tile once and reuse it
// across sixteen activation rows. FP32 staging preserves BF16 range and avoids
// silently narrowing arbitrary FP32 activations to FP16.
kernel void matmul_nvfp4_tiled_f32(device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],device const uchar* scales [[buffer(2)]],
    device const float* globals [[buffer(3)]],device float* out [[buffer(4)]],
    constant Nvfp4MatmulParams& p [[buffer(7)]],uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM=16,BN=32,BK=64;
    threadgroup float a[BM*BK],b[BN*BK],scratch[4*64];
    int m0=tile.y*BM,n0=tile.x*BN,sm=(sg&1)*8,sn=(sg>>1)*16,groups=p.K/16;
    simdgroup_float8x8 acc[2];
    for(int n=0;n<2;++n)acc[n]=make_filled_simdgroup_matrix<float,8>(0);
    for(int k0=0;k0<p.K;k0+=BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(int i=tid;i<BM*BK;i+=128) {
            int row=m0+i/BK,k=k0+i%BK;
            a[i]=row<p.M && k<p.K?x[row*p.a_row_stride+k]:0;
        }
        // Decode eight consecutive codes with one scale conversion. The
        // resulting FP32 staging tile and matrix accumulation order are unchanged.
        for(int i=tid;i<BN*(BK/8);i+=128) {
            int local_row=i/(BK/8),local_k=(i%(BK/8))*8;
            int row=n0+local_row,k=k0+local_k;
            uchar4 bytes=uchar4(0);float scale=0;
            if(row<p.N && k<p.K) {
                int g=k/16;
                ulong at=p.pair_packed?((ulong(row/4)*groups+g)*32+(row%4)*8+(k%16)/2):ulong(row)*(p.K/2)+k/2;
                bytes=uchar4(w[at],w[at+1],w[at+2],w[at+3]);
                scale=decode_e4m3(scales[row*groups+g]);
            }
            for(int j=0;j<8;++j) {
                uchar code=(bytes[j/2]>>((j&1)*4))&15;
                b[local_row*BK+local_k+j]=decode_e2m1(code)*scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(int kk=0;kk<BK;kk+=8) {
            simdgroup_float8x8 ma,mb;
            simdgroup_load(ma,a+sm*BK+kk,BK,0,false);
            for(int n=0;n<2;++n) {
                simdgroup_load(mb,b+(sn+8*n)*BK+kk,BK,0,true);
                simdgroup_multiply_accumulate(acc[n],ma,mb,acc[n]);
            }
        }
    }
    for(int n=0;n<2;++n) {
        simdgroup_store(acc[n],scratch+sg*64,8,0,false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(int i=lane;i<64;i+=32) {
            int row=m0+sm+i/8,col=n0+sn+8*n+i%8;
            if(row<p.M && col<p.N)out[row*p.c_row_stride+col]=scratch[sg*64+i]*globals[col];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Argument-buffer table: native provider allocations stay pinned for the
// resident layer lifetime. Expert IDs are selected entirely on the device.
struct Nvfp4ExpertWeights {
    array<device const uchar*,1024> codes [[id(0)]];
    array<device const uchar*,1024> scales [[id(1024)]];
    array<device const float*,1024> globals [[id(2048)]];
};

// Native reduction cache: scales are exactly expanded E4M3 values.
struct Nvfp4ReduceExpertWeights {
    array<device const uchar*,1024> codes [[id(0)]];
    array<device const half*,1024> scales [[id(1024)]];
    array<device const float*,1024> globals [[id(2048)]];
};

// Each SIMD group evaluates the same output channel for a different selected
// expert. Finish the BF16 boundary and ordered top-k sum inside the workgroup.
template<typename Weights,bool NormalScales>
inline void nvfp4_reduce_impl(constant Weights& table,device const float* x,
    device const int* ids,device float* out,constant Nvfp4SelectedParams& p,
    threadgroup float* partials,uint row,ushort tid,ushort selection,ushort lane) {
    int expert=ids[selection],groups=p.K/16;
    device const uchar* w=table.codes[expert];auto scales=table.scales[expert];
    x+=selection*p.input_stride;
    float sum=0;
    // A lane advances by 32 K values: 64 packed or 16 row-major bytes,
    // and two block scales. Preserve the original accumulation order.
    ulong at=p.pair_packed?((ulong(row/4)*groups+lane/16)*32+(row%4)*8+(lane%16)/2):ulong(row)*(p.K/2)+lane/2;
    const uint step=p.pair_packed?64:16;
    const uint shift=(lane&1)*4;
    const auto sc=scales+row*groups+lane/16;
    // Expose independent loads without changing the ordered FP32 sum.
    #pragma unroll 4
    for(int k=lane,g=0;k<p.K;k+=32,at+=step,g+=2) {
        uchar code=(w[at]>>shift)&15;
        float v=decode_e2m1(code);
        float scale=NormalScales?as_type<float>(0x3c000000u+(uint(sc[g])<<20)):float(sc[g]);
        sum+=x[k]*v*scale;
    }
    float value=simd_sum(sum)*table.globals[expert][row];
    if(!lane)partials[selection]=round_bf16(value);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!tid) {
        float result=0;for(int rank=0;rank<p.selections;++rank)result+=partials[rank];
        out[row]=result;
    }
}
kernel void nvfp4_selected_reduce_f16_scales_bf16(constant Nvfp4ReduceExpertWeights& table [[buffer(0)]],
    device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],constant Nvfp4SelectedParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
    ushort selection [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[16];
    nvfp4_reduce_impl<Nvfp4ReduceExpertWeights,false>(table,x,ids,out,p,partials,row,tid,selection,lane);
}
kernel void nvfp4_selected_reduce_normal_scales_bf16(constant Nvfp4ExpertWeights& table [[buffer(0)]],
    device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],constant Nvfp4SelectedParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
    ushort selection [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[16];
    nvfp4_reduce_impl<Nvfp4ExpertWeights,true>(table,x,ids,out,p,partials,row,tid,selection,lane);
}
template<bool NormalScales>
inline void nvfp4_selected_impl(constant Nvfp4ExpertWeights& table,device const float* x,
 device const int* ids,device float* out,device const int* slots,constant Nvfp4SelectedParams& p,
 uint2 pos,uint lane,uint sg) {
    // Four independent SIMD groups cover sixteen rows per long-dot workgroup.
    // Each row keeps the original lane assignment and accumulation order.
    int first=(pos.x*4+sg)*4,selection=pos.y,expert=ids[selection],groups=p.K/16;
    device const uchar* w=table.codes[expert];
    device const uchar* scales=table.scales[expert];
    int input_row=p.gather_route_input?slots[selection]/p.input_repeat:selection/p.input_repeat;
    x+=input_row*p.input_stride;
    if(p.K<1024 && !p.vector_short_dots) {
        // Match the established single-row reduction for short decode dots.
        int row=pos.x;float sum=0;
        for(int k=int(lane);k<p.K;k+=32) {
            int g=k/16;
            ulong at=p.pair_packed?((ulong(row/4)*groups+g)*32+(row%4)*8+(k%16)/2):ulong(row)*(p.K/2)+k/2;
            uchar code=(w[at]>>((k&1)*4))&15;
            float v=decode_e2m1(code);
            sum+=x[k]*v*(NormalScales?as_type<float>(0x3c000000u+(uint(scales[row*groups+g])<<20)):decode_e4m3(scales[row*groups+g]));
        }
        float value=simd_sum(sum)*table.globals[expert][row];
        if(!lane)out[selection*p.N+row]=value;
        return;
    }
    float sums[4]={0,0,0,0};
    // Four rows share a starting K address; advance by one 256-value slice.
    ulong at=p.pair_packed?((ulong(first/4)*groups+lane/2)*32+(lane%2)*4):ulong(first)*(p.K/2)+lane*4;
    const uint row_step=p.pair_packed?8:p.K/2;
    const uint k_step=p.pair_packed?512:128;
    const uint scale_base=first*groups+lane/2;
    for(int k=int(lane)*8,g=0;k<p.K;k+=256,at+=k_step,g+=16) {
        float4 a=*((device const float4*)(x+k));
        float4 b=*((device const float4*)(x+k+4));
        for(int r=0;r<4;++r) {
            int row=first+r;if(row>=p.N)continue;
            uchar4 bytes=*((device const uchar4*)(w+at+r*row_step));float dot=0;
            for(int j=0;j<8;++j) {
                uchar code=(bytes[j/2]>>((j&1)*4))&15;
                dot+=(j<4?a[j]:b[j-4])*decode_e2m1(code);
            }
            sums[r]+=dot*(NormalScales?as_type<float>(0x3c000000u+(uint(scales[scale_base+r*groups+g])<<20)):decode_e4m3(scales[scale_base+r*groups+g]));
        }
    }
    for(int r=0;r<4;++r) {
        float value=simd_sum(sums[r]);
        if(!lane && first+r<p.N)out[selection*p.N+first+r]=value*table.globals[expert][first+r];
    }
}

kernel void matmul_selected_nvfp4_f32(constant Nvfp4ExpertWeights& table [[buffer(0)]],
    device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],device const int* slots [[buffer(4)]],
    constant Nvfp4SelectedParams& p [[buffer(7)]],
    uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    nvfp4_selected_impl<false>(table,x,ids,out,slots,p,pos,lane,sg);
}
kernel void matmul_selected_nvfp4_adaptive_f32(constant Nvfp4ExpertWeights& table [[buffer(0)]],
 device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],device float* out [[buffer(3)]],
 device const int* slots [[buffer(4)]],device atomic_uint* flags [[buffer(5)]],
 constant Nvfp4SelectedParams& p [[buffer(7)]],uint2 pos [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
 uint tid [[thread_index_in_threadgroup]],uint2 threads [[threads_per_threadgroup]]) {
 uint count=threads.x;
 int expert=ids[pos.y];
 threadgroup uint validation[5];
 // One owner per sorted expert; only its first output tile scans the scales.
 if(pos.x==0 && (pos.y==0 || ids[pos.y-1]!=expert)) {
  if(!tid)validation[4]=atomic_load_explicit(flags+expert,memory_order_relaxed)==0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(validation[4]) {
   ulong size=ulong(p.N)*(p.K/16);uint invalid=0;
   for(ulong i=tid;i<size;i+=count){uint code=table.scales[expert][i];invalid|=uint(uchar(code-8u)>118u);}
   invalid=simd_or(invalid);if(!lane)validation[sg]=invalid;
   threadgroup_barrier(mem_flags::mem_threadgroup);
   if(!tid){uint bad=0;for(uint i=0;i<count/32;++i)bad|=validation[i];atomic_store_explicit(flags+expert,bad?2u:1u,memory_order_relaxed);}
  }
 }
 uint state=0;if(!lane)state=atomic_load_explicit(flags+expert,memory_order_relaxed);
 state=simd_shuffle(state,0); // Both SIMD reductions require a lane-uniform branch.
 if(state==1)nvfp4_selected_impl<true>(table,x,ids,out,slots,p,pos,lane,sg);
 else nvfp4_selected_impl<false>(table,x,ids,out,slots,p,pos,lane,sg);
}
// Four output rows share each activation vector load. Decode eight packed
// values per lane, and apply each block scale once to the partial dot product.
// Supports the package's four-row interleave without repacking weights.
kernel void matmul_nvfp4_qmv4_f32(device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
    device const float* globals [[buffer(3)]], device float* out [[buffer(4)]],
    constant Nvfp4MatmulParams& p [[buffer(7)]],
    uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int first=pos.x*4,t=pos.y,groups=p.K/16;
    float sums[4]={0,0,0,0};
    for(int k=int(lane)*8;k<p.K;k+=256) {
        float4 a=*((device const float4*)(x+t*p.a_row_stride+k));
        float4 b=*((device const float4*)(x+t*p.a_row_stride+k+4));
        for(int r=0;r<4;++r) {
            int row=first+r;
            if(row>=p.N)continue;
            ulong at=p.pair_packed?((ulong(row/4)*groups+k/16)*32+(row%4)*8+(k%16)/2):ulong(row)*(p.K/2)+k/2;
            uchar4 bytes=*((device const uchar4*)(w+at));
            float dot=0;
            for(int j=0;j<8;++j) {
                uchar code=(bytes[j/2]>>((j&1)*4))&15;
                float v=decode_e2m1(code);
                dot+=(j<4?a[j]:b[j-4])*v;
            }
            sums[r]+=dot*decode_e4m3(scales[row*groups+k/16]);
        }
    }
    for(int r=0;r<4;++r) {
        float result=simd_sum(sums[r]);
        if(lane==0 && first+r<p.N)
            out[t*p.c_row_stride+first+r]=result*globals[first+r];
    }
}

// Reference NVFP4 GEMM: native codes/scales remain compressed in device buffers.
kernel void matmul_nvfp4_f32(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]], device const float* globals [[buffer(3)]],
    device float* out [[buffer(4)]], constant Nvfp4MatmulParams& p [[buffer(7)]],
    uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int row=pos.x,t=pos.y;float sum=0; int groups=p.K/16;
    for(int k=lane;k<p.K;k+=32) {
        int g=k/16;
        ulong at=p.pair_packed?((ulong(row/4)*groups+g)*32+(row%4)*8+(k%16)/2):ulong(row)*(p.K/2)+k/2;
        uchar code=(w[at]>>((k&1)*4))&15;
        float v=decode_e2m1(code);
        sum+=x[t*p.a_row_stride+k]*v*decode_e4m3(scales[row*groups+g]);
    }
    float value=simd_sum(sum)*globals[row];
    if(!lane)out[t*p.c_row_stride+row]=value;
}

// Row-major packages may place FP32 globals directly after an odd number of
// scale bytes. Bind the scale allocation as bytes and reconstruct each global
// without a misaligned float pointer or a per-dispatch weight copy.
kernel void matmul_nvfp4_unaligned_f32(device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],device const uchar* scales [[buffer(2)]],
    device const uchar* scale_storage [[buffer(3)]],device float* out [[buffer(4)]],
    constant Nvfp4MatmulParams& p [[buffer(7)]],uint2 pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row=pos.x,t=pos.y,groups=p.K/16;float sum=0;
    for(int k=lane;k<p.K;k+=32) {
        int g=k/16;
        ulong at=p.pair_packed?((ulong(row/4)*groups+g)*32+(row%4)*8+(k%16)/2):ulong(row)*(p.K/2)+k/2;
        uchar code=(w[at]>>((k&1)*4))&15;float v=decode_e2m1(code);
        sum+=x[t*p.a_row_stride+k]*v*decode_e4m3(scales[row*groups+g]);
    }
    float value=simd_sum(sum);
    if(!lane) {
        ulong at=ulong(p.N)*groups+ulong(row)*4;
        uint bits=uint(scale_storage[at]) | (uint(scale_storage[at+1])<<8) |
            (uint(scale_storage[at+2])<<16) | (uint(scale_storage[at+3])<<24);
        out[t*p.c_row_stride+row]=value*as_type<float>(bits);
    }
}

// Classify immutable resident down scales once; the host reads these flags
// after command completion and keeps the steady-state reduction unchanged.
kernel void nvfp4_validate_scale_class(constant Nvfp4ExpertWeights& table [[buffer(0)]],
 device uint* flags [[buffer(5)]],constant uint2& shape [[buffer(7)]],
 uint expert [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
 const uint lane=tid&31,sg=tid>>5;const ulong count=ulong(shape.x)*shape.y;
 uint invalid=0;for(ulong i=tid;i<count;i+=128){uint code=table.scales[expert][i];invalid|=uint(uchar(code-8u)>118u);}
 invalid=simd_or(invalid);threadgroup uint partial[4];if(!lane)partial[sg]=invalid;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(!tid)flags[expert]=(partial[0]|partial[1]|partial[2]|partial[3])?2u:1u;
}
