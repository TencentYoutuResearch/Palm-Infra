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

inline float nvfp4_reduce_scale(half value){return float(value);}
inline float nvfp4_reduce_scale(uchar value){return decode_e4m3(value);}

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
        float scale=NormalScales?as_type<float>(0x3c000000u+(uint(sc[g])<<20)):nvfp4_reduce_scale(sc[g]);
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
kernel void nvfp4_selected_reduce_raw_scales_bf16(constant Nvfp4ExpertWeights& table [[buffer(0)]],
    device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],constant Nvfp4SelectedParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
    ushort selection [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[16];
    nvfp4_reduce_impl<Nvfp4ExpertWeights,false>(table,x,ids,out,p,partials,row,tid,selection,lane);
}
kernel void nvfp4_selected_reduce_normal_scales_bf16(constant Nvfp4ExpertWeights& table [[buffer(0)]],
    device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],constant Nvfp4SelectedParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
    ushort selection [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[16];
    nvfp4_reduce_impl<Nvfp4ExpertWeights,true>(table,x,ids,out,p,partials,row,tid,selection,lane);
}
// Decode both E2M1 nibbles with one 32-bit lookup. All values, including
// signed zeros, are exactly representable as half; FP32 dot order is unchanged.
constant uint nvfp4_pair_bits[256]={
    0x00000000u, 0x00003800u, 0x00003c00u, 0x00003e00u, 0x00004000u, 0x00004200u, 0x00004400u, 0x00004600u,
    0x00008000u, 0x0000b800u, 0x0000bc00u, 0x0000be00u, 0x0000c000u, 0x0000c200u, 0x0000c400u, 0x0000c600u,
    0x38000000u, 0x38003800u, 0x38003c00u, 0x38003e00u, 0x38004000u, 0x38004200u, 0x38004400u, 0x38004600u,
    0x38008000u, 0x3800b800u, 0x3800bc00u, 0x3800be00u, 0x3800c000u, 0x3800c200u, 0x3800c400u, 0x3800c600u,
    0x3c000000u, 0x3c003800u, 0x3c003c00u, 0x3c003e00u, 0x3c004000u, 0x3c004200u, 0x3c004400u, 0x3c004600u,
    0x3c008000u, 0x3c00b800u, 0x3c00bc00u, 0x3c00be00u, 0x3c00c000u, 0x3c00c200u, 0x3c00c400u, 0x3c00c600u,
    0x3e000000u, 0x3e003800u, 0x3e003c00u, 0x3e003e00u, 0x3e004000u, 0x3e004200u, 0x3e004400u, 0x3e004600u,
    0x3e008000u, 0x3e00b800u, 0x3e00bc00u, 0x3e00be00u, 0x3e00c000u, 0x3e00c200u, 0x3e00c400u, 0x3e00c600u,
    0x40000000u, 0x40003800u, 0x40003c00u, 0x40003e00u, 0x40004000u, 0x40004200u, 0x40004400u, 0x40004600u,
    0x40008000u, 0x4000b800u, 0x4000bc00u, 0x4000be00u, 0x4000c000u, 0x4000c200u, 0x4000c400u, 0x4000c600u,
    0x42000000u, 0x42003800u, 0x42003c00u, 0x42003e00u, 0x42004000u, 0x42004200u, 0x42004400u, 0x42004600u,
    0x42008000u, 0x4200b800u, 0x4200bc00u, 0x4200be00u, 0x4200c000u, 0x4200c200u, 0x4200c400u, 0x4200c600u,
    0x44000000u, 0x44003800u, 0x44003c00u, 0x44003e00u, 0x44004000u, 0x44004200u, 0x44004400u, 0x44004600u,
    0x44008000u, 0x4400b800u, 0x4400bc00u, 0x4400be00u, 0x4400c000u, 0x4400c200u, 0x4400c400u, 0x4400c600u,
    0x46000000u, 0x46003800u, 0x46003c00u, 0x46003e00u, 0x46004000u, 0x46004200u, 0x46004400u, 0x46004600u,
    0x46008000u, 0x4600b800u, 0x4600bc00u, 0x4600be00u, 0x4600c000u, 0x4600c200u, 0x4600c400u, 0x4600c600u,
    0x80000000u, 0x80003800u, 0x80003c00u, 0x80003e00u, 0x80004000u, 0x80004200u, 0x80004400u, 0x80004600u,
    0x80008000u, 0x8000b800u, 0x8000bc00u, 0x8000be00u, 0x8000c000u, 0x8000c200u, 0x8000c400u, 0x8000c600u,
    0xb8000000u, 0xb8003800u, 0xb8003c00u, 0xb8003e00u, 0xb8004000u, 0xb8004200u, 0xb8004400u, 0xb8004600u,
    0xb8008000u, 0xb800b800u, 0xb800bc00u, 0xb800be00u, 0xb800c000u, 0xb800c200u, 0xb800c400u, 0xb800c600u,
    0xbc000000u, 0xbc003800u, 0xbc003c00u, 0xbc003e00u, 0xbc004000u, 0xbc004200u, 0xbc004400u, 0xbc004600u,
    0xbc008000u, 0xbc00b800u, 0xbc00bc00u, 0xbc00be00u, 0xbc00c000u, 0xbc00c200u, 0xbc00c400u, 0xbc00c600u,
    0xbe000000u, 0xbe003800u, 0xbe003c00u, 0xbe003e00u, 0xbe004000u, 0xbe004200u, 0xbe004400u, 0xbe004600u,
    0xbe008000u, 0xbe00b800u, 0xbe00bc00u, 0xbe00be00u, 0xbe00c000u, 0xbe00c200u, 0xbe00c400u, 0xbe00c600u,
    0xc0000000u, 0xc0003800u, 0xc0003c00u, 0xc0003e00u, 0xc0004000u, 0xc0004200u, 0xc0004400u, 0xc0004600u,
    0xc0008000u, 0xc000b800u, 0xc000bc00u, 0xc000be00u, 0xc000c000u, 0xc000c200u, 0xc000c400u, 0xc000c600u,
    0xc2000000u, 0xc2003800u, 0xc2003c00u, 0xc2003e00u, 0xc2004000u, 0xc2004200u, 0xc2004400u, 0xc2004600u,
    0xc2008000u, 0xc200b800u, 0xc200bc00u, 0xc200be00u, 0xc200c000u, 0xc200c200u, 0xc200c400u, 0xc200c600u,
    0xc4000000u, 0xc4003800u, 0xc4003c00u, 0xc4003e00u, 0xc4004000u, 0xc4004200u, 0xc4004400u, 0xc4004600u,
    0xc4008000u, 0xc400b800u, 0xc400bc00u, 0xc400be00u, 0xc400c000u, 0xc400c200u, 0xc400c400u, 0xc400c600u,
    0xc6000000u, 0xc6003800u, 0xc6003c00u, 0xc6003e00u, 0xc6004000u, 0xc6004200u, 0xc6004400u, 0xc6004600u,
    0xc6008000u, 0xc600b800u, 0xc600bc00u, 0xc600be00u, 0xc600c000u, 0xc600c200u, 0xc600c400u, 0xc600c600u
};

constant bool FC_NVFP4_FULL_ROWS [[function_constant(13)]];
constant bool FC_NVFP4_HAS_FULL_ROWS=is_function_constant_defined(FC_NVFP4_FULL_ROWS);
template<bool NormalScales,bool PairedRoutes>
inline void nvfp4_selected_vector_impl(constant Nvfp4ExpertWeights& table,device const float* x,
 device const int* ids,device float* out,device const int* slots,constant Nvfp4SelectedParams& p,
 uint2 pos,uint lane,uint sg,int partner) {
    const bool full_rows=FC_NVFP4_HAS_FULL_ROWS ? FC_NVFP4_FULL_ROWS : false;
    // Four independent SIMD groups cover sixteen rows per long-dot workgroup.
    // Each row keeps the original lane assignment and accumulation order.
    int first=(pos.x*4+sg)*4,selection=pos.y,expert=ids[selection],groups=p.K/16;
    device const uchar* w=table.codes[expert];
    device const uchar* scales=table.scales[expert];
    int input_row=p.gather_route_input?slots[selection]/p.input_repeat:selection/p.input_repeat;
    device const float* second_x=x;
    if constexpr(PairedRoutes) {
        int second_row=p.gather_route_input?slots[partner]/p.input_repeat:partner/p.input_repeat;
        second_x+=second_row*p.input_stride;
    }
    x+=input_row*p.input_stride;
    float sums[4]={0,0,0,0},second_sums[PairedRoutes?4:1]={0};
    // Four rows share a starting K address; advance by one 256-value slice.
    ulong at=p.pair_packed?((ulong(first/4)*groups+lane/2)*32+(lane%2)*4):ulong(first)*(p.K/2)+lane*4;
    const uint row_step=p.pair_packed?8:p.K/2;
    const uint k_step=p.pair_packed?512:128;
    const uint scale_base=first*groups+lane/2;
    for(int k=int(lane)*8,g=0;k<p.K;k+=256,at+=k_step,g+=16) {
        float4 a=*((device const float4*)(x+k));
        float4 b=*((device const float4*)(x+k+4));
        float4 c=float4(0),d=float4(0);
        if constexpr(PairedRoutes) {
            c=*((device const float4*)(second_x+k));
            d=*((device const float4*)(second_x+k+4));
        }
        for(int r=0;r<4;++r) {
            int row=first+r;if(!full_rows && row>=p.N)continue;
            uchar4 bytes=*((device const uchar4*)(w+at+r*row_step));float dot=0,second_dot=0;
            for(int j=0;j<4;++j) {
                float2 values=float2(as_type<half2>(nvfp4_pair_bits[bytes[j]]));
                dot+=(j<2?a[2*j]:b[2*j-4])*values.x;
                dot+=(j<2?a[2*j+1]:b[2*j-3])*values.y;
                if constexpr(PairedRoutes) {
                    second_dot+=(j<2?c[2*j]:d[2*j-4])*values.x;
                    second_dot+=(j<2?c[2*j+1]:d[2*j-3])*values.y;
                }
            }
            float scale=NormalScales?as_type<float>(0x3c000000u+(uint(scales[scale_base+r*groups+g])<<20)):decode_e4m3(scales[scale_base+r*groups+g]);
            sums[r]+=dot*scale;
            if constexpr(PairedRoutes)second_sums[r]+=second_dot*scale;
        }
    }
    for(int r=0;r<4;++r) {
        float value=simd_sum(sums[r]);
        if(!lane && (full_rows || first+r<p.N))out[selection*p.N+first+r]=value*table.globals[expert][first+r];
        if constexpr(PairedRoutes) {
            float second_value=simd_sum(second_sums[r]);
            if(!lane && (full_rows || first+r<p.N))out[partner*p.N+first+r]=second_value*table.globals[expert][first+r];
        }
    }
}

// A complete sorted four-route group shares packed weights and scale decoding.
template <bool NormalScales>
inline void
nvfp4_selected_four_routes_impl(constant Nvfp4ExpertWeights &table, device const float *x,
                                device const int *ids, device float *out, device const int *slots,
                                constant Nvfp4SelectedParams &p, uint2 pos, uint lane, uint sg) {
    const bool full_rows = FC_NVFP4_HAS_FULL_ROWS ? FC_NVFP4_FULL_ROWS : false;
    const int first = (pos.x * 4 + sg) * 4, selection = pos.y, expert = ids[selection];
    const int groups = p.K / 16;
    device const uchar *w = table.codes[expert];
    device const uchar *scales = table.scales[expert];
    const int4 route = p.gather_route_input
                           ? int4(slots[selection], slots[selection + 1], slots[selection + 2],
                                  slots[selection + 3])
                           : int4(selection, selection + 1, selection + 2, selection + 3);
    const int4 input_rows = route / p.input_repeat;
    device const float *x0 = x + input_rows.x * p.input_stride;
    device const float *x1 = x + input_rows.y * p.input_stride;
    device const float *x2 = x + input_rows.z * p.input_stride;
    device const float *x3 = x + input_rows.w * p.input_stride;
    float4 sums[4] = {float4(0), float4(0), float4(0), float4(0)};
    ulong at = p.pair_packed ? ((ulong(first / 4) * groups + lane / 2) * 32 + (lane % 2) * 4)
                             : ulong(first) * (p.K / 2) + lane * 4;
    const uint row_step = p.pair_packed ? 8 : p.K / 2;
    const uint k_step = p.pair_packed ? 512 : 128;
    const uint scale_base = first * groups + lane / 2;
    for (int k = int(lane) * 8, g = 0; k < p.K; k += 256, at += k_step, g += 16) {
        const float4 a0 = *((device const float4 *)(x0 + k)),
                     b0 = *((device const float4 *)(x0 + k + 4));
        const float4 a1 = *((device const float4 *)(x1 + k)),
                     b1 = *((device const float4 *)(x1 + k + 4));
        const float4 a2 = *((device const float4 *)(x2 + k)),
                     b2 = *((device const float4 *)(x2 + k + 4));
        const float4 a3 = *((device const float4 *)(x3 + k)),
                     b3 = *((device const float4 *)(x3 + k + 4));
        for (int r = 0; r < 4; ++r) {
            const int row = first + r;
            if (!full_rows && row >= p.N)
                continue;
            const uchar4 bytes = *((device const uchar4 *)(w + at + r * row_step));
            float4 dots = float4(0);
            for (int j = 0; j < 4; ++j) {
                const float2 values = float2(as_type<half2>(nvfp4_pair_bits[bytes[j]]));
                const float4 even =
                    j < 2 ? float4(a0[2 * j], a1[2 * j], a2[2 * j], a3[2 * j])
                          : float4(b0[2 * j - 4], b1[2 * j - 4], b2[2 * j - 4], b3[2 * j - 4]);
                const float4 odd =
                    j < 2 ? float4(a0[2 * j + 1], a1[2 * j + 1], a2[2 * j + 1], a3[2 * j + 1])
                          : float4(b0[2 * j - 3], b1[2 * j - 3], b2[2 * j - 3], b3[2 * j - 3]);
                dots += even * values.x;
                dots += odd * values.y;
            }
            const float scale =
                NormalScales ? as_type<float>(0x3c000000u +
                                              (uint(scales[scale_base + r * groups + g]) << 20))
                             : decode_e4m3(scales[scale_base + r * groups + g]);
            sums[r] += dots * scale;
        }
    }
    for (int r = 0; r < 4; ++r) {
        const float4 values = simd_sum(sums[r]);
        if (!lane && (full_rows || first + r < p.N)) {
            const float4 result = values * table.globals[expert][first + r];
            out[selection * p.N + first + r] = result.x;
            out[(selection + 1) * p.N + first + r] = result.y;
            out[(selection + 2) * p.N + first + r] = result.z;
            out[(selection + 3) * p.N + first + r] = result.w;
        }
    }
}

template<bool NormalScales>
inline void nvfp4_selected_impl(constant Nvfp4ExpertWeights& table,device const float* x,
 device const int* ids,device float* out,device const int* slots,constant Nvfp4SelectedParams& p,
 uint2 pos,uint lane,uint sg) {
    if(p.K<1024 && !p.vector_short_dots) {
        int selection=pos.y,expert=ids[selection],groups=p.K/16;
        device const uchar* w=table.codes[expert];
        device const uchar* scales=table.scales[expert];
        int input_row=p.gather_route_input?slots[selection]/p.input_repeat:selection/p.input_repeat;
        x+=input_row*p.input_stride;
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
    nvfp4_selected_vector_impl<NormalScales,false>(table,x,ids,out,slots,p,pos,lane,sg,0);
}

// Sorted routes let adjacent inputs share weight loads and E2M1/E4M3 decoding.
// Odd routes in a run are written by their partner; unpaired routes retain the
// same vector dot. No accumulation crosses route or SIMD boundaries.
template<bool NormalScales>
inline void nvfp4_selected_paired_impl(constant Nvfp4ExpertWeights& table,device const float* x,
 device const int* ids,device float* out,device const int* slots,constant Nvfp4SelectedParams& p,
 uint2 pos,uint lane,uint sg) {
    int selection=pos.y,expert=ids[selection],rank=0;
    // The bucket pass stores each route's ordinal within its expert group.
    if(!lane)rank=slots[p.selections+selection];
    rank=simd_shuffle(rank,0);
    if(rank&1)return;
    if ((rank&3)==0 && selection+3<p.selections && ids[selection+3]==expert) {
        nvfp4_selected_four_routes_impl<NormalScales>(table,x,ids,out,slots,p,pos,lane,sg);
        return;
    }
    // The first route of a quartet writes this otherwise-even partner too.
    if ((rank&3)==2 && selection+1<p.selections && ids[selection+1]==expert)return;
    int partner=selection+1;
    if(partner<p.selections && ids[partner]==expert)
        nvfp4_selected_vector_impl<NormalScales,true>(table,x,ids,out,slots,p,pos,lane,sg,partner);
    else nvfp4_selected_vector_impl<NormalScales,false>(table,x,ids,out,slots,p,pos,lane,sg,0);
}

kernel void matmul_selected_nvfp4_f32(constant Nvfp4ExpertWeights& table [[buffer(0)]],
    device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],device const int* slots [[buffer(4)]],
    constant Nvfp4SelectedParams& p [[buffer(7)]],
    uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    nvfp4_selected_impl<false>(table,x,ids,out,slots,p,pos,lane,sg);
}
inline bool nvfp4_selected_normal_scales(constant Nvfp4ExpertWeights& table,
 device const int* ids,device atomic_uint* flags,constant Nvfp4SelectedParams& p,
 uint2 pos,uint lane,uint sg,uint tid,uint count,threadgroup uint* validation) {
 int expert=ids[pos.y];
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
 return state==1;
}
kernel void matmul_selected_nvfp4_adaptive_f32(constant Nvfp4ExpertWeights& table [[buffer(0)]],
 device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],device float* out [[buffer(3)]],
 device const int* slots [[buffer(4)]],device atomic_uint* flags [[buffer(5)]],
 constant Nvfp4SelectedParams& p [[buffer(7)]],uint2 pos [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
 uint tid [[thread_index_in_threadgroup]],uint2 threads [[threads_per_threadgroup]]) {
 threadgroup uint validation[5];
 bool normal=nvfp4_selected_normal_scales(table,ids,flags,p,pos,lane,sg,tid,threads.x,validation);
 if(normal)nvfp4_selected_impl<true>(table,x,ids,out,slots,p,pos,lane,sg);
 else nvfp4_selected_impl<false>(table,x,ids,out,slots,p,pos,lane,sg);
}
kernel void matmul_selected_nvfp4_paired_routes_f32(constant Nvfp4ExpertWeights& table [[buffer(0)]],
    device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],device const int* slots [[buffer(4)]],
    constant Nvfp4SelectedParams& p [[buffer(7)]],
    uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    nvfp4_selected_paired_impl<false>(table,x,ids,out,slots,p,pos,lane,sg);
}
kernel void matmul_selected_nvfp4_paired_routes_adaptive_f32(constant Nvfp4ExpertWeights& table [[buffer(0)]],
 device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],device float* out [[buffer(3)]],
 device const int* slots [[buffer(4)]],device atomic_uint* flags [[buffer(5)]],
 constant Nvfp4SelectedParams& p [[buffer(7)]],uint2 pos [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
 uint tid [[thread_index_in_threadgroup]],uint2 threads [[threads_per_threadgroup]]) {
 threadgroup uint validation[5];
 bool normal=nvfp4_selected_normal_scales(table,ids,flags,p,pos,lane,sg,tid,threads.x,validation);
 if(normal)nvfp4_selected_paired_impl<true>(table,x,ids,out,slots,p,pos,lane,sg);
 else nvfp4_selected_paired_impl<false>(table,x,ids,out,slots,p,pos,lane,sg);
}
kernel void matmul_selected_nvfp4_grouped_routes_f32(constant Nvfp4ExpertWeights& table [[buffer(0)]],
    device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],device const int* slots [[buffer(4)]],
    device const int* owners [[buffer(6)]],constant Nvfp4SelectedParams& p [[buffer(7)]],
    uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    pos.y=uint(owners[pos.y]);
    nvfp4_selected_paired_impl<false>(table,x,ids,out,slots,p,pos,lane,sg);
}
kernel void matmul_selected_nvfp4_grouped_routes_adaptive_f32(constant Nvfp4ExpertWeights& table [[buffer(0)]],
 device const float* x [[buffer(1)]],device const int* ids [[buffer(2)]],device float* out [[buffer(3)]],
 device const int* slots [[buffer(4)]],device atomic_uint* flags [[buffer(5)]],
 device const int* owners [[buffer(6)]],constant Nvfp4SelectedParams& p [[buffer(7)]],uint2 pos [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
 uint tid [[thread_index_in_threadgroup]],uint2 threads [[threads_per_threadgroup]]) {
 pos.y=uint(owners[pos.y]);
 threadgroup uint validation[5];
 bool normal=nvfp4_selected_normal_scales(table,ids,flags,p,pos,lane,sg,tid,threads.x,validation);
 if(normal)nvfp4_selected_paired_impl<true>(table,x,ids,out,slots,p,pos,lane,sg);
 else nvfp4_selected_paired_impl<false>(table,x,ids,out,slots,p,pos,lane,sg);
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
