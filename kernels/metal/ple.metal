#include <metal_stdlib>
#include "metal_common.h"
#include "numeric.h"
using namespace metal;

kernel void ple_gate_f32(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]], device float* o [[buffer(3)]], constant PleGateParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int t=row/p.streams,s=row%p.streams; float dot=0;
    for(int d=lane;d<p.hidden;d+=32)dot+=q[t*p.q_row_stride+s*p.hidden+d]*k[t*p.k_row_stride+s*p.hidden+d];
    float score=simd_sum(dot)/sqrt(float(p.hidden));
    score=(score<0?-1.0f:1.0f)*sqrt(max(abs(score),1e-6f));
    float gate=1.0f/(1.0f+exp(-score));
    for(int d=lane;d<p.hidden;d+=32)o[t*p.out_row_stride+s*p.hidden+d]=gate*v[t*p.v_row_stride+d];
}
kernel void ple_dilated_conv_f32(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device float* state [[buffer(2)]], device float* o [[buffer(3)]],
    constant PleConvParams& p [[buffer(7)]], uint c [[thread_position_in_grid]]) {
    if(c>=uint(p.channels))return;
    int history=(p.kernel_size-1)*p.dilation;
    for(int t=0;t<p.tokens;++t) {
        float sum=0;
        if(t<p.real_tokens)for(int tap=0;tap<p.kernel_size;++tap) {
            int j=t+tap*p.dilation;
            float v=j<history?state[c*history+j]:x[(j-history)*p.x_row_stride+c];
            sum+=v*w[c*p.kernel_size+tap];
        }
        o[t*p.out_row_stride+c]=t<p.real_tokens?sum/(1.0f+exp(-sum)):0;
    }
    for(int j=0;j<history;++j) {
        int src=p.real_tokens+j;
        state[c*history+j]=src<history?state[c*history+src]:x[(src-history)*p.x_row_stride+c];
    }
}
inline ulong ple_splitmix(ulong z) {
    z+=0x9e3779b97f4a7c15ul; z=(z^(z>>30))*0xbf58476d1ce4e5b9ul;
    z=(z^(z>>27))*0x94d049bb133111ebul; return z^(z>>31);
}
// Hash work is independent once the incoming history is known. All threads
// finish reading it before one owner advances the persistent history.
kernel void ple_hash_indices(device const int* ids [[buffer(0)]], device int* hist [[buffer(1)]],
    device const int* sizes [[buffer(2)]], device const int* offsets [[buffer(3)]],
    device int* out [[buffer(4)]], constant PleLookupParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint workers [[threads_per_threadgroup]]) {
    int n=p.ngram_size,heads=(n-1)*p.heads_per_ngram;
    bool initialized=hist[n-1]!=0;
    ulong seed=ulong(as_type<uint>(p.seed_low))|(ulong(as_type<uint>(p.seed_high))<<32);
    ulong half_range=(0x7ffffffffffffffful/ulong(p.vocab_size))/2;
    threadgroup ulong multipliers[8];
    for(int j=int(tid);j<n;j+=workers)
        multipliers[j]=2*(ple_splitmix(seed+ulong(p.layer_index)*10007+
            0x9e3779b97f4a7c15ul*ulong(j+1))%half_range)+1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int index=int(tid);index<p.real_tokens*heads;index+=workers) {
        int t=index/heads,head=index%heads,order=head/p.heads_per_ngram+1;
        ulong mixed=0;bool reset=false;
        for(int j=0;j<=order;++j) {
            int previous=t-j;
            int value=j==0?ids[t]:(previous>=0?ids[previous]:
                (initialized?hist[n-1+previous]:p.eos_token_id));
            if(j) {
                // Keep supplied history verbatim; only this chunk can reset it.
                if(previous>=0)reset=reset || value==p.eos_token_id;
                if(reset)value=p.eos_token_id;
            }
            mixed^=ulong(long(value))*multipliers[j];
        }
        long rem=as_type<long>(mixed)%long(sizes[head]);
        out[index]=int(rem<0?rem+sizes[head]:rem)+offsets[head];
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    if(tid)return;
    if(!initialized) {for(int i=0;i<n-1;++i)hist[i]=p.eos_token_id;hist[n-1]=1;}
    for(int t=0;t<p.real_tokens;++t) {
        if(ids[t]==p.eos_token_id)for(int j=0;j<n-1;++j)hist[j]=p.eos_token_id;
        else {for(int j=0;j<n-2;++j)hist[j]=hist[j+1];hist[n-2]=ids[t];}
    }
}
kernel void ple_decode_rows(device const uchar* rows [[buffer(0)]], device float* out [[buffer(1)]],
    constant PleLookupParams& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if(i>=uint(p.tokens*(p.ngram_size-1)*p.heads_per_ngram*p.row_dim))return;
    if(i>=uint(p.real_tokens*(p.ngram_size-1)*p.heads_per_ngram*p.row_dim)){out[i]=0;return;}
    if(p.table_bf16)out[i]=as_type<float>(uint(rows[2*i]|(ushort(rows[2*i+1])<<8))<<16);
    else out[i]=decode_e4m3(rows[i])*p.table_scale;
}
