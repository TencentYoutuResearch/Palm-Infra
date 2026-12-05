#include <metal_stdlib>
#include "metal_common.h"
#include "numeric.h"

using namespace metal;

// Flat indexing is enabled only after the host proves each tensor's layout.
inline uint3 binary_indices(constant EwiseParams& p, uint gid) {
    if (p.index_flags & EWISE_FLAT) {
        return uint3(p.a_offset + ((p.index_flags & EWISE_SCALAR_A) ? 0 : gid),
                     p.b_offset + ((p.index_flags & EWISE_SCALAR_B) ? 0 : gid),
                     p.out_offset + gid);
    }
    uint q = gid;
    uint i0 = q % uint(p.shape[0]); q /= uint(p.shape[0]);
    uint i1 = q % uint(p.shape[1]); q /= uint(p.shape[1]);
    uint i2 = q % uint(p.shape[2]); uint i3 = q / uint(p.shape[2]);
    return uint3(
        p.a_offset + i0*uint(p.a_stride[0]) + i1*uint(p.a_stride[1]) +
            i2*uint(p.a_stride[2]) + i3*uint(p.a_stride[3]),
        p.b_offset + i0*uint(p.b_stride[0]) + i1*uint(p.b_stride[1]) +
            i2*uint(p.b_stride[2]) + i3*uint(p.b_stride[3]),
        p.out_offset + i0*uint(p.out_stride[0]) + i1*uint(p.out_stride[1]) +
            i2*uint(p.out_stride[2]) + i3*uint(p.out_stride[3]));
}

// ---------------------------------------------------------------------------
// Elementwise add with scalar or four-dimensional broadcasting.
// ---------------------------------------------------------------------------
kernel void add_f32(
    device const float*   A      [[buffer(0)]],
    device const float*   B      [[buffer(1)]],
    device float*         O      [[buffer(2)]],
    constant EwiseParams& p      [[buffer(3)]],
    uint  gid                    [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    const uint3 indices = binary_indices(p, gid);
    O[indices.z] = A[indices.x] + B[indices.y];
}

// Elementwise multiply with scalar or four-dimensional broadcasting.
kernel void mul_f32(
    device const float*   A      [[buffer(0)]],
    device const float*   B      [[buffer(1)]],
    device float*         O      [[buffer(2)]],
    constant EwiseParams& p      [[buffer(3)]],
    uint  gid                    [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    const uint3 indices = binary_indices(p, gid);
    O[indices.z] = A[indices.x] * B[indices.y];
}

// Fused output gate: value * sigmoid(gate).
kernel void sigmoid_mul_f32(
    device const float*   VALUE  [[buffer(0)]],
    device const float*   GATE   [[buffer(1)]],
    device float*         O      [[buffer(2)]],
    constant EwiseParams& p      [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    const uint3 indices = binary_indices(p, gid);
    const float gate = GATE[indices.y];
    O[indices.z] = VALUE[indices.x] / (1.0f + exp(-gate));
}

// SILU: x * sigmoid(x) (contiguous).
kernel void silu_f32(
    device const float*   X      [[buffer(0)]],
    device float*         O      [[buffer(2)]],
    constant EwiseParams& p      [[buffer(3)]],
    uint  gid                    [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    float v = X[p.a_offset + gid];
    O[p.out_offset + gid] = v / (1.0f + exp(-v));
}

// SIGMOID: 1 / (1 + exp(-x)) (contiguous).
kernel void sigmoid_f32(
    device const float*   X      [[buffer(0)]],
    device float*         O      [[buffer(2)]],
    constant EwiseParams& p      [[buffer(3)]],
    uint  gid                    [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    float v = X[p.a_offset + gid];
    O[p.out_offset + gid] = 1.0f / (1.0f + exp(-v));
}

kernel void gelu_f32(
    device const float* X [[buffer(0)]], device float* O [[buffer(2)]],
    constant EwiseParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    uint col = gid % (uint)p.shape0, row = gid / (uint)p.shape0;
    float v = X[p.a_offset + row * (uint)p.a_row_stride + col];
    float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    O[p.out_offset + row * (uint)p.out_row_stride + col] =
        0.5f * v * (1.0f + precise::tanh(inner));
}

kernel void tanh_f32(
    device const float* X [[buffer(0)]], device float* O [[buffer(2)]],
    constant EwiseParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    uint col = gid % (uint)p.shape0, row = gid / (uint)p.shape0;
    float v = X[p.a_offset + row * (uint)p.a_row_stride + col];
    O[p.out_offset + row * (uint)p.out_row_stride + col] = precise::tanh(v);
}

kernel void exp_f32(
    device const float* X [[buffer(0)]], device float* O [[buffer(2)]],
    constant EwiseParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    uint col = gid % (uint)p.shape0, row = gid / (uint)p.shape0;
    float v = X[p.a_offset + row * (uint)p.a_row_stride + col];
    O[p.out_offset + row * (uint)p.out_row_stride + col] = precise::exp(v);
}

kernel void softplus_f32(
    device const float* X [[buffer(0)]], device float* O [[buffer(2)]],
    constant EwiseParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    uint col = gid % (uint)p.shape0, row = gid / (uint)p.shape0;
    float v = X[p.a_offset + row * (uint)p.a_row_stride + col];
    float y = v > 20.0f ? v :
              (v < -20.0f ? precise::exp(v) :
                            precise::log(1.0f + precise::exp(v)));
    O[p.out_offset + row * (uint)p.out_row_stride + col] = y;
}

// Fused SwiGLU: reads gate/up halves from a single merged [2I, rows] buffer
// (gate = row[0..I), up = row[I..2I)), writes dense out[row*I + i] =
// silu(gate[i]) * up[i]. Splits internally with the merged row stride so it does
// NOT depend on stride-aware slice views (the dense mul_f32/silu_f32 can't handle
// those). grid = p.n (1D).
kernel void swiglu_f32(
    device const float*   M      [[buffer(0)]],
    device float*         O      [[buffer(2)]],
    constant SwigluParams& p     [[buffer(3)]],
    uint  gid                    [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    int I = p.I;
    int row = int(gid) / I;
    int i   = int(gid) % I;
    uint base = p.merged_offset + (uint)row * (uint)p.merged_row_stride;
    float g = M[base + (uint)i];
    float u = M[base + (uint)(I + i)];
    O[p.out_offset + gid] = (g / (1.0f + exp(-g))) * u;
}

kernel void gr_reduce_f32(device const float* x [[buffer(0)]], device const float* g [[buffer(1)]],
    device float* o [[buffer(2)]], constant GatedResidualParams& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i >= uint(p.rows*p.hidden)) return;
    int t=i/p.hidden, d=i%p.hidden; float sum=0;
    for(int s=0;s<p.streams;++s) sum+=x[t*p.x_row_stride+s*p.hidden+d]*g[t*p.residual_row_stride+s*p.hidden+d];
    o[t*p.out_row_stride+d]=round_bf16(sum/float(p.streams));
}
kernel void gr_inject_f32(device const float* b [[buffer(0)]], device const float* r [[buffer(1)]],
    device const float* g [[buffer(2)]], device float* o [[buffer(3)]],
    constant GatedResidualParams& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if(i>=uint(p.rows*(p.hidden*p.streams)))return;
    int t=i/(p.hidden*p.streams), d=i%(p.hidden*p.streams);
    o[t*p.out_row_stride+d]=round_bf16(r[t*p.residual_row_stride+d]+g[t*p.gate_row_stride+d/p.hidden]*b[t*p.x_row_stride+d%p.hidden]);
}

// Generic sigmoid gate plus ordered gated-residual reduction. Preserve the
// intermediate gate's FP32 value and the established BF16 output boundary.
kernel void gr_reduce_sigmoid_f32(device const float* x [[buffer(0)]],
    device const float* logits [[buffer(1)]],device float* o [[buffer(2)]],
    constant GatedResidualParams& p [[buffer(7)]],uint i [[thread_position_in_grid]]) {
    if(i>=uint(p.rows*p.hidden))return;
    int t=i/p.hidden,d=i%p.hidden;float sum=0;
    for(int s=0;s<p.streams;++s) {
        float gate=1.0f/(1.0f+exp(-logits[t*p.residual_row_stride+s*p.hidden+d]));
        sum+=x[t*p.x_row_stride+s*p.hidden+d]*gate;
    }
    o[t*p.out_row_stride+d]=round_bf16(sum/float(p.streams));
}

kernel void mul_activation_f32(device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],device float* O [[buffer(2)]],
    constant EwiseParams& p [[buffer(3)]],constant uint& silu [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if(gid>=uint(p.n))return;
    uint3 indices=binary_indices(p,gid);
    float value=A[indices.x]*B[indices.y];
    O[indices.z]=(silu?value:1.0f)/(1.0f+exp(-value));
}

kernel void mul_activation_scale_f32(device const float* A [[buffer(0)]],
 device const float* B [[buffer(1)]],device float* O [[buffer(2)]],
 constant EwiseParams& p [[buffer(3)]],constant uint& silu [[buffer(4)]],
 device const float* scale [[buffer(5)]],uint gid [[thread_position_in_grid]]) {
 #pragma clang fp reassociate(off) contract(off)
 if(gid>=uint(p.n))return;
 uint3 indices=binary_indices(p,gid);
 float value=A[indices.x]*B[indices.y];
 float activated=fast::divide(silu?value:1.0f,1.0f+fast::exp(-value));
 O[indices.z]=activated*scale[0];
}
