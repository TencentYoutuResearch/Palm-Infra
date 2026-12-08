import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _routed_swiglu(gate, up, weights, output, rows: tl.constexpr, columns: tl.constexpr,
                  gate_stride: tl.constexpr, up_stride: tl.constexpr, weight_stride: tl.constexpr,
                  limit: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row = index // columns
    column = index % columns
    valid = row < rows
    g = tl.load(gate + row * gate_stride + column, valid, 0).to(tl.float32)
    u = tl.load(up + row * up_stride + column, valid, 0).to(tl.float32)
    w = tl.load(weights + row * weight_stride, valid, 0)
    g = tl.minimum(g, limit, propagate_nan=tl.PropagateNan.ALL)
    u = tl.clamp(u, -limit, limit, propagate_nan=tl.PropagateNan.ALL)
    silu = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    tl.store(output + index, (silu * u) * w, valid)


def routed_swiglu(gate, up, weights, limit):
    """Apply FP32 SwiGLU and route scaling, then round once for the down projection."""
    rows, columns = gate.shape
    output = torch.empty((rows, columns), device=gate.device, dtype=torch.bfloat16)
    block = 256
    _routed_swiglu[(triton.cdiv(rows * columns, block),)](
        gate, up, weights, output, rows, columns, gate.stride(0), up.stride(0),
        weights.stride(0), limit, block, enable_fp_fusion=False)
    return output
