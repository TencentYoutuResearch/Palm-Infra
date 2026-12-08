from functools import lru_cache

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F

from draft_moe import _gather_quantized_rows, combine_routes


_FP8 = "float8_e4m3"
_FP4 = "float4_e2m1fn"
_SCALE = "float8_e8m0fnu"
_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
}


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _grouped_projection(n, k, guarded):
    routes = T.symbolic("routes")
    experts = T.symbolic("experts")
    block_m, block_n, block_k = 32, 128, 32

    @T.macro
    def project_expert(activations, act_scales, weight_addresses, scale_addresses, output, tile, expert, first, end):
        weight = T.make_tensor_from_addr(weight_addresses[expert], (n, k), _FP4)
        scales = T.make_tensor_from_addr(scale_addresses[expert], (n, k // block_k), _SCALE)
        a = T.alloc_shared((block_m, block_k), _FP8)
        packed_b = T.alloc_shared((block_n, block_k), _FP4)
        b = T.alloc_shared((block_n, block_k), _FP8)
        rounded = T.alloc_shared((block_m, block_n), "bfloat16")
        dot = T.alloc_fragment((block_m, block_n), "float32")
        total = T.alloc_fragment((block_m, block_n), "float32")
        a_scale = T.alloc_fragment((block_m,), "float32")
        b_scale = T.alloc_fragment((block_n,), "float32")
        T.clear(dot)
        T.clear(total)
        # Match the reference: one FP8 dot per 32 columns, then apply
        # activation scale, weight scale, and accumulate in FP32.
        for group in T.Pipelined(k // block_k, num_stages=2):
            for i, j in T.Parallel(block_m, block_k):
                a[i, j] = T.if_then_else(first + i < end,
                                        activations[first + i, group * block_k + j], T.cast(0, _FP8))
            T.copy(weight[tile * block_n, group * block_k], packed_b)
            for i, j in T.Parallel(block_n, block_k):
                b[i, j] = T.Cast(_FP8, T.Cast("float32", packed_b[i, j]))
            for i in T.Parallel(block_n):
                b_scale[i] = T.Cast("float32", scales[tile * block_n + i, group])
            for i in T.Parallel(block_m):
                a_scale[i] = T.if_then_else(first + i < end,
                                             T.Cast("float32", act_scales[first + i, group]),
                                             T.cast(0, "float32"))
            T.gemm(a, b, dot, transpose_B=True)
            for i, j in T.Parallel(block_m, block_n):
                total[i, j] += dot[i, j] * a_scale[i] * b_scale[j]
            T.clear(dot)
        T.copy(total, rounded)
        for i, j in T.Parallel(block_m, block_n):
            if first + i < end and tile * block_n + j < n:
                output[first + i, tile * block_n + j] = rounded[i, j]

    @T.prim_func
    def project(
        activations: T.Tensor[(routes, k), _FP8],
        act_scales: T.Tensor[(routes, k // block_k), _SCALE],
        weight_addresses: T.Tensor[(experts,), T.int64],
        scale_addresses: T.Tensor[(experts,), T.int64],
        offsets: T.Tensor[(experts + 1,), T.int32],
        output: T.Tensor[(routes, n), "bfloat16"],
    ):
        with T.Kernel(T.ceildiv(n, block_n), experts, threads=128) as (tile, expert):
            first = offsets[expert]
            end = offsets[expert + 1]
            if guarded:
                if first < end:
                    if weight_addresses[expert] != 0 and scale_addresses[expert] != 0:
                        project_expert(activations, act_scales, weight_addresses, scale_addresses, output, tile, expert, first, end)
                    else:
                        for i, j in T.Parallel(block_m, block_n):
                            if first + i < end and tile * block_n + j < n:
                                output[first + i, tile * block_n + j] = 0
            else:
                project_expert(activations, act_scales, weight_addresses, scale_addresses, output, tile, expert, first, end)

    return project


@lru_cache(maxsize=8)
def _projection(output_width, input_width, guarded=False):
    return _grouped_projection(output_width, input_width, guarded)


def _project(codes, act_scales, packed, offsets):
    output_width = packed[0].size(0)
    pointers = torch.tensor([[weight.data_ptr() for weight in packed],
                             [weight.scale.data_ptr() for weight in packed]],
                            dtype=torch.int64, device="cpu").to(codes.device)
    return project_grouped(codes, act_scales, pointers[0], pointers[1], offsets, output_width)


def project_grouped(codes, act_scales, weights, factors, offsets, output_width, guarded=False):
    output = torch.empty((codes.size(0), output_width), dtype=torch.bfloat16, device=codes.device)
    _projection(output_width, codes.size(1), guarded)(codes, act_scales, weights, factors, offsets, output)
    return output


def expert_swiglu(model, gate, up, weights, limit):
    if model.draft_swiglu is not None:
        return model.draft_swiglu(gate, up, weights, limit)
    return (F.silu(gate.float().clamp_max(limit)) * up.float().clamp(-limit, limit) * weights).bfloat16()


def dispatch_grouped_experts(layer, official, model, x, weights, groups, route_map):
    codes, scales = official.act_quant(x, 32, official.scale_fmt, official.scale_dtype)
    rows, slots = route_map.unbind(dim=1)
    offsets = [0]
    order = [[] for _ in range(x.size(0))]
    gate_weights, down_weights = [], []
    for expert, group in groups:
        gate, down = layer.experts[expert].draft_packed_weights()
        gate_weights.append(gate)
        down_weights.append(down)
        for route, (row, _) in enumerate(group, offsets[-1]):
            order[row].append(route)
        offsets.append(offsets[-1] + len(group))
    offsets = torch.tensor(offsets, dtype=torch.int32, device="cpu").to(x.device)
    gate_up = _project(_gather_quantized_rows(codes, rows), _gather_quantized_rows(scales, rows),
                       gate_weights, offsets)
    gate, up = gate_up.chunk(2, dim=-1)
    route_weights = weights[rows, slots, None]
    limit = layer.experts[groups[0][0]].swiglu_limit
    mid = expert_swiglu(model, gate, up, route_weights, limit)
    codes, scales = official.act_quant(mid, 32, official.scale_fmt, official.scale_dtype)
    routed = _project(codes, scales, down_weights, offsets)
    order = torch.tensor(order, dtype=torch.int32, device="cpu").to(x.device)
    return combine_routes(routed, layer.shared_experts(x), order)
