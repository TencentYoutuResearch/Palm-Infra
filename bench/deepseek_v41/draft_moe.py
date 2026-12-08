import torch
import triton
import triton.language as tl


@triton.jit
def _combine(routed, shared, route_indices, result,
             WIDTH: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    channels = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for slot in tl.static_range(TOP_K):
        route = tl.load(route_indices + row * TOP_K + slot)
        values = tl.load(routed + route * WIDTH + channels, channels < WIDTH, other=0)
        total += values.to(tl.float32)
    common = tl.load(shared + row * WIDTH + channels, channels < WIDTH, other=0)
    tl.store(result + row * WIDTH + channels, total + common.to(tl.float32), channels < WIDTH)


def combine_routes(routed, shared, route_indices):
    rows, width = shared.shape
    result = torch.empty_like(shared, memory_format=torch.contiguous_format)
    block = 256
    _combine[(rows, triton.cdiv(width, block))](
        routed, shared.contiguous(), route_indices, result,
        width, route_indices.shape[1], block)
    return result


def _gather_quantized_rows(tensor, rows):
    # PyTorch does not implement index_select for every FP8 dtype. Copy the
    # byte payload without decoding it, including E8M0 scales.
    if tensor.element_size() == 1:
        return tensor.view(torch.uint8).index_select(0, rows).view(tensor.dtype)
    return tensor.index_select(0, rows)


def dispatch_packed_experts(layer, official, x, weights, groups, route_map):
    codes, scales = official.act_quant(
        x, official.fp8_block_size, official.scale_fmt, official.scale_dtype)
    rows, slots = route_map.unbind(dim=1)
    codes = _gather_quantized_rows(codes, rows)
    scales = _gather_quantized_rows(scales, rows)
    routing_weights = weights[rows, slots, None]
    routed = x.new_empty((route_map.size(0), x.size(1)))
    indices = [[] for _ in range(x.size(0))]
    start = 0
    # Groups are in ascending expert-ID order. Preserve that order when
    # accumulating each row and add the shared expert last.
    for expert, group in groups:
        end = start + len(group)
        for route, (row, _) in enumerate(group, start):
            indices[row].append(route)
        value = layer.experts[expert](x, routing_weights[start:end],
                                      prequantized=(codes[start:end], scales[start:end]))
        routed[start:end].copy_(value)
        start = end
    ordered = torch.tensor(indices, dtype=torch.int32, device="cpu").to(x.device)
    return combine_routes(routed, layer.shared_experts(x), ordered)
