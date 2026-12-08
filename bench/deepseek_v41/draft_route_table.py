import torch
import triton
import triton.language as tl


@triton.jit
def _group(indices, rows_out, slots_out, offsets, experts, inverse,
           routes: tl.constexpr, slots: tl.constexpr, block: tl.constexpr):
    i = tl.arange(0, block)
    idx = tl.load(indices + i, i < routes, other=0).to(tl.int32)
    # Include the original flattened position to keep equal expert IDs stable.
    keys = tl.where(i < routes, idx * block + i, 2147483647)
    sorted_keys = tl.sort(keys, descending=False)
    ids = sorted_keys // block
    original = sorted_keys % block
    previous = tl.gather(ids, tl.maximum(i - 1, 0), axis=0)
    first = (i < routes) & ((i == 0) | (previous != ids))
    group = tl.cumsum(first.to(tl.int32), axis=0) - 1

    tl.store(rows_out + i, original // slots, i < routes)
    tl.store(slots_out + i, original % slots, i < routes)
    tl.store(inverse + original, i, i < routes)
    tl.store(experts + group, ids, first)
    tl.store(offsets + group, i, first)
    # Inactive groups have an empty [offset, next_offset) segment.
    active = tl.sum(first.to(tl.int32), axis=0)
    tl.store(experts + i, 0, (i >= active) & (i < routes))
    tl.store(offsets + i, routes, (i >= active) & (i < routes))
    tl.store(offsets + routes, routes)


@triton.jit
def _order(inverse, result, slots: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.arange(0, block)
    rank = tl.load(inverse + row * slots + slot, slot < slots, other=2147483647)
    ordered = tl.sort(rank, descending=False)
    tl.store(result + row * slots + slot, ordered, slot < slots)


def build_route_table(indices):
    rows, slots = indices.shape
    routes = rows * slots
    assert 0 < rows <= 32 and 0 < slots <= 8 and indices.is_contiguous()
    kwargs = dict(device=indices.device)
    route_rows = torch.empty(routes, dtype=torch.int64, **kwargs)
    route_slots = torch.empty_like(route_rows)
    offsets = torch.empty(routes + 1, dtype=torch.int32, **kwargs)
    experts = torch.empty(routes, dtype=torch.int32, **kwargs)
    inverse = torch.empty_like(experts)
    order = torch.empty(indices.shape, dtype=torch.int32, **kwargs)
    _group[(1,)](indices, route_rows, route_slots, offsets, experts, inverse,
                 routes, slots, triton.next_power_of_2(routes))
    _order[(rows,)](inverse, order, slots, max(2, triton.next_power_of_2(slots)))
    return route_rows, route_slots, offsets, experts, order
