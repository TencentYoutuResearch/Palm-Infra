import math

import torch

from draft_moe import _gather_quantized_rows, combine_routes
from draft_moe_grouped import expert_swiglu, project_grouped
from draft_route_table import build_route_table


def weights_table(draft, layer_id, device):
    expert_count = len(draft.model.mtp[layer_id].ffn.experts)
    table = [[0] * expert_count for _ in range(4)]
    for expert in range(expert_count):
        prefix = f"mtp.{layer_id}.ffn.experts.{expert}"
        packed = draft.expert_cache.get(f"{prefix}.gate_up")
        down = draft.expert_cache.get(f"{prefix}.w2")
        if packed is not None and down is not None:
            gate = packed[0]
            for row, tensor in enumerate((gate, gate.scale, down, down.scale)):
                table[row][expert] = tensor.data_ptr()
    return torch.tensor(table, dtype=torch.int64, device="cpu").to(device)


def gpu_ffn(draft, layer, x, resident):
    shape = x.shape
    x = x.reshape(-1, layer.dim)
    weights, indices = layer.gate(x, None)
    rows, slots, offsets, experts, order = build_route_table(indices)
    addresses = resident.index_select(1, experts)
    active = offsets[:-1] != offsets[1:]
    valid = (addresses != 0).all(dim=0)
    miss = (active & ~valid).any()
    # Guard both projections even if a table row only partially exists.
    addresses = torch.where(valid[None, :], addresses, 0)
    official = draft.official
    codes, scales = official.act_quant(x, 32, official.scale_fmt, official.scale_dtype)
    up_dim = layer.experts[0].w1.out_features
    gate_up = project_grouped(
        _gather_quantized_rows(codes, rows), _gather_quantized_rows(scales, rows),
        addresses[0], addresses[1], offsets, 2 * up_dim, guarded=True)
    gate, up = gate_up.chunk(2, dim=-1)
    mid = expert_swiglu(draft.model, gate, up, weights[rows, slots, None], layer.experts[0].swiglu_limit)
    codes, scales = official.act_quant(mid, 32, official.scale_fmt, official.scale_dtype)
    routed = project_grouped(codes, scales, addresses[2], addresses[3], offsets, layer.dim, guarded=True)
    value = combine_routes(routed, layer.shared_experts(x), order)
    return value.view(shape), miss


def attention(official, attn, x, main_x, position):
    # The steady-state draft consumes exactly one committed target row.
    assert main_x.shape[:2] == (1, 1)
    rd = attn.rope_head_dim
    win = attn.window_size
    block = x.shape[1]
    rows = torch.arange(win + block, device=x.device)
    valid = torch.minimum(position + 1, position.new_full((), win))
    index = torch.where(rows < valid, rows,
                        torch.where(rows < valid + block, win + rows - valid, -1))
    topk = index.int().view(1, 1, -1).expand(1, block, -1).contiguous()
    frequency_indices = position + 1 + torch.arange(block, device=x.device)
    main_freq = attn.freqs_cis.index_select(0, position)
    draft_freq = attn.freqs_cis.index_select(0, frequency_indices)
    cache = attn.window_kv_cache[:1]
    slot = position % win
    old = cache.index_select(1, slot)
    target = attn.kv_norm(attn.wkv(main_x))
    official.apply_rotary_emb(target[..., -rd:], main_freq)
    official.act_quant(target, official.fp8_block_size, official.scale_fmt, official.scale_dtype, True)
    cache.index_copy_(1, slot, target)

    q = attn.wq_b(attn.q_norm(attn.wq_a(x))).unflatten(-1, (attn.n_local_heads, attn.head_dim))
    kv = attn.kv_norm(attn.wkv(x))
    official.apply_rotary_emb(q[..., -rd:], draft_freq)
    official.apply_rotary_emb(kv[..., -rd:], draft_freq)
    official.act_quant(kv, official.fp8_block_size, official.scale_fmt, official.scale_dtype, True)
    out = official.sparse_attn(q, torch.cat((cache, kv), dim=1), attn.attn_sink, topk, attn.softmax_scale)
    official.apply_rotary_emb(out[..., -rd:], draft_freq, True)
    out = out.view(1, block, attn.n_local_groups, -1)
    official.act_quant(out, official.fp8_block_size, official.scale_fmt, official.scale_dtype, True)
    wo_a = attn.wo_a.weight.view(attn.n_local_groups, attn.o_lora_rank, -1)
    out = torch.einsum("bsgd,grd->bsgr", out, wo_a)
    return attn.wo_b(out.flatten(2)), cache, slot, old


def speculative_block(draft, token, target, position, resident):
    blocks = draft.model.mtp
    h, main_x = blocks[0].forward_embed(target, token)
    mix = draft.official.make_identity_pre_mix(h, draft.model.hc_mult)
    misses, backups = [], []
    for block, weights in zip(blocks, resident, strict=True):
        attn_pre, attn_post, attn_comb = block.hc_mixes(
            h, block.hc_attn_fn, block.hc_attn_scale, block.hc_attn_base)
        x = block.attn_norm(block.hc_pre(h, mix))
        x, cache, slot, saved = attention(draft.official, block.attn, x, main_x, position)
        backups.append((cache, slot, saved))
        h = block.hc_post(x, h, attn_post, attn_comb)

        ffn_pre, ffn_post, ffn_comb = block.hc_mixes(
            h, block.hc_ffn_fn, block.hc_ffn_scale, block.hc_ffn_base)
        x = block.ffn_norm(block.hc_pre(h, attn_pre))
        x, missed = gpu_ffn(draft, block.ffn, x, weights)
        misses.append(missed)
        h, mix = block.hc_post(x, h, ffn_post, ffn_comb), ffn_pre

    missed = torch.stack(misses).any()
    for cache, slot, saved in backups:
        # A later layer may discover a missing expert after earlier layers
        # modified their KV slots. Restore every touched slot before fallback.
        committed = cache.index_select(1, slot)
        cache.index_copy_(1, slot, torch.where(missed, saved, committed))
    ids, logits, confidence = blocks[-1].forward_head(h, mix, token)
    return ids, logits, confidence, missed


class WholeDraftGraph:
    def __init__(self, draft, token, target, position):
        self.draft = draft
        self.token = token.clone()
        self.target = target.clone()
        self.position = torch.full((1,), position, device=target.device, dtype=torch.long)
        self.resident = [weights_table(draft, i, target.device) for i in range(len(draft.model.mtp))]
        self.replays = self.misses = 0
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        # Capture/warmup execute kernels. Restore the touched rows afterward.
        caches = [layer.attn.window_kv_cache for layer in draft.model.mtp]
        slots = [position % layer.attn.window_size for layer in draft.model.mtp]
        saved = [cache[:, slot].clone() for cache, slot in zip(caches, slots, strict=True)]
        try:
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._forward()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.outputs = self._forward()
        finally:
            torch.cuda.current_stream().wait_stream(side)
            for cache, slot, values in zip(caches, slots, saved, strict=True):
                cache[:, slot].copy_(values)

    def _forward(self):
        return speculative_block(self.draft, self.token, self.target, self.position, self.resident)

    def replay(self, token, target, position):
        self.token.copy_(token)
        self.target.copy_(target)
        self.position.fill_(position)
        self.graph.replay()
        self.replays += 1
        return self.outputs

    def __call__(self, token, target, position):
        ids, logits, confidence, missed = self.replay(token, target, position)
        if not missed.item():
            return ids, logits, confidence
        return self.recover(token, target, position)

    def propose(self, token, target, position):
        ids, _, confidence, missed = self.replay(token, target, position)
        # One transfer for the candidates, confidences, and expert miss flag.
        payload = torch.cat((missed.reshape(1).float(), ids[0, 1:].float(), confidence[0])).tolist()
        if payload[0]:
            ids, _, confidence = self.recover(token, target, position)
            return self.draft.decode_proposals(ids, confidence)
        width = confidence.shape[1]
        return ([int(value) for value in payload[1:1 + width]],
                [value if math.isfinite(value) else None for value in payload[1 + width:]])

    def recover(self, token, target, position):
        self.misses += 1
        output = self.draft.model.forward_spec(token, target, position)
        for i, table in enumerate(self.resident):
            table.copy_(weights_table(self.draft, i, target.device))
        return output
