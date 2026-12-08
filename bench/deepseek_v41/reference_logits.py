"""Run the checkpoint's text forward with streamed parameters and PyTorch kernels."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F

from reference import V41TextCheckpoint, decode, quantize_activation, read


def dense_fp8(weight, scales, block_size=32):
    n, k = weight.shape
    factors = scales.float().repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)
    return weight.float() * factors[:n, :k]


def install_reference_kernels():
    module = ModuleType("kernel")

    def act_quant(x, block_size, scale_fmt, scale_dtype, inplace=False):
        if block_size != 32 or scale_fmt != "ue8m0":
            raise ValueError("unexpected activation format")
        value = quantize_activation(x)
        return x.copy_(value.to(x.dtype)) if inplace else (value, None)

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
        if not inplace:
            raise ValueError("reference implements the in-place FP4 path")
        groups = x.float().reshape(-1, block_size)
        maximum = groups.abs().amax(1, keepdim=True)
        if scale_dtype == torch.float8_e4m3fn:
            scale = (maximum.clamp_min(6 * 2**-9) / 6).clamp_max(448).to(torch.float8_e4m3fn).float()
        else:
            scale = torch.exp2(torch.ceil(torch.log2(maximum.clamp_min(6 * 2**-126) / 6)))
        values = (groups / scale).clamp(-6, 6)
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=x.device)
        distance = (values.abs().unsqueeze(-1) - levels).abs()
        best = distance.amin(-1, keepdim=True)
        # FP4 round-to-nearest-even when distances tie.
        order = torch.tensor([0, 5, 1, 6, 2, 7, 3, 8], device=x.device)
        index = torch.where(distance == best, order, 9).argmin(-1)
        x.copy_((levels[index].copysign(values) * scale).reshape_as(x).to(x.dtype))
        return x

    def fp8_gemm(x, unused, weight, scales, dtype, block_size):
        return F.linear(x, dense_fp8(weight, scales, block_size)).bfloat16()

    def fp4_gemm(x, unused, weight, scales, dtype, act_block_size):
        # Routed experts are provided through the streaming Expert hook.
        raise RuntimeError("unexpected materialized FP4 expert")

    def hc_split_sinkhorn(m, scale, base, hc, iters, eps):
        p, s, c = m.split((hc, hc, hc * hc), dim=-1)
        pre = (p * scale[0] + base[:hc]).sigmoid() + eps
        post = 2 * (s * scale[1] + base[hc:2 * hc]).sigmoid()
        comb = (c * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc)).softmax(-1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre, post, comb

    def sparse_attn(q, kv, sink, indices, scale):
        b, m, h, d = q.shape
        indices = indices.to(kv.device)
        gather = indices.clamp_min(0).long().reshape(b, -1, 1).expand(-1, -1, d)
        keys = kv.gather(1, gather).reshape(b, m, indices.shape[-1], d).float()
        scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), keys) * scale
        scores = scores.masked_fill(indices.unsqueeze(-2) < 0, -torch.inf)
        maximum = scores.new_full((b, m, h), -1e30)
        denominator = torch.zeros_like(maximum)
        output = torch.zeros_like(q, dtype=torch.float32)
        # The checkpoint kernel rounds exponentials before its value GEMM.
        for start in range(0, indices.shape[-1], 64):
            block = scores[..., start:start + 64]
            largest = torch.maximum(maximum, block.amax(-1))
            correction = (maximum - largest).exp()
            exponentials = (block - largest.unsqueeze(-1)).exp()
            denominator = denominator * correction + exponentials.sum(-1)
            output = output * correction.unsqueeze(-1) + torch.einsum(
                "bmhk,bmkd->bmhd", exponentials.bfloat16().float(), keys[:, :, start:start + 64])
            maximum = largest
        denominator += (sink.float() - maximum).exp()
        return (output / denominator.unsqueeze(-1)).bfloat16()

    for name, value in list(locals().items()):
        if callable(value):
            setattr(module, name, value)
    sys.modules["kernel"] = module


def replay_branches(checkpoint, model, runtime_dump, tokens, device):
    """Compare each branch with the runtime's own normalized input."""
    import numpy as np
    from deepseek_v41 import build_engram_metadata, build_text_graph
    from transpile import OpType

    graph, _ = build_text_graph(checkpoint, build_engram_metadata(checkpoint), 32, 1024)
    nodes = graph._nodes
    posts = [node for node in nodes if node.op_type == OpType.HC_POST]
    if len(posts) != len(model.layers) * 2:
        raise ValueError("Unexpected model branch count")

    def read_node(node):
        path = runtime_dump / f"raw_{node.id:03d}_op_{node.op_type.value}.f32"
        data = np.fromfile(path, dtype="<f4")
        if data.size != tokens * node.out_shape[0]:
            raise ValueError(f"Unexpected tensor size for {path}")
        return torch.from_numpy(data.reshape(1, tokens, -1)).to(device=device)

    results, hooks = [], []
    for layer_num, layer in enumerate(model.layers):
        for branch_num, name in enumerate(("attn", "ffn")):
            branch_out = nodes[posts[2 * layer_num + branch_num].inputs[0]]
            lo = posts[2 * layer_num + branch_num - 1].id if layer_num or branch_num else -1
            norm = next(node for node in nodes[lo + 1:branch_out.id]
                        if node.op_type == OpType.RMS_NORM)
            x = read_node(norm).bfloat16()
            expected = read_node(branch_out)

            def compare(module, args, output, expected=expected, key=(layer_num, name)):
                delta = output.float() - expected
                results.append((*key, float(delta.norm() / expected.norm()),
                                float(delta[:, -1].norm() / expected[:, -1].norm()),
                                float(delta.abs().max())))

            module = getattr(layer, name)
            hooks.append(module.register_forward_pre_hook(lambda module, args, x=x: (x, *args[1:])))
            hooks.append(module.register_forward_hook(compare))
    return hooks, results


def load_model(checkpoint, sequence, device, kernels, *, enable_dspark=False,
               draft_only=False, draft_experts=None, pack_draft_gate_up=False, draft_head_bf16=False,
               draft_io=None, pack_draft_upload=False, draft_markov_native=False):
    from tokenizers import Tokenizer

    # Preserve FP32 reductions through the PyTorch replacements for the
    # checkpoint's kernels. Round to BF16 only at the model's cast boundaries.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    root = checkpoint.index.root
    sys.path.append(str(root / "inference"))
    if kernels == "torch":
        install_reference_kernels()
    # The checkpoint's text path only needs these import-time vision symbols.
    images = ModuleType("image_processor")
    images.IMAGE, images.IMAGE_START, images.IMAGE_END, images.IMAGE_NEW_LINE = range(4)
    vision = ModuleType("vision")
    vision.Aligner = vision.ViT = None
    sys.modules["image_processor"], sys.modules["vision"] = images, vision
    spec = importlib.util.spec_from_file_location("official_v41", root / "inference/model.py")
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    spec.loader.exec_module(official)
    if kernels == "tilelang" and torch.cuda.get_device_properties(device).major == 12:
        # Each head has its own softmax and uses the same KV and indices.
        # The 64-head TileLang launch exceeds GB10's shared-memory limit.
        native_sparse_attn = official.sparse_attn

        def sparse_attn_by_head(q, kv, sink, indices, scale):
            return torch.cat([
                native_sparse_attn(group.contiguous(), kv, bias.contiguous(), indices, scale)
                for group, bias in zip(q.split(16, dim=2), sink.split(16))
            ], dim=2)

        official.sparse_attn = sparse_attn_by_head

    args = json.loads((root / "inference/config.json").read_text())
    draft_width = args["dspark_block_size"] if enable_dspark else 0
    args.update(max_batch_size=1, max_seq_len=max(sequence + draft_width, 128),
                temperature=0, vision_n_layers=0)
    if not enable_dspark:
        args.update(n_mtp_layers=0, dspark_block_size=0, dspark_target_layer_ids=[])
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    class TokenizerAdapter:
        backend_tokenizer = tokenizer
        def __len__(self):
            return tokenizer.get_vocab_size()

    # Module parameter allocation is deferred. The Engram table and routed
    # experts are read on demand from the original checkpoint.
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = official.Transformer(official.ModelArgs(**args), TokenizerAdapter())
    model.fuse_draft_gate_up = pack_draft_gate_up
    model.draft_swiglu = None
    if draft_head_bf16 and (not draft_only or torch.device(device).type != "cuda" or official.world_size != 1):
        raise ValueError("the BF16 draft head requires a CUDA draft on one device")
    markov = None
    if draft_markov_native:
        if not draft_only or not enable_dspark or torch.device(device).type != "cuda" or official.world_size != 1:
            raise ValueError("the native Markov projection requires a CUDA DSpark draft on one device")
        markov = model.mtp[-1].markov_head
    if pack_draft_upload and (not draft_only or not pack_draft_gate_up or draft_experts is None
                              or kernels != "tilelang" or torch.device(device).type != "cuda"):
        raise ValueError("packing the draft upload requires the retained CUDA gate/up cache")
    official.precompute_freqs_cis.cache_clear()
    if not draft_only:
        model.engram_hash = official.NgramHashState(official.ModelArgs(**args), model.engram_layout, TokenizerAdapter()).to(device)

    byte_types = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.uint8,
                  "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu}

    def tensor_bytes(name, weight):
        if draft_io is not None and name.startswith("mtp.") and ".ffn.experts." in name:
            start = time.perf_counter()
            data = read(weight.source)
            draft_io["read_ms"] += (time.perf_counter() - start) * 1000
            draft_io["bytes"] += len(data)
            draft_io["reads"] += 1
        else:
            data = read(weight.source)
        return data

    def tensor(name):
        weight = checkpoint.index.tensor(name)
        return torch.frombuffer(bytearray(tensor_bytes(name, weight)),
                                dtype=byte_types[weight.dtype]).reshape(weight.shape)

    def fp4_weight(prefix, key):
        name = f"{prefix}.{key}"
        if draft_experts is not None and name in draft_experts:
            return draft_experts[name]
        start = time.perf_counter() if draft_io is not None else None
        codes = tensor(f"{name}.weight").to(device=device)
        weight = codes.view(torch.float4_e2m1fn_x2)
        weight.scale = tensor(f"{name}.scale").to(device=device)
        if draft_experts is not None and prefix.startswith("mtp."):
            draft_experts[name] = weight
        if start is not None and prefix.startswith("mtp."):
            draft_io["prepare_ms"] += (time.perf_counter() - start) * 1000
        return weight

    def cache_draft_gate_up(prefix, codes, factors, code_rows, scale_rows):
        packed = codes.view(torch.float4_e2m1fn_x2)
        packed.scale = factors
        # The separate projection sees identical code and scale row ranges.
        gate, up = [part.view(packed.dtype) for part in codes.split(code_rows)]
        gate.scale, up.scale = factors.split(scale_rows)
        draft_experts[f"{prefix}.gate_up"] = packed, gate, up

    def upload_draft_expert(prefix):
        names = [f"{prefix}.{key}.{part}" for part in ("weight", "scale") for key in ("w1", "w3", "w2")]
        tensors = [checkpoint.index.tensor(name) for name in names]
        buffers = [tensor_bytes(name, weight) for name, weight in zip(names, tensors, strict=True)]
        sizes = [len(buffer) for buffer in buffers]
        if any(size % 16 for size in sizes):
            raise ValueError(f"unaligned packed expert data for {prefix}")
        uploaded = torch.frombuffer(bytearray().join(buffers), dtype=torch.uint8).to(device=device)
        gate_bytes, up_bytes, down_bytes, gate_scale_bytes, up_scale_bytes, down_scale_bytes = sizes
        gate_rows, up_rows, down, gate_scale, up_scale, down_scale = tensors
        gate_up, down_codes, gate_up_scales, down_factors = uploaded.split(
            (gate_bytes + up_bytes, down_bytes, gate_scale_bytes + up_scale_bytes, down_scale_bytes))
        cache_draft_gate_up(
            prefix, gate_up.view(-1, gate_rows.shape[1]),
            gate_up_scales.view(byte_types[gate_scale.dtype]).view(-1, gate_scale.shape[1]),
            [gate_rows.shape[0], up_rows.shape[0]], [gate_scale.shape[0], up_scale.shape[0]])
        weight = down_codes.view(torch.float4_e2m1fn_x2).view(down.shape)
        weight.scale = down_factors.view(byte_types[down_scale.dtype]).view(down_scale.shape)
        draft_experts[f"{prefix}.w2"] = weight

    def draft_gate_up(prefix):
        name = f"{prefix}.gate_up"
        if name not in draft_experts:
            start = time.perf_counter() if draft_io is not None else None
            if pack_draft_upload:
                upload_draft_expert(prefix)
            else:
                rows = [tensor(f"{prefix}.{key}.weight") for key in ("w1", "w3")]
                scales = [tensor(f"{prefix}.{key}.scale") for key in ("w1", "w3")]
                codes = torch.cat(rows).to(device=device)
                factors = torch.cat([scale.view(torch.uint8) for scale in scales]).to(device=device)
                cache_draft_gate_up(prefix, codes, factors.view(scales[0].dtype),
                                    [w.shape[0] for w in rows], [s.shape[0] for s in scales])
            if start is not None:
                draft_io["prepare_ms"] += (time.perf_counter() - start) * 1000
        return draft_experts[name]

    def packed_draft_weights(prefix):
        return draft_gate_up(prefix)[0], fp4_weight(prefix, "w2")

    def load_module(module, prefix):
        for name, value in module.named_parameters(recurse=False):
            key = prefix + name
            data = tensor(key)
            dtype = value.dtype
            if draft_head_bf16 and module is model.head and name == "weight":
                if data.dtype != torch.bfloat16:
                    raise ValueError("the draft head must have BF16 checkpoint weights")
                dtype = data.dtype
            if markov is not None and module is markov.head and name == "weight":
                if data.dtype == torch.bfloat16 and data.shape == (129280, 256):
                    dtype = data.dtype
            if name == "weight" and isinstance(module, official.Linear) and value.dtype == torch.bfloat16 and data.dtype == torch.float8_e4m3fn:
                data = dense_fp8(data, tensor(prefix + "scale")).bfloat16()
            setattr(module, name, torch.nn.Parameter(data.to(device=device, dtype=dtype), requires_grad=False))
        if isinstance(module, official.Linear) and module.scale is not None:
            module.weight.scale = module.scale

    for name, module in model.named_modules():
        if ".experts." in name or name.endswith("engram.embed") or name.startswith("engram_hash"):
            continue
        if draft_only and name not in ("embed", "head") and not name.startswith("mtp."):
            continue
        load_module(module, name + "." if name else "")

    if draft_head_bf16:
        def bf16_head(x, full_logits=False):
            if not full_logits:
                x = x[:, -1]
            width = x.size(-1)
            logits = torch.mm(x.reshape(-1, width), model.head.weight.t(), out_dtype=torch.float32)
            return logits.reshape(*x.shape[:-1], -1)

        model.head.forward = bf16_head

    model.draft_markov_native = False
    if markov is not None:
        from draft_markov import install_markov_projection
        model.draft_markov_native = install_markov_projection(markov)

    layer_paths = ([(f"layers.{i}", layer) for i, layer in enumerate(model.layers)]
                   if not draft_only else [])
    layer_paths.extend((f"mtp.{i}", layer) for i, layer in enumerate(model.mtp))
    for prefix, layer in layer_paths:
        attn = layer.attn
        attn.freqs_cis = official.precompute_freqs_cis(
            attn.rope_head_dim, args["max_seq_len"],
            args["original_seq_len"] if attn.compress_ratio else 0,
            args["compress_rope_theta"] if attn.compress_ratio else args["rope_theta"],
            args["rope_factor"], args["beta_fast"], args["beta_slow"]).to(device)
        for owner in (attn, attn.compressor, attn.indexer):
            if owner is None:
                continue
            for name, buf in owner.named_buffers(recurse=False):
                if buf.is_meta:
                    setattr(owner, name, torch.zeros(buf.shape, device=device, dtype=buf.dtype))
        packed_layer = (pack_draft_gate_up and draft_experts is not None and kernels == "tilelang" and
                        prefix.startswith("mtp."))
        all_packed = packed_layer
        for i, expert in enumerate(layer.ffn.experts):
            expert_prefix = f"{prefix}.ffn.experts.{i}"
            packed = (packed_layer and expert.w1.out_features == expert.w3.out_features and
                      expert.w1.out_features % 128 == 0)
            all_packed = all_packed and packed

            def forward(x, weights=None, prefix=expert_prefix, limit=expert.swiglu_limit,
                        packed=packed, draft=prefix.startswith("mtp."), prequantized=None):
                def linear(a, key):
                    if kernels == "tilelang":
                        return official.linear(a, fp4_weight(prefix, key))
                    data = checkpoint.index.tensor(f"{prefix}.{key}.weight")
                    scales = checkpoint.index.tensor(f"{prefix}.{key}.scale")
                    matrix = decode(read(data.source), read(scales.source),
                                    (data.shape[0], data.shape[1] * 2), device=device)
                    return F.linear(quantize_activation(a), matrix).bfloat16()
                if packed:
                    weight, gate_weight, up_weight = draft_gate_up(prefix)
                    if model.fuse_draft_gate_up:
                        if prequantized is None:
                            gate_up = official.linear(x, weight)
                        else:
                            codes, scales = prequantized
                            gate_up = official.fp4_gemm(
                                codes, scales, weight, weight.scale, official.scale_dtype,
                                act_block_size=official.fp8_block_size)
                        gate, up = gate_up.chunk(2, dim=-1)
                    else:
                        gate = official.linear(x, gate_weight)
                        up = official.linear(x, up_weight)
                else:
                    gate, up = linear(x, "w1"), linear(x, "w3")
                if draft and weights is not None and model.draft_swiglu is not None:
                    return linear(model.draft_swiglu(gate, up, weights, limit), "w2")
                gate = gate.float().clamp_max(limit)
                up = up.float().clamp(-limit, limit)
                mid = F.silu(gate) * up
                if weights is not None:
                    mid = mid * weights
                return linear(mid.bfloat16(), "w2")
            expert.forward = forward
            if packed:
                expert.draft_packed_weights = lambda prefix=expert_prefix: packed_draft_weights(prefix)
        layer.ffn.draft_packed_gate_up = all_packed
        if layer.engram is not None:
            codes, scales = checkpoint.engram_table(layer.layer_id)
            width = layer.engram.embed.dim
            def lookup(ids, codes=codes, scales=scales, width=width):
                rows = ids.flatten().tolist()
                data = b"".join(read(codes, row * width, width) for row in rows)
                sf = b"".join(read(scales, row * (width // 32), width // 32) for row in rows)
                values = torch.frombuffer(bytearray(data), dtype=torch.float8_e4m3fn).float().reshape(-1, 32)
                factors = torch.frombuffer(bytearray(sf), dtype=torch.float8_e8m0fnu).float()
                return (values * factors[:, None]).reshape(*ids.shape, width).to(device=device, dtype=torch.bfloat16)
            layer.engram.embed.forward = lookup

    torch.set_default_device(device)
    return official, model, args


def run(checkpoint, tokens, prefill, output, device, layer_states=None, early_stages=None,
        runtime_dump=None, branch_report=None, kernels="torch", dspark_output=None,
        dspark_replay=None):
    _, model, args = load_model(checkpoint, len(tokens), device, kernels,
                                enable_dspark=dspark_output is not None,
                                draft_only=dspark_replay is not None)

    captures, hooks = {}, []
    stages = {}
    if runtime_dump is not None:
        branch_hooks, branch_results = replay_branches(checkpoint, model, runtime_dump, prefill, device)
        hooks.extend(branch_hooks)
    if layer_states is not None or early_stages is not None or dspark_output is not None:
        import numpy as np

    if dspark_replay is not None:
        state_path, logit_path = dspark_replay
        replay_states = np.fromfile(state_path, dtype="<f4").reshape(
            len(tokens), args["dim"] * len(args["dspark_target_layer_ids"]))
        replay_logits = np.fromfile(logit_path, dtype="<f4").reshape(len(tokens) - prefill + 1, args["vocab_size"])
        if not np.isfinite(replay_states).all() or not np.isfinite(replay_logits).all():
            raise ValueError("non-finite DSpark replay inputs")

    draft_records = []
    target_states = []

    if layer_states is not None:
        def capture(layer, output):
            state = output[0].detach().float().cpu().numpy()
            captures.setdefault(layer, []).append(state.reshape(state.shape[1], -1))

        for number, layer in enumerate(model.layers):
            hooks.append(layer.register_forward_hook(
                lambda module, args, output, number=number: capture(number, output)))
    if early_stages is not None:
        first = model.layers[0]

        def capture_stage(name, value):
            if name not in stages:
                stages[name] = value.detach().float().cpu().numpy().copy()

        for name in ("attn_norm", "attn", "ffn_norm", "ffn"):
            hooks.append(getattr(first, name).register_forward_hook(
                lambda module, args, output, name=name: capture_stage(name, output)))
        for name in ("wq_a", "q_norm", "wq_b", "wkv", "kv_norm"):
            hooks.append(getattr(first.attn, name).register_forward_hook(
                lambda module, args, output, name=name: capture_stage(name, output)))
        hooks.append(first.attn.wo_b.register_forward_pre_hook(
            lambda module, args: capture_stage("grouped_projection", args[0])))
        for number in (1, 2):
            layer = model.layers[number]
            for name in ("engram", "attn_norm", "attn", "ffn_norm", "ffn"):
                module = getattr(layer, name)
                if module is not None:
                    hooks.append(module.register_forward_hook(
                        lambda module, args, output, key=f"layer_{number}_{name}": capture_stage(key, output)))
        hooks.append(model.layers[1].engram.embed.register_forward_hook(
            lambda module, args, output: capture_stage("engram_rows", output)))
        hooks.append(model.layers[1].engram.wkv.register_forward_hook(
            lambda module, args, output: capture_stage("engram_projection", output)))
        hooks.append(model.layers[2].attn.compressor.register_forward_hook(
            lambda module, args, output: capture_stage("first_compressed_latent", output)))
        for number in (2, 20):
            attn = model.layers[number].attn
            for name, module in (("compress_projection", attn.compressor.wkv),
                                 ("compress_latent", attn.compressor),
                                 ("local_query", attn.wq_b), ("local_kv", attn.kv_norm)):
                hooks.append(module.register_forward_hook(
                    lambda module, args, output, key=f"layer_{number}_{name}": capture_stage(key, output)))
            original = attn._compress_kv

            def capture_kv(*args, original=original, number=number):
                kv, indices = original(*args)
                capture_stage(f"layer_{number}_compressed_kv", kv)
                capture_stage(f"layer_{number}_indices", indices)
                return kv, indices

            attn._compress_kv = capture_kv
        hooks.append(first.ffn_norm.register_forward_pre_hook(
            lambda module, args: capture_stage("ffn_input", args[0])))
        hc_mixes = first.hc_mixes

        def capture_mixes(x, weight, scale, base):
            mixes = hc_mixes(x, weight, scale, base)
            branch = "attn" if weight is first.hc_attn_fn else "ffn"
            capture_stage(f"{branch}_hc_residual", x)
            for name, value in zip(("pre", "post", "comb"), mixes):
                capture_stage(f"{branch}_hc_{name}", value)
            return mixes

        first.hc_mixes = capture_mixes
        hc_post = first.hc_post

        def capture_post(x, residual, post, comb):
            output = hc_post(x, residual, post, comb)
            if "attn_residual" not in stages:
                capture_stage("attn_residual", output)
            else:
                capture_stage("ffn_residual", output)
            return output

        first.hc_post = capture_post
    graph_name = "DSpark replay" if dspark_replay is not None else "40-layer text graph"
    print(f"Official {graph_name} initialized with streamed experts and {kernels} kernels", flush=True)
    batches = [(0, tokens[:prefill])] + [(i, tokens[i:i + 1]) for i in range(prefill, len(tokens))]
    with torch.inference_mode(), output.open("wb") as handle:
        for step, (start, ids) in enumerate(batches):
            if dspark_replay is None:
                next_id, logits, main_hidden = model(torch.tensor([ids], device=device), start)
            else:
                logits = torch.from_numpy(replay_logits[step:step + 1]).to(device=device)
                next_id = logits.argmax(dim=-1)
                main_hidden = torch.from_numpy(replay_states[start:start + len(ids)]).to(
                    device=device, dtype=torch.bfloat16).unsqueeze(0)
            logits.float().cpu().numpy().astype("<f4").tofile(handle)
            handle.flush()
            print(f"position={start + len(ids) - 1} top1={logits.argmax().item()}", flush=True)
            if dspark_output is not None:
                target_states.append(main_hidden[0].float().cpu().numpy())
                draft = model.forward_spec(next_id, main_hidden, start)
                if draft is not None:
                    draft_ids, draft_logits, confidence = draft
                    draft_records.append((start, draft_ids[0].cpu().numpy(),
                                          draft_logits[0].float().cpu().numpy(),
                                          confidence[0].float().cpu().numpy()))
                    print(f"dspark position={start} ids={draft_ids[0].tolist()}", flush=True)
    for hook in hooks:
        hook.remove()
    if layer_states is not None:
        np.savez(layer_states, **{f"layer_{i}": np.concatenate(chunks)
                                 for i, chunks in captures.items()})
    if early_stages is not None:
        np.savez(early_stages, **stages)
    if dspark_output is not None:
        positions, ids, logits, confidence = zip(*draft_records, strict=True)
        np.savez(dspark_output, target_state=np.concatenate(target_states),
                 positions=positions, ids=np.stack(ids), logits=np.stack(logits),
                 confidence=np.stack(confidence))
    if branch_report is not None:
        with branch_report.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("layer", "branch", "relative_l2", "last_relative_l2", "max_abs"))
            writer.writerows(branch_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("prefill", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layer-states", type=Path)
    parser.add_argument("--early-stages", type=Path)
    parser.add_argument("--runtime-dump", type=Path)
    parser.add_argument("--branch-report", type=Path)
    parser.add_argument("--dspark-output", type=Path, help="record official DSpark draft and target tensors as NPZ")
    parser.add_argument("--dspark-replay", type=Path, nargs=2, metavar=("STATE_F32", "LOGITS_F32"),
                        help="run only the official drafter using captured target states and logits")
    parser.add_argument("--kernels", choices=("torch", "tilelang"), default="torch")
    args = parser.parse_args()
    tokens = list(map(int, args.tokens.read_text().split()))
    if not 0 < args.prefill <= len(tokens):
        parser.error("prefill count exceeds token sequence")
    if args.dspark_output and args.prefill == len(tokens):
        parser.error("DSpark capture requires a prefill and at least one decode token")
    if args.dspark_replay and (not args.dspark_output or args.layer_states or args.early_stages or args.runtime_dump):
        parser.error("DSpark replay requires --dspark-output and is incompatible with backbone capture")
    if bool(args.runtime_dump) != bool(args.branch_report) or (
            args.runtime_dump and args.prefill != len(tokens)):
        parser.error("branch replay requires one prefill and both dump/report paths")
    if args.kernels == "tilelang" and torch.device(args.device).type != "cuda":
        parser.error("the checkpoint's TileLang kernels require CUDA")
    torch.set_num_threads(12)
    run(V41TextCheckpoint(args.checkpoint), tokens, args.prefill, args.output, args.device,
        args.layer_states, args.early_stages, args.runtime_dump, args.branch_report, args.kernels,
        args.dspark_output, args.dspark_replay)
