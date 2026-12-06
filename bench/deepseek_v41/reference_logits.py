"""Run the checkpoint's text forward with streamed parameters and PyTorch kernels."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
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


def run(checkpoint, tokens, prefill, output, device, layer_states=None, early_stages=None,
        runtime_dump=None, branch_report=None, kernels="torch"):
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
    args.update(max_batch_size=1, max_seq_len=max(len(tokens), 128), temperature=0,
                n_mtp_layers=0, dspark_block_size=0, vision_n_layers=0,
                dspark_target_layer_ids=[])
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
    official.precompute_freqs_cis.cache_clear()
    model.engram_hash = official.NgramHashState(official.ModelArgs(**args), model.engram_layout, TokenizerAdapter()).to(device)

    byte_types = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.uint8,
                  "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu}

    def tensor(name):
        weight = checkpoint.index.tensor(name)
        return torch.frombuffer(bytearray(read(weight.source)), dtype=byte_types[weight.dtype]).reshape(weight.shape)

    def load_module(module, prefix):
        for name, value in module.named_parameters(recurse=False):
            key = prefix + name
            data = tensor(key)
            if name == "weight" and isinstance(module, official.Linear) and value.dtype == torch.bfloat16 and data.dtype == torch.float8_e4m3fn:
                data = dense_fp8(data, tensor(prefix + "scale")).bfloat16()
            setattr(module, name, torch.nn.Parameter(data.to(device=device, dtype=value.dtype), requires_grad=False))
        if isinstance(module, official.Linear) and module.scale is not None:
            module.weight.scale = module.scale

    for name, module in model.named_modules():
        if ".experts." in name or name.endswith("engram.embed") or name.startswith("engram_hash"):
            continue
        load_module(module, name + "." if name else "")

    for layer in model.layers:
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
        for i, expert in enumerate(layer.ffn.experts):
            prefix = f"layers.{layer.layer_id}.ffn.experts.{i}"
            def forward(x, weights=None, prefix=prefix, limit=expert.swiglu_limit):
                def linear(a, key):
                    if kernels == "tilelang":
                        codes = tensor(f"{prefix}.{key}.weight").to(device=device)
                        weight = codes.view(torch.float4_e2m1fn_x2)
                        weight.scale = tensor(f"{prefix}.{key}.scale").to(device=device)
                        return official.linear(a, weight)
                    data = checkpoint.index.tensor(f"{prefix}.{key}.weight")
                    scales = checkpoint.index.tensor(f"{prefix}.{key}.scale")
                    matrix = decode(read(data.source), read(scales.source),
                                    (data.shape[0], data.shape[1] * 2), device=device)
                    return F.linear(quantize_activation(a), matrix).bfloat16()
                gate = linear(x, "w1").float().clamp_max(limit)
                up = linear(x, "w3").float().clamp(-limit, limit)
                mid = F.silu(gate) * up
                if weights is not None:
                    mid = mid * weights
                return linear(mid.bfloat16(), "w2")
            expert.forward = forward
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

    captures, hooks = {}, []
    stages = {}
    if runtime_dump is not None:
        branch_hooks, branch_results = replay_branches(checkpoint, model, runtime_dump, prefill, device)
        hooks.extend(branch_hooks)
    if layer_states is not None or early_stages is not None:
        import numpy as np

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
    torch.set_default_device(device)
    print(f"Official 40-layer text graph initialized with streamed experts and {kernels} kernels", flush=True)
    batches = [(0, tokens[:prefill])] + [(i, tokens[i:i + 1]) for i in range(prefill, len(tokens))]
    with torch.inference_mode(), output.open("wb") as handle:
        for start, ids in batches:
            _, logits, _ = model(torch.tensor([ids], device=device), start)
            logits.float().cpu().numpy().astype("<f4").tofile(handle)
            handle.flush()
            print(f"position={start + len(ids) - 1} top1={logits.argmax().item()}", flush=True)
    for hook in hooks:
        hook.remove()
    if layer_states is not None:
        np.savez(layer_states, **{f"layer_{i}": np.concatenate(chunks)
                                 for i, chunks in captures.items()})
    if early_stages is not None:
        np.savez(early_stages, **stages)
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
    parser.add_argument("--kernels", choices=("torch", "tilelang"), default="torch")
    args = parser.parse_args()
    tokens = list(map(int, args.tokens.read_text().split()))
    if not 0 < args.prefill <= len(tokens):
        parser.error("prefill count exceeds token sequence")
    if bool(args.runtime_dump) != bool(args.branch_report) or (
            args.runtime_dump and args.prefill != len(tokens)):
        parser.error("branch replay requires one prefill and both dump/report paths")
    if args.kernels == "tilelang" and torch.device(args.device).type != "cuda":
        parser.error("the checkpoint's TileLang kernels require CUDA")
    torch.set_num_threads(12)
    run(V41TextCheckpoint(args.checkpoint), tokens, args.prefill, args.output, args.device,
        args.layer_states, args.early_stages, args.runtime_dump, args.branch_report, args.kernels)
