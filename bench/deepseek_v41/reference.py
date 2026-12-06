"""Extract small numerical fixtures from a local DeepSeek V4.1 checkpoint."""
import argparse
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "models"))
from deepseek_v41 import V41TextCheckpoint


def read(byte_range, offset=0, size=None):
    size = byte_range.size - offset if size is None else size
    if offset < 0 or size < 0 or offset + size > byte_range.size:
        raise ValueError("read outside tensor")
    with open(byte_range.path, "rb") as f:
        f.seek(byte_range.offset + offset)
        data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated tensor")
    return data


def decode(codes, scales, shape, device="cpu"):
    raw = torch.frombuffer(bytearray(codes), dtype=torch.uint8).to(device)
    nibbles = torch.stack((raw & 15, raw >> 4), dim=-1).flatten().long()
    table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                          -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=device)
    scale = torch.frombuffer(bytearray(scales), dtype=torch.uint8).to(device).float()
    return (table[nibbles].reshape(-1, 32) * torch.exp2(scale - 127)[:, None]).reshape(shape)


def quantize_activation(x):
    groups = x.float().reshape(-1, 32)
    scales = torch.exp2(torch.ceil(torch.log2(groups.abs().amax(1).clamp_min(1e-4) / 448)))
    return ((groups / scales[:, None]).to(torch.float8_e4m3fn).float() * scales[:, None]).reshape(x.shape)


def expert_fixture(checkpoint, output):
    gate_up, down = checkpoint.routed_expert(0, 0)
    codes = [b"".join(map(read, weight.data_ranges)) for weight in (gate_up, down)]
    scales = [b"".join(map(read, weight.scale_ranges)) for weight in (gate_up, down)]
    hidden = checkpoint.config["hidden_size"]
    limit = checkpoint.config["swiglu_limit"]
    x = torch.randn(hidden, generator=torch.Generator().manual_seed(1017))
    group_amplitudes = .1 * torch.exp2(torch.arange(hidden // 32) % 4 - 2)
    x = (x * group_amplitudes.repeat_interleave(32)).bfloat16()
    gate, up = (decode(codes[0], scales[0], gate_up.logical_shape) @ quantize_activation(x)).bfloat16().float().chunk(2)
    mid = (torch.nn.functional.silu(gate.clamp_max(limit)) * up.clamp(-limit, limit) * .31).bfloat16()
    y = (decode(codes[1], scales[1], down.logical_shape) @ quantize_activation(mid)).bfloat16()
    with output.open("wb") as f:
        for codes_data, scales_data in zip(codes, scales):
            f.write(codes_data)
            f.write(scales_data)
        x.float().numpy().tofile(f)
        y.float().numpy().tofile(f)


def engram_residual(checkpoint, layer, rows, token_count):
    """Compute the real FP8 projection and check the official residual equation."""
    hidden = checkpoint.config["hidden_size"]
    copies = checkpoint.config["hc_mult"]
    eps = checkpoint.config["rms_norm_eps"]
    prefix = f"layers.{layer}.engram"
    source = checkpoint.index.tensor(f"{prefix}.wkv.weight")
    scale = checkpoint.index.tensor(f"{prefix}.wkv.scale")
    raw = torch.frombuffer(bytearray(read(source.source)), dtype=torch.float8_e4m3fn)
    sf = torch.frombuffer(bytearray(read(scale.source)), dtype=torch.uint8).float()
    matrix = raw.float().reshape(source.shape)
    factors = torch.exp2(sf.reshape(scale.shape) - 127)
    blocks = matrix.reshape(scale.shape[0], 32, scale.shape[1], 32)
    blocks *= factors[:, None, :, None]
    projection = (quantize_activation(rows.reshape(token_count, -1)) @ matrix.T).bfloat16()
    weights = []
    for name in ("q_weight", "k_weight"):
        data = checkpoint.index.tensor(f"{prefix}.{name}")
        weights.append(torch.frombuffer(bytearray(read(data.source)), dtype=torch.bfloat16)
                       .reshape(copies, hidden).float())
    generator = torch.Generator().manual_seed(layer)
    x = torch.randn(1, token_count, copies, hidden, generator=generator).bfloat16()
    key = projection[:, :copies * hidden].float().reshape(token_count, copies, hidden)
    value = projection[:, copies * hidden:].float()
    h = x.float()
    score = (h * (weights[0] * weights[1]) * key).sum(-1)
    score *= torch.rsqrt(h.square().mean(-1) + eps)
    score *= torch.rsqrt(key.square().mean(-1) + eps)
    score *= hidden ** -.5
    result = (h + torch.sigmoid(score.abs().clamp_min(1e-6).sqrt().copysign(score))
              .unsqueeze(-1) * value[:, None, :]).bfloat16()

    # Execute the checkpoint's actual Engram.forward with the projection
    # above substituted for its TileLang GEMM.
    tree = ast.parse((checkpoint.index.root / "inference/model.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Engram")
    forward = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[forward], type_ignores=[]), "Engram.forward", "exec"), namespace)
    module = SimpleNamespace(embed=lambda _: rows.reshape(1, token_count, -1, rows.shape[-1]),
                             wkv=lambda _: projection.unsqueeze(0), hc_mult=copies, dim=hidden,
                             eps=eps, clamp_value=1e-6, q_weight=weights[0], k_weight=weights[1])
    expected = namespace["forward"](module, x, None)
    difference = (result.float() - expected.float()).abs()
    print(f"Engram layer {layer}: residual max_abs={difference.max():.6g}, "
          f"different={torch.count_nonzero(difference).item()}/{difference.numel()}")
    torch.testing.assert_close(result, expected, rtol=.008, atol=1e-6)
    return x.float(), projection.float(), *weights, expected.float()


def engram_fixture(checkpoint, output):
    root = checkpoint.index.root
    spec = importlib.util.spec_from_file_location("official_engram", root / "inference/engram.py")
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    spec.loader.exec_module(official)
    backend = Tokenizer.from_file(str(root / "tokenizer.json"))
    args = SimpleNamespace(**checkpoint.config, max_batch_size=1, max_seq_len=128,
                           engram_pad_id=checkpoint.config["engram_pad_token_id"])
    class TokenizerAdapter:
        backend_tokenizer = backend
        def __len__(self):
            return backend.get_vocab_size()
    layout = official.EngramLayout.from_args(args)
    state = official.NgramHashState(args, layout, TokenizerAdapter())
    ids = backend.encode("The first four even numbers are 2, 4, 6 and 8.").ids
    tokens = torch.tensor([ids])
    full = state(tokens, 0)
    chunks = torch.cat((state(tokens[:, :5], 0), *(state(tokens[:, i:i + 1], i)
                       for i in range(5, len(ids)))), dim=1)
    torch.testing.assert_close(full, chunks, rtol=0, atol=0)
    width = layout.head_dim
    payload = {"tokens": np.asarray(ids), "row_ids": full.numpy(),
               "token_map": state.token_map.numpy(), "primes": state.primes.numpy(),
               "offsets": state.offsets.numpy(), "multipliers": state.multipliers.numpy()}
    for j, layer in enumerate(layout.layer_ids):
        codes, scales = checkpoint.engram_table(layer)
        rows = full[0, :, j].flatten().tolist()
        raw = b"".join(read(codes, row * width, width) for row in rows)
        sf = b"".join(read(scales, row * (width // 32), width // 32) for row in rows)
        values = torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn).float().reshape(-1, 32)
        factors = torch.frombuffer(bytearray(sf), dtype=torch.uint8).float()
        output_rows = (values * torch.exp2(factors - 127)[:, None]).bfloat16().float().reshape(-1, width)
        assert torch.isfinite(output_rows).all()
        payload[f"layer_{layer}_rows"] = output_rows.numpy()
        residual = engram_residual(checkpoint, layer, output_rows, len(ids))
        payload[f"layer_{layer}_residual"] = residual[-1].numpy()
        with output.with_name(f"engram-{layer}.bin").open("wb") as fixture:
            header = [len(ids), state.token_map.numel(), layout.max_ngram_size,
                      layout.n_heads, width, checkpoint.config["hc_mult"],
                      checkpoint.config["hidden_size"], layout.num_embeddings[j],
                      codes.offset, scales.offset, state.pad_id]
            np.asarray(header, dtype="<u8").tofile(fixture)
            np.asarray(ids, dtype="<i4").tofile(fixture)
            state.token_map.numpy().astype("<i4").tofile(fixture)
            state.multipliers[j].numpy().astype("<u8").tofile(fixture)
            state.primes[j].numpy().astype("<u4").tofile(fixture)
            full[0, :, j].numpy().astype("<u4").tofile(fixture)
            output_rows.numpy().astype("<f4").tofile(fixture)
            for tensor in residual:
                tensor.numpy().astype("<f4").tofile(fixture)
            weight = checkpoint.dense_weight(f"layers.{layer}.engram.wkv.weight")
            fixture.write(read(weight.data_ranges[0]))
            fixture.write(read(weight.scale_ranges[0]))
        print(f"  codes: {codes.path}\n  scales: {scales.path}")
        print(f"Engram layer {layer}: {len(rows)} row lookups, {len(set(rows))} unique")
    np.savez(output, **payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    options = parser.parse_args()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = V41TextCheckpoint(options.checkpoint)
    torch.set_num_threads(4)
    expert_fixture(checkpoint, options.output_dir / "expert.bin")
    engram_fixture(checkpoint, options.output_dir / "engram.npz")
