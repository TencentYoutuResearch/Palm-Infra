"""Text checkpoint inputs for DeepSeek V4.1."""
from __future__ import annotations

import json
from pathlib import Path

from safetensors_stream import SafeTensorIndex, aggregate_mxfp4_experts, dense_streamed_weight


class V41TextCheckpoint:
    def __init__(self, model_dir: str | Path):
        self.index = SafeTensorIndex(model_dir)
        config = json.loads((self.index.root / "config.json").read_text())
        if config.get("model_type") != "deepseek_v41":
            raise ValueError("expected a DeepSeek V4.1 checkpoint")
        self.config = config["text_config"]
        block = config["quantization_config"]["weight_block_size"]
        if block != [32, 32]:
            raise ValueError("expected 32×32 dense FP8 scale tiles")
        self.fp8_block_size = block[0]

    def routed_layer(self, layer: int, *, compact_scales: bool = False):
        """Return the entire layer's expert streams for the interleaved package."""
        count = self.config["n_routed_experts"]
        return self._routed_weights(layer, range(count), interleave=count, compact_scales=compact_scales)

    def routed_expert(self, layer: int, expert: int):
        """Return native gate/up and down weight streams in execution order."""
        if not 0 <= expert < self.config["n_routed_experts"]:
            raise ValueError("expert ID out of range")
        return self._routed_weights(layer, range(expert, expert + 1), interleave=0)

    def _routed_weights(self, layer: int, experts: range, *, interleave: int, compact_scales: bool = False):
        if not 0 <= layer < self.config["num_hidden_layers"]:
            raise ValueError("expert layer out of range")
        prefix = f"layers.{layer}.ffn.experts"
        if compact_scales and (self.config["hidden_size"], self.config["moe_intermediate_size"]) != (5120, 2304):
            raise ValueError("compact scales require the V4.1 5120 × 2304 routed expert shape")
        gate_up = aggregate_mxfp4_experts(
            self.index,
            (f"{prefix}.{expert}.{name}.weight" for expert in experts for name in ("w1", "w3")),
            interleave_expert_count=interleave, compact_scales=compact_scales)
        down = aggregate_mxfp4_experts(
            self.index, (f"{prefix}.{expert}.w2.weight" for expert in experts),
            interleave_expert_count=interleave, compact_scales=compact_scales)
        hidden = self.config["hidden_size"]
        intermediate = self.config["moe_intermediate_size"]
        count = len(experts)
        if (gate_up.logical_shape != (count * 2 * intermediate, hidden)
                or down.logical_shape != (count * hidden, intermediate)):
            raise ValueError(f"unexpected routed expert dimensions: {prefix}")
        return gate_up, down

    def dense_weight(self, name: str):
        # BF16 sources keep their bits: FP16 would change the small weights.
        return dense_streamed_weight(
            self.index, name, fp8_block=self.fp8_block_size, bf16_bits=True)

    def engram_table(self, layer: int):
        """Return FP8 codes and per-row E8M0 scales as indexed byte ranges."""
        layers = self.config["engram_layer_ids"]
        if layer not in layers:
            raise ValueError("layer has no Engram table")
        rows = self.config["engram_num_embeddings"][layers.index(layer)]
        width = self.config["engram_head_dim"]
        prefix = f"layers.{layer}.engram.embed"
        codes = self.index.tensor(f"{prefix}.weight")
        scales = self.index.tensor(f"{prefix}.scale")
        if codes.dtype != "F8_E4M3" or codes.shape != (rows, width):
            raise ValueError(f"unexpected Engram code layout: {prefix}")
        if scales.dtype != "F8_E8M0" or scales.shape != (rows, width // 32):
            raise ValueError(f"unexpected Engram scale layout: {prefix}")
        return codes.source, scales.source


def build_engram_metadata(checkpoint: V41TextCheckpoint):
    """Derive the trained token map and per-layer hash constants."""
    import math
    import numpy as np
    from tokenizers import Regex, Tokenizer, normalizers

    config = checkpoint.config
    tokenizer = Tokenizer.from_file(str(checkpoint.index.root / "tokenizer.json"))
    sentinel = "\ue000"
    normalize = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
        normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel), normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    vocab = {}
    mapping = np.empty(config["vocab_size"], dtype=np.int32)
    if tokenizer.get_vocab_size() != mapping.size:
        raise ValueError("Engram tokenizer vocabulary size mismatch")
    for token in range(mapping.size):
        text = tokenizer.decode([token], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tokenizer.id_to_token(token)
        else:
            key = normalize.normalize_str(text) or text
        mapping[token] = vocab.setdefault(key, len(vocab))
    if len(vocab) != config["engram_compressed_vocab_size"]:
        raise ValueError("Engram compressed vocabulary does not match the checkpoint")

    ngram = config["engram_max_ngram_size"]
    heads = config["engram_n_heads"]
    bound = (np.iinfo(np.int64).max // len(vocab)) // 2
    used = set()
    layouts = {}
    for layer, rows in zip(config["engram_layer_ids"], config["engram_num_embeddings"], strict=True):
        primes = []
        for _ in range(ngram - 1):
            prime = config["engram_vocab_size"] - 1
            for _ in range(heads):
                prime += 1
                while prime in used or any(prime % i == 0 for i in range(2, math.isqrt(prime) + 1)):
                    prime += 1
                used.add(prime)
                primes.append(prime)
        if sum(primes) != rows:
            raise ValueError(f"Engram bucket sizes do not span layer {layer}")
        rng = np.random.default_rng(10007 * layer)
        multipliers = (2 * rng.integers(0, bound, size=ngram, dtype=np.int64) + 1).astype("<u8")
        layouts[layer] = np.concatenate((multipliers.view("<i4"), np.asarray(primes, dtype=np.int32)))
    return mapping, layouts


def append_engram(graph, streamed, checkpoint: V41TextCheckpoint, metadata,
                  layer: int, residual: int, tokens: int, position: int, count: int):
    """Append lookup, dense projection, and residual update for one Engram layer."""
    from safetensors_stream import fp32_streamed_weight, raw_u8_streamed_weight
    from transpile import Precision

    mapping, layouts = metadata
    cfg = checkpoint.config
    width = cfg["engram_head_dim"]
    ngram, heads = cfg["engram_max_ngram_size"], cfg["engram_n_heads"]
    rows = cfg["engram_num_embeddings"][cfg["engram_layer_ids"].index(layer)]
    hidden, copies = cfg["hidden_size"], cfg["hc_mult"]
    prefix = f"layers.{layer}.engram"
    checkpoint.engram_table(layer)

    table_nodes = []
    for key, cols, dtype in (("weight", width, "F8_E4M3"), ("scale", width // 32, "F8_E8M0")):
        ref = f"./engram_table_{layer}_{key}.weights"
        streamed[ref] = raw_u8_streamed_weight(
            checkpoint.index, [f"{prefix}.embed.{key}"], (rows, cols), accepted_dtypes=(dtype,))
        table_nodes.append(graph.weight(ref, (cols, rows), Precision.RAW_U8))
    map_node = graph.constant(mapping)
    layout = graph.constant(layouts[layer])
    # Attention uses aux_state numbers below 16 * num_hidden_layers.
    history = graph.input(f"aux_state{16 * cfg['num_hidden_layers'] + layer}",
                          (ngram - 1,), prec=Precision.INT32)
    lookup = graph.engram_lookup(tokens, history, position, count, *table_nodes,
                                 map_node, layout, width, heads, ngram,
                                 int(mapping[cfg["engram_pad_token_id"]]))
    projection_ref = f"./layer_{layer}_engram_wkv.weights"
    streamed[projection_ref] = checkpoint.dense_weight(f"{prefix}.wkv.weight")
    projection = graph.matmul(lookup, graph.weight(
        projection_ref, (hidden * (copies + 1), width * heads * (ngram - 1)), Precision.FP8_E4M3))
    weights = []
    for key in ("q_weight", "k_weight"):
        ref = f"./layer_{layer}_engram_{key}.weights"
        streamed[ref] = fp32_streamed_weight(checkpoint.index, f"{prefix}.{key}",
                                             logical_shape=(hidden * copies,))
        weights.append(graph.weight(ref, (hidden * copies,), Precision.FP32))
    return graph.engram_residual(residual, projection, *weights, hidden, copies, cfg["rms_norm_eps"])


def build_text_graph(checkpoint: V41TextCheckpoint, metadata, seq_len: int, n_ctx: int,
                     dspark_target_layers=(), *, compact_scales=False):
    from deepseek_v4 import _add_hc_branch, _add_moe_branch, _fp32_graph_weight, _ref
    from safetensors_stream import fp32_streamed_weight
    from transpile import DimExpr, GraphBuilder, Precision

    cfg = {**checkpoint.config, "num_hash_layers": 0}
    h, copies = cfg["hidden_size"], cfg["hc_mult"]
    heads, dim, window = cfg["num_attention_heads"], cfg["head_dim"], cfg["sliding_window"]
    q_rank, o_rank, groups = cfg["q_lora_rank"], cfg["o_lora_rank"], cfg["o_groups"]
    index_heads, index_dim = cfg["index_n_heads"], cfg["index_head_dim"]
    eps = cfg["rms_norm_eps"]
    g, streamed = GraphBuilder(), {}
    pf = seq_len > 1
    dynamic = (DimExpr.const(), DimExpr.seq()) if pf else None
    hidden = g.input("hidden", (h, seq_len), prec=Precision.FP32, dynamic=dynamic)
    tokens = g.input("token_ids", (seq_len,), prec=Precision.INT32,
                     dynamic=(DimExpr.seq(),) if pf else None)
    pos = g.input("position", (1,), prec=Precision.INT32)
    count = g.input("n_tokens", (1,), prec=Precision.INT32)
    zero = g.scalar_mul(hidden, 0.0)  # Placeholder input for optional projections.
    state = g.tile(hidden, (copies, 1))
    prior_mix = None
    kv_cache, index_cache, index_nodes = {}, {}, {}
    kv_source = index_source = None
    candidate_state = candidate_node = None

    def aux(layer, slot, shape, precision=Precision.FP32):
        return g.input(f"aux_state{16 * layer + slot}", shape, prec=precision)

    def weight(layer, name, shape, fp32=False):
        ref = _ref(f"layer_{layer}_attn_{name.replace('.', '_')}")
        source = f"layers.{layer}.attn.{name}"
        weight = (fp32_streamed_weight(checkpoint.index, source, logical_shape=shape)
                  if fp32 else checkpoint.dense_weight(source))
        if weight.logical_shape != shape:
            raise ValueError(f"wrong weight shape for {source}: {weight.logical_shape}, expected {shape}")
        streamed[ref] = weight
        return g.weight(ref, shape, weight.precision)

    def attention(layer, x):
        nonlocal kv_source, index_source, candidate_state, candidate_node
        ratio = cfg["compress_ratios"][layer]
        tuning = cfg["rope_scaling"]
        rope = (cfg["qk_rope_head_dim"], tuning["original_max_position_embeddings"] if ratio else 0,
                cfg["compress_rope_theta"] if ratio else cfg["rope_theta"],
                tuning["factor"] if ratio else 1.0, tuning["beta_fast"], tuning["beta_slow"])
        qr = g.rms_norm(g.matmul(x, weight(layer, "wq_a.weight", (q_rank, h))),
                        weight(layer, "q_norm.weight", (q_rank,), True), eps)
        query = g.matmul(qr, weight(layer, "wq_b.weight", (heads * dim, q_rank)))
        kv = g.rms_norm(g.matmul(x, weight(layer, "wkv.weight", (dim, h))),
                        weight(layer, "kv_norm.weight", (dim,), True), eps)
        sink = weight(layer, "attn_sink", (heads,), True)
        ring = aux(layer, 0, (dim, window))
        compressed = selected = None
        if ratio:
            owns_kv = layer in cfg["kv_source_layer_ids"]
            if owns_kv:
                kv_source = layer
                k_proj = g.matmul(x, weight(layer, "compressor.wkv.weight", (dim, h), ratio > 1))
                gates = g.matmul(x, weight(layer, "compressor.wgate.weight", (dim, h), True)) if ratio > 1 else zero
                kv_cache[layer] = aux(layer, 1, (dim, n_ctx // ratio))
                partial = aux(layer, 2, (dim, 2)) if ratio > 1 else zero
                latent = g.dsv41_compress_kv(
                    k_proj, gates, weight(layer, "compressor.norm.weight", (dim,), True),
                    partial, kv_cache[layer], pos, count, ratio, rope, eps)
                index_cache[layer] = aux(layer, 3, (index_dim, n_ctx // ratio))
            compressed = kv_cache[kv_source]
            if layer in cfg["index_source_layer_ids"]:
                index_source = layer
                index_query = g.matmul(qr, weight(layer, "indexer.wq_b.weight", (index_heads * index_dim, q_rank)))
                scores = g.matmul(x, weight(layer, "indexer.weights_proj.weight", (index_heads, h)))
                keys = zero
                if owns_kv:
                    keys = g.rms_norm(g.matmul(latent, weight(layer, "indexer.wk.weight", (index_dim, dim))),
                                      weight(layer, "indexer.k_norm.weight", (index_dim,), True), eps)
                candidate_layer = cfg["candidate_source_layer_id"]
                mode = 0
                if layer == candidate_layer:
                    candidate_state = g.dsv41_candidate_buffer(n_ctx // ratio, seq_len)
                    mode = 1
                elif layer > candidate_layer >= 0:
                    mode = -1
                dependencies = ((candidate_node,) if mode == -1 else ()) + (
                    (index_nodes[kv_source],) if not owns_kv else ())
                index_nodes[layer] = g.dsv41_index(
                    index_query, scores, keys, index_cache[kv_source], candidate_state if mode else zero,
                    pos, count, ratio, rope, owns_kv, mode, index_heads, index_dim,
                    cfg["candidate_block_size"], cfg["candidate_topk_blocks"], cfg["index_topk"],
                    dependencies)
                if mode == 1:
                    candidate_node = index_nodes[layer]
            selected = index_nodes[index_source]
        rd, original, theta, factor, beta_fast, beta_slow = rope
        attended = g.dsv4_sparse_attention(
            query, kv, sink, ring, pos, count, heads, dim, window, ratio, cfg["index_topk"],
            rd, original, dim ** -.5, eps, theta, factor, beta_fast, beta_slow,
            compressed_cache=compressed, compressed_indices=selected, v41=True)
        projected = g.dsv4_grouped_linear(
            attended, weight(layer, "wo_a.weight", (groups * o_rank, heads * dim // groups)), groups)
        return g.matmul(projected, weight(layer, "wo_b.weight", (h, groups * o_rank)))

    target_layers = tuple(dspark_target_layers)
    if target_layers != tuple(sorted(set(target_layers))) or any(
            not 0 <= layer < cfg["num_hidden_layers"] for layer in target_layers):
        raise ValueError("DSpark target layers must be unique backbone layers in order")
    target_nodes = []
    for layer in range(cfg["num_hidden_layers"]):
        if layer in cfg["engram_layer_ids"]:
            state = append_engram(g, streamed, checkpoint, metadata, layer, state, tokens, pos, count)
        if layer in target_layers:
            # The drafter sees the HC residual entering the layer, after Engram.
            target_nodes.append(g.contiguous(state))
        for branch in ("attn", "ffn"):
            norm = _fp32_graph_weight(g, streamed, checkpoint.index, f"layer_{layer}_{branch}_norm",
                                     f"layers.{layer}.{branch}_norm.weight", (h,))
            def compute(x):
                x = g.rms_norm(x, norm, eps)
                if branch == "attn":
                    return attention(layer, x)
                return _add_moe_branch(g, streamed, checkpoint.index, cfg, layer, x, tokens, fp8_block=32,
                                       compact_scales=compact_scales)
            state, prior_mix = _add_hc_branch(
                g, streamed, checkpoint.index, cfg, layer, branch, state, compute,
                carry_pre_mix=True, previous=prior_mix)
    if target_nodes:
        g.set_metadata("dspark_target_state_nodes", ",".join(map(str, target_nodes)))
        g.set_metadata("dspark_target_state_copies", copies)
    final_norm = _fp32_graph_weight(g, streamed, checkpoint.index, "final_norm", "norm.weight", (h,))
    g.rms_norm(g.hc_collapse(state, prior_mix, h, copies), final_norm, eps)
    return g, streamed


def convert_text(model_dir, output, *, prefill_seq_len=32, n_ctx=1024,
                 dspark_target_state=False, compact_scales=False):
    import tempfile
    from deepseek_v4 import _add_engine_boundary_weights, _ref
    from safetensors_stream import fp32_streamed_weight
    from transpile import save_package

    if prefill_seq_len < 2 or n_ctx < prefill_seq_len or n_ctx < 128:
        raise ValueError("invalid text model context or prefill sequence length")
    checkpoint = V41TextCheckpoint(model_dir)
    cfg = checkpoint.config
    if compact_scales and (cfg["hidden_size"], cfg["moe_intermediate_size"]) != (5120, 2304):
        raise ValueError("compact scales require V4.1 5120 × 2304 routed experts")
    metadata = build_engram_metadata(checkpoint)
    target_layers = cfg["dspark_target_layer_ids"] if dspark_target_state else ()
    prefill, streamed = build_text_graph(checkpoint, metadata, prefill_seq_len, n_ctx, target_layers,
                                        compact_scales=compact_scales)
    decode, decoded = build_text_graph(checkpoint, metadata, 1, n_ctx, target_layers,
                                        compact_scales=compact_scales)
    streamed.update(decoded)
    _add_engine_boundary_weights((prefill, decode), streamed, checkpoint.index, cfg)
    # Store both BF16 boundary weights bit for bit. The head still accumulates in FP32.
    head = (dense_streamed_weight(checkpoint.index, "head.weight", bf16_bits=True)
            if checkpoint.index.tensor("head.weight").dtype == "BF16"
            else fp32_streamed_weight(checkpoint.index, "head.weight"))
    streamed[_ref("lm_head")] = head
    for graph in (prefill, decode):
        node = next(node for node in graph._nodes if node.weight_path == _ref("lm_head"))
        node.out_prec = head.precision
    streamed[_ref("embed_tokens")] = dense_streamed_weight(
        checkpoint.index, "embed.weight", bf16_bits=True)
    layers = []
    for layer in range(cfg["num_hidden_layers"]):
        layers.append({
            "layer": layer, "num_experts": cfg["n_routed_experts"],
            "gate_up": {"weight": _ref(f"layer_{layer}_experts_gate_up"),
                        "rows_per_expert": 2 * cfg["moe_intermediate_size"], "cols": cfg["hidden_size"]},
            "down": {"weight": _ref(f"layer_{layer}_experts_down"),
                     "rows_per_expert": cfg["hidden_size"], "cols": cfg["moe_intermediate_size"]},
        })
    package = {
        "model_name": "DeepSeek-V4.1-Flash-1017", "architecture": "deepseek-v4",
        "model_variant": "deepseek-v4.1", "n_ctx": n_ctx, "prefill_seq_len": prefill_seq_len,
        "num_layers": cfg["num_hidden_layers"], "hidden_size": cfg["hidden_size"],
        "num_heads": cfg["num_attention_heads"], "num_kv_heads": 1, "head_dim": cfg["head_dim"],
        "rope_dim": cfg["qk_rope_head_dim"], "rope_theta": cfg["rope_theta"],
        "vocab_size": cfg["vocab_size"], "num_experts": cfg["n_routed_experts"],
        "quantization": "native-fp8-mxfp4",
        "moe_expert_storage": {"version": 1, "layout": "expert_interleaved_v1",
                               "num_experts": cfg["n_routed_experts"], "layers": layers},
    }
    with tempfile.TemporaryDirectory(prefix="mollm_v41_graph_") as temporary:
        save_package(str(output), prefill, decode, temporary, package,
                     tokenizer_path=str(checkpoint.index.root / "tokenizer.json"),
                     streamed_weights=streamed)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Convert DeepSeek V4.1 text weights, without MTP.")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefill-seq-len", type=int, default=32)
    parser.add_argument("--n-ctx", type=int, default=1024)
    parser.add_argument("--dspark-target-state", action="store_true",
                        help="export the target hidden inputs required by the official DSpark drafter")
    parser.add_argument("--compact-expert-scales", action="store_true",
                        help="include experimental lossless MXFP4 scale masks for routed experts")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    convert_text(args.model_dir, args.output, prefill_seq_len=args.prefill_seq_len, n_ctx=args.n_ctx,
                 dspark_target_state=args.dspark_target_state, compact_scales=args.compact_expert_scales)
