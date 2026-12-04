# Qwen4 BF16 checkpoint conversion and CPU offload

`models/qwen4_exp.py` accepts `qwen4_moe` BF16 checkpoints in addition to
prequantized `qwen4_exp` checkpoints. This is a text-only, short-context
bring-up path: no vision or MTP is exported. Contexts above the QSA budget
are rejected by the existing graph builder.

Build `mollm-quantize` first, then run:

```sh
MOLLM_QUANT_HELPER=build/mollm-quantize python models/qwen4_exp.py \
  /path/to/Qwen4-35B-A3B qwen4_nvfp4.mollm \
  --prefill-seq-len 32 --n-ctx 2048 --nvfp4-method max

build/mollm_bench --package qwen4_nvfp4.mollm --device cpu \
  --ssd-cache-mb 4096 --threads 4 --n-ctx 2048 \
  --prompt '请用两句话介绍你自己。' --no-think --max-new-tokens 64
```

The current source directory uses `tokenizer-compat/tokenizer.json` and
`tokenizer-compat/chat_template.jinja`. A source with tokenizer files directly
in its root is also supported. These files must describe the original vocabulary;
conversion does not construct or alter token IDs.

## Quantization contract

Each expert's gate, up, and down projection is quantized separately. For each
projection, max/RTN uses `global = amax / (6 * 448)` (one for an all-zero
projection), FP8 E4M3 block scales with blocks of 16 K elements, and E2M1
round-to-nearest-even values. Nonzero scales are clamped to the minimum E4M3
subnormal before conversion. Negative zero is representable. Source BF16 is
decoded directly to FP32, without an intermediate FP16 conversion.

`--nvfp4-method mse` searches all 126 positive finite E4M3 scale codes for
each block at the same global scale, minimizing squared reconstruction error.
It requires no calibration inputs and costs substantially more conversion time.
It does not implement Hessian calibration, GPTQ, or activation quantization.

Conversion holds one expert's unquantized projection at a time. Temporary
quantized files are assembled into the existing `expert_pair_v2` package layout:
four-row packed codes, E4M3 block scales, and FP32 per-row globals. Separate gate
and up globals survive fusion. Dense projections use the existing C++ W4G32
quantizer; token embeddings remain FP16 and the LM head uses W8PC.

The PLE table is copied byte-for-byte as little-endian BF16, with no FP8 or FP16
conversion. It remains an mmap-backed lookup table and is excluded from dense
warmup/pinning. `PLE_LOOKUP` parameter 8 tags BF16 rows; older graphs default to
FP8 rows. RAW_U8 table shapes count bytes, so BF16 rows have twice the embedding
width. Only CPU lookup implements the new tag.

This produces NVFP4 **weights**, not a calibrated Blackwell W4A4 checkpoint.
No activation scales are invented. CPU execution uses the existing NVFP4 weight
kernels. Metal NVFP4 compute is not implemented yet.

## Validation and baseline

`test_nvfp4_quantize` covers E2M1 tie handling, zero and invalid input,
independent scalar reconstruction, MSE error, expert layout and separate gate/up
globals. `test_ple` covers byte-exact BF16 gathering, including values outside
FP16 range. `test_qwen4_exp_graph` checks byte widths and the BF16 graph tag.

Weight reconstruction tests do not establish model quality. Check real text
generation and model-level loss separately. Freeze the package, source revision,
binary, token IDs, cache capacity and benchmark command before comparing cache
or transport changes. The CPU baseline intentionally retains the existing
`MoeSsdCache` implementation until the initial measurements finish.

### Initial CPU measurements (2026-12-04)

Before the cache rename, revision `bc194df`, Apple M5 Pro / 48 GiB RAM,
NVFP4 max/RTN experts, BF16 PLE, W4G32 dense weights and W8PC head:

| Expert cache | Prefill tokens/s | Decode tokens/s | Peak RSS (MiB) |
|---|---:|---:|---:|
| 512 MiB | 33.16 | 17.25 | 3266.0 |
| 4096 MiB | 35.57 | 36.57 | 6355.3 |

These are medians of three repeats **within one process**, after one warmup,
using four CPU threads, 256 dummy input tokens, 64 generated tokens, greedy
sampling and context 2048. They are diagnostic baselines, not five-process
medians or real-prompt quality measurements. Generated token IDs matched across
all repeats and both cache sizes. The larger-cache decode was nearly entirely
warm, so its throughput does not establish cold-storage performance.

The exported package is 61,876,868,164 bytes. Its 40,960,917,504-byte PLE table
was sampled at the beginning, middle and end of all 128 source shards; all 384
byte comparisons matched. A separate 18-input-token / 32-output-token Chinese
prompt produced coherent text; this is a smoke check, not a model-quality score.

Local commands, frozen binary, logs, token IDs, package metadata and sampled
quantization errors are under
`../bench-results/qwen4-nvfp4-cpu-baseline/` relative to the main repository.

Reference: NVIDIA Model Optimizer
[`NVFP4QTensor`](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/qtensor/nvfp4_tensor.py).
