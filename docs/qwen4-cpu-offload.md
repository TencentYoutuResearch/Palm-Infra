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
  --expert-cache-mb 4096 --threads 4 --n-ctx 2048 \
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
width. CPU and Metal lookup implement both BF16 and FP8 rows.

This produces NVFP4 **weights**, not a calibrated Blackwell W4A4 checkpoint.
No activation scales are invented. CPU execution uses the existing NVFP4 weight
kernels. Metal supports compressed NVFP4 matrix multiplication and routed MoE
through the generic expert provider/cache interface.

## Metal operator coverage

For subsequent generic GEMM/scratch-pool work, numerical limits and performance
evidence, see [Metal inference performance](metal-performance.md). The token-ID
matches reported below describe their specific checkpoints; later changes to
FP32 accumulation order can change greedy generation.

Backend dispatch is organized by operation and dtype, with no model-name checks:
PLE lookup/gating/convolution live in `ple_ops`, NVFP4 matrix multiplication in
the existing matmul backend, and NVFP4 routed execution in `MetalMoeOps`.
Group RMSNorm, gated residual reduce/inject and general tile operations extend
their existing operator modules. PLE tables remain host-pageable; only selected
rows are staged for GPU processing.

The native NVFP4 MoE path supports softmax routing with one expert group,
resident weights or provider leases, and shared experts. Small resident batches
keep routing, expert buckets and projections on Metal. Larger batches and
nonresident providers retain host grouping and compressed-weight requests.
Unsupported routing variants fail explicitly under
`--require-native`. Metal supplies a generic host-visible weight allocator to
the shared cache. Transport reads fill Shared Metal buffer contents directly;
leases expose the buffer handles and remain pinned until GPU completion. Both
resident and demand-cache modes use this storage, with no per-forward weight
copy. Host-only providers retain the staging path. Waves retain up to eight
experts or 32 MiB of copied payload (one oversized expert is allowed); native
streaming flushes before releasing capacity needed by the next borrow.
Long-context QSA coverage is not established.
Projection scratch is reused across experts with device buffer barriers; route-ID
buffers remain separate to avoid host overwrite before GPU consumption. The last
wave and shared-expert accumulation complete in a single submission. Tests cover
immediate host-slot recycling and more than eight selected experts across waves.

Validation: all 103 CTests pass, including CPU/Metal numerical comparisons,
provider lifetime tests and native-only rejection. A real-model smoke test with
`--device metal --require-native --expert-cache-mb 512 --n-ctx 2048`, prompt
`请用两句话介绍你自己。`, greedy sampling and 32 generated tokens matches the
frozen CPU token IDs exactly. It also exposed and fixed the GDN fused decode
kernel ignoring sigmoid output gating. Smoke throughput was approximately
14.53 prompt and 2.78 generated tokens/s; this is not a controlled benchmark.

The small-M NVFP4 path now computes four output rows per SIMD group, sharing
vectorized activation loads and decoding packed bytes in groups of eight.
It preserves row globals and both weight layouts. Dispatch retains the reference
kernel for single-token K < 1024, where the extra row accumulators did not help.
This follows the multi-row/input-reuse approach in MLX's floating-point QMV
implementation (reviewed at `f581aec46495d8a3a95d2c01f46e0b8b9faf842d`), adapted
to this package layout; it does not import MLX code or dependencies.

Run `test_metal_extended_ops --bench-nvfp4` for a resident-weight microbenchmark:
seven measured batches of 100 dispatches, reporting median wall time per dispatch
including encoding and batch completion. The current harness warms the first
shape for at least 500 ms. Older reference comparisons use captured binaries;
production reference/legacy overrides have been removed. This measures neither
expert transport nor model latency.

Local microbenchmark for N=1024, K=2048 measured 31.73 -> 13.78 microseconds
at M=1 and 125.22 -> 33.99 at M=4. A sequential, single-run short-prompt model
comparison measured decode 3.13 -> 3.27 tokens/s (prefill 13.60 -> 15.43), with
all 32 generated token IDs identical. These model numbers have no repeat-based
confidence estimate. Raw logs and protocol are under the workspace's
`bench-results/nvfp4-metal-qmv/`; do not treat them as a strict pp256/tg64 result.
After bounded wave submission and scratch reuse, the same short-prompt smoke
measured prefill 20.60 and decode 3.69 tokens/s, with identical 32 token IDs.
This is another single-run observation, not a repeated performance comparison.

## Resident Metal profiling

Metal now accepts `--offload-ple` for native provider-supported MoE precisions.
It eagerly loads and locks every expert and dense non-PLE weight, leaving the
PLE table pageable. It is incompatible with `--mmap` and `--expert-cache-mb`.
The original profiling below used host residency and temporary GPU copies;
the native allocation implementation described below replaces that path.

Set `MOLLM_METAL_SCHEDULE_PROFILE=1` to record inclusive dispatch wall times,
MoE phase breakdowns and GPU execution intervals at natural completion points.
It inserts no extra waits, unlike `MOLLM_METAL_PROFILE`. Nested scopes overlap;
do not add wait times to sampled GPU intervals. The GPU samples omit command
buffers submitted outside the instrumented completion points, so they are not
a complete per-kernel GPU attribution.

On the 48 GiB machine, the same greedy32 short-prompt smoke with
`--offload-ple` loaded 18.25 GB of experts and measured 4.45 decode tokens/s,
15.50 prefill tokens/s and 21747.8 MiB peak RSS. Decode expert misses, logical
read bytes and cache-wait time were all zero. All 32 generated token IDs match
the CPU baseline. Decode wall time was 6969.78 ms; MoE copied weights for
2199.60 ms and borrowed experts for only 6.32 ms. Device-wait scopes within
MoE took 4266.49 ms, including GPU execution. These are single-run profiled
observations, not repeat-based speedup claims. Raw logs are in the workspace's
`bench-results/nvfp4-metal-profile/`.

### Native weight storage

`AcceleratorBackend::weight_storage_allocator()` now supplies owned, host-visible
native allocations through `runtime/weight_storage.h`. Metal allocates Shared
buffers; the cache reads directly into their contents and attaches device handles
to borrowed tensors. The provider owns the allocation, and GPU consumers retain
leases through completion, including error exits. Demand eviction therefore
cannot recycle weights still being read by the GPU. No model-name dispatch or
second expert payload is introduced. Dense INT8 weights and their scales also
receive Shared storage; direct CPU edits are visible to GPU consumers.

All 103 CTests pass, including real cache/transport tests in resident and demand
modes, multi-wave native MoE numerical parity, allocation teardown, allocator
replacement rejection and coherent CPU writes to INT8 weights/scales.

Real-model native Metal validation with `--offload-ple`, the same short prompt,
greedy32, threads4, ctx2048, warmup1 and repeat3 measured median prefill 40.39 and
decode 13.49 tokens/s. Reported peak RSS was 18003.1 MiB. Every run matches the
CPU baseline's 32 generated token IDs. Profiling records native expert pairs
and no `copy_weight` calls. A separate 512 MiB demand-cache smoke also matches
CPU token IDs and performs no per-forward expert copies. These are short-prompt
results, not pp256/tg64 comparisons. Raw logs and summary are under the workspace's
`bench-results/nvfp4-metal-native-storage/`.

### Device routing for resident decode

For single-token decode, providers that explicitly support
`borrow_resident_layer()` can now expose the complete native layer to Metal
argument-buffer tables. The backend pins those leases until teardown, and the
provider must outlive it. Routing IDs stay on GPU; two selected-expert projection
dispatches process all top-k experts, followed by device reduction. There is no
per-layer host routing readback or expert-completion wait. Shared experts retain
the existing compute path. At this checkpoint, nonresident providers and
multi-token prefill kept the bounded scheduling path. Current small resident
prefill batches also use device routing; see `metal-performance.md`. The table supports up to 1024 experts, consistent
packing per projection, and the existing single-group softmax routing contract.

Routes are sorted by expert ID before accumulation. Short dot products preserve
the old single-row reduction order; changing that reduction changed greedy
generation even though tolerance-based operator tests passed. The retained
version matched all 32 CPU baseline token IDs over repeated real-model runs at
that checkpoint; subsequent GEMM updates changed greedy continuations as recorded
in `metal-performance.md`.
Unit tests cover both packing layouts, distinct expert payloads, shared experts,
resident/demand providers and release of table leases at backend teardown.

The captured comparison binary supported forced host routing for measurement.
That override has since been removed. Normal execution selects device routing
when the provider offers full native residency and the batch fits the supported
shape limits. Profiling records `moe.decode.device_routing` and
`moe.prefill.device_routing`; their call counts are diagnostic, not durations.

Same-binary sequential comparison (host routing, then device routing), with
native resident weights, the same greedy32 real prompt, threads4, ctx2048,
warmup1, repeat3 and scheduling profiling enabled, measured median decode
12.70 -> 23.34 tokens/s (1.84x). All six measured runs match the CPU baseline's
32 token IDs. All 103 CTests pass. This improvement targets single-token decode;
prefill uses the existing path. The short prompt, sequential run order and small
repeat count limit performance generalization. Raw logs, binary SHA256 and the
summary are in `bench-results/nvfp4-metal-device-routing/` under the workspace.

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
