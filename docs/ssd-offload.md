# Running Large MoE models with SSD offload

mollm runs Qwen3.5-122B-A10B, Qwen3.8-Flash-Next, DeepSeek-V4-Flash, and
Hy3-295B-A21B on a 48GB Apple Silicon Mac without keeping the complete model
resident. Always-used dense weights stay locked in RAM, while asynchronous
`pread` workers fetch only the routed MoE expert pairs from the package. A
bounded RAM cache, configured with `--expert-cache-mb`, retains recently used
expert pairs.

The shared cache also serves remote and mixed transports. Its options use
`--expert-` and its benchmark counters use `expert_cache_` (formerly `moe_ssd_`).
The previous `--ssd-` cache flags remain accepted as aliases. File-specific controls
such as `--ssd-io-decode-poll` still refer to local storage.

## Cache policy

The default uses one shared cache instead of fixed per-layer quotas. Eviction
adapts to cache pressure: when a layer's fair share cannot hold its current
route, entries from layers already executed in this pass are recycled first;
when the route fits, Least-Stale ordering instead preserves cross-token hits.
A next-layer router prediction submits low-priority reads before the following
MoE layer needs them.

On macOS, the expert cache is pinned by default. Without pinning, the VM
compressor may compress cold anonymous expert buffers and later decompress them
inside matmul. This can make a larger cache slower despite a higher hit rate.
Use `--no-lock-expert-cache` when system-memory headroom matters more than stable
decode throughput.

Historical cache-policy isolation run: real chat prompt, four CPU threads, 16 prompt tokens, 128 generated tokens,
`warmup=1`, and five independent process runs:

| 16 GiB cache policy | Decode | Expert-cache hit rate | Avg. SSD reads / generated token |
|---|---:|---:|---:|
| Legacy equal per-layer cache, no prediction | 10.89 t/s | 74.5% | 0.54 GB/token |
| **Shared cache + cross-layer prefetch** | **12.70 t/s** | **89.3%** | 0.59 GB/token |

The default row locks both dense weights and the expert cache. The prediction
uses somewhat more SSD bandwidth but hides enough latency to improve
interactive decode. With a longer 256-token context, the strict `pp256 + tg64`,
`warmup=3` five-process median refreshed on 2026-07-27 is 51.06 pp / 13.11 tg.

## Cache-size sweep

This sweep was rerun on 2026-07-29 using the prompt “给我讲一个故事”, greedy
decoding, 16 prompt tokens, 256 generated tokens, `warmup=0`, and three
independent processes per cache size.

| Expert RAM cache | Decode | Peak RSS | Expert-cache hit rate | Avg. SSD reads / generated token |
|---:|---:|---:|---:|---:|
| **1 GiB** | 12.38 t/s | **5.90 GiB** | 47.9% | 1.72 GB/token |
| **10 GiB** | 16.19 t/s | 14.64 GiB | 83.5% | 0.75 GB/token |
| **16 GiB** | **16.53 t/s** | 20.60 GiB | **88.6%** | **0.51 GB/token** |

Ten GiB is within 2.1% of the 16 GiB throughput while using about 6 GiB less
peak RSS. The 1 GiB configuration demonstrates that the 122B package can run
at about 6 GiB peak RSS, at the cost of substantially more SSD I/O.

The tables above use the original combined-run counter: logical routed-expert
bytes successfully loaded by demand or prefetch across both prompt prefill and
decode, divided by generated tokens. It excludes dense-weight and CPU-sidecar
loading and is not a direct measurement of filesystem or physical-device
traffic. In particular, it must not be combined with decode-only throughput to
estimate a bandwidth roofline.

Current `mollm_bench` output takes a statistics snapshot after prefill and
resets counters before timed decode. It reports separate `expert_cache_prefill_*`
and `expert_cache_decode_*` keys. Within each phase:

- `logical_load` is the logical size of cache entries whose load completed;
- `demand_origin_load` and `prefetch_origin_load` split entries by the request
  that originally created their residency;
- `useful_prefetch` counts prefetched entries when first consumed;
- `unused_prefetch_evicted` counts prefetched entries evicted before use;
- `expert_bytes_acquired` counts routed-expert bytes handed to compute,
  including cache hits;
- `wait_ms` is foreground time blocked in expert acquisition.
- `slot_waits` and `slot_wait_ms` isolate waits caused by every eviction
  candidate still loading; zero means foreground time was spent waiting for
  the requested expert itself rather than for cache capacity.

Loads and usefulness can occur in different phases. For example, a prefetch
completed near the end of prefill appears in prefill load bytes, while its
first use can appear in decode useful-prefetch bytes. All byte counters remain
logical application-level quantities rather than physical NAND traffic.

Cache capacity must leave room for dense weights, KV cache, runtime buffers, and
other applications.

### Resident experts with PLE paging

On CPU or CUDA, `--offload-ple` extends the default resident mode: eagerly load and
lock every routed expert, lock the dense working set and its prepared CPU
layouts, and leave the PLE embedding table file-backed and demand-paged.
Qwen3.8-Flash-Next has about 67.55 GiB of non-PLE weights and a 47.68 GiB PLE
table. Allow additional RAM for runtime buffers and KV state.

For experimental large-page-backed resident experts on Linux, set
`MOLLM_RESIDENT_EXPERT_ARENA=1`. The allocator reads experts directly into one
locked anonymous arena with 64-byte-aligned slices and transparent huge-page
advice; it does not retain a second expert copy. Actual huge-page allocation is
up to the kernel. The option is off by default (`0` also disables it), does not
change demand-cache allocation or global memory policy, and fails resident
loading if allocation or locking fails. See [performance.md](performance.md)
for the measured CUDA configuration and current validation scope.

`MOLLM_RESIDENT_EXPERT_ARENA=cuda-device` is a separate experimental CUDA
storage mode: a single device allocation holds the prepared expert payload,
with no retained full host copy. I/O workers use small reusable host staging
buffers and finish their asynchronous transfers before publishing ready views.
Resident CUDA layer leases expose device pointers; ordinary CPU expert leases
instead own temporary host copies for the duration of the lease. The legacy
CPU-pointer-only `acquire` API rejects this mode. CPU-only builds reject device
arena allocation, and allocation failure aborts loading. The default remains
unchanged. On GB10 this still consumes unified physical RAM: a lower process
RSS reflects driver accounting, not removal of the expert weights. A first
full-model run measured 35.54 decode tok/s, which does not establish a speedup
over the large-page host arena. Five cache/provider/CUDA/PLE/tiny-model
regression tests pass with this option enabled.

```bash
./build_i8mm/mollm_chat --package qwen38_flash_next_nvfp4.mollm \
  --offload-ple --threads 8 --n-ctx 2048
```

This mode reuses the per-expert provider (including NVFP4 scales), sizes its
pool for all registered experts, and completes all expert reads before
generation. It does not copy the full package into a second resident buffer.
Startup takes longer; subsequent expert requests hit RAM. PLE page faults can
still read the package, so keep it on local storage for inference.

For CUDA, add `--device cuda` using a CUDA-enabled build. On coherent-memory
devices such as GB10, CUDA reads the resident NVFP4 expert buffers directly:
expert and shared-expert projections run on GPU. Fully resident providers
lend the complete layer through long-lived leases; ungrouped route selection
stays on GPU, prefill groups jobs by expert, and eligible Q4 decode replays a
cached MoE CUDA graph. Descriptor tables are tiny metadata, not another copy
of the expert matrices. Leases are released after outstanding device work
finishes, before provider teardown. Demand caches retain per-call leases and
CPU route selection and are never pinned in full by this optimization.
This requires both pageable-memory access and host-page-table support,
checked at runtime. Other devices/layouts use the reference bridge. PLE lookup
stays on CPU and demand-paged; its gate and dilated convolution run on CUDA.
CUDA also allocates device copies of supported dense
weights, so allow additional memory beyond the CPU resident estimate.
`MOLLM_CUDA_DISABLE_NVFP4_MOE=1` restores the reference MoE bridge for numerical
or performance comparisons without changing the loading policy.
`MOLLM_CUDA_DISABLE_RESIDENT_ROUTES=1`,
`MOLLM_CUDA_DISABLE_NVFP4_GROUPING=1`, and
`MOLLM_CUDA_DISABLE_MOE_GRAPHS=1` disable individual optimizations for diagnostics.
On GB10 with CUDA 13, build with `-DCMAKE_CUDA_ARCHITECTURES=121a` to enable
the architecture-specific FP4 conversion instructions. A plain `121` build
uses the compatible conversion fallback.

The option requires a package with PLE weights, resident mode, enough RAM,
and a sufficient OS locked-memory allowance (`ulimit -l`). It rejects
`--mmap`, `--expert-cache-mb`, and Metal devices. Locking failure aborts the
load rather than silently falling back to paging. `--no-load-warmup` and
`--no-lock-dense-weights` do not disable its residency guarantee. Without this
option, existing loading behavior is unchanged.

Qwen3.8-Flash-Next NVFP4 reaches a best observed 16.2 prefill and 21.8 decode
tokens/s in real-prompt interactive generation with eight CPU threads and a
20 GiB expert cache. This is not a strict five-process median. A controlled
four-thread / 16 GiB real-prompt run reaches a five-process median of 18.70 pp /
15.74 tg; its 64-token decode loads 206.6 MB of logical expert data per token.
The synthetic warm-cache run reaches 21.37 pp / 22.21 tg but has no timed SSD
cache misses.

## Trace SSD overlap

Both `mollm_chat` and `mollm_bench` accept `--trace <path.json>` and write a
Chrome Trace / Perfetto timeline. It includes prefill/decode, per-layer routing
and expert compute, cache requests and acquisition, merged worker `pread`
operations, and flow arrows from queued reads to their workers.

```bash
./build/mollm_bench \
  --package /path/to/qwen35_122b_a10b_w4g128_ssd.mollm \
  --expert-cache-mb 16384 --expert-io-workers 8 --threads 4 \
  --prompt "Give me a short story" --max-new-tokens 128 --warmup 1 \
  --trace /tmp/mollm_122b_trace.json
```

Open the resulting JSON in [Perfetto](https://ui.perfetto.dev/).

![Chrome Trace / Perfetto view of decode, MoE execution, and SSD I/O workers](../assets/ssd_io_trace.png)

### Cross-layer expert prefetch

With a global demand cache, single-token decode can prepare the next MoE layer
while the current layer runs. Use `--no-expert-cross-layer-prefetch` for a
demand-only comparison. The graph submits a ranked list of expert IDs through
`ExpertProvider`. The target layer still executes its own router and computes
with the weights and scores it selects.

* **Producing a hint.** An executor snapshots a live activation, then a worker
  evaluates the target router. On matching gated-residual graphs the worker
  applies the target branch's group normalization and learned read gates to
  the earlier residual. CPU captures it before the current normalization.
  CUDA captures it after normalization dispatch, while the input is still
  live and a fused residual can be restored for readback. Other eligible graphs
  use the preceding MoE input. A token-to-expert table can supply exact IDs directly.
  CPU and CUDA share the provider interface and keep their own compute paths.
* **Choosing reads.** Each hint names a forward pass and a target layer. For
  ranked predictions the cache learns how often a candidate that was absent
  at its rank later appeared in the actual route. It shortens the tail as the
  fraction of time with reads in flight between consecutive decode passes
  increases. Two consecutive fully hot routes suppress the next estimated
  prediction for that layer. A cold route enables it again. Exact token-table
  hints bypass both heuristics.
* **Dispatching and expiring.** The I/O worker takes demand first and reserves
  a slot for a speculative expert only when it can issue the read. At most two
  speculative experts can be in flight. Real demand joins any matching load
  and the layer's ready queue publishes the complete weight pair. Demand for
  the target layer expires its remaining candidates. Starting another pass
  also invalidates outstanding hint lists. Physical reads already in flight
  complete normally.
* **Reusing a slot in the active layer.** CPU confirms the last use of each
  weight pair when a single-token ready batch finishes all projections. CUDA
  can confirm it after the existing demand wave event or full-batch device
  synchronization succeeds. A hint can reuse a slot if it comes first in the
  global eviction order, has no borrowers, and is outside the set retained
  for the next pass.
  A new request or borrow invalidates the earlier confirmation. CPU streaming
  refills keep the active slots available for outstanding demand.

The transport reports occupancy and dispatch capacity. Package offsets,
splitting reads over QPs or storage devices, and registration of destination
buffers stay inside the I/O path. A trace can follow `next_layer_router`,
`hint_experts` and `pread.prefetch` through to `wait_ready_batch`. On matching
CPU and CUDA graphs it also shows `next_layer_residual_projection`. Compare
decode-only foreground wait, actual bytes read and tokens/s together. A
correct prediction can help by making more experts ready for the same CPU
batch even if foreground wait changes little.


### Local paired-expert reads

On Linux, `MOLLM_SSD_DIRECT_IO=1` with an `expert_pair_v2` demand cache uses one
native AIO submitter. `--expert-io-workers` sets its maximum outstanding reads.
Each completion publishes that expert to the shared CPU/CUDA ready queue.
If the kernel cannot create the AIO context the cache uses blocking direct-read
workers. The benchmark reports completed direct bytes and transport active time
(the union of intervals with outstanding reads) for each phase.

With CUDA, `--ssd-io-decode-poll` keeps the native AIO worker runnable during
decode. It polls the submission queue between reads and checks for completed
reads while I/O is outstanding. The foreground continues to block while
waiting for experts. This can use one logical CPU during decode. At the end of
the request, the worker drains outstanding reads and sleeps. The default
local policy uses blocking waits. `--no-expert-decode-poll` disables decode
polling for all expert queues.

On macOS the file transport requests uncached access with `F_NOCACHE` and
serves reads with the existing worker pool.

### DeepSeek V4.1 MXFP4 expert options

The default converter writes the original E8M0 scales. For 5120 × 2304
experts, `models/deepseek_v41.py --compact-expert-scales` also writes an
optional CUDA lookup mask after each expert's raw scales. The mask encodes
rows containing only E8M0 codes 120 and 121. Other rows use the original
scales. This increases the package size and the bytes per cache slot.
Existing packages work without conversion.

CUDA groups compatible prefill rows by default. Set
`MOLLM_CUDA_MXFP4_PREFILL_READY=1` to batch ready experts on the supported
coherent host path. Setting `MOLLM_CUDA_DISABLE_MXFP4_PREFILL_GROUPING=1`
disables both optimizations for comparison.

`MOLLM_SSD_IO_DEPTH` overrides the requested expert read queue depth with
a positive integer. The transport can cap the depth. By default the
requested depth follows the configured number of I/O workers.

### Optional CUTLASS MXFP8 prefill on DGX Spark

For DeepSeek V4.1 Flash 1017, configure a CUDA build with an existing
CUTLASS checkout. The tested CUTLASS revision is
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`. This option requires CUDA
12.9 or later and a single SM121a target.

```sh
cmake -S . -B build_cuda -DMOLLM_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a \
    -DMOLLM_CUTLASS_ROOT=/path/to/cutlass
cmake --build build_cuda -j
```

A CUTLASS build automatically enables eligible prefill GEMMs with at least
128 input rows. No runtime switches are needed.

- Attention Wq_b, Wo_a and Wo_b unpack exponent planes one group at a time
  into reusable CUDA scratch and preserve the BF16 output boundary.
- The Engram projection reads resident E4M3 codes directly and expands
  block scales into scratch. Engram I/O is unchanged.
- The shared expert in the host MoE bridge reuses packed activations for
  gate and up, applies the existing clipped SwiGLU and BF16 rounding,
  and packs the result for down. Routed MXFP4 experts are unchanged.

At shutdown, stderr reports the number of attention projections, Engram
projections and shared FFNs that used CUTLASS. The model file and expert
cache layout stay unchanged. Tensor Core accumulation can change logits
and generated tokens. Short inputs, unsupported layouts, single-token
decode and DSpark verification retain their original paths.

Leave `MOLLM_CUTLASS_ROOT` empty to build without a CUTLASS dependency.

### DeepSeek V4.1 runtime context

For V4.1 text packages, set `--n-ctx` for the prompt plus generated tokens.
The engine can grow the compressed KV, index key and candidate buffers at
load time beyond the capacity recorded by the converter. For example, a
1017 package exported with a 1024-token context can run with `--n-ctx 4096`.
The engine keeps the sliding window and RoPE settings from the model.
Larger contexts require additional memory. Prefill chunk limits still apply.

The CUDA index fast path handles up to 1024 visible compressed keys per
layer. Longer prefixes can use the existing CPU index fallback. The visible
key count depends on the layer's compression ratio.

### Engram reads during CUDA inference

For mapped DeepSeek V4.1 packages with direct Engram reads, CUDA can start
reading at graph entry for prefill, single-token decode and DSpark batch
verification. The loader registers the immutable table metadata before the
first prompt. A single worker reads the tables in graph order using the
unpadded input tokens and mapped history. Paired prefill shares one request
across both tiles. The worker sleeps between requests and drains before the
engine unmaps the package.

Each table reuses an FP32 buffer sized to the largest request seen, up to
2,048 tokens or 48 MiB per table, whichever comes first. Flash 1017 needs
24 KiB per token per table, or at most 96 MiB for both result buffers.
The graph reads any remaining suffix on demand. The normal lookup still
computes and checks every row ID before using the result at that position.
After DSpark restores an accepted prefix, its saved history can seed the next
request. Missing history or a row mismatch falls back to synchronous lookup.

With batch prefetch enabled, prompts of at least 32 positions read each
distinct row once per table. The worker restores token order in the same
output buffer. It requests up to 256 Engram reads in flight (128 rows),
falling back to 64 if the larger queue cannot open. This raises the aligned
read buffer from 512 KiB to 2 MiB. Short requests still issue at most 64 reads
per batch. During paired prefill, the worker may finish a batch already in
flight but waits between batches of later tables while MoE executes.

By default, only single-token decode starts reads early. Set these variables
before loading the engine. Neither changes expert prefetch or expert queue
depth.

- `MOLLM_ENGRAM_BATCH_PREFETCH=1` also prefetches prompts and verification batches.
- `MOLLM_ENGRAM_PREFETCH=0` disables all early Engram reads.
