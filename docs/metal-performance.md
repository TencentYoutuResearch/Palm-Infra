# Metal inference performance

Optimizations belong to the backend's operators, storage formats and provider
capabilities. Dispatch must not depend on a model name. Qwen4-35B-A3B is one
local validation package; its name is not a kernel-selection condition.

## Batch ready NVFP4 experts from the demand cache

Single-token Metal MoE can borrow just the selected, already-ready native cache
entries and submit their projections through one temporary argument table.
The table and leases belong to the current command, rather than the model.
The command context releases them after GPU completion at an existing host-read
or graph boundary, removing the operator-local completion wait. A missing,
loading or host-only entry keeps the bounded streaming/copy path. A demand
cache remains evictable and never gains permanent resident-layer leases.
Score order is preserved for cross-token cache retention; projection/reduction
use expert order. No new kernel or runtime switch is added.

On M5 Pro, the same 33-token real chat prompt with greedy 128-token generation,
threads4, ctx2048 and a 12GiB cache reaches zero prefill/decode misses and zero
expert transport bytes after warmup. The final frozen BAAB comparison
(warmup2/repeat3) measured **29.205 → 34.390 decode tok/s**, a median paired
**+17.20%**. All twelve generated sequences match. An earlier pre-cleanup ABBA
measured +19.80%; use the final frozen result for this implementation.
This is a demand-cache improvement, not parity with resident execution:
CPU routing readback still requires one host synchronization per layer.

All 108 CTests pass. GPU Validation covers extended provider/Metal operations
and command-owner lifetimes, plus matched real-model 64-token output. The
105/467-target decode loss CSVs are byte-identical to the previous demand path.
Tests check host-only recycling, native cache offsets/layouts, release before
backend teardown, asynchronous command prefixes and context destruction.
Matched 512MiB-cache generation retains all 128 token IDs; its I/O-heavy timing
is recorded separately and is not an all-hit throughput claim. Protocol,
frozen binaries/metallibs and logs are under
`bench-results/metal-demand-selected-batch/`.

## Reuse temporary demand-cache descriptor buffers

Ready NVFP4 cache batches allocate their argument tables from the existing
Metal graph scratch pool. Tables are cleared before filling the current route,
so unselected IDs cannot retain stale pointers. The pool reuses buffers only
after graph completion; resident tables keep their model lifetime. Weight
leases, eviction, transport, kernels and arithmetic are unchanged.

The same all-hit 12GiB real-prompt protocol above measured
**35.590 → 36.480 tok/s (+2.62% paired)** in ABBA (warmup1/repeat3), and
**35.450 → 36.315 (+2.42%)** in reverse BAAB (warmup2/repeat3).
All24 generated sequences match and timed decode misses are zero; a late
31.95tok/s candidate sample remains included. All108 tests pass, including
new repeated-graph/changed-route provider checks. Extended tests and a matched
64-token model pass GPU Validation;105/467-target decode loss CSVs are
byte-identical. An earlier reverse run contaminated by overlapping test
compilation is explicitly invalidated and excluded. Frozen pairs, hashes and
raw logs are under `bench-results/metal-demand-table-pool/`.

## Fuse cached NVFP4 down projections with route reduction

Ready native demand batches can use a raw E4M3 variant of the existing fused
NVFP4 down/reduction helper. It preserves per-expert globals, the BF16 boundary
and ordered top-k sum without building an FP16 scale sidecar or pinning a
complete layer. One-token K<1024,N>=128,top<=16 geometry and pipeline thread
limits select it; other cases retain separate projection/reduction. Resident
normal/FP16 variants keep their original scale conversion. No new runtime
switch or model-specific dispatch is introduced.

A same-Engine comparison uses one warm 12GiB cache, the same33-token chat
prompt and greedy128-token generation,threads4,ctx2048,workers8. The existing
unfused control is changed only between complete generations. Twelve randomly
ordered pairs measured **32.6659 → 35.5778 tok/s, +9.14% median paired**;
all twelve gains are positive (+7.28..+10.09%). Process CPU time does not rise.
All24 full greedy sequences match, with zero timed decode misses/reads. This
Engine-loop measurement includes LM-head sampling and excludes detokenization.
Frozen cross-process fixed-input replay measured +8.55%; separate greedy
process comparisons suffered large late slowdowns, so same-Engine pairs form
the acceptance evidence rather than filtered cross-process results.

All108 tests pass. Expanded demand/resident fused-vs-unfused tests include
negative/subnormal scales and varied globals. GPU Validation passes extended
provider/lifetime tests and matched real-model64-token output;105/467-target
decode loss CSVs remain byte-identical. Source,complete frozen pairs, hashes,
all timing samples and protocol are in `bench-results/metal-demand-raw-reduce/`.

## Reuse argument encoders instead of rebuilding reflection each layer

MetalPipelineCache retains argument encoders by function name/buffer index.
They are mutable, non-reentrant command-thread objects. A scope guard at both
call sites clears the argument-buffer binding on success or early return, so
cached encoders retain neither expert buffers nor descriptor tables. Kernels,
expert leases, eviction policy and weights are unchanged.

Fresh function+encoder creation measured56.8us per call; even with a cached
function, creating an encoder cost47.6us. Reusing the encoder avoids that setup
at each routed layer. A same-Engine12GiB-cache test uses an artifact-only
creation/reuse control, with identical GPU pipelines and weight addresses:
twelve random greedy128-token pairs measured **42.6327 → 47.7085 tok/s,
+11.90% median paired**, every pair positive (+9.62..+13.61%). Process CPU time
fell **0.8814 → 0.5641s per127 decode steps**. All24 full sequences match and
timed misses/reads are zero. No experimental control is shipped in production.
Frozen CLI ABBA independently measured+11.59% paired amid rate drift.

All108 tests pass. New tests verify reuse keys, independent function state,
unchanged descriptor bytes across unbinding/rebinding, changed buffer offsets
and weak-reference release. GPU Validation passes those lifecycle checks,
extended ops and a matched64-token model;512MiB-cache smoke matches, and
105/467-target decode loss CSVs are byte-identical. Full snapshots, hashes,
raw timing and instrumented comparison sources are under
`bench-results/metal-cached-argument-encoder/`.

## GPU routing over a warm demand-cache snapshot

Qualified native NVFP4 decode can execute a whole token against sparse, temporary
snapshots of already-ready experts. Admission requires consecutive hot passes,
quiet I/O, one provider and a supported state/writer plan. Cache capacity stays
bounded and snapshots are released after the token; this does not load or pin
the complete model as resident. Cold/unsupported graphs retain ordinary demand
execution. MTP remains outside this admission rule. No new runtime knob is added.

A GPU guard records true route IDs and maps missing/invalid selections to a
safe, declared cache resource for the trial. Readbacks copy routes only after
their own command completes and before scratch recycling. The provider validates
all routes before committing rank-sensitive retention, actual demand counters
and consumption tokens in layer order. Failed trials commit no route usage or
predictions. Native Metal blits back up recurrent/auxiliary state using reusable
storage; a miss restores it, KV lengths and the sampler, then replays once through
ordinary demand execution in the same forward epoch. Header-preserving KV views
are tracked; unknown state consumers/aliases decline admission.

On M5 Pro, the same Engine/cache/weights/pipelines used the33-token chat prompt,
greedy128 outputs (127 timed decode steps),threads4,ctx2048,workers8 and12GiB.
An artifact-only control changes admission between complete generations; each
arm warms once, then runs12 randomly ordered pairs. Median throughput was
**41.7922 → 56.4183 tok/s, +34.89% median paired**; all12 gains are positive
(+31.37..+37.95%). All24 full token sequences match, with zero timed misses,
transport bytes or replay. LM-head/sampling is included; detokenization is not.
Process CPU time rises **0.5960 → 1.0851s per127 steps**, since ready-view and
argument-table construction still occur every token. This is not resident parity.

All109 CTests pass, including transaction admission, all-or-nothing ordered
commit, deferred pin/consumption lifetimes, reference eviction, state-plan rejection
and native state-backup tests. GPU Validation covers extended operations, native
snapshots and the route guard, plus31 forced real-model replays. Normal forced
replay matches128 greedy IDs across127 retries; seeded sampling with repetition
penalty matches32 IDs across31 retries. These forced tests read no extra expert
bytes. A direct active-path check compares31 full248320-element raw logit vectors
bit-for-bit with admission disabled, and verifies31 snapshot trials and no retry.
The105/467-target PPL CSVs and512MiB-cache32-token outputs also match the frozen
baseline. PPL's decode_hidden still uses ordinary execution, so the direct-logit
check supplies the numerical evidence specifically for the new active path.

Production sources contain no experimental controls. Frozen binaries/metallibs,
raw paired samples, isolated control sources and validation logs are under
`bench-results/metal-ready-decode/` in the workspace. Absolute rates drift across
experiments; do not combine these timings with older resident measurements as
an exact gap or additive cost breakdown.

## Enumerate ready snapshots without repeated linear lookup

Ready snapshot construction now walks each layer's cache entries once, filters
the matching ready pair, sorts pointers by expert ID and creates the same native
views in that order. The old path queried every possible ID through a linear
layer scan. No weight/address, pin lifetime, accounting, GPU kernel or runtime
control changes. A sparse out-of-order fixture checks ID/view association and
successful commit to the selected entry.

On the same all-hit Engine protocol, twelve whole-generation random pairs
measured +2.06% median paired throughput, but only8/12 were positive and clocks
varied substantially; CPU fell in every pair. A second comparison
randomly interleaves old/new collection per token, then complements the assignment
on an identical generation: each position has one execution of each variant.
Twelve such pairs measured **+2.53% median paired**,11/12 positive, retaining the
negative pair (-5.77..+5.11% range). Summed CPU medians were **1.01894 → 0.96010s
per127 steps**, with **6.15% median paired CPU reduction**, all12 positive.
All48 measured128-ID sequences match, with zero timed misses, bytes and replays.
This is a modest local scheduling improvement; absolute rates from different
clock periods must not be compared as a regression or additional speedup.
All109 CTests pass. Raw controls and all samples are in
`bench-results/metal-ready-linear-scan/`.

## Fold scalar output scaling into pointwise activation fusion

The generic executor can extend its existing MUL → SiLU/sigmoid fusion through
a constant scalar MUL. It requires unexposed, single-use intermediates and
matching shapes, and may cross constant metadata nodes. CPU/CUDA stay opt-out.
Prefix and segment boundaries retain the original dispatches; a declined
three-node dispatch tries the existing pair before materializing the original
operators. Combined release queues keep pooled and borrowed inputs alive.

Metal uses explicit fast division/exp with local reassociation/contraction
disabled, preserving the activation's FP32 boundary before output scaling.
It adds no scratch buffer, weight format/cache or runtime switch. A local
one-prefill/three-decode diagnostic confirms 320 fusions replacing 320 standalone
scalar-MUL dispatches. Layout, broadcasting, scalar offsets, output canaries,
non-scalar rejection and input/output aliases are checked. Lifecycle coverage
includes repeated/dynamic rows, workspace reuse, exposed/shared intermediates,
constant metadata, overlapping pairs, segment/prefix cuts and both rejection
fallbacks. All 107 CTests and extended Metal GPU Validation pass; 384 prototype
checks are bit-exact, and the 105/467-target loss CSVs are byte-identical.

M5 Pro pp32/tg256, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB measured decode
**62.335 → 62.940 tok/s (+0.97%)** and
**58.775 → 60.380 (+2.73%)**. An additional BAAB measured
**58.745 → 60.225 (+2.52%)**; all 36 generated sequences match.
Desktop conditions varied considerably, including within-process slowdowns,
so use roughly **1%** as the conservative local result, not a stable 2.5–2.7%
claim. Prefill changes were +2.95%, +0.98% and +4.11%, also amid that variability.
Frozen production host/shader hashes match the tested pair. Source, logs and
hashes are under `bench-results/metal-mul-activation-scale/`; an initial run
with zero fusion hits is explicitly marked invalid and excluded.

## Partially unroll the G32 W4 GEMV loop

The common W4 row helper partially unrolls its G32 loop four times, exposing
independent loads while preserving each lane's accumulation order. Ordinary
and paired projections share this helper. G64/G128 code, row ownership,
quantization, scales and output boundaries are unchanged. No kernel entry,
pipeline-cache key, scratch buffer or runtime switch is added.

M5 Pro pp32/tg256, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB measured decode
**68.615 → 71.525 tok/s (+4.24%)** and
**68.205 → 70.595 (+3.50%)**. All 24 generated sequences match; 105/467-target
loss CSVs are byte-identical. Prefill changed +1.39% / +0.32%; these are decode
results, not a claim of a material prefill improvement.

A matched-flag six-case GPU comparison is bit-exact. Rotating 48 weight layers
shows geometry-dependent gains and a short-K regression; the full-model
comparison determines acceptance. The permanent decoded-weight CPU oracle
expands from 144 to 216 cases, adding K768/K1280 loop remainders across row
and SIMD-group counts and G32/G64/G128. It passes with GPU Validation, as do
the extended Metal tests; all 107 CTests pass. Frozen host/shader pairs,
source and raw logs are under `bench-results/metal-w4-g32-partial-unroll/`.

## Complete-row NVFP4 selected projection tiles

The existing sixteen-row vector projection kernels can omit repeated row-tail
checks when N is divisible by sixteen. Dispatch selects this specialization
from vector geometry alone, for ordinary and paired routes, raw and adaptively
validated scales. Tail tiles retain the generic kernel; unavailable or
thread-limited specializations fall back to it. The K loop, lane ownership,
FP32 arithmetic, scales, output layout and BF16 boundaries remain unchanged.
No kernel entry, runtime switch, weight cache or intermediate buffer is added.
Ordinary functions are explicitly materialized with empty function constants,
so optional constants also work for generic pipelines and argument encoders.

M5 Pro pp32/tg256, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB measured decode
**61.080 → 61.795 tok/s (+1.17%)** and
**59.990 → 60.835 (+1.41%)**. All 24 generated sequences match; 105/467-target
loss CSVs are byte-identical. These paired measurements were taken amid desktop
GPU activity, and are not isolated peak-performance results. Prefill changed
-2.77% / +0.34%; no model prefill gain is claimed.

Matched-flag rotating-weight gate microbenchmarks measured
49.409 → 41.642 and 49.607 → 44.377 microseconds. The generic-path control
measured 50.274 / 51.994, showing the ambient timing variability. With
77 paired routes out of 256, separate gate/down measurements were
816.017 → 792.850 and 495.426 → 454.738 microseconds. Gains vary by geometry.
The permanent GPU oracle expands from 360 to 840 comparisons across generic,
complete-row, ordinary and paired routes, including tail rows, short K,
odd/512-route runs, scale classification, input gathers and offset canaries.
All 107 CTests, the expanded oracle with GPU Validation, and the extended
Metal tests with GPU Validation pass.

Standalone NVFP4 trials must use the production `-fno-fast-math` setting.
Earlier default-math prototype comparisons have been marked invalid in their
local evidence folders; they are not acceptance evidence for this change.
Matched build commands, frozen host/shader pairs, source, hashes and raw logs
are under `bench-results/metal-nvfp4-full-rows/`.

## Amortize staging barriers for narrow W4 prefill projections

Generic N8 W4A16 tensor GEMM stages sixteen K32 weight slices per workgroup
barrier pair, instead of four. K32 tensor operations still accumulate in their
original order, with FP32 activations and half-staged weights. The existing
G128 specialization keeps its four-slice implementation, and wider N64/M128
tiles retain their previous staging. The common helper takes a compile-time
slice count; no kernel entry, pipeline-cache key, runtime switch or prepared
weight cache is added. Generic N8 scratch grows from 2 KiB to 8 KiB.

On M5 Pro pp32/tg64, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB, prefill
measured **418.720 → 435.535 tok/s (+4.02%)** and
**418.650 → 434.365 (+3.75%)**. All 24 generated sequences match (19 distinct
IDs); decode is effectively unchanged in the reverse-order block, so no decode
gain is claimed. Seven warmed alternating microbenchmark rounds measured
M32/N4/K8192/G32 **75.830 → 69.181 microseconds**, and N256
**79.069 → 76.351**. Gains vary with shape; these are validation-workload
measurements rather than a universal improvement claim.

Independent before/after GPU comparisons pass all 336 shape/stride/offset and
canary cases with GPU Validation, including K640 crossing a staging boundary
and G32/G64/G128. The permanent W4A16 half-weight CPU oracle expands from
72 to 147 cases, covering the partially filled final K512 stage and the long
K8192 narrow projection. All 107 CTests and Metal operator tests with GPU
Validation pass. The 105/467-target loss CSVs are byte-identical to the prior
version. Captured matched binaries/libraries, sources and raw evidence are
under `bench-results/metal-w4-n8-stage8/`.

An M16/N8 single-SIMD tile was rejected after exact-output checks because common
G32 cases regressed. Eight-slice staging and function-constant-dependent loop
bounds were also superseded; only compile-time sixteen-slice generic staging
and the still-useful existing G128/wide-tile paths remain in production.

## SIMD-owned W4 projection and ordered stream reduction

The generic decode-time W4 projection/sigmoid/GR reduction now gives each SIMD
one output channel. It visits streams in their original order, keeping the
existing W4 dot-product and BF16 output boundaries. Four independent channels
share a threadgroup. This replaces the previous one-SIMD-per-stream layout,
shared gate array and workgroup barrier; no second kernel, cache, intermediate
buffer or runtime switch is retained. Existing dtype, alignment, shape and
alias eligibility checks remain in force.

M5 Pro pp32/tg256, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB measured decode
**70.775 → 71.680 tok/s (+1.28%)** and
**71.060 → 71.690 (+0.89%)**. All 24 generated sequences match (100 distinct
IDs). Prefill changed +2.66% / +0.34%; no prefill gain is claimed for this
decode-only change. A rotating 48-layer H2048/K256/4-stream microbenchmark
measured median **7.810 → 6.769 microseconds**. These measurements establish
the gain on the validation workload, not a universal speedup for every shape.

Independent before/after GPU checks pass 125 shapes, including hidden tails,
K32/96/256/512/1024 and 1/3/4/7/16 streams. The permanent fused/unfused GPU
oracle expands from 60 to 140 cases, covering one-channel tails, partially
occupied K groups, multiple K iterations and the maximum supported stream
count. All 107 CTests and the extended Metal tests with GPU Validation pass;
105/467-target loss CSVs remain byte-identical. Matched host/shader captures,
source, raw logs and hashes are under
`bench-results/metal-w4-project-serial-streams/`.

Three GDN experiments were rejected rather than added as alternate paths:
sharing q·k introduced another barrier and lost 7–9%; pairing Q/K shared-memory
layout improved the microbenchmark by less than 1%; sharing gate coefficients
per value head was flat or slower. Sources/logs remain outside the repository
under `bench-results/metal-gdn-shared-qk/`; generated trial binaries were removed.

## Shared Group RMS reduction and aligned residual injection

Standalone Group RMS and fused GR injection/RMS now use one scale helper.
Its eight-step partial loop unroll exposes independent loads while retaining
the existing 32-lane accumulation sequence. This removes the duplicated
reduction bodies. When normalization groups equal the injection hidden width,
the injection uses the group index and local channel directly and loads its
stream gate once; other group layouts keep their existing addressing.
Both device/workgroup visibility and scale-broadcast barriers remain intact.
No kernel entry, runtime switch, cache or intermediate buffer is added.

M5 Pro pp32/tg256, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB measured decode
**70.295 → 71.125 tok/s (+1.18%)** and
**70.035 → 71.450 (+2.02%)**. All 24 generated sequences match and both
105/467-target loss CSVs are byte-identical. Prefill changes are mixed, so no
prefill speedup is claimed. All 107 CTests pass, including exact fused/unfused
output checks on pitched views, group layouts and aliases. The extended Metal
tests also pass with GPU Validation without reported errors.

Independent before/after GPU checks compare both carry/normalized output bits
and canaries in eight GR cases, plus eight standalone Group RMS cases using
unrounded FP32 inputs. Representative H2048 fused latency measured
5.655 → 3.709 microseconds for one token and 8.992 → 5.717 for 32 tokens.
Standalone H2048 measured 8.170 → 2.969 and 8.818 → 3.677; H4096/32 tokens
23.133 → 7.039. Tiny H47/H128 cases are flat or slightly slower, so this is
not a universal per-shape speedup. Source, matched host/shader pairs, raw logs
and hashes are under `bench-results/metal-gr-inject-aligned/`.

A threadgroup carry-cache prototype and four-step unroll were not retained;
the shared eight-step helper needs neither extra scratch nor a cache-selection
path. Prototype sources/logs are archived and generated trial binaries removed.

## Reuse paired W4 GEMV inside shared-expert scheduling

The generic NVFP4 MoE shared-expert path can pair its gate projection and
shared-gate scalar projection, which read the same activation. It calls the
existing canonical W4 `dispatch_pair` capability and computes the scalar
earlier. The existing SwiGLU, BF16 boundaries, down projection and shared-gate
activation stay unchanged. Unsupported precision, layout, geometry or aliases
retain the separate projections; multi-token scheduling retains its original
dispatches. There is no new shader, format, prepared weight cache or runtime
switch. The before/after metallib is byte-identical.

On M5 Pro pp32/tg256, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB measured
decode **69.540 → 70.170 tok/s (+0.91%)** and
**69.510 → 69.915 (+0.58%)**. All 24 long sequences agree (100 distinct IDs).
No prefill gain is claimed. Scheduling diagnostics confirm 600 shared
projection pairs over 600 decode-layer invocations and 2400 matrix-dispatch
calls, one fewer per eligible layer. An independent N512+N1, K2048, G32
primitive comparison measured two calls 5.675 → paired 3.770 microseconds;
all 36 shape/group/offset/canary cases match output bits.

All 107 CTests pass. Existing paired-projection coverage now includes K2048
and N512, expanding to 108 exact API comparisons across mixed groups, input
and output views, tails, activations, aliases and fallback guards. The extended
Metal tests also pass with GPU Validation, and 105/467-target loss CSVs remain
byte-identical. Captured matched binaries, unchanged shader libraries, raw logs
and hashes are under `bench-results/metal-moe-shared-pair/`.

A scalar NVFP4 byte-pair decoder trial was not retained: 160 exact cases pass,
but normal-scale reduction measured 40.525 → 40.249 microseconds and FP16-scale
reduction 40.622 → 40.794, without a useful stable gain. The corrected FP16
harness declares the indirectly referenced scale buffer; its earlier invalid
measurement is explicitly labelled and excluded. Sources/logs remain under
`metal-nvfp4-reduce-byte-component/`; generated trial binaries were removed.

## Direct final-order route output

Each selected SIMD lane now retains its own expert and exponential weight,
then writes the final normalized result. Lane zero still accumulates the
normalization denominator in the original order and broadcasts it, preserving
the original FP32 arithmetic and tie handling. Resident routing directly
writes expert-ID order; streaming routing keeps score order for cache-priority
inputs. An internal output-order parameter expresses this semantic difference,
without a new CLI, environment or debug option. Non-finite logits and top-k>32
keep the scalar selection arithmetic, followed by the same token-local sort
when expert order is requested.

This removes the independent `moe_sort_routes` kernel and its dispatch.
No replacement shader entry or scratch buffer is introduced. Scheduling
profiles at pp32/tg16 show decode auxiliary launches 3000 → 2400 across
600 layer invocations, and prefill 280 → 240 across 40 invocations.

On M5 Pro, pp32/tg256, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB measured
decode **68.815 → 69.400 tok/s (+0.85%)** and
**68.530 → 69.250 (+1.05%)**. All 24 long sequences match and each contains
100 distinct generated IDs. The shorter pp32/tg64 comparison is mixed:
69.355 → 69.330 (-0.04%) and 69.110 → 69.715 (+0.88%), so no reliable short-run
speedup is claimed. Its prefill changes +0.05%/+0.10%; long-run prefill varies,
and no prefill improvement is claimed. These are small local decode gains.

All 107 CTests pass. Routing now has 2940 bitwise comparisons with the serial
GPU oracle (plus CPU ordering of its unchanged results), covering both output
orders, ties, exceptional logits, normalization and scalar fallback. Routing
and its 80 bucket-oracle cases also pass with Metal GPU Validation. Both
105/467-target loss CSVs remain byte-identical, and all 24 short sequences
match. Captured matched binaries/libraries, raw logs, hashes and scheduling
profiles are under `bench-results/metal-route-direct-output/`.

A separate multi-row reduction retest after incremental addressing and partial
unroll4 remained slower: packed N2048/K512/top8 normal-scale two-row and
four-row variants measured 39.802 → 56.969 and 40.556 → 53.810 microseconds.
Both matched output bits, but neither is retained; generated trial binaries
were removed while sources/logs remain in `metal-nvfp4-reduce-rows-stride/`.

## Reuse within-expert ordinals from route bucketing

The stable route bucket pass now records each route's ordinal within its
expert group while computing the stable rank. It reuses the same expert-ID
loads and adds a SIMD integer reduction. The existing route buffer holds the
original route indices followed by these ordinals. Both selected projections
read the ordinal to decide pair ownership, replacing their repeated backward
search for the expert-group start. The old GPU search is removed. Prefill
scratch grows by one integer per route in the existing buffer; there is no
extra dispatch or runtime switch. Decode retains its original route-buffer
size and does not consume the metadata.

M5 Pro pp32/tg64, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB prefill medians
were **389.925 → 416.825 tok/s (+6.90%)** and
**388.320 → 416.030 (+7.14%)**. Decode was 69.285 → 69.375 and
69.255 → 69.015; no decode improvement is claimed. All 24 generated sequences
match and both 105/467-target loss CSVs are byte-identical. All 107 CTests pass.
The 80 stable-bucket CPU-oracle cases now check ordinals as well as original
indices, inverse order and offset canaries; 360 exact paired-projection cases
consume the metadata across layouts, gathers, odd expert runs and 512-route
runs. Both tests pass with Metal GPU Validation without reported errors.

Synthetic projection-only timings do not include the extra bucket work:
random-route gate/up was 694.781 → 697.102 microseconds and down
436.632 → 427.112; a 32-expert hot set measured
503.797 → 507.453 / 393.908 → 361.184. These are not universal kernel wins;
the complete-model comparison above includes the metadata producer and added
scratch. Matched host/shader pairs, raw logs and verification results are
under `bench-results/metal-nvfp4-route-ranks/` in the workspace.

## Shared weight decoding for adjacent expert routes

Sorted resident routes can pair two inputs assigned to the same expert. A
workgroup loads and decodes each weight once and maintains two independent
FP32 dots, preserving each input's original lane assignment, ordered dot,
block scales and output/global scaling. An unpaired route uses the same
single-input vector body; the second route of a pair is written by its partner.
The existing raw/adaptive scale paths share one validation helper and one
vector template. The backend enables pairing for multi-token vector projections
and retains the existing scalar/decode and capability fallback paths. There
is no model-name condition, prepared weight layout, new scratch buffer or
runtime switch. Both new entry points are used by resident prefill projections.

M5 Pro resident-package pp32/tg64, threads4, ctx2048, warmup1/repeat3 ABBA/BAAB
measured prefill **341.940 → 389.165 tok/s (+13.81%)** and
**341.455 → 389.125 (+13.96%)**. Decode was 69.355 → 69.380 and
69.165 → 69.205; no decode speedup is claimed. All 24 generated sequences match,
and the 105/467-target loss CSVs remain byte-identical. The existing 106-test
suite and the added selected-NVFP4 test pass. Its 360 exact comparisons cover
raw/adaptive scales, both layouts, row/K tails, gathered/strided inputs, unique
and odd-length expert runs, a 512-route run, independent classification state,
buffer offsets and canaries. The test also passes with Metal GPU Validation
without reported memory errors.

The benefit depends on repeated routes. In rotating eight-layer synthetic
checks, 256 uniform-random routes contained 77 pairs: gate/up latency measured
809.393 → 693.905 microseconds and down 468.207 → 437.029. A 32-expert hot set
contained 120 pairs and measured 802.639 → 518.363 / 468.613 → 381.520.
A low-collision input with 23 pairs slightly regressed gate/up
978.949 → 990.560; this is not a universal per-distribution speedup. A two-row
variant did not improve the low-collision gate test and slowed down projection
by approximately 12%; it was discarded. The retained four-row implementation
reuses common code with the unpaired path. Captured matched binaries/libraries,
raw logs, test results and rejected prototype sources are under
`bench-results/metal-nvfp4-paired-routes/` in the workspace; generated prototype
binaries are removed.

## Compact paired E2M1 lookup for selected vector dots

Selected NVFP4 vector dots decode the two nibbles of each byte with one
32-bit lookup into a 1 KiB read-only table. Its two FP16 bit patterns convert
exactly to FP32, including signed zero; this introduces no extra quantization.
The ordered eight-term dot, per-block scale application, SIMD reduction and
row/global scaling stay unchanged. Short scalar dots and the fused reduction
continue to use the existing 16-value decoder. The optimization belongs to the
generic selected-NVFP4 backend path, with no model-name check, new kernel entry,
weight cache or environment switch.

On M5 Pro, pp32/tg64, threads4, ctx2048, warmup1/repeat3, ABBA and BAAB measured
prefill **331.955 → 341.750 tok/s (+2.95%)** and
**331.515 → 342.050 (+3.18%)**. Decode changed
68.970 → 69.425 (+0.66%) and 68.860 → 69.090 (+0.33%); these are small local
gains. All 24 generated sequences match. Direct GPU validation checks all
256 byte values / 512 FP32 output bits, including negative zero. Rotating
48-layer gate/up measured 44.565 → 42.586 microseconds; vector-down moved
22.463 → 22.596 (+0.6% latency), so no per-shape universal improvement is
claimed. Checks include normal/general-scale output parity, an invalid final
scale and duplicate sorted experts. All 106 CTests pass, and both
105/467-target loss CSVs are byte-identical.

The larger 2 KiB FP32-pair table was rejected after model prefill regressed
1.1–1.2%, despite better primitive timing. Explicit dot/row loop unroll trials
were also discarded. No such trial path remains in production. Matched
binaries/libraries, test sources, raw logs and hashes are stored under
`bench-results/metal-nvfp4-half-pair-lut/`; rejected sources and logs remain
in `metal-nvfp4-pair-lut/` and `metal-nvfp4-dot-unroll/`, without their binaries.

## GPU validation of resident reduction scales

Resident NVFP4 down scales are classified once on the GPU, one workgroup per
expert. The host reads the small Shared-buffer flag array only after the
recorded command buffer completes. Until then, the existing general projection
and reduction remain available without a new wait. Validated positive-normal
layers keep the previous branch-free fused reduction. Other layers retain the
FP16 scale cache: a direct raw-scale reduction prototype matched output bits,
but measured approximately 4% slower and was discarded. No new runtime switch
or model-name condition is introduced.

This removes the CPU full-layer scale scan and its now-unused header, public
install entry and CPU-only validation tests. The GPU classifier has 160 oracle
cases covering all 256 codes, short/tail/65536-byte spans, a single invalid
byte at several positions including the last expert's last byte, repeated
classification and offset canaries. Existing resident tests cover cold and
completed-validation paths, both layouts, normal/mixed scales, coherent global
scale edits, exact fused/unfused results and allocation lifetime.

M5 Pro model-first-use pp32/tg16 ABBA/BAAB decode-phase medians were
**280.370 → 233.230 ms** and **269.735 → 234.640 ms**. An independent
scheduling profile attributed 32.538 ms to the old 40-layer CPU validation;
that scan is gone, while both paths recorded 600 fused reductions. Cold
prefill varied substantially with process/page/compiler state, so these data
establish no total startup or TTFT improvement. Warm pp32/tg64 medians moved
69.090 → 68.855 and 68.940 → 68.935 tok/s; there is no steady-state throughput
gain claim. The 8 cold and 24 warm token sequences agree within each protocol,
and 105/467-target loss CSVs are byte-identical. All 106 tests pass, including
the package-install test after removal of the obsolete header's install entry.
Matched binaries/libraries, raw logs and summaries are under
`bench-results/metal-nvfp4-gpu-scale-validation/` in the workspace.

## Read-only E4M3FN decode bits

The shared Metal E4M3FN decoder reads canonical FP32 bit patterns from a
1 KiB constant table. Signed zeros, subnormals and both NaN codes preserve
the previous helper's bits; NaNs remain canonical positive quiet NaNs.
The existing E2M1 constants stay before the new table. The arithmetic E4M3
helper is removed; no additional kernel, prepared weight cache or runtime
switch is introduced. Earlier half-bit lookup trials preceded the current
addressing/unroll/E2M1 changes; this version stores FP32 bits directly.

On M5 Pro, resident-package pp32/tg64 ABBA and BAAB measured prefill
**326.225 → 332.895 tok/s (+2.04%)** and
**326.890 → 332.700 tok/s (+1.78%)**. Decode moved +0.17% and -0.40%, so
no decode improvement is claimed. All 24 generated sequences match. Both
105/467-target loss CSVs are byte-identical and all 105 CTests pass.

Direct GPU checks cover all 256 E4M3FN bit patterns and 160 reduction cases
across layouts, scales, K tails, expert counts, offsets, strides and canaries.
With the retained declaration order, rotating vector-down measured
22.960 → 22.525 microseconds and gate/up 44.718 → 44.350.
The first layout prototype regressed gate/up and was not retained.
A supplementary uniform-code GEMM ABBA check of 18 shapes mostly improved;
two small tiled K512 shapes rose by approximately 0.6%/0.8%. These are local
operator checks, not a universal per-shape guarantee. Matched binaries/libraries
and raw logs are in `bench-results/metal-e4m3-e2-first-lut/`.

## Read-only E2M1 decode values

The shared Metal E2M1 conversion now reads its canonical signed-magnitude FP32
value from a 64-byte program-scope constant table. All 16 bit patterns,
including negative zero, are preserved; the index masks the low four bits.
This directly replaces integer bit construction in the existing format helper.
It changes no weight format, cache, kernel entry point or environment switch.
The earlier decoder comparisons used different kernel scheduling; the table
was remeasured after incremental addressing and the retained four-step
reduction loop.

On M5 Pro with the resident package and pp32/tg64 protocol, ABBA and BAAB
measured prefill **273.535 → 326.685 tok/s (+19.43%)** and
**274.755 → 326.965 tok/s (+19.00%)**. Decode medians were
**68.270 → 69.070 tok/s (+1.17%)** and
**68.615 → 69.105 tok/s (+0.71%)**. All 24 generated sequences match, both
105/467-target loss CSVs are byte-identical, and all 105 CTests pass.

The independent GPU decoder check covers all 256 masked byte inputs, including
signed zero. Further exact GPU comparisons cover 160 reduction cases across
K tails, expert counts, layouts, scale representations, strides and canaries.
Gate/up rotating-weight trials measured 47.790 → 44.433 microseconds and
47.694 → 44.773 microseconds; vector-down measured 26.984 → 22.586.
The ordered fused reduction itself was slightly slower, 40.266 → 40.493
microseconds, so no primitive improvement is claimed for that path.
A supplementary same-binary ABBA trial of the existing uniform-code NVFP4
matmul benchmark checked 18 M/K shapes; observed wall-time medians all improved,
by approximately 2–29%. These are operator checks, not additional model
throughput estimates. Matched binaries/libraries and raw evidence are in
`bench-results/metal-nvfp4-constant-lut/`.

## Four-step NVFP4 down/reduce loop

The shared selected-expert down/reduce helper uses `#pragma unroll 4` after
incremental weight/scale addressing. This exposes independent loads while
retaining one ordered FP32 sum, the SIMD reduction, BF16 rounding and the
original expert-sum order. Positive-normal raw scales and the exact FP16
scale-cache fallback share the same loop. No new entry point, format, dispatch
branch or environment switch is added. An earlier full-unroll trial preceded
the address simplification and was rejected; this bounded hint was measured
again against the current implementation.

On M5 Pro, N2048/K512 with eight selected experts, real scale bytes and
48 rotating layers measured 67.604 → 40.420 microseconds (-40.2% latency).
The FP16-scale variant measured 67.019 → 39.039 microseconds.
Unroll counts 2/8/16 were also compared; 4 was fastest. The alternative
implementations were not retained. In pp32/tg64 ABBA and BAAB, median decode
was **63.705 → 68.645 tok/s (+7.75%)** and
**63.765 → 68.585 tok/s (+7.56%)**. Combined medians were
63.765 → 68.615 tok/s (+7.61%). No prefill gain is claimed.
All 24 generated token sequences match. All 105 CTests pass, and the
105/467-target fixed-loss CSVs are byte-identical to the preceding implementation.

Direct GPU comparisons cover 160 exact output cases: K16/48/80/512/768,
1/3/8/16 experts, both layouts, normal/FP16 scales, input stride, buffer offsets
and output canaries. Both pipeline thread limits remain 1024 on this device.
The native provider/storage tests additionally exercise the maximum 16-expert
reduction with K48, including partial unrolled tails and exact fused/unfused
GPU parity. Raw logs and matched binaries/libraries are in
`bench-results/metal-nvfp4-reduce-unroll4-stride/`.

## GDN prefill buffer-view offsets

GDN prefill treats QKV as dim-major storage, but its bound-buffer offset is
already measured in elements. The row-parallel, K-parallel and serial paths
now address `offset + channel * sequence + token`. Previously they multiplied
the view offset by sequence as well: a four-element view offset with six
tokens started at element 24 instead of element 4, changing output and state.
The zero-offset path retains its original addresses and arithmetic.

The native operator regression first reproduces failure on all three original
paths, then checks bit-identical output/state between a nonzero-offset QKV view
and the original allocation. Each baseline also retains an independent CPU
reference check; view padding remains untouched. No kernel, dispatch alternative
or environment switch is introduced by this correction. It was discovered
while validating a combined GDN preparation prototype; that optimization is
not part of this fix. All 105 CTests pass; the existing 105/467-target loss
CSVs for the zero-offset resident package are byte-identical to the preceding
implementation. Local before/after failure and validation logs are in
`bench-results/metal-gdn-combined-prepare/offset-*`.

## Balanced staging owners for narrow W4 tiles

The M64 W4 tensor kernel reuses one G128 scale across four K32 slices only
when the staging owners already fill the workgroup. Narrow N8 tiles instead
use the existing flattened slice-staging loop, spreading work across more
threads. This is one compile-time condition on tile work, not a model or
runtime tuning switch. Tensor dimensions, half staging, K32 accumulation and
output storage are unchanged; no new pipeline or helper is introduced.

The retained path matches the previous GPU output bits on 252 shape/stride/
offset/canary cases with nonbinary inputs, and separately passes the existing
independent decoded-weight double oracle using binary inputs. Twelve timed
shape cases include N256. On M5 Pro, G128 narrow primitive latency improved
substantially: M32/K8192 G128 latency was 64.455 → 48.354 microseconds
for N4 and 72.095 → 59.549 microseconds for N256. G32 primitive results were
mixed. The resident G32 validation
package measured pp32/tg64 prefill **272.570 → 274.455 tok/s (+0.69%)** in
ABBA and **272.775 → 274.205 tok/s (+0.52%)** in BAAB. No decode gain is
claimed. All 24 generated sequences match. All 105 CTests pass, and the
105/467-target loss CSVs are byte-identical to the preceding implementation.
Raw logs and matched libraries/
binaries are in `bench-results/metal-w4-n8-stage-owners/`.

## SIMD stable route buckets

The small resident-batch bucket kernel now assigns one 32-lane SIMD group to
each route's stable rank. Lanes count disjoint source-route ranges and an exact
integer SIMD sum combines the counts. Only lane zero writes the sorted expert,
original slot and inverse mapping. The tail check is uniform within each SIMD
group; stable ordering still uses `(expert ID, original slot)`, so subsequent
floating-point expert accumulation keeps its previous order. The host launches
32 threads per route through the existing kernel. The previous scalar scan is
replaced, without another pipeline or environment switch.

On M5 Pro, seven alternating primitive batches measured 256 routes at
9.811 → 1.936 microseconds (-80.3% latency), and 512 routes at
19.051 → 2.745 microseconds (-85.6%). The earlier four-at-a-time comparison
prototype was slower than this SIMD layout and is not part of production.
The native routing test checks 80 independent CPU stable-sort cases, including
partial threadgroups, duplicate IDs, ascending/descending ties, input/output
buffer offsets and both output canaries. Existing serial-GPU softmax/top-k
checks remain in place.

In the resident 35B package, pp256/tg16 ABBA and BAAB measured prefill
**272.385 → 273.020 tok/s (+0.23%)** and
**272.235 → 273.020 tok/s (+0.29%)**. pp32/tg64 measured +0.01% and +0.37%;
no decode gain is claimed. Both protocols use the engine's default 32-token
prefill chunks. This is a large primitive speedup with a small end-to-end
impact. All 48 generated sequences match their respective baseline protocol. All 105
CTests pass, and the 105/467-target loss CSVs are byte-identical to the
preceding implementation.
Local raw logs, CPU oracle checks and matched binaries/libraries are in
`bench-results/metal-route-rank-simd/`.

## Incremental addressing in NVFP4 projections

The shared native down/reduce kernel computes each SIMD lane's weight and scale
start once. Advancing by 32 K values then advances 64 bytes in four-row packing
or 16 bytes in row-major storage, and two block scales. Nibble selection is
also lane-invariant. This removes repeated layout arithmetic from the inner
loop without changing weight storage, lane assignment, FP32 accumulation,
BF16 rounding or the ordered expert sum. Both positive-normal raw scales and
the exact FP16 scale-cache fallback use this one implementation. No alternative
kernel, shape-specific dispatch or environment switch is added.

On the M5 Pro, 48 rotating layers with real positive-normal scale bytes,
eight selected experts, N2048/K512 and four-row packing measured
**75.796 → 67.604 microseconds (-10.8% latency)**, with identical output bits.
The final matched binaries in pp32/tg64 ABBA and BAAB measured decode
**61.910 → 63.165 tok/s (+2.03%)** and
**61.750 → 62.735 tok/s (+1.60%)**. Combined medians were
61.860 → 63.015 tok/s (+1.87%). No prefill improvement is claimed.
All 24 generated sequences match, and the 105/467-target loss CSVs are
byte-identical to the previous implementation. All 105 CTests pass.
Native storage/provider tests additionally cover K48 tails, both layouts,
normal/raw and FP16 fallback scales, and exact fused/unfused GPU parity.
Local artifacts are in `bench-results/metal-nvfp4-pointer-stride/`;
`final/` and `final-model-*` identify the retained implementation.

The four-row selected projection now also computes a shared starting address
for its row tile, the row stride, and the 256-K slice stride before the dot
loop. Scale addresses use an integer base, so inactive output rows never form
an out-of-range scale pointer. Pair-packed and row-major storage retain their
original loads, dot order and normal/full E4M3 decoding. This replaces the old
inner address expression in the existing kernel, without adding another
pipeline or dispatch condition. Both gate/up and prefill vector down projections
use it.

At the next checkpoint, pp32/tg64 ABBA and BAAB measured median decode
**63.135 → 63.670 tok/s (+0.85%)** and
**63.140 → 63.720 tok/s (+0.92%)**. Prefill medians were
**243.910 → 271.885 tok/s (+11.47%)** and
**243.785 → 272.190 tok/s (+11.65%)**. These prefill results apply to pp32,
which uses the selected vector projection; larger prefill chunks can use
other kernels. All 24 generated sequences match; fixed-target loss CSVs for
105 and 467 targets are byte-identical. All 105 CTests pass, including both
weight layouts, non-256-multiple K, normal/fallback scales and fused/unfused
GPU parity. Gate/up primitive comparisons with real scales also preserve
output bits, invalid-scale fallback and duplicate-expert behavior. A rotating
N2048/K512 vector-down comparison measured 27.950 → 25.142 microseconds
(-10.05% latency), also with identical output bits.
Local raw evidence and matched binaries/libraries are in
`bench-results/metal-nvfp4-gate-address/`.

## Adjacent multiply/activation fusion

The generic executor can defer a single-use, unexposed FP32 MUL into an
adjacent SiLU, Sigmoid or SigmoidExact. Metal evaluates both in one dispatch,
using the existing binary broadcast/stride indexing and preserving the division
form of the activation. There is no intermediate buffer or model-specific
selection. Existing sigmoid/gated-residual reduction fusion takes priority.
Unsupported layouts fall back to the original two operators; diagnostic paths
retain individual dispatches. Prefix and opted-in segment execution require
both nodes inside the executed range. No new environment switch is introduced.
The shared binary dispatch helper replaces duplicated parameter setup.

On the same M5 Pro resident package and pp32/tg64 protocol, ABBA and BAAB
measured median decode **60.995 → 61.950 tok/s (+1.57%)** and
**61.245 → 61.850 tok/s (+0.99%)**. Combined medians were
61.240 → 61.920 tok/s (+1.11%). Prefill moved in opposite directions across
the rounds; no prefill gain is claimed. All 24 generated sequences match.
Independent GPU comparisons cover 32 primitive cases; native backend tests
also compare full output-buffer bits for broadcast, strided inputs, offsets
and canaries. CPU mock tests exercise 21 lifecycle modes with three
activations and three passes, plus overlapping-fusion priority.
All 105 CTests pass; fixed-target loss CSVs for 105 and 467 targets are
byte-identical to the preceding implementation. Raw logs and matched
binaries/libraries are in
`bench-results/metal-mul-activation/` in the local workspace.

## SIMD softmax/top-k routing

The generic NVFP4 MoE route kernel uses one 32-lane SIMD group per token,
instead of one thread serially scanning every expert. SIMD maximum/index
reductions choose each expert; ties still prefer the lowest expert index.
Weight exponentiation, denominator summation and scaling retain their serial
order. Top-k above 32 and non-finite logits use a bounded-storage compatibility
path. Selection depends on routing inputs, without a model-name check or a
new environment switch. The old standalone scalar dispatch is removed.

On Apple M5 Pro 48 GiB, the resident 35B NVFP4 package with BF16 PLE offload
was measured with pp32/tg64, threads4, ctx2048, temperature0, warmup1 and
repeat3 per process. ABBA followed by BAAB produced 12 measurements per
variant. Median decode throughput was **23.710 → 40.580 tok/s
(+71.2%)**; prefill was 151.840 → 166.990 tok/s
(+10.0%). These are paired local measurements, separate from the
repository's strict llama.cpp comparison protocol. All 24 generated token
sequences match. Both fixed-target loss CSVs (105 and 467 targets) are
byte-identical to the previous implementation.

`test_metal_routing` compares IDs and weight bits against serial GPU arithmetic
for 1,470 cases, including partial SIMD widths, ties, top-k above 32, both
normalization modes, non-unit scaling, signed zeros and NaN/Inf inputs.
All 105 CTests pass. Raw logs, captured binaries/libraries and SHA-256 checksums
are in the local workspace's `bench-results/metal-route-simd/` directory.

## Paired single-row W4 projections

The executor can pair two pure MATMUL nodes sharing an input within a bounded
32-node window. Both weights must be constants. Unknown/stateful operators
stop the search, and HC up/sigmoid/reduce producers retain their existing
fusion priority. The second output is materialized early, but original input
last-use release queues remain unchanged. Only complete pairs inside the
executed prefix/segment can fuse. Rejection or failure of the optional early
allocation keeps the original execution order. Executor node profiling/tracing
also retains the original dispatches. CPU/CUDA defaults remain opt-out.

Metal accepts one FP32 activation row with canonical, zero-offset W4 buffers,
G32/G64/G128 and K>=1024. One output has 1–8 channels and the other 64–512;
other shapes/formats keep separate projections. Both outputs retain their
own activation range and allocation. No weight concatenation, expanded cache,
serialized graph change or environment switch is needed. The paired kernel
and existing single-projection kernel share the same decode/dot helper.

Direct GPU checks cover 36 paired output/canary cases, while native backend
tests cover 48 cases with reversed output order, mixed quantization groups,
input/output offsets, odd tails and distinct activations. Rejected layouts,
different logical inputs and overlapping outputs leave outputs untouched.
Executor tests cover 24 modes across three passes, including prefix/segment
boundaries, stateful barriers, multi-row fallback, exposed outputs, workspace
reuse, dynamic shape changes, backend rejection and early-allocation failure.
The retained row-tile benchmark's 144 independent decoded-weight oracle cases
also pass, as do all 105 CTests.

On M5 Pro, the N256+N4/K8192/G32 primitive measured 13.444 → 7.589 microseconds
for the two projections. A separate literal-NR1 kernel showed no improvement,
isolating the benefit to paired dispatch rather than changing that constant.
Whole-model pp32/tg64 ABBA and BAAB checks used resident NVFP4 non-PLE weights,
BF16 PLE offload, threads4, ctx2048, temperature0 and warmup1/repeat3.
Decode medians were 58.265 → 61.325 tok/s (+5.25%) and
58.435 → 61.365 tok/s (+5.01%). All 24 measured token sequences match; both
105/467-target loss CSVs are byte-identical. A final smoke after the allocation
fallback fix matched tokens and measured 61.35/61.30/61.08 tok/s. Prefill is
not the target of this single-row optimization and no prefill gain is claimed.
These are local comparisons, separate from the strict llama.cpp protocol.
Raw logs, matching host/shader pairs and checksums are under
`bench-results/metal-w4-projection-pair/`.

## Parallel PLE hash indices

PLE_LOOKUP hashes token/head pairs in one workgroup of up to 128 threads.
The group shares its small table of n-gram multipliers, derives each token's
context from the incoming history and earlier tokens in the chunk, and finishes
all history reads before a single owner advances the persistent state. EOS
resets from this chunk are applied without rewriting the supplied incoming
history. Empty/padded chunks retain the original initialization/update rules.
The old one-thread hash loop is removed. Table row transport and BF16/FP8
conversion are unchanged; no CPU hashing, new kernel or environment switch
was introduced. Shared multiplier storage is 64 bytes per workgroup.

On M5 Pro, direct GPU comparisons against the captured serial implementation
cover 432 index/history/padding-canary cases: n-grams 2/3/8, 1/8 heads per
n-gram, zero/short/long chunks, initialized and uninitialized histories, EOS,
signed token IDs and high/low seed words. Bits match, including repeated chunks.
Representative 1/32/256-token hash latencies were 19.801 → 5.014,
551.728 → 11.702 and 4347.770 → 67.509 microseconds. CPU reference regression
cases also verify exact gathered FP8/BF16 output and history across two chunks.
All 105 CTests pass, and the 105/467-target loss CSVs remain byte-identical.

Whole-model benefit is small. Resident NVFP4/BF16-PLE pp32/tg64 ABBA and BAAB
checks (threads4, ctx2048, temperature0, warmup1/repeat3) measured decode medians
58.215 → 58.440 tok/s (+0.39%) and 58.345 → 58.385 (+0.07%); all 24 token
sequences match. Short-prefill results varied between rounds (+0.02%/-1.42%).
A separate pp256/tg16 ABBA check measured 243.615 → 243.920 prefill tok/s
(+0.13%), with all 12 token sequences matching. These results establish the
hash-operator improvement rather than a substantial end-to-end throughput gain.
They are local experiments, separate from the strict llama.cpp protocol.
Captured binaries/libraries, checksums and raw logs are under
`bench-results/metal-ple-hash-parallel/`.

## Flat binary elementwise indexing

ADD, MUL and SIGMOID_MUL share one index helper. When the host proves the
output contiguous and each input either an equal-shape contiguous tensor or
a scalar, the shader uses flat offsets instead of three runtime divisions.
Scalar inputs on either side are supported. Pitched views and multidimensional
broadcasts retain the original stride calculation in the same helper. The
parameter flags describe these proven layouts; no kernel or environment
switch was added. The three duplicated index implementations were removed.

A direct GPU comparison covers 48 cases across the three operators, sizes
4/256/8192/1048576, full/scalar inputs on either side, offsets and pitched
fallbacks. Output and padding bits match the captured implementation. Scalar
8192-element cases reduced local primitive latency by roughly 12–14%; large
arrays benefit more, while tiny arrays remain launch-bound. Backend regression
cases cover both scalar sides, 3D logical shapes, offsets and padding canaries.

On M5 Pro, pp32/tg64 ABBA and BAAB comparisons used threads4, ctx2048,
temperature0, warmup1 and repeat3, resident NVFP4 non-PLE weights and BF16 PLE
offload. Decode medians were 57.710 → 58.345 tok/s (+1.10%) and
57.975 → 58.185 tok/s (+0.36%). Prefill medians improved 0.86%/0.73%.
All 24 measured token sequences match, both 105/467-target loss CSVs are
byte-identical, and all 105 CTests pass. These are small local gains, separate
from the strict llama.cpp protocol. Raw logs and matching binaries/libraries
are under `bench-results/metal-elementwise-flat/`.

## GDN decode state reuse

The generic fused ShortConv/Gated DeltaNet decode kernel specializes K=128
through a Metal function constant. Its two sequential state loops are fully
unrolled; each thread retains its column's decayed state for the update pass.
This removes the second state read and decay multiplication while preserving
the q/k dot order, state update, attention identity and output gate. Other K
values use the original dynamic loop through the same helper. No model-name
condition, expanded persistent buffer or environment switch is introduced.
The pipeline cache explicitly specializes both the enabled and fallback cases.
If the specialized pipeline cannot support the requested threadgroup size,
dispatch selects the dynamic pipeline before encoding any work. All 105
CTests pass, including K64/128 and repeat1/2/4/8 coverage for both output gates.

Direct GPU checks compare output, GDN state and ShortConv state against the
captured implementation after one step and after 700 further steps, with one
or two value heads per key head and 2/16 key heads. All bits match. On the
local M5 Pro, the representative H16/repeat2 primitive falls from roughly
22.2 to 7.8 microseconds. Fully unrolling without state reuse measured about
10.2 microseconds; specifying an unroll count failed to preserve this code
generation and was replaced by full unrolling. Those intermediate variants
remain outside the repository under `bench-results/metal-gdn-state-cache/`.

Paired M5 Pro whole-model checks used pp32/tg64, threads4, ctx2048,
temperature0, warmup1 and repeat3 per process, with resident non-PLE NVFP4
weights and BF16 PLE offload. ABBA decode medians were 54.885 → 57.960 tok/s
(+5.60%); BAAB medians were 55.075 → 58.005 tok/s (+5.32%). All 24 token
sequences match, as do the 105/467-target loss CSVs byte for byte. Prefill
changes varied between rounds and are not claimed as a gain from this
decode-only specialization. These are local comparisons, separate from the
strict llama.cpp benchmark protocol. Raw logs and matched host/shader pairs
are in `bench-results/metal-gdn-state-cache/`.

## Narrow W4A16 prefill projections

The M64 tensor GEMM shares one compile-time-width implementation for its
existing N64 tile and an N8 tile. Projections with N<=8, or small batches
(M<=64 and N<=512), use the latter; other shapes retain their previous dispatch. This reduces weight staging from
16 KiB to 2 KiB and avoids computing 64 output columns for tiny projections.
FP16 weight staging, FP32 activations, K32 tensor accumulation, group-scale
specialization and activation handling are retained. No model name or new
environment switch selects the tile, and the original M64 body is factored
rather than copied.

A direct GPU comparison covers 252 cases across G32/G64/G128, K128/256/8192,
M5/32/65/256, N1/3/4/8/17/31/32, input/output offsets and row strides. All
output and padding bits match the captured N64 implementation. Separate exact
input/oracle checks validate the FP16-staged dot products. Production backend
regression cases include M32/64/65 and N1/4/8/9/64/256/512/513 for all three
group sizes, covering both dispatch boundaries.

On Apple M5 Pro 48 GiB, ABBA and BAAB comparisons used the resident 35B NVFP4
package with BF16 PLE offload, pp256/tg16, threads4, ctx2048, temperature0,
warmup1 and repeat3 per process. Prefill medians were 219.845 → 228.670 tok/s
(+4.01%) and 220.020 → 228.840 tok/s (+4.01%). Decode was essentially unchanged
(+0.13%/+0.15%). All 24 measured token sequences match, both 105/467-target
loss CSVs are byte-identical, and all 105 CTests pass. These are paired local
results, separate from the strict llama.cpp protocol. Captures, checksums and
raw logs are under `bench-results/metal-w4-n8/`.

The N8 dispatch was subsequently extended to M<=64 and N<=512. A tile sweep
compared N8/N16/N32/N64 at K8192, M32/64, N64/128/256/512 and G32/G128;
N8 consistently reduced latency, while a larger M256/N256/G128 case regressed and
therefore retains N64. A K256/1024/2048/4096 sweep at N256 confirmed the
small-batch benefit beyond long dots. No additional kernel or switch was added.

Against the N<=8-only checkpoint, pp32/tg64 ABBA medians were
224.715 → 235.365 tok/s (+4.74%) for prefill; reverse-order BAAB medians were
221.490 → 235.490 tok/s (+6.32%). The same threads/context/temperature and
warmup/repeat settings were used. Decode was effectively unchanged
(-0.09%/+0.15%), and all 24 generated sequences match. Both 105/467-target
loss CSVs remain byte-identical, and all 105 CTests pass. Raw results and matching
host/shader captures are under `bench-results/metal-w4-midwidth/`.

## NVFP4 matrix multiplication

The generic matmul backend consumes compressed E2M1 codes, E4M3 block scales
(16 weights per block), and FP32 row globals. Both row-major and four-row pair
packing are supported. Weights stay compressed in device storage.

The backend selects among a reference row reduction, vectorized multi-row QMV,
and a 16x32 output-tile GEMM. GEMM decodes a weight tile once and reuses it across
16 activation rows. Activations and decoded tiles remain FP32, including values
outside FP16 range; globals are applied after accumulation. The epilogue reuses
the existing generic activation-range operator.

Current measured dispatch thresholds are M>=8 for K<1024 and M>=32 for K>=1024,
with N>=16 and K>=128. Smaller matrices use QMV or the reference kernel. These
are shape-based choices, not model-specific geometry checks. The thresholds
were measured on this Apple Silicon machine; they are not universal hardware
performance guarantees.

Retained diagnostic controls, set before backend construction:

- `MOLLM_METAL_NVFP4_UNFUSED_REDUCE=1`: GPU reference used by bitwise regression tests.
- `MOLLM_METAL_GROUP_RMS_SINGLE_SIMD=1`: GPU reference used by normalization bitwise tests.
- `MOLLM_METAL_LIBRARY=/path/default.metallib`: load a captured, host-ABI-compatible
  library for controlled comparisons. An explicit backend constructor path
  takes precedence. Primitive benchmarks also accept a library path.

The old reference/legacy/QMV-only matmul overrides, forced host routing,
experimental device-prefill switch and unfused sigmoid/reduce switch have been
removed. Shape/capability checks select the retained paths automatically.
Historical comparison scripts use their captured binaries and matching shader
libraries, which retain the switches that existed when those runs were made.
Existing scheduling/per-op profiling remains available; no new performance
switch is required for normal operation.

`test_metal_extended_ops --bench-nvfp4` measures resident primitive dispatches
at M=1,4,8,16,32,64 and K=256,512,2048. The current harness warms its first shape
for at least 500 ms, then uses seven batches of 100 dispatches; subsequent
shapes have one warmup batch. Earlier captured runs used only one warmup batch
for every shape, which allowed startup variation in the first measurement.
This includes batch encoding/completion overhead, and excludes
expert I/O, routing and model state.

FP32 row globals immediately follow E4M3 scale bytes. For odd output counts
and some K values, that byte offset is not float-aligned. The backend detects
this layout and uses a byte-addressed global load with the reference dot
kernel; aligned weights retain the existing optimized dispatch. This avoids
incorrect float-pointer reads without a weight copy or a format change. Tests
cover odd N=133 at K=48/144, single/multiple rows, and a pitched prefill case
with N=37,K=144, including activation ranges and output-padding canaries.

## Rejected narrow W4 prefill trials

After SIMD routing, the local per-op profile still showed substantial MoE
projection time and narrow W4 prefill projections (N=4,K=8192). Per-op profiling
isolates command buffers and changes throughput; its timings identify candidates,
not end-to-end performance guarantees.

A batched reuse of the existing FP32 W4 GEMV increased paired pp256 throughput
from 172.020 to 188.330 tok/s (+9.5%, ABBA, six measurements per variant,
threads4/ctx2048/tg16/warmup1/repeat3). It also replaced FP16-staged tensor
weights with FP32 arithmetic. On the fixed short/long corpora, CE changed from
3.543390/2.759563 to 3.528723/2.773677. These small samples do not establish a
quality improvement; the dispatch change and its kernel edits were removed.

Initializing tensor-GEMM tail rows once instead of at every K tile did not
improve paired pp256 throughput (172.295 to 171.670 tok/s); it was removed.
Prototypes using smaller 8/16/32-column tensor tiles compiled and executed but
failed the model numerical check, so their entry points, cache specializations
and dispatch changes were removed as well. The subsequent inject/RMS barrier
failure reproduced on the unmodified baseline too; these failed trials do not
isolate the smaller tile's correctness. No new environment switches remain.
Captured experiments are outside the repository in the local workspace's
`bench-results/metal-w4-thin/`, `metal-w4-tail-stage/` and
`metal-w4-narrow-tile/` directories. Production retains the verified W4 paths.

## Resident NVFP4 gate/up scale decoding

The generic resident selected-expert kernel now lazily classifies each expert's
immutable E4M3 block scales on the GPU. The first output workgroup scans the
complete scale span once; other workgroups can continue with the full decoder
while validation is pending. Positive normal codes use exact FP32 bias-only
expansion. Zero, subnormal, signed and NaN codes retain the full decoder.
Each SIMD group reads one classification value so its reduction branch stays
lane-uniform. Accumulation order, compressed weights and row globals are unchanged.

The three-state words occupy the tail of the existing gate/up argument buffer:
40 KiB for the 40-layer, 256-expert validation package. There is no CPU scale
scan, expanded scale cache, extra dispatch, CPU synchronization/readback or new
performance switch. The generic decoder remains the compatibility path;
the former standalone implementation is shared through a template rather than
duplicated. This applies to backend capabilities and scale values, without a
model-name dispatch condition.

On Apple M5 Pro 48 GiB, paired pp32/tg64 comparisons used threads4, ctx2048,
temperature0, warmup1 and repeat3. ABBA medians were 54.195 → 54.905 tok/s
(+1.31%); reverse-order BAAB medians were 54.420 → 54.860 tok/s (+0.81%).
All 24 generated sequences match. Both fixed-target loss CSVs (105 and 467
targets) are byte-identical, and all 105 CTests pass. GPU checks also exercise
a negative subnormal at the final byte of a selected expert's scale span.

A cold pp32/tg2 ABBA check measured prefill at 307.51/306.28 ms before and
306.93/307.01 ms after; the single following decode step was 39.72/39.21 ms
before and 42.04/41.78 ms after. Thus the small steady-state gain comes with
about 2.4 ms of additional first-step work in this sample. These timings exclude
model loading and are not TTFT. These are local experiments, separate from the
strict llama.cpp benchmark protocol. Captured matching host/shader pairs,
checksums and raw logs are under `bench-results/metal-nvfp4-gate-normal/`.

## Resident NVFP4 reduction scales

The short-K resident down-projection/ordered-reduction path validates each
layer's immutable E4M3 block scales once. `core/fp8.h` checks the complete
span of every expert: codes 8 through 126 are positive normal E4M3FN values.
That domain has an exact bias-only FP32 expansion:
`bits = (120 << 23) + (code << 20)` (FP32 bias 127 minus E4M3 bias 7).
The GPU then reads the existing compressed Metal storage directly, without
an expanded scale buffer or a new argument table.

Zero, FP8 subnormals, negative values and NaNs do not pass this validation.
Those layers keep the exact FP16 scale cache: every finite E4M3 value is
representable in FP16. Allocation failure still retains the existing
raw-scale selected projection/ordered reduction. Both native data paths share
one reduction template and preserve lane assignment, FP32 accumulation,
row globals and the BF16 output boundary. Gate/up and general prefill
projections retain their existing compressed-scale paths. No model-name
condition, package format change or environment switch selects the new path.

All 40 layers of the resident 35B NVFP4/BF16-PLE validation package pass the
range check. Expanded scale storage falls from **1,342,177,280 bytes
(1.25 GiB) to zero**, and the original argument-table resource count returns
from 353 to 313. Local scheduling profiles measured about 40–50 ms of total
host validation, compared with the previous 0.21–0.27 seconds of expansion.
This work occurs once per backend/layer lifetime.

For first-decode latency, an ABBA check used pp32/tg2, threads4, ctx2048,
temperature0, warmup0 and repeat1, so exactly one step follows prefill.
The previous implementation took 500.50 and 229.09 ms; the validated path
took 42.29 and 43.21 ms. These are first decode-step measurements, excluding
model loading; they are not TTFT or a steady-state speedup claim.

Steady-state ABBA+BAAB comparisons used pp32/tg64 with the same thread/context
settings, warmup1 and repeat3: 12 measurements per variant. Pooled medians
were 45.025 → 44.895 tok/s (-0.3%); the two rounds moved in opposite directions,
so this change establishes memory/first-use benefits rather than a throughput
gain. All 24 generated token sequences match, and both 105/467-target loss
CSVs are byte-identical. All 105 CTests pass. CPU checks cover all 256 scale
codes and single invalid bytes at span boundaries; GPU tests cover the full
positive-normal range and the exact fallback on zero/subnormal/signed values,
with both packed layouts. The format validator is installed as a common core
header, independent of Metal or a model family.

The earlier unconditional FP16 cache improved local median decode throughput
from 42.585 to 44.600 tok/s (+4.7%) at the 1.25 GiB memory cost; its captures
remain under `bench-results/metal-nvfp4-half-scales/`. Current results and
matching binaries/libraries are under `bench-results/metal-nvfp4-normal-scales/`.
Rejected full-table and general conversion prototypes are archived outside
the repository under `bench-results/metal-nvfp4-scale-lut/`. None adds a
production switch or an unused kernel. These are local experiments, separate
from the strict llama.cpp comparison tables.

## Scratch storage

`MetalCommandContext::acquire_graph_scratch()` obtains Shared buffers from the
existing bucketed Metal buffer pool. MoE and PLE use this common lifetime rule.
Buffers cannot recycle until `end_graph()` has completed queue work, including
asynchronously submitted prefixes. This avoids per-forward Metal allocations
without allowing CPU route writes or GPU intermediates to overwrite live data.
Staged expert weight copies, when a host-only provider requires them, retain
their separate bounded-wave lifetime.

## Resident weight storage

The generic backend allocation interface distinguishes independently evictable
weights from model-lifetime weights. Metal resident expert weights use 64 MiB
Shared-buffer arenas with 256-byte-aligned views. CPU transport writes directly
into each view; GPU tensors bind the same buffer plus its byte offset. Views
retain the backing allocation, while the allocator itself keeps only a weak
reference, so clearing a cache releases storage even if its factory survives.
Bounded demand caches retain independent allocations for individual eviction.

Resident argument tables deduplicate backing resources and declare them once
per compute encoder. On the local 35B package, the sum of per-layer resource
counts for original expert weights falls from 40,960 to 313. The reduction-scale
cache adds one resource per prepared layer when required; validated positive
normal scales use the original resources without this cache. Arena packing
reduces API scheduling work without changing the projection kernels. Tests cover arena rollover, nonzero offsets,
lease ownership, cache clearing and shared CPU/GPU views.

Native-capable Metal expert packages without PLE can use ordinary resident
loading without SSD-cache or PLE flags. Provider selection checks backend
precision capabilities and package storage metadata. Packages containing PLE
still require the explicit PLE-offload choice for this loading mode. A small
non-PLE Qwen3 fixture exercises the generic resident package entry point.

An ABBA comparison on Apple M5 Pro used pp32/tg64, threads4, ctx2048, warmup1
and repeat3 per process, with the same shader library. Median decode throughput
was 23.655 -> 23.850 tokens/s (+0.8%). Inclusive CPU MoE encoding time fell
from approximately 484 to 89 ms over 10,080 calls per process (81.5%). This is
primarily a CPU scheduling improvement; end-to-end throughput remains dominated
by GPU work. All 12 measured generated sequences match. After the subsequent
FP32 matmul fix, the 105-target prefill-plus-decode loss CSV also remains
byte-identical to the earlier decode-fusion checkpoint (CE 3.543818).
Raw logs, captured executables/libraries and hashes are in the workspace's
`bench-results/metal-resource-declaration/`.

## Unquantized FP32 matrix multiplication

FP32 weights have explicit FP32 reference and tiled matmul kernels; they must
never be interpreted as FP16 storage. The tiled path uses FP32 staging and
16x32 output tiles for M>=8, N>=16 and K>=32. Tests compare against an independent
double-precision oracle, including values beyond FP16 range, pitched views,
weight offsets, matrix tails, fused activation ranges and padding canaries.

## Group RMSNorm output parallelism

Large normalization groups (group_size>=1024) use 256 threads per workgroup.
The first SIMD group computes the established 32-lane sum of squares and
broadcasts its normalization scale through threadgroup memory. All threads
then apply the independent output transform. Smaller groups keep 32 threads.
An earlier attempt to distribute the sum itself changed model loss through
BF16 rounding; that version was discarded. The retained path preserves the
sum order. Tests check output bits against the single-SIMD path for group sizes
1024, 2048, 2049 and 4096, in both decode and multi-row operation, alongside
an independent CPU reference and smaller/tail group coverage.

`MOLLM_METAL_GROUP_RMS_SINGLE_SIMD=1` selects the previous 32-thread behavior;
set it before constructing the backend. `test_metal_extended_ops
--bench-group-rms [metallib-path]` measures repeated resident dispatches. For
group_size=2048, four groups per row and rows=1, two process-order comparisons
measured approximately 15.9/16.0 -> 10.0/10.3 microseconds per dispatch.

On Apple M5 Pro, an ABBA comparison with pp32/tg64, threads4, ctx2048 and
warmup1/repeat3 per process measured median decode 22.660 -> 23.605 tokens/s
(+4.2%). All twelve generated sequences match, and the fixed 105-target loss
CSV is byte-identical. All 103 CTests pass, including the new bitwise checks.
Captured matching binaries/libraries, raw logs, the rejected sum experiment's
loss data, hashes and a rerun script are under the workspace's
`bench-results/metal-group-rms/`.

## Sigmoid and gated-residual reduction

Metal implements the executor's existing optional `SIGMOID -> GR_REDUCE`
interface. The fused kernel computes FP32 gates and the original ordered stream
sum, then applies the same BF16 output rounding. It removes the gate temporary
and one dispatch. The ordinary operators remain available for fallback and
diagnostics. Both paths share the backend's command completion, profiling and
prefix-submission bookkeeping.

Backend capabilities explicitly declare the minimum row count and whether
ordinary prefix execution can fuse. Metal accepts one row and bounded prefixes;
other backends retain their defaults. The executor checks that the adjacent
consumer lies inside the executed prefix before deferring sigmoid. It retains
exclusive-consumer, graph-output, diagnostic and BF16-emulation guards.

Tests compare fused/unfused GPU output bits for hidden sizes 7, 256 and 2048,
stream counts 1, 4 and 7, single/multiple rows, pitched input/output views,
nonzero offsets and output-padding canaries. Rejected shapes leave output
untouched. Generic lifecycle tests cover single-row opt-in, prefix stops at
sigmoid/reduce, backend rejection and reconstruction of the original chain.

The fused kernel uses 64-thread workgroups. The resident primitive benchmark
`test_metal_extended_ops --bench-gr-reduce` covers hidden sizes 256/2048 and
rows 1/32, with four streams. At hidden=2048, rows=1, measured unfused/fused
dispatches were approximately 6.45/4.30 microseconds. These batch measurements
include encoding/completion overhead and exclude model computation.

A same-binary BAAB comparison on Apple M5 Pro, pp32/tg64, threads4, ctx2048,
warmup1/repeat3 per process, measured median decode 25.690 -> 25.745 tokens/s.
The approximately 0.2% difference and overlapping samples do not establish a
meaningful end-to-end speedup. The earlier 256-thread ABBA trial also had
substantial variation and did not establish an improvement. Do not combine
the two trials into a throughput claim. The retained change reduces operator
work while preserving outputs. All twelve generated sequences in each trial
match. A scheduling-profile fixed-target pass confirms 5,994 fused calls over
74 prefill/decode passes; the 105-target loss CSV remains byte-identical.
Raw logs, captured matching binaries/libraries, numerical corpora, primitive
measurements and a same-binary rerun script are in the workspace's
`bench-results/metal-sigmoid-gr-reduce/`.

## Rejected output-row packing experiments

A two-row selected-expert down/reduce kernel retained output bits but did not
establish a throughput improvement. An ABBA pp32/tg64 comparison measured
median 25.46 -> 25.22 tokens/s, with substantial variation in the final baseline
process. It was removed. Four serial short GEMV dots and four independent SIMD
groups per short-dot workgroup were also removed after primitive comparisons
failed to show an improvement. With the added startup warmup, N=8192,K=256,M=1
measured 30.052 microseconds for the established single-SIMD path and 31.573
for packed SIMD groups; these sequential process measurements do not establish
a hardware-independent regression, but provide no reason to enable the change.

Raw rejected trials and captured binaries/libraries are under the workspace's
`bench-results/metal-down-two-rows-rejected/` and
`bench-results/metal-short-gemv-rejected/`. The retained MoE tests now exercise
intermediate width 512 for hidden width 1024, including exact fused/unfused
checks with both layouts, clipping, shared experts and non-unit route scales.

The trials were rechecked after positive-normal scale decoding and the later
GDN optimization, using the current strict NVFP4 compile flags
(`-fno-fast-math`). A 48-layer rotating primitive with real positive-normal
scale samples, eight selected experts, N2048/K512 and four-row packing measured
75.843 → 91.911 microseconds for two output rows per group (+21.2% latency)
and 75.855 → 85.945 for four (+13.3%). All output bits match; neither batching
variant is retained. These are primitive measurements, not whole-model rates.

Fully unrolling the K512 down/reduce loop likewise retained bits but measured
75.821 → 77.833 microseconds (+2.7% latency). K2048 gate/up unrolling showed
no stable improvement around 49 microseconds, including exact checks for an
invalid final scale and duplicate selected experts. It also remains excluded.
An initial prototype compilation omitted the strict floating-point flag; that
run was discarded, and the numbers here use matching production flags.
Current sources have no additional kernel, shape branch or diagnostic switch
from these trials. Logs and prototypes are outside the repository under
`bench-results/metal-nvfp4-reduce-unroll/`, `metal-nvfp4-gate-unroll/` and
`metal-nvfp4-reduce-rows/`.

## Resident prefill routing and expert buckets

Small resident batches now keep routing, expert grouping and projections on the
GPU. Each token's routes are sorted by expert ID. A stable GPU bucket pass then
groups routes across tokens by expert, recording both the source token/top-k
slot and its inverse permutation. Gate/up projection gathers the corresponding
activation; SwiGLU reads the original route weight. Down projection uses the
four-row QMV path, and inverse gathering restores ordered per-token accumulation.
The bounds are tokens<=32 and at most 512 selected routes. Larger batches and
nonresident providers retain the bounded grouped scheduling path. Decode keeps
its existing short-dot reduction and fused down/reduce behavior.

Both grouping and vectorized down projection matter. The first per-token
device-only trial measured about 105 tokens/s versus 132 for host grouping;
GPU bucketing alone did not recover the loss. Reusing the batch QMV down
projection removed that bottleneck. Rejected intermediate versions and their
switches are not retained in production.

On Apple M5 Pro, a captured-binary/library ABBA comparison used pp256/tg16,
threads4, ctx2048, warmup1/repeat3 per process, with six measurements per variant.
Median prefill changed from 131.360 to 161.715 tokens/s (+23.1%), with no overlap
between sample ranges. The prompt and prefill work match; greedy continuations
differ, so decode rates are not used as an isolated speedup claim. Each variant
is deterministic across its six measured continuations.

Selected-vector projections and the previous grouped matmul can accumulate
FP32 products differently before BF16 boundaries. On the 105-target
prefill-plus-decode sample CE changed 3.543818 -> 3.543390; on the 467-target
chunked-prefill sample it changed 2.786562 -> 2.759563. These samples do not
establish quality equivalence. Operator and lifecycle tests cover resident and
demand providers, both layouts, shared experts, small multi-row batches and the
32/33-row selection boundary. All 103 CTests pass. Logs, captured binaries,
matching libraries, fixed-target data and hashes are under the workspace's
`bench-results/metal-resident-prefill/`.

## Vectorized GEMM weight staging

The generic NVFP4 tiled GEMM now decodes eight adjacent values together, reading
four code bytes and converting one shared block scale. Its FP32 staging tile
and matrix accumulation sequence remain unchanged. This replaces per-value
code/scale conversion in place; there is no alternate implementation or new
performance switch.

Two process-order primitive comparisons on Apple M5 Pro measured approximately
158 -> 90 microseconds at M=32,N=1024,K=2048 and 245 -> 128 microseconds at M=64.
The existing scheduling profiler now exposes `matmul.nvfp4.tiled`, `.qmv` and
`.reference` dispatch counts (not GPU durations) to identify which path a
workload actually exercises.

The current resident 35B package's small-batch expert path uses selected-vector
projections, while its dense/shared weights use W4. It does not invoke this
tiled kernel; the resident end-to-end trial's approximately 1.7% variation is
therefore not counted as a speedup. With a 512 MiB expert cache, grouped prefill
does use tiled NVFP4 GEMM (459 calls in the profiled pp32 pass). A same-binary,
captured-library ABBA pp32/tg1 comparison, threads4, ctx2048, warmup1/repeat3,
measured median prefill 85.770 -> 89.015 tokens/s (+3.8%). Sample ranges overlap,
so this is a modest local observation, not a broad throughput guarantee.

All twelve cached continuations match. The cached 105-target chunked-prefill
loss CSV is byte-identical between libraries; the resident 105/467-target CSVs
also remain unchanged. All 103 CTests pass, and the extended Metal regression
passes again after adding the profiler counters. Captured libraries, binaries,
profiles, primitive timings, model logs and hashes are under the workspace's
`bench-results/metal-vector-stage/`.

## W4 GEMV scheduling and tails

The rotating-weight W4 GEMV benchmark now accepts group size 32/64/128 as its
sixth positional argument, after iterations, warmup, row tile, SIMD groups and
layer count. It includes short-K wide outputs and long-K narrow outputs, and
checks every output against an independent decoded-weight double-precision
reference outside the timed region. `--check-only` covers 144 combinations of
odd/small output counts, row tiles, SIMD group counts and quantization groups.

Larger row tiles were not retained in production. At G32,N=12352,K=2048,
NR=1/2/4 measured approximately 70.4/75.8/83.5 microseconds; at N=256,K=8192,
13.2/23.3/39.4. A small short-K gain did not justify a new dispatch rule. These
sequential trials are tuning evidence, not an end-to-end speedup claim. The
forced W4 row-tile environment override was removed; production keeps NR=1,
while the standalone benchmark can still explore row tiles.

Output-tail checks now precede weight/scale reads, including SIMD groups beyond
the final row. Partially valid row tiles skip invalid row loads, and pointer
tables never construct an invalid-row weight view. The unused cross-SIMD
threadgroup-memory argument and its host bindings were also removed; this
row-parallel kernel has no cross-SIMD reduction. All 104 CTests pass, including
the new tail check; the 105-target prefill-plus-decode loss CSV is byte-identical.
Raw tuning logs, regression output and captured benchmark/library files are in
`bench-results/metal-w4-row-tuning/` in the workspace. This cleanup makes no
additional model speedup claim.

## W4 projection, sigmoid and residual-stream reduction

For one-token FP32 activations and native W4G32 weights, Metal can fuse
`MATMUL -> SIGMOID -> GR_REDUCE` into one dispatch. Each SIMD group computes
one stream's projection with the existing W4 lane/reduction order. Shared
memory holds the sigmoid gates, then one thread performs the original ordered
stream sum and BF16 output boundary. The wide logits and sigmoid tensors are
not materialized. Format, shape, bounds and overlap checks reject unsupported
cases before writing; the executor then materializes the original operators.

Structural matching now derives hidden width, stream count and projection K
from the graph instead of fixing 2560/4/320. The backend proves its supported
physical format separately. Row limits are optional backend capabilities:
Metal enables this FP32-equivalent path for one row; existing CUDA limits stay
at 16 through its established maximum. Prefix execution fuses only when the
complete consumer is inside the executed range. Exported/multiply consumed
intermediates, diagnostics and unsupported formats retain ordinary dispatch.
No model name or new environment switch selects this kernel.

On the resident 35B NVFP4/BF16-PLE validation package, 81 such combinations
per decode step become single dispatches. Apple M5 Pro measurements used
pp32/tg64, threads4, ctx2048, temperature0, warmup1, repeat3 per process, with
ABBA followed by BAAB. Each round has six measurements per variant:
47.785 → 48.270 and 49.950 → 50.435 tok/s, both **about +1%**. The pooled
medians are 48.675 → 49.465 tok/s (+1.62%); inter-round drift is larger than
this modest gain, so the round comparisons are more representative.
All 24 generated token sequences match, and the 105/467-target loss CSVs
are byte-identical. This is a local comparison, separate from strict
llama.cpp benchmark tables.

GPU tests compare output bits for hidden widths 47/256/2048, stream counts
1/3/4/7 and K=32/64/128/256/512, plus rejection without output writes.
Structural tests cover other graph widths and weight precisions; CPU lifecycle
mocks cover 29 modes across three passes, including single-row/prefix fusion,
intermediate prefix stops, backend rejection, diagnostics and borrowed inputs.
Raw primitive/model results, binaries, libraries and hashes are in the local
workspace's `bench-results/metal-w4-project-reduce/` directory.

## Dual-output gated residual and RMSNorm

The materialized carry is synchronized with both `mem_device` and
`mem_threadgroup` scopes before normalization reads it. Local pitched-view
regression tests reproduced matching carry values but incorrect normalized
outputs with the device-only barrier; combining the scopes restores bitwise
agreement with the unfused GPU operations. Three old-library runs each failed
all 30 inject/RMS cases; three fixed-library runs passed every check. All 105
CTests pass, and the 105/467-target model loss CSVs are byte-identical to the
previous baseline. Logs and both libraries are captured in the local workspace's
`bench-results/metal-inject-rms-barrier/`. Failure reports include shape and
which output differs. In the final pp32/tg64 comparison the old library produced
all-zero greedy sequences, while all six fixed-library sequences matched the
previous verified routing benchmark's outputs. Consequently these old/fixed
throughput samples are not a valid performance comparison; no additional speedup
is claimed for this correctness fix. This adds no runtime switch or alternate
kernel.

Metal implements the executor's existing `GR_INJECT -> GROUP_RMS_NORM`
dual-output contract. Both BF16-rounded carry and FP32 normalized output remain
materialized, including raw-carry graph outputs and later consumers. A
workgroup handles one normalization group: threads first write the original
carry values, synchronize device memory, and retain the established 32-lane
sum-of-squares order before the normalization transform. This removes one
dispatch per eligible pair without adding an intermediate tensor.

Optional fusion row/range capabilities are now producer-specific, shared by
sigmoid/reduce and inject/RMS. Metal opts into single-row and bounded-prefix
execution; other backends keep their existing two-row/no-prefix defaults.
The executor checks the consumer is inside the executed range. Invalid shapes,
buffer bounds and overlapping input/output views reject before writing, allowing
the original operators to execute. There is no added environment switch.

GPU tests compare both outputs bit-for-bit with separate operators across
hidden sizes 47/256/2048, stream counts 1/3/4, several normalization partitions,
single/multiple rows, pitched views and nonzero offsets. Lifecycle tests also
exercise prefix stops, rejection, additional carry users and downstream state.
The profiled model invokes 79 fused pairs per forward. All 104 CTests and a
Metal-disabled build pass; 105/467-target loss CSVs are byte-identical.

On Apple M5 Pro, ABBA followed by BAAB pp32/tg64 comparisons used threads4,
ctx2048 and warmup1/repeat3 per process. Across twelve measurements per variant,
median decode was 26.530 -> 26.695 tokens/s (+0.6%). Both rounds moved in the
same direction, but sample ranges overlap, so this supports only a small local
improvement. All 24 generated sequences match. The pp256/tg16 ABBA prefill
medians (176.695 -> 176.795) were effectively unchanged. A shared-memory carry
staging experiment produced no further observed benefit and was removed.
Captured binaries/libraries, numerical data and raw logs, including the
rejected staging experiment, are under `bench-results/metal-inject-rms/` in the
workspace.

## Numerical verification

Matrix tests cover both layouts, nontrivial row scales, matrix tails, pitched
input/output views, fused activation ranges and output-padding canaries. FP32
dot-product error is checked against independently reconstructed absolute term
sums and a relative L2 bound; comparison solely relative to a cancelled output
would overstate accumulation-order errors. Inputs beyond FP16 range detect
accidental narrowing. E4M3 decoding is exhaustively checked over all 256 codes,
including subnormals and NaNs, against the independent CPU implementation.
The E2M1 helper uses canonical read-only FP32 values and is checked against
all 16 independent scalar code values. A direct GPU check additionally verifies
all 256 masked byte inputs and signed-zero bits.

Matrix instructions and vector reductions change the order of FP32 additions.
In a model with BF16 rounding boundaries, this can change later greedy tokens
despite passing operator error bounds. Generation consistency and fixed-target
cross entropy must be evaluated separately; finite or coherent output alone is
not evidence of equivalent model quality.

On a fixed 105-target sample, earlier versus optimized dispatch measured mean
CE 3.549543 versus 3.560583. On a separate mixed-language 467-target sample it
measured 2.793024 versus 2.786562. Targets and positions match in each pair.
These small samples move in opposite directions and do not establish equivalent
quality or a systematic quality change. The 105-target CPU reference measured
3.411109, so baseline Metal/CPU differences also remain. Greedy continuations
changed while remaining deterministic across repeats; do not report token-ID
equivalence for this GEMM update. All 103 CTests pass with the added primitive,
view, range, format and state-lifetime coverage.

## Local performance evidence

With the same resident NVFP4 package, threads4, ctx2048, a synthetic 256-token
prompt, 64 generated tokens, warmup1 and repeat3, measured median prefill changed
from 51.32 to 122.34 tokens/s (2.38x). The prompt is identical before first-token
generation, so this compares the same prefill work. Generated token sequences
changed after the matrix dispatch update, so the observed decode rates (20.43
and 21.47 tokens/s) are not an isolated measurement of scratch-pool improvement.
The reference's third decode run was substantially slower; these observations
do not establish a stable decode speedup.

Primitive examples with N=1024,K=2048: reference versus optimized dispatch
measured 952.33 versus 179.46 microseconds at M=32, and 1895.45 versus 260.65 at
M=64. The reference and optimized paths were measured sequentially; these are
local measurements, not hardware-independent claims.

The tiled kernel subsequently increased its K staging depth from 32 to 64,
halving workgroup barriers while preserving the 8-wide matrix accumulation
sequence. A same-host-binary, captured-library ABBA comparison on Apple M5 Pro
used pp256/tg16, threads4, ctx2048 and warmup1/repeat3 per process. Median
prefill was 129.57 -> 132.04 tokens/s (+1.9%); decode was effectively unchanged
(23.665 -> 23.725). All 12 generated sequences match, and a separate 105-target
prefill-plus-decode loss CSV is byte-identical. All 103 CTests pass. Captured
libraries, binaries, primitive timings, logs and hashes are stored under
`bench-results/metal-nvfp4-bk64/` in the workspace. The synchronized per-op
profile there identifies hotspots but inserts waits and must not be used as
an end-to-end throughput measurement.

Scheduling profiles independently show the scratch change: average decode
scratch acquisition went from approximately 6.04 microseconds (359.230 ms over
59520 calls) to 0.234 microseconds (13.051 ms over 55680 calls). Different greedy
continuations change the call counts; the per-call diagnostic is not a model
throughput claim.

Raw logs, frozen binaries/metallib and numerical corpora are stored under the
workspace's `bench-results/metal-generic-gemm/`. The earlier native-storage and
device-routing comparisons are recorded in `qwen4-cpu-offload.md`.

## Decode reduction fusion

The resident selected-expert path can now combine down projection, BF16 rounding
and ordered top-k accumulation. Each SIMD group computes one selected expert;
groups cooperate through a small threadgroup buffer to write the final output
channel directly. This removes the selected-output temporary and its reduction
dispatch. Shape/capability guards require K<1024, N>=128, top-k<=16 and enough
threads per threadgroup; other cases keep the existing device path. This is a
generic NVFP4 MoE optimization with no model-name condition.

Tests compare fused and unfused GPU output bits across both packing layouts,
shared experts, clipping, distinct per-row globals, non-unit route scaling and
both normalization settings. The legacy CPU softmax router ignores non-unit
scaling; those cases use the exact unfused GPU reference without changing CPU
semantics. Gate/up/SwiGLU fusion was also measured with two tile sizes and removed
because it slowed decode despite matching output tokens.

On Apple M5 Pro, a same-binary ABBA process-order comparison measured median
decode 22.26 -> 22.98 tokens/s (+3.2%). Each process used pp32/tg64, threads4,
ctx2048, resident non-PLE weights, warmup1 and repeat3: six measurements per
variant. The baseline loaded the captured LUT-decoder library and separate
reduction; the optimized path combined bit decoding and reduction fusion. All
12 measured token sequences are identical. This is a modest local improvement,
with overlapping sample ranges, rather than a broad speedup guarantee.

A separate fixed-target test prefills 32 tokens and then scores through decode.
All 105 target cross-entropy rows are byte-identical between configurations.
This supports no observed additional numerical change from these decode
optimizations; it does not resolve the earlier GEMM accumulation differences.
All 103 CTests pass. Logs, loss CSVs, captured libraries, the executable and SHA256
metadata are under `bench-results/metal-decode-fusion/` in the workspace.
The captured `run_compare.py --package <path>` repeats that ABBA comparison with
the saved executable/libraries and rejects token mismatches. It preserves the
recorded logs by writing separate `rerun-*` artifacts.

## Selected-expert workgroup packing

The resident long-dot projection (K>=1024) packs four independent SIMD groups
into each 128-thread workgroup, covering sixteen output rows. Each group retains
the previous four-row lane mapping and FP32 accumulation order. Short dots and
the fused down/reduce kernel retain their existing dispatch. This reduces the
number of workgroups without adding synchronization or changing weight layout.

On Apple M5 Pro, ABBA followed by BAAB process-order comparisons used pp32/tg64,
threads4, ctx2048 and warmup1/repeat3 per process. Across twelve measurements per
variant, median decode was 23.145 -> 23.330 tokens/s (+0.8%). Both rounds moved
in the same direction, but sample ranges overlap substantially; this supports
only a small local improvement. All 24 generated sequences match, the separate
105-target loss CSV is byte-identical, and all 103 CTests pass. Captured host
binaries and their matching shader libraries, raw logs, hashes and a rerun
script are in `bench-results/metal-selected-simdgroups/` in the workspace.

## Reuse ready-cache descriptors without retaining expert weights

Ready snapshots now expose an optional opaque layout token. The cache replaces
it under its mutex when an entry becomes ready, is removed, or the cache is
cleared. Epoch/route accounting alone preserves the token. Providers without a
token keep the transient descriptor path.

Metal reuses the two encoded NVFP4 argument tables and the deduplicated resource
address list when source identities, expert geometry and token match. Cached
addresses are unowned: the current snapshot still pins the actual entries and
the current command batch retains its resources through GPU completion. A new
generation allocates new tables; an in-flight batch can keep its old tables.
There is no persistent expert lease, cache-policy change, model-name dispatch,
shader arithmetic change, or new production debug switch.

On M5 Pro, token-interleaved randomized complementary-position comparisons used
one Engine/cache/weight set, a 33-token prompt, 128 greedy outputs (127 timed
steps), 12 GiB cache, threads4, ctx2048 and eight I/O workers. Each of 12 pairs
executes each token position once per mode. Disabling reuse in an artifact-only
control retains the former transient-table/resource-enumeration path; both
modes use the current ready-snapshot API and GPU decode transaction. Median
paired throughput improves 1.37% (10/12 pairs positive, range -1.18% to +3.11%).
Median paired CPU reduction is 19.48%, with all 12 pairs improving; CPU medians
are 0.976353 -> 0.780819 seconds per 127 steps. Absolute rates vary with GPU
frequency and are not comparable to earlier runs. All 24 sequences match,
with zero timed misses, transport bytes or replays. The initial table-only
prototype saved 1.46% CPU but just 0.13% throughput; rebuilding the resource
hash set each step erased most of its benefit, so that implementation was
replaced rather than retained behind a switch.

All 109 CTests pass. Tests cover token stability across accounting/epochs,
invalidation on ready publication/eviction/clear/reload, loading-entry exclusion,
weight release while encoded tables remain alive, and exact GPU output after
clearing/reloading the same sources while the backend remains alive. A direct
model comparison checks all 31 x 248320 raw logits bit for bit before sampling,
with active GPU transactions in both modes. A forced-miss test performs 127
rollbacks/replays while preserving all 128 greedy token IDs and zero I/O.
Scheduling counters confirm 40
table builds and 2440 reuses across the two enabled generations. Artifacts and
reproducible control sources are in `bench-results/metal-ready-descriptor-cache/`
in the workspace; controls are not part of the production build.

## Queue recurrent backups before GPU-only cache trials

Profiling the 2935eb4 ready-cache path over 127 steps measured 57 ms snapshot
construction, 18 ms lease release, 11 ms replay-coverage proof and 224 ms state
capture. These are instrumented inclusive wall times (commit includes release),
not additive CPU costs. This pointed to capture's immediate GPU wait rather
than individual lease-release locks.

`capture_device_state_snapshot` permits GPU-only continuation on the backend's
ordered stream, while the existing capture API remains synchronous for host
callers. Metal queues the complete native blit backup before decode, allowing
CPU preparation to overlap it. This applies only to tracked state resources on
the same `MTLCommandQueue`; other cases keep synchronous capture. The ordering
uses [command queue submission order](https://developer.apple.com/documentation/metal/mtlcommandbuffer)
and [tracked resource synchronization](https://developer.apple.com/documentation/metal/resource-synchronization).
The snapshot retains the command and buffers, checks completion before accepting
a trial/restoring, and drains an abandoned capture before recycling storage.
No backup bytes, replay coverage, expert policy or sampling state are omitted.

The production implementation's 12 randomized complementary-position pairs
used the same Engine/cache/weights, pp33/tg128 (127 timed steps), 12 GiB cache,
threads4, ctx2048 and eight I/O workers. Artifact-only controls toggle queued
capture; both arms include the new API/completion checks. Median paired
throughput improves 2.63% (10/12 positive, range -0.78% to +4.63%). CPU time
increases 2.32% paired; this is a scheduling-overlap gain, not a CPU reduction.
All 24 sequences match with zero timed misses, transferred bytes or replays.
The earlier prototype independently measured +2.28%, 12/12 positive, before the
final guards/API were added; its data is retained separately, not pooled.

All 109 CTests pass, and Metal validation passes the extended/native lifetime
tests. New coverage includes ordered shared/private states, multiple live
snapshots, abandoned-copy reuse, explicit completion before host mutation,
untracked-resource fallback, empty captures and snapshots surviving backend
teardown. Direct model tests compare all 31 x 248320 raw logits bit for bit,
assert 31 active transactions per arm and 31 queued captures in the enabled arm.
The forced-miss test asserts 127 queued captures/replays with all 128 greedy IDs
matching and zero I/O. Artifact sources/logs are under
`bench-results/metal-queued-state-backup/` in the workspace. A separate gate-scale
classification trial was rejected (-0.33% paired throughput); no production
implementation or switch from that trial remains.

## Bound native weight pointer lifetimes under ARC

The native Metal weight allocator used `MTLBuffer.contents` without a local
autorelease boundary. The SDK marks this accessor `NS_RETURNS_INNER_POINTER`;
[ARC's interior-pointer rules](https://clang.llvm.org/docs/AutomaticReferenceCounting.html#interior-pointers)
can retain/autorelease its receiver. Dropping the C++ storage owner therefore
was insufficient to release the actual Metal buffer in a long-lived caller
pool. An experiment repeatedly clearing/reloading a demand cache accumulated
memory until macOS exhausted swap and killed it. That incomplete performance
run is invalid and retained only as an incident record.

Both independent and model-arena allocation callbacks now scope those temporary
retains locally. Returned host pointers remain backed by their explicit shared
owner; GPU command/lease retention is unchanged. There are no shader, cache
policy or production diagnostic-switch changes.

A 50 x 1 MiB native allocation/GPU-completion regression retained all 50 objects
before the fix and zero afterward, without draining the caller's pool. The
model-arena mode also releases its actual objects (two bounded iterations), and
50 small-cache warm/GPU-transaction/clear cycles release every weight object
while the backend and cached descriptors remain alive. The fixture has a
128 MiB capacity and about 7 MiB of actual weights. Tests use Objective-C weak
references, not just weak C++ owners. All 109 CTests and Metal validation pass.
The same lifetime tests also pass with the exact b841dc0 cache implementation,
independently of the pending expert-buffer grouping change.

Artifacts are in `bench-results/metal-resource-lifetime/`. The external watchdog
checks kernel physical footprint, global swap growth and free disk space; it
was independently exercised with a bounded allocation that deliberately trips
its cap. Small regression jobs use a 1 GiB cap and no swap growth was observed.
Large-model performance testing must use the actual model process under these
checks; the old unmonitored clear/reload benchmark must not be reused.

## Keep a native expert pair in one independently evictable buffer

A fixed-input decode comparison at b841dc0 measured full-hit cache throughput at
84.18% of resident throughput (40.816 vs 48.486 tokens/s). Each mode had four
independent processes, one warmup and three measurements per process, ordered
ABBA then BAAB. The 127 decode inputs are fixed from an offload greedy trace;
decode and sampling still execute in full. A single-token prefill chunk gives
the same predicted-ID sequence in both modes; this is a fixed-input diagnostic,
not a normal greedy-generation benchmark or proof of identical hidden tensors.
All measured cache misses/transport bytes/replays are zero. Both order blocks
show a similar gap (85.03% and 83.65%); absolute clocks vary substantially.
Baseline logs and an 8-second CPU sample are in
`bench-results/metal-resident-gap-b841/`. The sample identifies resource
use declarations and Objective-C retain/release as significant CPU work.

Native cache allocation now places gate/up data, scales, down data and scales
in exact slices of one backing allocation per expert pair. This reduces four
independent Metal resource handles to one, preserving the existing per-pair
capacity/eviction/lifetime boundary. There is no multi-entry demand arena or
new padding. Component sizes must preserve 16-byte alignment; odd sizes and
allocators unable to hold a whole pair retain component allocation. Recycled
victims are released before allocating replacements. CUDA storage is unchanged.

On top of the 3c94a56 lifetime fix, 12 randomized generation-level pairs reuse
one Engine/dense weights/pipelines. Each arm first clears the cache and warms a
full generation outside timing, then measures the same pp33/tg128 greedy work
(127 timed steps), 12 GiB cache, threads4, ctx2048 and eight I/O workers. Both
layouts use current descriptor reuse and queued backups. All 24 measured
128-ID sequences match, with zero timed misses, transferred bytes or replays.
Median paired CPU reduction is 36.38%, all 12 pairs positive (CPU medians
0.875628 -> 0.560951 seconds). Throughput's paired median is +2.78%, but only
7/12 pairs improve, ranging -21.66% to +11.24%; these data do not establish a
reliable throughput gain. Allocation changes cannot use per-token interleaving.

The actual benchmark PID is guarded at 24 GiB footprint, 512 MiB global swap
growth and 40 GiB disk free. Sampled peak footprint is 14533.66 MiB, swap growth
is zero, and minimum disk free is 58.75 GiB. GPU allocation drops by about
9 GiB at cache clear. Post-clear totals still drift 3.411 -> 3.469 GB across
24 arms, so argument-table lifetime cleanup remains separate pending work;
this does not claim completely flat total resource usage. The pre-fix low-swap
run remains invalid and is never pooled with these results.

All 109 tests and Metal validation pass. Added tests check exact-capacity
accounting, parent-buffer offsets, scatter-read bytes, whole-pair release before
replacement, and fallback for per-buffer allocation limits. Model checks compare
31 x 248320 raw logits bit for bit with 31 active ready transactions per arm,
force 127 replays with identical 128 IDs, and exercise real eviction in a
512 MiB cache with identical 16 IDs. Sources, logs, monitoring records and
reproduction scripts are in `bench-results/metal-expert-pair-storage/`.

The shared scratch-pool `contents()` helper also needs a precise ARC receiver
lifetime: otherwise an interior-pointer return retains each accessed buffer
until the caller autorelease pool drains, even after `clear()`. A bounded
10 x 1 MiB weak-MTLBuffer regression changes from 10 retained objects to zero
without draining that pool. The caller/pool still owns the returned pointer;
GPU submission and pool-reuse rules are unchanged. This is a resource-lifetime
fix, with no claimed throughput benefit or claim that the separate persistent
argument-table drift above is resolved. Guarded reproduction logs are in
`bench-results/metal-resource-lifetime/pool-{before,after}.log`.

Persistent ready argument tables now give the local `MTLBuffer` receiver a
precise ARC lifetime too. A real one-layer cache fixture repeatedly warms all
eight NVFP4 experts, dispatches a ready GPU transaction, commits and clears the
cache without draining the outer autorelease pool. Over 50 generations the
process's Metal allocation previously grew from 802816 to 4014080 bytes;
with the fix it stays at 802816 bytes. The regression allows 128 KiB of bounded
allocation variation, while still rejecting the previous per-generation growth.
Actual expert buffers also release after every clear. Metal debug validation
passes. This resolves the reproduced table accumulation; a full-model rerun
is still required before claiming a flat full-model plateau or a speed gain.
Logs: `bench-results/metal-resource-lifetime/tables-{before,after,validation}.log`.

A guarded full-model check on 13db1c4 now confirms the reproduced drift is gone:
six clear/warm/full-hit arms exercise both component and joined allocation.
After the initial cold clear, all five subsequent post-clear GPU totals equal
3411230720 bytes. All six measured 128-ID greedy sequences match, with no timed
misses, transfers or replays. Sampled peak footprint is 14387.88 MiB, global
swap growth zero, and disk free stays above 58.66 GiB. This is a bounded memory
and correctness check, not a throughput experiment or an unbounded leak proof.
Artifacts: `bench-results/metal-tables-lifetime-model/` (sources, hashes, logs,
monitoring and summary); temporary archives and objects were removed.

The same fixed-input diagnostic was rerun on a88d5b8 after resource allocation
and lifetime fixes: four independent sequential processes per mode, one warmup
and three measurements each, ABBA then BAAB; every actual model PID guarded.
Overall medians are resident 51.385737 and cache 50.013350 tok/s (97.33%), but
individual throughput ranges are 31.47–65.19 and 31.33–58.44 respectively; the
two block ratios are 87.97% and 99.25%. This large frequency variation prevents
claiming a stable 97% resident ratio or a reliable improvement over b841dc0.
CPU medians remain 0.212516 versus 0.551178 seconds per 127 steps, indicating
substantial cache-path host overhead remains. Both modes predict the same IDs
at all 128 positions, though 14 differ identically from the forced input trace;
this does not establish identical raw logits. All timed misses/transfers/replays
are zero. Peak sampled footprint is 22654.89 MiB, swap growth zero, disk free
at least 58.65 GiB. Full protocol, per-process results, monitoring and sources:
`bench-results/metal-resident-gap-a88/`. Intermediate archives/objects removed.

A fresh CPU sample on ddcd96f (`bench-results/metal-profile-ddcd/`) still shows
ready snapshot construction/sorting/Tensor copies among cache-path host costs.
The cache now reuses immutable sorted IDs, entry positions and non-owning Tensor
headers under the existing ready-layout token. Ready publication, removal and
clear invalidate this metadata; it never owns weights or permanent pins. Each
snapshot independently pins entries, stores its own actual use records and
releases through the existing consumption helper. Transport, eviction, GPU
execution, route retention and replay behavior are unchanged.

Twelve complementary-position token-interleaved pairs compare the complete old
transaction implementation with the new one in one Engine, pp33/tg128 and a
12 GiB cache. Runtime counters verify every measured decode selects the expected
implementation. Median paired throughput improves 2.50%, all 12 pairs positive
(range +0.20% to +5.35%); CPU falls 13.45%, all 12 positive, with medians
0.509803 -> 0.443271 seconds per 127 steps. All 24 measured greedy sequences
match; timed misses, transfers and replays are zero. This does not establish a
new absolute resident/cache ratio. Production contains no comparison switch or
legacy implementation.

All 109 tests pass, including new immutable-view sharing, independent pin and
publication-while-old-view-live regressions. Metal debug lifecycle validation
passes 50 warm/GPU/clear cycles with actual buffer release and flat table usage.
31 x 248320 raw logits match bit for bit, with 31 active ready transactions per
arm; 127 forced replays preserve 128 IDs without I/O; a 512 MiB cache preserves
16 IDs through real eviction and about 5.48 GB transferred per arm. Every model
job is guarded: sampled footprint stays below 14303 MiB, swap growth is zero,
and disk free remains above 58.35 GiB. Protocol, original control body, runtime
counters, reproduction sources, monitoring, summaries and hashes are retained
in `bench-results/metal-ready-view-cache/`; temporary archives/objects removed.

Two subsequent host-side candidates were rejected and fully reverted to c59db02:

- Batch snapshot pin release under one mutex/CV notification: all 109 tests and
  24 output sequences pass, but paired throughput is only +0.37% (6/12 positive)
  and CPU reduction 0.86%. No helper or production switch retained. Artifacts:
  `bench-results/metal-batched-snapshot-release/`.
- A reusable retention membership mask replaces three linear searches without
  changing sorting/decay/limits. CPU drops 3.12% (12/12 positive), but throughput
  +0.91% is inconsistent (8/12 positive). A 512-step serialized old/new policy
  comparison, all 109 tests, debug lifecycle validation, raw logits and forced
  replay checks pass. Initial small-cache timing is anomalously slow; six random
  pairs then eight pairs with balanced first-mode order remain noisy, with paired
  medians -3.22% and -1.24% (3/6 and 3/8 positive). The latter geometric ratio is
  -0.36%, spanning -5.47% to +8.65%. These data do not prove a persistent
  regression, but do not justify adopting the small CPU saving. The mask and
  comparison switches were removed; original logs were retained rather than
  pooled or discarded. Artifacts: `bench-results/metal-retention-membership/`.

Every model job was memory/swap/disk guarded and all observed swap growth was
zero. Temporary archives/objects were removed after terminal jobs. Production
remains at the accepted immutable-view implementation; its CI run 369 passed
all eight jobs, including Linux sanitizers, CUDA compilation and macOS Metal.

A subsequent phase probe on the c59db02 implementation preserves normal command
boundaries and includes asynchronous graph chunks. Per 127 fixed-input steps it
records 1905 graph command buffers (15/token), of which 1651 are async prefixes,
plus 127 separate native backup command buffers. Each backup copies 66158604
logical bytes. Aggregate graph GPU intervals are 2.088–2.369s and backup intervals
.122–.220s; these can overlap and are not exclusive utilization or causal
latency costs. Steady snapshot construction is about 2 ms, release 8 ms, proof 10 ms,
capture encoding 7 ms and inclusive commit 50 ms. An earlier incomplete probe only
counted 254 sync-ended graph buffers; its aggregate graph timing/count is invalid
and is not pooled. The initial resident process was stopped during loading by
the 512 MiB system-swap-growth guard (545.31 MiB sampled growth, disk still 58.30 GiB
free), so no new resident ratio is available. Artifacts:
`bench-results/metal-phase-profile-c59/`.

A diagnostic-only token-interleaved reference omits backups on selected measured
zero-miss tokens, exits on failed trial instead of unsafe replay, and asserts 127
active ready transactions per pass. All 24 sequences match with no timed I/O or
replay. Median paired throughput is +2.31% (10/12 positive), CPU reduction 6.18%
(12/12); this is a workload reference, not a safe replacement or mathematical
bound. Production backup/rollback is unchanged. Artifacts:
`bench-results/metal-backup-ceiling/`.

A bounded standalone residency-set probe validates a possible next resource
tracking approach: 64 distinct indirect GPU reads match under API/GPU validation
without per-pass useResources on those immutable buffers; all 64 weak buffer
references expire on removal/commit before the caller pool drains. The separate
16-buffer lifetime check also retains zero buffers. No cache/backend integration
or performance benefit is claimed yet. Cache members must still follow ordinary
allocation/eviction and writable resources need their existing synchronization.
Source and logs: `bench-results/metal-residency-set-probe/`. This follows Apple's
[residency-set sample](https://github.com/apple/game-porting-toolkit/blob/main/samples/StartingAGamePortWithMetal/08%20-%20MetalRendering/README.md).

Two integrated residency-set variants were subsequently rejected. Both retain
ordinary cache allocation/pin/eviction semantics, register native independent
buffers and remove/commit on final owner release. Cached coverage only permits
immutable ready bindings to omit per-pass useResources; older/unsupported and
writable bindings keep explicit usage. Scoped command autorelease pools resolve
GPU-validation-only retention of allocation versions. Both variants pass all
109 tests and API/GPU validation of 50 cache cycles, flat allocation, and storage
owners/allocators outliving the backend. No model raw-logit/forced-replay checks
were run after performance rejection.

Queue-wide attachment plus persistent residency request cuts CPU by 19.86% in
12 token-interleaved complementary-position pairs, but throughput is +0.89%
(8/12 positive). Eight independent processes with the entire set disabled/enabled
at construction show CPU -19.93%, throughput ratio 97.05%, block ratios 99.61%
and 96.64%. The command-buffer-only variant cuts CPU by 19.14% in the same mixed
protocol, but throughput is -0.04% (6/12 positive); independent-process CPU drops
21.78%, throughput ratio 97.52%, blocks 102.63% and 98.08%, with substantial clock
variation. All measured outputs match, no timed misses/transfers/replays, and
runtime counters prove 127 ready transactions and expected resource declarations
per measured run. Neither variant establishes a reliable throughput improvement.
The mixed queue comparison keeps registration active in both arms; the separate
process controls disable the entire set to check the complete feature.

Both new residency classes/paths, tests, CMake edits and command-pool changes
were removed, and the production build restored to c59db02. Model monitoring
shows zero swap growth and peak sampled footprint below 14320 MiB. Source
snapshots, original failures, both protocols/controls, summaries, monitoring and
hashes remain in `bench-results/metal-cache-residency/` (queue variant under
`queue/`); temporary archives and objects were removed after terminal jobs.
Next investigation targets the extra ready-guard GPU dispatch/barrier rather
than adding more host resource-management machinery.


The ready-guard fusion investigation also did not establish a useful gain.
Separate-buffer fusion gives -0.105% throughput (6/12 positive), CPU -1.30%.
Packing execution/actual IDs, ready bitmap and miss flag into one allocation
while fusing the guard gives +0.487% throughput (9/12 positive, range
-3.309% to +1.666%), CPU -0.761%. Both use twelve complementary-position
token-interleaved pairs and preserve 24 output sequences, with no timed
misses/transfers/replays. Packed routing passes 3840 ordinary, 4224 ready and
306 bucket cases; API/GPU-validated native lifecycle allocation stays flat.
The full 109-test and API/GPU routing checks apply to the first variant only;
raw logits and forced replay were not run after rejecting performance.
Both prototypes and added tests were removed; baseline rebuilt successfully.
Monitored packed model footprint ends at 14265.68 MiB with zero swap growth.
Sources, controls, logs and summary: `bench-results/metal-fused-ready-route/`.
Latest accepted performance implementation remains c59db02. Further work
should examine GPU memory layout differences between resident arena weights
and independently evictable cache buffers, starting with bounded allocation
measurements rather than assuming a cache-coloring benefit.

A bounded Shared-buffer probe on this M5 Pro measures 1781760-byte expert-pair
storage as 1785856 allocated bytes; lengths through 1785856 share that same
allocation size, while +4352 bytes crosses to 1802240. Final device allocation
returns to its baseline. This supports testing small aligned offsets within
existing allocation slack without increasing driver-accounted size on this
device, but establishes no cache-indexing or performance benefit. Probe source
and watcher log: `bench-results/metal-allocation-layout/`.

The follow-up allocator offset experiment was artifact-only and rejected.
Independent storage cycles256-byte offsets within page slack, asserts unchanged
allocatedSize, and moves CPU/device pointers together. Twelve randomized
same-Engine generation pairs clear/warm the cache for each arm: throughput
median -0.292% (5/12 positive), CPU time +3.664%. Large slow samples remain in
the report; no causal regression claim is made from those outliers. All24
128-token outputs match, no timed miss/transfer/replay, and every post-warm clear
returns GPU allocation to3411230720 bytes. Watcher peak14298.46MiB, zero swap
growth. No production changes or flags; archives/objects removed after terminal
jobs. Sources, logs, branch checks and summary remain in
`bench-results/metal-allocation-layout/`. Next hypothesis compares raw cached
scale reduction with the validated resident scale path; no gain is assumed.


The final artifact-only investigation classifies pinned down scales when the
immutable descriptor is built, then compares existing raw and normal-scale
reduction kernels. All40 ready layouts have normal positive codes (337117184
scale bytes checked). Two independent12-pair token-interleaved trials show
+0.692% (9/12 positive) and +1.003% (11/12 positive) median throughput; CPU
reductions0.337% and0.673%. Branch/transaction counters prove execution; all48
measured128-token sequences match and timed misses/transfers/replays stay zero.
Classification initialization is common to both arms, so these numbers isolate
dispatch, not whole-feature startup cost. Raw-logit/replay/eviction validation
was not run for this prototype. At the user's request to conclude this round,
the small candidate is not adopted and no new resident comparison is launched.
Production stays at the accepted c59db02 implementation. Sources, guarded logs
and summaries remain in `bench-results/metal-ready-normal-scales/`; temporary
archives/objects were removed after terminal jobs. This conclusion does not
establish a stable exact current full-hit/resident ratio.
