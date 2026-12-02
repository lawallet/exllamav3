# HY4 Flash native execution follow-up

**GO — implemented, installed and validated**, 2026-12-01.
Branch `native-ir/hy4-flash`, base
`ef5820e6f6e76c9ecbb30909084f1dde475da255`. Prior research, raw evidence and
the rejected candidate remain untouched. New evidence: `native-results/hy4-native/`.

The installed candidate improves matched ordinary coding from **25.29 to 62.66
tok/s (+147.8%)**, populated 8K decoding from **18.89 to 45.44 (+140.5%)**, and
128K decoding from **14.89 to 33.66 (+126.0%)** on one GPU. DFly5 coding improves
40.08 to 73.41 tok/s; concurrent drafting also benefits from wider verification
regions. These are sustained, unprofiled installed-engine comparisons, with
mandatory disk Engram streaming and exact paired trajectories.

Retained changes include compiled FP32 identity-HC execution and guards, larger
HC/MoE regions, exact index-update and Engram composition regions, DFly correction
and wider verification, own-pool integer expansion, and exact two-tile selection
merging. Shared IR now has owned compiled region execution, eager launch entry
points for capture, bounded bindings and allocation-safe lifetime contracts.
Upstream architecture, MLA attention and hyperconnection modules are unchanged;
common model/module/transformer hooks only register and dispatch native lowering.

The allocation-safe binary passes **2805 tests, 6 skips and 305 subtests**;
the final focused payload passes **118 tests**. The report distinguishes earlier
six-checkpoint architecture regressions from the final binary's full suite.
Installed numerical/cache/DFly audits and actual TabbyAPI HTTP/SSE checks pass.
Concurrent HTTP exactness uses matched enrollment schedules; uncontrolled stock
repeats themselves can differ, as documented below. HY4 TP history transport
and TabbyAPI's target-attached DFly loading remain separate upstream limitations.

The verified wheel is installed in the existing TabbyAPI venv. Persistent
configuration is unchanged; native IR remains opt-in. Changes are left
**uncommitted** on the preserved branch for review.

## Starting evidence and scope

The first disposable graph probe improved ordinary decoding by 12-16%; the
guarded Python implementation regressed 6-8%. Matched profiling implicated
Python binding/eligibility checks, per-stage validation and copies, not changed
model arithmetic. The user has explicitly authorized extending native IR and
compiled operations, including larger regions and different boundaries.

Initial GO: implement and independently measure a compiled identity-HC stage
primitive using existing exact kernels, FP32 collapse, both sandwich norms and
dynamic input-pointer patching. This should remove the five Python tensor-copy
submissions per block and move stage validation/replay to C++. Then investigate
compiled eligibility/binding checks and larger stateless regions rather than
stopping at the primitive. Require exact stage/logit/cache/token/acceptance
parity and repeated sustained gains; no deployment based only on profiler totals.

Parallel lines of inquiry (one agent; serial GPU campaigns): low-overhead host
spans with instrumentation-on/off controls, GPU trace critical path, indexer
update/selection, latent-MoE region capture, temporary allocations, DFly target
verification and drafter work, and potential overlap. TP is a separate issue.

All runs use TabbyAPI Python, mask `2,1,0`, `EXL3_NGRAM_STREAM=1` and the existing
stdio bootstrap/checkpoint. No model algorithm or upstream architecture edits.

Environment: Windows/WDDM, driver 610.88, EPYC 7663, 256 GiB host RAM;
`D:\tabbyAPI\venv\Scripts\python.exe` 3.13.12, Torch 2.9.0+cu128, CUDA 12.8.
Logical 0 is physical NVIDIA-SMI 2, RTX PRO 6000 Blackwell Max-Q 96 GB, PCI bus
C5:00; logical 1 is physical 0, another 96-GB PRO 6000; logical 2 is physical 1,
48-GB RTX 4090D. Peer access is unavailable in this environment. HY4 measurements
use logical 0 exclusively. The checkpoint is the existing junction
`D:\tabbyAPI\models\turboderp_Hy4-flash-exl3_sc_4.00bpw`, EXL3 metadata 4.14
bits/weight, 11 target shards plus the streamed Engram table. Configuration,
extent/index validation and complete hardware evidence remain in the preserved
original [feasibility report](native_hy4_flash_feasibility.md) and raw artifacts.
No checkpoint file, model junction, persistent server configuration or upstream
architecture source is changed.

## Early findings

The first larger-region probe attempted to capture stock latent-MoE dispatch
and HC tail around unchanged attention. It failed before measurements because
the existing dense/shared-expert graph launch cannot be nested in the outer
Torch capture on this runtime (`graph.cu:252`). The failure is archived in
`initial.log`; it is not a numerical failure or evidence against larger regions.
Native capture must expose an eager launch sequence or flatten the region
instead of nesting existing graph execution objects.

## Phase gates

1. Compiled identity primitive: direct-changing input storage, exact FP32
   arithmetic, invalid-input transactionality, binding changes, lifecycle and
   graph-disabled behavior. Matched ordinary and DFly performance.
2. Broader regions and compiled binding policy: measured additional benefit,
   immutable bindings validated efficiently, explicit ownership and invalidation;
   preserve dynamic state and exports. Do not bypass necessary checks.
3. Attention/indexer, MoE and drafter opportunities: quantify costs separately,
   test alternatives and retain only meaningful independently measured wins.
4. Full model/parity and current architecture regressions, long populated
   contexts, batching, wheel payload/source verification, installation with a
   known-good rollback wheel, actual TabbyAPI HTTP validation.

Final results, rejected approaches, cumulative gains and remaining limits will
be added as the investigation completes.

## Measured host path and first successful experiments

`host/`: lightweight nested wall spans, enabled only after 16 generated tokens,
with uninstrumented controls. Short control 28.16 tok/s versus instrumented
27.41 (about 3% observer cost). Exclusive spans avoid double-counting nested
calls, but still contain GPU waits and are not an additive steady-state latency
model. Per short decode step, block-exclusive HC/plumbing was 11.52 ms, latent
MoE inclusive 9.73 ms, attention inclusive 9.35 ms, and Engram 4.20 ms. Within
attention, indexer update was 5.62 ms (pool projection 1.64) and selection 0.72.
At populated 8K, selection increased to 12.93 ms while HC/MoE stayed similar.
DFly coding used 192 verification rounds: whole drafter forward 2.72 ms/round
(its transformer blocks 1.39), target forward 51.56, target pool projection
6.89 and target MoE 13.29. Head selection needs additional instrumentation.

`compiled/`: exact compiled HC stages with direct dynamic residual binding
reached 31.35 tok/s versus stock 26.15-26.29. Compiling module eligibility and
binding validation increased this to 34.05-34.13. The 18-token actual-weight
audit matched all logits and complete KV/indexer/pool hashes and all 42
block stage oracles. The primitive suite passed 75 tests. The subsequent
larger-region attempt rejected an overly strict eager-MLP operand check:
fused MGEMM legitimately has no separate `up` BC. Fixed by checking its actual
fused input scratch and down operand; archived failure remains in compiled.log.

`regions/`: flat capture of HC begin and the complete stateless MLP tail
reached 50.10-50.13 tok/s versus 25.74 stock (256 tokens). Separately capturing
pool projection and Engram GPU composition each reached about 26.6. Combining
all three reached 57.76-58.01 versus 25.72 (512 creative), 58.13 versus 25.74
(512 coding), and 32.55 versus 18.98 at populated 8K. All paired generated
tokens matched; the 18-token full-logit/full-cache audit matched exactly.
These are diagnostic captures with incomplete production guards, not retained
performance claims. The large gain justifies a generic native owned-region
executor and a new block-completion IR boundary, with capture-time Python
lowering of unchanged upstream math and compiled steady-state copy/replay.

Nsight Systems 2024.6.2 profiling ran the workload but failed report import
with ReadStreamException on this driver/runtime; no usable GPU timeline was
produced. Even its control slowed substantially. Its logs and workload JSON
are retained; no GPU-idle fraction is inferred from this failed trace.

## Guarded regions, critical path, and further experiments

`native-region-v2/`: the owned compiled block executor reached 47.55 and 49.13
tok/s versus 27.56, and 58.03 with diagnostic pooling/Engram captures. Exact
tokens, full logits and complete cache hashes matched at B1/B2/B3. Its first
attempt (`native-region.log`) failed because the diagnostic per-instance MLP
timer closure retained the original module during shallow-copy lowering. The
candidate now declines overridden MLP dispatch; this campaign disables that
particular timer. Live model dispatch is never temporarily replaced by lowering.

CUDA-only Kineto tracing succeeded, but slowed stock 27.88 to 18.03 tok/s and
also affected the subsequent control; use it for kernel identity and diagnostic
timing, not steady-state utilization. Both 112-step traces contain exactly
188,496 kernels. GPU activity union was 1.28696 s stock and 1.28611 s region,
while the timeline span fell 5.217 to 3.098 s. Host cudaLaunchKernel submissions
fell 106,736 to 22,960; graph submissions increased 9,408 to 14,112 (84 to 126
per step), versus the 210 graphs/step a three-HC-stage plus separate MLP/attention
design would need. This is unchanged GPU arithmetic with much less individual
host submission. The current owned region uses three compiled boundary copies
per block and publishes only the final residual. These are explicit remaining
costs, not an assertion that all copies have disappeared.

`aux-draft/`: guarded native pooling and Engram composition plus block regions
reached 55.12-58.05 creative versus 27.38 control; coding 55.21 versus 26.42.
DFly5 coding 62.97 versus 41.41; creative 42.29 versus 27.63. All paired
generated tokens and acceptance statistics match. B1/B2/B3 DFly audits also
match full target logits and complete KV/indexer/pool hashes. The 18-token
8K audit matched as well. Instrumentation after these gains showed target
indexer update 15.36 ms/round, of which pooling only 1.22; drafter forward
2.72 ms/round, sample_from_state 4.38 (target head dispatch 0.55 included).
These nested spans still include waits and are not additive latency components.

The initial selection experiments were **ineligible for HY4**, a mistake found
by the later replay-counter audit. Both the integer-expansion probe and the
compiled selector excluded `index_kpool_own`, while HY4 projection pooling sets
that field true. The recorded 32.84/32.79 versus 32.63/32.86 at 8K therefore
measured fallback, not the proposed optimization. The standalone primitive
checks pass, but matching model outputs while falling back do not establish
model-path correctness or performance. The code remains archived in
`rejected-indexer/` and absent from production. These results cannot support a
claim that compiled selection or integer expansion has no benefit for HY4.
The later experiments below use the correct own-pool semantics and verify
execution counters explicitly.

Two separate experiments passed their feasibility gate: capturing index-key
projection, append, completed-pool gather/projection and pool append gave
65.11/65.04 versus 57.31 ordinary tok/s. DFly correction alone gave 65.72 versus
62.97 coding; index update alone 68.86; both 74.69. Exact tokens, acceptance,
full logits and cache audits passed. Retained production lowering adds
compiled guards, explicit cache-free invalidation, and a bounded prefix-input
contract so growing page-table widths do not create unbounded graph variants.
The registered update region leaves scheduling, KV/history/rewind, selection
exports and all cache management with upstream. Prefix copies permit only one
contiguous row within a fixed capacity; live context bounds are checked before
cache mutation. Batching/unsupported parameters retain upstream execution.

## Retained implementation and contracts

The candidate is `1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.1`.
The earlier fully validated small-row extension SHA256 was
`b14c54bdc42f5771b0b0c6df4c231e4166c921460cb5d6f27cc77c0cfc511f1c`.
The global `EXL3_NATIVE_PLAN` remains opt-in. Under that flag, qualified HY4
identity HC, compiled guards, larger block regions, auxiliary pooling/Engram
regions, indexer updates and DFly correction default on. `EXL3_GRAPHS=0`
disables graph paths. Individual diagnostic switches are
`EXL3_NATIVE_HY4_GRAPHS`, `EXL3_NATIVE_HY4_COMPILED_GUARDS`,
`EXL3_NATIVE_HY4_REGIONS`, `EXL3_NATIVE_HY4_WIDE_REGIONS`, `EXL3_NATIVE_HY4_AUX`,
`EXL3_NATIVE_HY4_INDEX_UPDATE`, `EXL3_NATIVE_HY4_DFLY` and
`EXL3_NATIVE_HY4_TILE_MERGE` and `EXL3_NATIVE_HY4_POOL_EXPAND`.

- `BC_IdentityHCPlan`: exact existing FP32 identity-HC arithmetic and both
  input/post normalization sites. Three compiled stages with dynamic pointer
  patching, no residual copies. Shape support B1–3/Q1–6; fixed checkpoint width
  and identity-comb contract. This remains the fallback when larger regions
  cannot lower the MLP. The later wider tier covers qualified 9–18-row
  deterministic verification windows as described below.
- `NativeModuleGuard`: compile the eligibility snapshot once and check scalar
  policy, object identity, tensor pointer/shape/stride/dtype/device and relevant
  invocation metadata in C++. Weak owner references prevent model cycles;
  retained weights/opaque BC handles protect captured operands. Empty LoRA
  dictionaries detect in-place insertion. Reload/rebinding invalidates before
  execution. The optimization amortizes policy construction, not correctness.
- `NativeCapturedRegion`: Python lowers the unchanged operator sequence once;
  C++ clones and owns the executable graph, pins Torch's allocation pool,
  validates bindings, submits boundary copies and launches. Outputs are borrowed
  stable buffers whose contents can change on the next replay. Executors are
  bound to their construction thread and CUDA stream and reject nested capture.
  Destruction drains their stream before freeing graphs, storage or weight pins.
- `NativeCapturedBlock`: two regions surround dynamic upstream attention. The
  tail includes post-attention normalization/HC, MLP input normalization, dense
  or latent-MoE execution, post-MLP normalization and final HC. The residual is
  private until block completion; intermediate publication is eliminated.
  A compiled eager dense/shared MLP entry point flattens the previous nested
  graph boundary. Routing and expert arithmetic are unchanged.
- Auxiliary regions reuse storage for projection, normalization and elementwise
  temporaries. Engram hashing, history, disk lookup and streaming stay upstream.
  Index update captures only raw-key and completed-pool writes, specializes by
  Q and pool phase, and copies a validated live prefix into a capacity-bounded
  page table. Explicit cache free and cache-layer collection invalidate graphs.
  DFly correction preserves its exact FP32 intermediate arithmetic and FP16
  output; unsupported/noncontiguous batched layouts fall back.

The new code lives in `modules/native_hy4*.py`, `modules/native_regions.py`,
and `exllamav3_ext/libtorch/{identity_hc_plan,native_guard,native_region}.*`.
Shared changes are small registration/lifecycle hooks in Model, Module,
Transformer and native_plan; graph-aware identity HC and RMSNorm entry points;
bindings and the package version. No architecture implementation is edited.
Common graph/norm defaults preserve existing callers. An exception between
block begin and completion retires the block plans rather than reusing an
incomplete execution transaction.

## Intermediate candidate validation

`shared-regression/`: **2773 passed, 6 skipped, 305 subtests passed**, 530.86 s.
This includes all native architecture tests plus MoE, HC, normalization,
recurrent kernels and generator failure containment. New tests cover exact
half/BF16 identity HC across the supported batch/query shapes, graph-disabled
execution, binding/thread/stream errors, private region ownership, cache-free
and garbage-collection invalidation, prefix capacity, retained operand lifetime,
and qualification/rebinding/LoRA/export fallbacks.

`native-stateful/`: full production guards reached 63.50–64.06 ordinary tok/s
versus 25.90 stock, and 73.84–74.04 DFly coding versus 40.23. B1/B2/B3 DFly
audits and ordinary/8K audits match tokens, acceptance statistics, full target
logit hashes and complete KV/index/pool cache hashes. The subsequent final
candidate additionally pins captured operands explicitly for destruction-order
safety. Its exactness and sustained results are checked again below.

`final-short/`, pre-wide/pre-selection binary `b14c54bd...`, 512 generated
tokens, telemetry on both paths:

| Workload | Stock tok/s | Native tok/s | Gain |
|---|---:|---:|---:|
| Creative B1, three alternating pairs | 25.19–25.44 | 61.39–62.27 | 141–147% |
| Coding B1, three alternating pairs | 24.97–25.20 | 62.23–62.39 | 147–150% |
| Ordinary B2, aggregate | 42.15 | 83.46 | 98% |
| Ordinary B3, aggregate | 58.91 | 107.47 | 82% |
| DFly5 coding B1 | 40.03 | 73.66 | 84% |
| DFly5 coding B2, aggregate | 54.20 | 69.25 | 28% |
| DFly5 coding B3, aggregate | 67.71 | 77.54 | 15% |

All eleven paired trajectories in this campaign match exactly, including DFly accepted,
rejected and per-round draft statistics. Aggregate throughput uses total
generated tokens after the first divided by the longest job generation time;
raw per-job timings are preserved. All runs are logical GPU0 only, FP16 cache,
capacity 16384, max batch three, mandatory disk Engram streaming, draft resident
with target history six even in ordinary controls. This avoids comparing
different model placement or draft-residency conditions. Shape warmups precede
the measured pairs. Cold specialization costs are excluded from steady-state
claims and remain visible in warmup JSON.

External 1-Hz telemetry, restricted to decode interiors, records ordinary stock
GPU busy activity about 33–34% versus 76–78% native, with roughly one CPU core
equivalent in both. These are activity samples, not SM occupancy or achieved
memory bandwidth. Native SM clocks were slightly lower (about 2216 versus
2257 MHz), so the gain is not explained by higher clocks. GPU power rises as
the device receives more work. Profiling and exact kernel identity establish
the host submission bottleneck; throughput and sampled activity independently
confirm its reduction. No claim of measured memory-bandwidth saturation is made.

The unchanged TabbyAPI backend currently loads MTP independently and does not
pass `draft_model` into target loading. Upstream HY4 DFly explicitly rejects
independent loading (`caps['load_with_target']`). Ordinary HTTP validation
therefore uses the normal backend with drafting disabled. DFly installed-wheel
validation uses the engine's required target-attached API. This is a serving
integration limitation, not an IR correctness failure; no hidden backend shim
or persistent Tabby configuration change is introduced.

### Populated-context results and the final padding refinement

`final-long/`, two alternating 128-token pairs per populated context, no drafter,
FP16 cache capacity 134144, same single GPU and mandatory Engram disk mode:

| Populated tokens | Stock tok/s | Native tok/s before padding refinement |
|---|---:|---:|
| 8192 | 19.01–19.09 | 32.43–33.93 |
| 32768 | 18.78–18.85 | 32.12–34.01 |
| 65536 | 19.11–19.13 | 34.17–34.40 |
| 131072 | 15.04–15.16 | 21.36–22.10 |

Every paired token trajectory matches. The separate 18-token 128K audit matches
full logits, all 42 block stage oracles and complete KV/index/pool cache hashes.
Audit throughput is deliberately not a performance result: the native audit
also executes reference block work and copies/hashes tensors.

The replay counters exposed a conservative boundary at 128K: upstream
`Generator.iterate_gen` pads page tables to multiples of 16 columns. A
134144-token cache has 524 pages, while the active table can have 528 columns.
The first native guard declined that table even though its live indices fit.
The final refinement bounds `host_position + query_length` by BOTH the table
width and physical cache capacity, then takes a contiguous view excluding the
unused padded columns. No physical capacity or live-context check is removed.

`padded-table/` verifies the exact original fallback against the new eligibility
path. Both 128-token pairs match, and the repeated full-logit/full-cache 128K
audit passes. The warmed pair is **23.20 versus 21.78 tok/s, +6.54%**. The first
pair is 22.68 versus 19.44 but includes first-specialization cost in its control,
so its larger 16.7% is not the retained steady-state claim. The new 85-case
primitive/ownership suite passes, including a padded allocation supplied as a
bounded view. This small refinement is retained. The earlier 15.04–15.16 stock
numbers and final 23.20 are separate campaigns; they suggest about 53% cumulative
improvement at 128K but are not labeled a new directly paired measurement.

The update specialization count does not grow with context. Ordinary B1 uses
four phase variants per indexed layer; 48 update regions across 12 layers plus
four Engram regions. The 128K fallback experiment also instantiated 12 standalone
pool regions. Page-table width is not a specialization key. All graph outputs
and operand storage are retained until their lifecycle boundary.

Measured allocated device memory in the warmed final short campaign is 78.517
GiB at B1 and 78.762 GiB after all DFly/batch shapes; maximum allocated is
78.777 GiB. The 128K campaign peaks around 84.254 GiB. Other logical devices
have zero Torch allocation in HY4 runs. Stock and native are toggled in one
process after warmup, so both retain native caches: their equal warmed footprint
does not imply zero optimization overhead. Cold loaded memory, peak/reserved
device memory, host RSS and committed/virtual memory remain separately recorded
in each raw JSON. No CPU-offloaded expert path is used.

## Critical path, alternatives, and stopping criteria

A modest active parameter count does not imply a cheap decode step. HY4 has
42 dependent transformer blocks, four FP32 HC residual streams and sandwich
normalization, dense/shared and latent routed expert work, 12 indexed attention
layers, and four disk-streamed Engram layers. The GPU cannot execute the next
dependent operation until the host has submitted it. The original path creates
many small tensors and submits many individual operations between existing
graphs. A single Python-driven host thread can therefore leave the GPU idle
without using many CPU cores. Fitting weights on one device removes inter-device
transport, but does not remove this submission chain or Engram I/O.

The retained design attacks that measured chain: flatten exact eager kernels
into larger regions, reuse graph-owned temporaries, and move stable validation
and replay into C++. It does not optimize by dropping norms, changing precision,
altering routing/top-k ordering, changing cache updates, or shortening DFly
verification. The block-region trace has identical kernel counts and GPU active
time, yet a much shorter timeline. That is stronger evidence of host scheduling
overhead than assigning nested profiler totals to independent latency buckets.

After the stateful changes, low-overhead spans over 240 ordinary steps report
target forward 14.93 ms/step; block-inclusive 10.75, attention-inclusive 4.98,
index update 1.46 and Engram 3.13. These are nested wall spans, including waits.
They do not separate every microsecond of Python, C++ dispatch and GPU work and
must not be added. Source and call-count changes identify the eliminated Python
orchestration; CUDA runtime traces identify submitted launches/copies and explicit
synchronization. The 448 stream-sync calls in both earlier 112-step traces did
not increase. Native destructors synchronize only at plan/cache teardown.

| Opportunity | Evidence/decision | Cost and remaining constraints |
|---|---|---|
| Exact compiled identity HC | Retained; 31.35 versus about 26.2 tok/s before later changes | Moderate, architecture-specific primitive and precision tests |
| Compiled qualification/bindings | Retained; about 34.1 versus 31.35 | Moderate shared guard; retain ownership and validate mutable metadata |
| HC plus full latent-MoE tail | Retained; guarded block about 48–49 versus 27.6 | Moderate shared region executor; eager BC entry removes nested-graph restriction |
| Wider DFly verification regions | Retained; B2/B3 gain about 16–25% over the earlier native tier | Exact all-fused 9–18-row lowering; compiled sequence fingerprints and workspace ownership |
| Pool/Engram GPU composition | Retained with larger block regions | Small exact lowering adapters; disk/history and scheduling remain upstream |
| Index append/pooling scheduling | Retained after isolated gain and full cache audit | Moderate; bounded table prefixes and cache lifecycle are essential |
| DFly correction | Retained; isolated 65.72 versus 62.97 coding in the diagnostic gate | Small; preserves FP32 correction and target-head dependencies |
| Initial compiled pooled selection | Ineligible, archived and removed | Primitive checks passed, but the model stayed on fallback; no speed conclusion is valid |
| Initial integer expansion | Ineligible for HY4 own-pool semantics | Superseded by an own-pool experiment with explicit execution counters |
| HY4 own-pool integer expansion | Retained; guarded 8K gain 39.6% over the preceding native candidate | Small compiled integer kernel, exact positions/order, independently owned output |
| Two-tile selection merge | Retained; guarded 128K gain 20.3% before adding expansion | Exact captured Torch merge with bounded inputs; no changed top-k tree or ordering |
| Engram prefetch/CPU overlap | Earlier preserved investigation found only about 0.7% | Windows lookup and known-token dependency constrain useful overlap; no retained speculative I/O change |
| Parallel Python workers per layer | Not justified by dependencies and ownership | The next block needs the previous residual; GIL, stream ordering and queue overhead add complexity |
| Cross-block graphs / whole attention | Future research, not a retained optimization | Requires explicit cross-block state/export contracts and dynamic attention/page-table/selection lowering; independent Engram boundaries remain |
| Remove remaining boundary copies | Future targeted experiment | Three per block remain. Embedding copies in graphs needs dynamic memcpy-node binding; direct output aliasing needs a stronger ownership contract |

The previous trace's approximately 11.5 ms/step GPU activity is a diagnostic
reference, not a hard bound for the final implementation. Together with roughly
76–78% sampled short-decode busy activity, it suggests substantially less
host-only headroom remains than at the start. Reducing a few dozen launches
could still save a fraction of a millisecond; the evidence does not establish
an additional large gain. Extending regions across cache/attention/Engram
boundaries would be a separate substantial compiler/scheduler project. The
initial selection-dispatch experiments stayed on fallback and did not establish
a performance limit; the later own-pool and multi-tile work is measured separately.
Further bandwidth/kernel algorithm work would need hardware-counter evidence
and exactness-preserving proposals; memory-activity percentages alone are not
that evidence. No bandwidth saturation or exhaustive optimality claim is made.

## Existing-architecture regression gates

All six `shared-models/` gates passed against the isolated candidate extension
and Python payload, with the required parent visibility mask `2,1,0`:

| Gate | Result | Coverage |
|---|---|---|
| Qwen single GPU | Pass, 147.9 s | B1–4 stock/native prefill/decode and MTP generator oracles; native path active |
| Nemotron single GPU | Pass, 152.7 s | 240 component parity checks, independent/identical concurrent prompts, MTP and fallback paths, actual unload/reload |
| GLM TP3 | Pass, 529.5 s | B1–4 exact local native stages, rank agreement, stock-repeatability gate and MTP generator checks |
| DeepSeek V4 TP3 | Pass, 400.9 s | Same established three-rank local-stage/repeatability and generator gates |
| Gemma single GPU | Pass, 97.7 s | B1–4 prefill/decode/generator parity and reload cycle |
| Devstral single GPU | Pass, 134.1 s | B1–4 prefill/decode/generator parity |

The GLM/DeepSeek three-rank whole-model trajectories are **not bit-exact** even
between stock repeats, because reduction arrival order changes floating-point
rounding. Their original regression oracle measures that noise, verifies exact
local IR stages and rank traces, and bounds native error against the measured
stock-repeat error. All such checks pass; this is not a claim of exact global
three-rank logits or generated-token parity. Qwen/Gemma/Devstral single-device
oracles and Nemotron component/generation/reload comparisons are exact.
These checks do not alter HY4's separate upstream TP history-transport issue.

The harness stages only validation utilities/tests and imports the candidate
package by explicit path, verifies origins/version and hashes the product payload
before/after. It permits explicit cuda:0 single-device validation while retaining
three visible devices, and reuses the established CRT bootstrap. Existing source
utilities and old regression artifacts are preserved. Fresh per-rank Triton
caches make these elapsed times include compilation; they are validation times,
not architecture speed comparisons. No performance regression claim is inferred
from noisy historical timing comparisons.

## Wider DFly verification regions and workspace ownership

The initial region qualification stopped at eight flattened rows, the limit of
the existing fused decode BC entry. That excluded most B2/B3 DFly verification
windows. Source inspection showed a second captureable path: the unchanged
deterministic sorted/scattered MoE implementation keeps expert counts on the
GPU whenever the row count fits the fused expert capacity (256 here). Dense and
shared experts use their existing multi-GEMM path above eight rows. A disposable
9–18-row probe passed B2/B3 stage, full-logit, cache and acceptance audits and
improved sustained batched performance by roughly 18–21% over the earlier
native candidate. This justified extending the lowering, rather than extending
the small-row CUDA kernel or changing expert arithmetic.

Production qualification now supports up to 18 flattened rows with explicit
checks for the exact deterministic all-fused path, supported MultiLinear/Linear
types, activation settings, expert ownership, LoRA absence and reconstruction
policy. The shared compiled guard also snapshots and retains exact list/tuple
members: retaining a list alone does not detect or safely own an in-place
member replacement. Tests cover sequence replacement, tensor-storage rebinding,
LoRA insertion and policy changes. The added extension ABI is
`native_guard_sequence_abi=1`; `EXL3_NATIVE_HY4_WIDE_REGIONS=0` disables this tier.

In `native-wide/`, fully guarded B2 throughput per longest-running job was
35.606/35.432 without the wider tier and 44.379/44.381 with it (+24.6–25.3%).
B3 was 29.711/29.721 versus 34.447/34.404 (+15.8–15.9%). All four 512-token
comparisons and both full audits matched. These are incremental gains over
native execution, not comparisons against stock; installed-package cohorts
provide the cumulative comparison.

A deliberate global temporary-cache eviction then exposed a lifecycle defect:
HC capture used shared scratch whose last-shape module reference could later
be replaced. CUDA graph capture does not own external kernel pointer arguments.
The stock eviction control passed, while the original native stress case
reported an illegal access. The first attempted retention was overwritten by
the executor's subsequent guard binding and also failed; both logs are kept.
The final fix adds the exact HC scratch tensors to the retained compiled guard,
alongside router buffers and the wide path's cached token-index constant. This
pins storage until the executor drains and destroys its graph, independently
of shape changes, global-cache eviction, or another model's unload.
The executor's `retain` contract is also made cumulative, so adding a second
dependency cannot accidentally release an earlier one; a regression exercises
multiple retention calls and final release after graph teardown.

`eviction-fixed-v2/` passes real-model B2/B3 audits and B3 eviction/reuse, with
exact intermediate stages, full logits, all cache planes, generated tokens and
DFly acceptance. `ownership-parity.json` compares these against the earlier
control and against the independently passing stock eviction test. The focused
regression also replaces HC's last-shape cache, clears the global cache, checks
that every captured workspace remains alive, and replays all retained shapes
against the stock arithmetic. No upstream HC implementation was modified.

The wider-tier C++ binary SHA-256 is
`05f730756616ee449e5b23eb3a3c97ae763f7742bf29ca8905fe44380bceef3c`.
The six real-model gates above used the preceding `b14c54bd...` binary; their
coverage must not be represented as a rerun against this newer binary. The
additional C++ change is the compiled sequence fingerprint/ownership contract;
the final regression suite and installed runtime checks cover the final payload.

## Long-context submission bottleneck

`long-profile/` records CUDA-only traces after the first 16 tokens, with separate
uninstrumented controls. Each trace spans 48 ordinary decode steps. At 8K the
GPU activity union is 596.68 ms over a 1918.59 ms instrumented span; at 128K it
is 655.31 ms over 2770.03 ms. These correspond to roughly 12.43 and 13.65 ms of
GPU work per step, but **not** uninstrumented GPU utilization or additive
steady-state host/GPU latency. Control rates were 28.66 and 19.26 tok/s; traced
rates were 15.91 and 17.97. Profiler cost and cold-start differences prevent
using the traced rates as performance claims.

The striking change is submitted kernel launches: 16,464 at 8K versus 35,472
at 128K, an additional 396 launches per token. Graph launches remain 6,816
in both traces. Explicit stream synchronizations remain 48 and take only
1.22–1.40 ms summed across the instrumented span. GPU GEMV and latent-MoE
kernel totals are nearly unchanged; these observations do not support a sudden
memory-bandwidth limit at 128K.

Source inspection identifies the threshold: 128K raw keys fill 32,768 pools at
compression four. Subsequent tokens enter the scorer's multi-tile branch,
which repeatedly gathers and masks tile scores, constructs candidate tensors,
calls Torch top-k and gathers merged indices. This creates many individual
submissions although the second tile is initially tiny. The earlier rejected
compiled single-tile selector deliberately excluded this branch to preserve
the exact top-k algorithm. A separate disposable experiment therefore captures
the unchanged tile-merge operations, retaining the stock scorer, tile top-k,
merge ordering and token-index expansion; it is evaluated independently.

The isolated `tiled-merge/` experiment improves the two warmed 256-token runs
from 23.227/23.136 to 28.001/28.041 tok/s (+20.55/+21.20%). Both trajectories
and the separate 18-token full-logit/full-cache audit match exactly. This
justifies the bounded production lowering in `native_hy4_selection.py`: B1/Q1,
compression four, top-2048, two score tiles, 511 earlier pools plus the
query's own raw pool, including the original query RoPE. Unsupported shapes,
non-own-pool mode, debug bounds, altered
score-tile configuration, prefill and unsupported invocation metadata fall back.

The native implementation uses the original scorer and CUDA tile top-k, then
`NativeCapturedRegion` replays exactly the Torch gather/mask/concatenate/top-k/
gather sequence. It retains a private input/output allocation pool and copies
only bounded score/index inputs. No shared score scratch or cache-plane pointer
is captured. Specialization depends on padded candidate shape, tile offset and
execution stream, not each absolute token position. Upstream architecture and
attention files remain unmodified; the feasibility source-substitution probe is
confined to `util/` and is not used in production.

`tiled-tests/` passes **95 tests** with the final cumulative-retention executor.
This includes tied scores, masked/padded selections, changing live score-prefix
lengths, invalid backing bounds and all previous precision/lifecycle guards.
The extension SHA-256 at this phase is
`88c030f7040c086d2bc5bb9db4e86457381937c93e0a37754041c7c84f8bfcbf`.

The first guarded tiled rollout (`native-tiled/`) also stayed on fallback:
its initial qualification excluded own-pool mode. Those timings are not an
optimization result. The corrected `indexer-final/` rollout includes query
RoPE, selects 511 earlier pools and appends the query's own pool with the stock
position convention. It records 36 active tile-merge specializations across
12 indexed layers in the 256-token run and improves 22.505 to 27.065 tok/s.

Correcting the original expansion experiment exposed a larger single-tile
opportunity. The native integer operation expands the 511 selected pool IDs
and appends the own-pool positions in one compiled Triton kernel. It performs
no floating-point computation, changes no score/top-k ordering, writes every
output index, and returns independently owned output storage. The disposable
8K experiment records 5,952 active calls after the first 16 tokens and improves
32.357/33.525 to 44.033/44.919 tok/s over two 512-token pairs. Both trajectories
and the independent full-logit/full-cache audit are exact. This is evidence for
retaining the corrected operation, replacing the earlier invalid fallback-only
conclusion. Its production guard limits use to the verified HY4 own-pool
geometry; flags allow expansion and tile merging to be evaluated independently.

`selection-final/` measures the guarded combined implementation. At 8K it
improves 32.935 to 45.963 tok/s (+39.6%) over the preceding native candidate;
at 128K, where the control already includes the new tile merge, expansion
improves 28.757 to 36.869 (+28.2%). All paired generated tokens, acceptance
records, full logits and complete cache hashes match. The 128K cache-eviction
and reuse audit also matches exactly. Counters confirm expansion in all 12
indexed layers and native tile-merge replays where applicable. The final
installed stock/native cohorts provide the direct cumulative comparison;
these separate phase gains should not be added or multiplied across workloads.

## Allocation ownership under tensor rebinding

The first final suite passed 2,802 tests, 6 skipped and 305 subtests in 519.11 s
(`final-regression/`, extension `88c030f7...`). A subsequent lifetime review
found a gap not covered by merely rejecting changed bindings: keeping a Tensor
alive does not keep its previous allocation alive after `.data` replaces its
storage. A captured kernel still contains that original raw address.

Three focused regressions reproduced the gap against the preceding binary
(`storage-repro/`: 3 failed, 114 passed). They measure live allocated bytes
before/after rebinding for compiled guards, HC plans and captured-region inputs;
they do not launch a graph with a stale pointer. All three showed the original
allocation being released while the executor still existed.

Each native tensor-binding record now owns a separate `c10::Storage` reference
to the original allocation as well as the live Tensor used for metadata checks.
Rebinding still invalidates replay, while original storage remains owned until
the executor drains its stream and destroys its graph. This is an ownership
reference, not a copied tensor or extra steady-state allocation. HC eager-only
execution also records submission so teardown drains the bound stream even
when no CUDA graph was replayed. The final rebuild and regression results are
recorded separately from the preceding successful numerical suite.

`storage-fixed/` passes **117 focused tests**, including all three allocation
regressions. The allocation-safe extension SHA-256 is
`dcab2d973508df12bec305ca0bc4a99692a0a564be56373f9400b87f4e8230dc`.
The original installed extension is still preserved by the rollback wheel
whose SHA-256 is `318a3b731dab8adf6c5f0cee0305be2279e258a914dbe920e31c4f39fe00dc60`.

`final-regression-storage/` passes **2805 tests, 6 skipped, 305 subtests**, in
502.66 s with the allocation-safe extension. A final Python-only device-context
guard was then added around the integer expansion launch; `final-focused/`
passes **118 tests** in 3.55 s, including execution on logical GPU2 (SM89) while
the caller's current device is GPU0. The full suite precedes that narrow guard;
the final focused and installed model checks exercise it. No compiled code
changed after the full suite.

The six real-model regression campaigns used the earlier `b14c54bd...` binary.
`shared-model-final-code-scope.json` records every source difference from that
build to the installed candidate. Differences are the newly introduced HY4
executors/guards, HY4 lowering and registration, their bindings, and removal of
the rejected indexer source from staging. Existing architecture hot paths and
shared norm/HC kernels are unchanged since those real-model checks. The final
full suite covers the existing native architecture tests with the new binary;
the six checkpoint campaigns are not misrepresented as having been repeated
with that binary.

## Verified wheel installation

Wheel: `exllamav3-1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.1-cp313-cp313-win_amd64.whl`,
under `native-results/hy4-native/package/wheels/`.
SHA-256: `b2901051907f702f0d90bcf9cbdd53b86116be62d3bd27d697d917305cb660f5`.
The compiled extension is the exact `dcab2d97...` binary tested above.

The first packaging verification caught two stale `native_indexer.cpp/.h`
source files in the build staging directory. They matched the archived rejected
experiment and were absent from the checkout. Only those generated copies were
removed; the rejected wheel/log were preserved. Clean repackaging passed exact
source-set and binary verification. This was a packaging failure, not a new
compiled build or a change to the tested executable.

The verified wheel was installed with `--no-index --no-deps --force-reinstall`.
`package/installed-proof.json` confirms installed site-packages origins, exact
extension hash, all **688** source payload hashes with no extra source files,
all three native ABI markers, Python/Torch/CUDA versions, CRT limit 4096, and
the required device mask/streaming environment. No dependencies were upgraded.

## Installed engine results

`installed-smoke/` imports only the installed wheel. Each sustained job generates
512 tokens; controls and candidates share checkpoint, FP16 cache, single GPU,
disk Engram streaming, prompts and draft residency. Audit cases precede sustained
runs and exercise the supported shapes. Throughput excludes prompt processing;
concurrent aggregate throughput uses the longest job's generation interval.

| Workload | Stock tok/s | Installed native tok/s | Gain |
|---|---:|---:|---:|
| Ordinary coding B1 | 25.29 | 62.66 | 147.8% |
| DFly5 coding B1 | 40.08 | 73.41 | 83.2% |
| DFly5 B2 aggregate | 53.94 | 88.41 | 63.9% |
| DFly5 B3 aggregate | 68.85 | 103.00 | 49.6% |

DFly B2 individual rates are 26.97/29.45 stock and 44.21/47.81 native;
B3 rates are 22.95/25.24/28.56 and 34.33/37.12/41.63. Their sum is not the
reported aggregate because jobs finish at different times. All eight installed
short-context pairs match generated tokens and full draft acceptance records.
The four audit pairs additionally match full target logits and complete cache
hashes, including ordinary and DFly batches one, two and three. Audit timings
include shadow/reference execution and hashing and are not performance results.

The final ordinary run records 33.6% versus 76.5% sampled GPU busy activity,
with about 0.99 process CPU core equivalents in both paths. Native clocks are
lower, 2205 versus 2242 MHz. These measurements reproduce the original host
submission diagnosis without interpreting activity as bandwidth or occupancy.
The installed ordinary native process has 78.76 GiB allocated GPU memory and
3.47 GiB host RSS; the larger reserved/committed figures remain in its raw JSON.
Both paths retain previously constructed native plans, so this is an operational
footprint, not an isolated measurement of graph memory overhead.

`installed-long/` uses no drafter, a 134144-token FP16 cache and genuinely
populated contexts, with separate warmups and 512 generated tokens per measured
run. The final installed cumulative comparisons are:

| Populated context | Stock tok/s | Installed native tok/s | Gain |
|---|---:|---:|---:|
| 8192 | 18.89 | 45.44 | 140.5% |
| 131072 | 14.89 | 33.66 | 126.0% |

Both full trajectories match exactly. Native block replay counts increase and
all twelve indexed layers execute the own-pool expansion; the 128K candidate
also executes the tile merge. These are direct paired cumulative measurements,
not products of percentage gains from different experiments. The earlier
32K/64K repeated pairs remain evidence for the earlier tier; no final-version
32K/64K speed is inferred or fabricated.

At 8K, prefill is 2.342/2.337 s stock/native and TTFT 2.414/2.372 s. At 128K,
prefill is 38.370/37.905 s and TTFT 38.449/37.937 s. The work targets decoding;
these small prefill differences do not establish a prompt-processing gain.
The final long-context native run allocates 83.738 GiB, peaks at 84.254 GiB,
and has 3.80 GiB process RSS. Other logical GPUs have zero Torch allocation.
Decode-interior sampled GPU activity rises from 27.9% to 59.8% at 8K and from
25.2% to 50.5% at 128K. Process CPU/wall ratios in these files include substantial
prefill and must not be interpreted as decode-only interpreter utilization.

### Final diagnostic timelines

CUDA-only traces contain 48 post-warmup decode steps each. Comparison is against
`long-profile/`, the native candidate preceding selection improvements, not
against stock. Units below are totals across those 48 steps:

| Context/tier | GPU activity union ms | Timeline span ms | Individual kernel launches | Graph launches | Async copies |
|---|---:|---:|---:|---:|---:|
| 8K preceding native | 596.68 | 1918.59 | 16464 | 6816 | 10368 |
| 8K installed native | 581.02 | 1425.80 | 4944 | 6816 | 9216 |
| 128K preceding native | 655.31 | 2770.03 | 35472 | 6816 | 11520 |
| 128K installed native | 645.98 | 1874.08 | 8976 | 7968 | 13824 |

The 8K timeline shortens 25.7% and the 128K timeline 32.3%, while GPU activity
changes only modestly. The 128K merge introduces bounded graph/copy submissions
but replaces many individual Torch launches; actual sustained throughput is the
acceptance gate. Each trace has 48 stream synchronizations, totaling only
1.27/1.30 ms in the installed 8K/128K traces. Gaps longer than 100 microseconds
fall from 2073 to 1568 at 8K and 2675 to 1857 at 128K.

Profiler observer cost remains large: the profiled jobs reach only 20.36/26.57
tok/s at 8K/128K versus unprofiled 45.44/33.66. Timeline idle fractions and API
duration sums therefore are not steady-state latency budgets. The new traces
strengthen the dispatch diagnosis without providing an exact decomposition of
Python interpreter, compiled host runtime and driver costs. No hardware-counter
bandwidth or occupancy measurement was obtained.

Remaining long-context host gaps are real opportunities for future targeted
work, but the remaining individual launch count is much smaller. Broad attention
or cross-block capture would require dynamic state/selection and ownership
contracts beyond the bounded regions validated here. The present investigation
retains every measured successful candidate, including the second selection
research pass; it does not assert that HY4 has reached an architectural maximum.

## HTTP validation and scheduling qualification

The second serving attempt, `http-installed-streaming/`, correctly used disk
Engram streaming and passed the ordinary and B2 token comparisons. Its B3
comparison failed. That failure is preserved rather than silently accepting
text similarity or reducing the requested token count.

`http-batch3-diagnostic/` then ran stock twice and native twice, 256 tokens for
each of three independent prompts, while recording each generator iteration's
active jobs, generated lengths and pending jobs. **Stock-versus-stock tokens
also differ.** Admission steps and prompt-to-slot order differ across repeats.
For example, stock repeat zero starts with two jobs queued; repeat one starts
with one. A superficially equal numeric schedule between stock repeat one and
native repeat three assigns the first two prompts to opposite slots. Numeric
serials alone therefore do not identify equivalent model invocations. The
prompt-aware comparison is saved separately in
`comparisons-with-prompt-slots.json`; the original diagnostic matrix is retained.

The final exactness fixture uses a **validation-only HTTP enrollment barrier**:
queue the independent requests in a known order, then release the first generator
iteration only when the full cohort is present. It does not change the model,
sampler, cache logic or production decoder. The comparison additionally requires
identical prompt-to-slot mapping and the complete recorded iteration schedule.
This fixture is explicitly enabled by `--synchronize-concurrent-start`; ordinary
single requests and SSE use normal admission. Unrestricted concurrent HTTP
requests are valid operational tests, but their unequal batch schedules are not
an exact native-versus-stock numerical oracle. The report does not claim
schedule-independent token reproducibility for either execution path.

`http-final/` passes **18 real requests, 4224 generated tokens**, covering warmup,
512-token coding, B2/B3 independent coding/creative prompts, a genuinely populated
8492-token prompt, and 128-token SSE streaming. All six paired cases match actual
generator token IDs; SSE also matches assembled content and completes with
`[DONE]`. Concurrent schedules and prompt-slot mappings match exactly. Native
replay counts increase, all four Engram modules remain `trellis_disk`, and
runtime package/version/extension hashes match the installed proof.

| HTTP cohort | Stock aggregate tok/s | Native aggregate tok/s | Stock/native maximum request wall s |
|---|---:|---:|---:|
| Ordinary B1, 512 tokens | 21.55 | 53.49 | 23.88 / 9.73 |
| B2, 256 tokens each | 35.40 | 74.37 | 14.77 / 7.20 |
| B3, 256 tokens each | 48.97 | 99.67 | 16.11 / 8.17 |
| 8492-token prompt, 128 generated | 15.99 | 37.35 | 10.32 / 5.72 |

HTTP decode rates use generator timing inside the serving process; request wall
times include the HTTP/prefill path and, for concurrent fixtures, enrollment.
They are separate measurements from the standalone installed-engine campaign.
The validation-only diagnostics add work, so these are runtime confirmation,
not a replacement for the sustained benchmark table. DFly is disabled in HTTP
because the unchanged backend cannot perform HY4's target-attached draft load;
its installed-engine correctness and performance gates are reported separately.

The final server exits normally with code zero and unloads the model. Config and
authentication file hashes are unchanged. `http-final/summary.json` records the
combined checks; no validation server remains running.

## Reproduction and deployment protocol

Every Python command uses `D:\tabbyAPI\venv\Scripts\python.exe`, with
`CUDA_VISIBLE_DEVICES=2,1,0` and `EXL3_NGRAM_STREAM=1` set before import. Research
and validation entry points invoke the established Windows CRT bootstrap.
Use a fresh output directory when repeating a campaign to preserve its evidence.

- Build: `cmd /c util\build_hy4_native.bat`; CUDA 12.8, MSVC 2022,
  architectures 8.9 and 12.0, compression required, eight build workers.
- Focused/full gates: `util/validate_hy4_shared.py --package <candidate-root>
  --output <fresh-dir> --only hy4-primitives` or `--only installed-regression`.
- Package: `python -I util/package_hy4_native.py` packages the tested build with
  `bdist_wheel --skip-build`. A hard binary hash assertion prevents accidental
  recompilation or substitution of an untested extension.
- Verify: `util/verify_hy4_wheel.py --wheel <wheel> --output <proof.json>` checks
  ZIP integrity, the CPython 3.13/Windows tag, exact compiled-binary identity,
  every packaged Python/C++/CUDA source against this checkout, and the complete
  known-good rollback artifact before installation.
- Install: the same Tabby Python runs `-m pip install --no-index --no-deps
  --force-reinstall <verified-wheel>`. No dependency upgrades are needed.
- Installed engine: `python -I util/hy4_native_research.py run --native
  --drafts 5 --spec native-results/hy4-native/installed-smoke-spec.json
  --output <fresh-dir>`, deliberately without `--package` or a source-tree
  import. The separate `installed-long-spec.json` uses `--capacity 134144`
  and no drafter. The harness asserts installed origins and records binary/source
  hashes, tokens, acceptance, full-cache/logit audits and native execution counts.
- HTTP: `python -I util/validate_hy4_http.py --synchronize-concurrent-start
  --output <fresh-dir>` starts an
  authenticated local TabbyAPI instance on an unused port, runs normal chat
  completions, verifies actual generated token IDs and active native paths,
  and shuts down only that instance. Existing config/auth files are checked
  by hash before/after; credentials are never included in the report.

The first HTTP attempt, `http-installed/`, is excluded. Saved Tabby settings
enabled `ngram_ram`, which overrides `EXL3_NGRAM_STREAM=1` through inference
parameters. Its startup log exposed that conflict. It then stopped normally
when the harness assumed usage statistics were returned by default; this Tabby
version requires `stream_options.include_usage=true` even for complete responses.
The attempted process-stop guard found that the server had already exited and
did not terminate any process. Its logs and unchanged configuration hashes are
preserved. The corrected harness supplies `--ngram-ram false`, includes that
setting in `--use-as-default`, verifies all four `trellis_disk` modes before
sending inference, and requests usage explicitly. These are validation launch
and request options, not persistent configuration or model-code changes.

The final wheel retains the existing opt-in `EXL3_NATIVE_PLAN=1` policy. It does
not edit persistent launch/config files. Disabling native IR selects upstream
execution; per-feature flags support isolated diagnosis. Upstream architecture,
MLA attention and hyperconnection implementation files remain unchanged. The native lowering
adapters must be checked against their upstream counterparts during future
semantic changes, using the exactness oracles rather than assuming that a
conflict-free source merge proves compatibility.

For normal use, keep `CUDA_VISIBLE_DEVICES=2,1,0` and `EXL3_NGRAM_STREAM=1`, and
opt in with `EXL3_NATIVE_PLAN=1`. Ensure Tabby's effective `ngram_ram` is **false**;
the saved environment used here had it enabled, so the validated launch supplies
an explicit CLI override. The environment variable alone does not defeat that
Tabby inference-parameter override. Existing launch/config files were deliberately
left intact. The old wheel remains available for rollback.

Final handoff: branch and HEAD are unchanged from the identifiers above;
`git diff --check` passes. All source changes remain available for review with
no commit, merge, reset or push. Original research and failed experiment logs
are preserved, including the false-positive fallback experiments, lifetime
reproductions, rejected wheel, HTTP configuration error and scheduling diagnosis.
