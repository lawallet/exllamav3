# HY4 Flash native IR feasibility

Final decision, 2026-12-01: **NO-GO for retaining the tested integration.**
The initial experiment justified implementation, but the guarded IR version
regressed sustained throughput by 6.5-8.2% across the measured workloads.
It passed exact numerical/state checks, then failed the predeclared performance
gate. All production edits were reverted; the installed TabbyAPI package was
never replaced. See [implementation and rejection results](native_hy4_flash_implementation.md).
This does not establish that a future compiled identity-HC plan cannot benefit
HY4; it rejects this implementation and avoids shipping an unproven replacement.

The **pre-implementation assessment**, preserved verbatim at
`native-results/hy4-flash/feasibility-before-production.md`, was:
**GO for bounded identity-HC graph stages on
non-TP execution.** Three matched ordinary-decode trials improve about 16%,
with exact stage and generated-token parity; a second coding workload confirms
15.7%. This justifies an isolated IR implementation. It does not justify Engram
scheduling changes, new TP machinery, attention rewrites or new MoE kernels.
This assessment is saved before production edits. Raw evidence:
`native-results/hy4-flash/`; diagnostic harness: `util/hy4_research.py`.

## Provenance and environment

Starting branch `integration/v1.6.8-native-ir-tp-moe`, HEAD
`ef5820e6f6e76c9ecbb30909084f1dde475da255`. Tracked working tree clean; preexisting
untracked research prompts, reports and utilities preserved. No merge, reset,
commit, push, implementation branch or package installation had been performed
at that assessment point. Implementation subsequently used `native-ir/hy4-flash`;
its rejected changes are archived, and the final tracked diff is empty.

Installed package: `D:\tabbyAPI\venv\Lib\site-packages\exllamav3`, version
`1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1`. Every checkout Python
source compares byte-for-byte equal with its installed counterpart. Extension
path and SHA256 are retained in `facts.json`. All Python work uses
`D:\tabbyAPI\venv\Scripts\python.exe`: Python 3.13.12, Torch 2.9.0+cu128,
runtime CUDA 12.8. Driver 610.88 advertises CUDA 13.3; that is not Torch's runtime.
The diagnostic reuses `util/v166_test_progress.py::pytest_configure` to raise
Windows CRT stdio to 4096 before opening checkpoint files; readback is 4096.

Required variables set before imports and inherited by children:
`CUDA_VISIBLE_DEVICES=2,1,0`, `EXL3_NGRAM_STREAM=1`. Benchmark processes disable
all inherited `EXL3_NATIVE_*` options explicitly; upstream CUDA graphs remain on.
The stock baseline means stock model execution within this existing development
wheel, not a separately downloaded upstream release.

UUID-derived mapping, not an assumption that CUDA and nvidia-smi ordinals agree:

| Logical CUDA | nvidia-smi index / PCI bus | GPU | CUDA total bytes | SM / capability |
|---|---|---|---:|---|
| 0 | 2 / C5:00.0 | RTX PRO 6000 Blackwell Max-Q | 102641500160 | 188 / 12.0 |
| 1 | 0 / 01:00.0 | RTX PRO 6000 Blackwell Max-Q | 102641500160 | 188 / 12.0 |
| 2 | 1 / 81:00.0 | RTX 4090 D | 51526500352 | 114 / 8.9 |

All six directed CUDA peer-access checks return false. Windows/WDDM is active.
CPU: EPYC 7663, 56 cores / 112 logical processors; reported RAM 274735357952 bytes.
D: is the 4 TB Samsung 990 PRO NVMe model/workspace volume; C: resides on a
500 GB WDS500G3X0C NVMe. Detailed PCIe link/device telemetry and topology command
results are archived. CUDA free-memory accounting on WDDM must not be treated
as interchangeable with nvidia-smi's physical residency. Both endpoints are
recorded. An unrelated llama-server initially occupied both Blackwell GPUs;
the user unloaded it before model benchmarks.

## Checkpoint and architecture

The requested junction exists and resolves to
`D:\text-generation-webui\user_data\models\turboderp_Hy4-flash-exl3_sc_4.00bpw`.
All eleven indexed model shards and the separate Engram file exist. Header
validation found every indexed tensor and checked data extents against file
sizes; this establishes structural completeness, not a full payload checksum.
No checkpoint files were modified, duplicated, downloaded or requantized.

Directory label is 4.00 bpw; actual configuration reports **4.14 bits**, EXL3
conversion version 1.6.7, head/vision 6 bits, MTP 4, `mul1`, calibration 384x4096.
Runtime Engram tables use K=8, head dimension 96, `trellis_disk` and
`DiskTensorHandle` stores. All four tables independently assert `on_disk=True`.
The table file is 64,680,645,120 bytes. Tables occur before zero-based backbone
layers 1, 11, 21, 31, each with sixteen heads (eight bigram, eight trigram).

The [Tencent model card](https://huggingface.co/tencent/Hy4-flash) describes
approximately 220B total parameters, 12B active, including about 63.5B Engram
parameters; its table separates a 155.5B backbone, vision tower and 0.85B DFly2.
The local config and source, rather than these rounded totals, govern execution:

- `HYV4FlashForConditionalGeneration`; text component `HyV4FlashModel` in
  `exllamav3/architecture/hy_v4_flash.py`.
- 42 blocks, hidden width 3072, four FP32 residual streams. Identity HC has
  `comb=False`, no Sinkhorn iterations, post scale 2 and epsilon 1e-6. Every
  attention and MLP sublayer has both input and output RMS normalization.
- Gated MLA: 512 latent KV dimensions plus 64 rotary dimensions, query LoRA
  rank 1024. Sliding layers use 64 heads and a 512-token window; twelve indexed
  layers use 32 heads, top-2048 selection and a four-token compressed indexer.
  Learned sinks and per-element output gates apply. RoPE bases are 10,000 and
  10,000,000 respectively. Configured maximum position is 1,048,576; this is
  capacity support, not evidence of tested 1M-token inference.
- One dense MLP of width 13824, then 41 latent MoEs: 512 experts, sixteen
  selected, latent and expert width 1536, one shared full-width expert. Sigmoid
  bias-corrected normalized routing, scale 3.998, routed SwiGLU limit 10.
- Five-layer DFly2 component is discovered from actual `model.dfly_layers`
  tensors despite `num_nextn_predict_layers=0`. It shares target KV/indexer
  state at layers 25/29/33/37/41, uses seed-plus-mask block drafting, hidden
  correction and confidence prediction; it owns no independent KV cache.
  This is not sequential GLM MTP or the previous DeepSeek DSpark protocol.

## Stock Engram path and concurrency ownership

`PLELayer._prepare_ids/_state_history` builds two-token history on CPU and maps
normalized token IDs. `NGramEmbedding._resolve` calls C++ `ngram_hash_cpu` for
hashing, deduplication and inverse/head maps. Decode's disjoint heads permit
identity output order. `RowTable.lookup` resolves or consumes a matching
prefetch, gathers unique packed rows into reusable pinned buffers, uploads
nonblocking, launches trellis dequantization, then restores ordering as needed.
CUDA events prevent overwriting staging memory until uploads finish. There are
at most two staging sets per table; pending work owns a set explicitly.

On Windows, `ngram_gather_win.cpp` uses overlapped, unbuffered aligned reads,
coalesces contiguous rows and issues small gathers from the caller. Large
gathers use a persistent worker pool. Critically, Windows
`ngram_gather_start_cpu` calls the synchronous gather and returns zero;
`ngram_gather_wait_cpu` is a no-op. Async OS reads within a gather do not mean
the Python call returns before completion. Linux NOWAIT/cache comments do not
establish Windows page-cache behavior. Cold/warm labels in results refer to
runtime/graph warmup, not a flushed OS storage cache.

Large prefills (>=256 positions) already submit all PLE row lookups ahead of
blocks through `prefetch_ids`, using one Python worker per table. HY4's
stateless PLE path excludes the existing single-token decode-prefetch shortcut.
Changing only that shortcut would still call synchronous Windows start; actual
overlap requires a worker/asynchronous boundary. Batch-two/three and DFly
verification rows also require their own history/dependency analysis.

HY4 uses the PLE reference composition after retrieval: per-head RMSNorm,
separate key/value projections, value norm, key/query norms, dot-product gate,
learned per-stream value branch and residual update. The fused DeepSeek-V4.1
Engram kernels require a single combined KV projection and lack HY4's extra
normalizations/branch, so they cannot safely be reused by removing a guard.
The non-stateless PLE fast decode path also does not apply.

TP PLE allocation has `max_devices=1`; other ranks are stubs receiving the
owner's result. Generic NGram TP export allows rank-local file handles, but
that does **not** prove HY4 duplicates its Engram lookup on every rank.
Batching shares the table's staged buffers under serial model dispatch;
arbitrary simultaneous forwards from independent threads are not supported by
the existing buffer contract. Speculation needs exact previous accepted token
history, not blindly prefetched predicted histories.

## Existing IR applicability and limits

Reviewed previous GLM/Qwen investigations, Nemotron assignment/profiling work,
DeepSeek V4/V4.1 reports, IR v2 design, TP/stage graphs and the v1.6.8 integration
report. Current source is authoritative; historical rates are not HY4 controls.

`native_plan.py` supplies resolved mix/norm/route/MoE/apply stages; v2 supplies
typed values, owned scratch, verified dependencies and explicit attention/MLP
boundaries. Existing eager/graph stages, binding signatures, unload invalidation,
pre-mutation guards, and exact stock oracles are reusable implementation patterns.
They are not an asynchronous disk-I/O scheduler. Persistent pinned ownership,
cross-stream events, and speculative/cancellation cleanup remain separate work.

Current HC IR assumes combining or carried HC, and native TP explicitly rejects
`comb=False`. Its FP16 collapse and missing post-normalization contract cannot
represent HY4's FP32 identity collapse by configuration alone. V2's single
residual shape is also not a drop-in four-stream identity-HC site. Required new
semantics would be an identity mix and post-norm/apply stages, with preserved
FP32 intermediate precision and separately owned scratch. HY4 has no native
block emitter. Nemotron assignment is explicitly restricted to its architecture,
1024-wide latent rows, top-22 and row counts 12/16; HY4 is 1536/top-16.

Stock already uses fused two-kernel identity mixing, cached small-row workspace
views, native HC apply, native routing/experts, and MLA CUDA graphs. Attention
selection/indexer work occurs outside the gathered MLA graph. TP already exists
upstream, so adding HY4 IR is not a prerequisite for using more GPUs.

## Measurements and decision

All rates below are backend measurements, not HTTP rates. Greedy seed 1234,
fixed minimum/maximum output lengths, stop conditions empty, n-gram speculation
off, upstream graphs on, FP16 MLA cache and mandatory disk Engram streaming.
Each request creates a fresh generator/page table; retained results report zero
cached prompt tokens. Decode rate is `(new_tokens-1)/time_generate`.
Concurrency aggregate uses summed decoded intervals divided by the longest
session generation interval; end-to-end aggregate is separately archived.
Output IDs, per-iteration arrival timing, TTFT, CPU time, host RSS and per-device
allocation/reservation are retained per request. Inter-token timing under MTP
is a delivered-token burst, not an independent backend forward for each token.

| Stock single-GPU workload | Runs / generated per session | Decode tok/s |
|---|---:|---:|
| Creative, short | 3 / 512 | 26.073–26.233, median 26.161 |
| Coding, short | 3 / 512 | 25.979–26.125, median 26.092 |
| Two independent sessions, warmed | 2 / 256 | 37.840–37.944 aggregate; about 18.95 each |
| Three independent sessions, warmed | 2 / 256 | 52.683–52.718 aggregate; about 17.57 each |
| 8,192 populated positions | 2 / 128 | 16.878–16.922 |
| 32,768 populated positions | 2 / 128 | 16.770–16.942 |
| 65,536 populated positions | 2 / 128 | 16.729–16.859 |
| 131,072 populated positions | 2 / 128 | 13.226–13.449 |

Long-context prompts are synthetic measurement-record text, exactly token-sized,
not merely large configured caches. At 32K/64K/128K, prefill takes about
9.40/19.01/38.62 seconds (roughly 3.4K prompt tok/s), TTFT about
9.48/19.09/38.71 seconds. Long campaign cache capacity is 134144 versus 16384
for the first short campaign; do not infer a context-only effect across these
campaigns. Long runs allocate about 83.48–83.49 GiB on logical 0, host RSS
3.65–3.93 GiB. Whole-table residency is not required. The initial B2/B3 samples
included first-use shape work and are kept separately from warmed repeats.

Stock DFly2 with five fixed drafts: three 512-token creative trials
27.106–27.223 tok/s, coding 40.746–40.958. Coding draft acceptance is 308
accepted / 712 rejected, unchanged in graph-probe pairs. Speculation's gains
depend strongly on text. Initial multi-session DFly samples include shape
compilation and are not warmed concurrency recommendations. The first drafter
harness attempt omitted the required cache wrapper and stopped at a Generator
assertion; `draft5/` preserves this harness failure. Corrected `draft5-probe/`
uses the established Cache wrapper and target-owned KV protocol successfully.

### Profiling and isolated opportunities

The separate 32-step short decode trace contains 84 graph launches/step:
42 MLA blocks and 42 dense/shared MLP graphs. GPU activity union is 373.4 ms
over a 2179.6 ms instrumented span. Profiling materially slows execution;
the 17.1% ratio is **not** an uninstrumented utilization measurement or an
achievable speedup claim. Profile throughput is excluded from benchmark tables.
Engram C++ disk gathers total 35.039 ms/32 steps, about 1.095 ms per step;
CPU hashing totals 0.729 ms, and recorded staging-event synchronization
0.688 ms. Host inclusive call times overlap and cannot be summed as independent
latency components. Attention indexer host dispatch, identity HC, RMSNorm and
temporary tensor/view construction are visible costs outside existing graphs.

| Candidate | Evidence and estimated benefit | Complexity / risk / disposition |
|---|---|---|
| Identity HC + norms + apply graph stages | Measured stock 26.218/26.234/26.184 versus probe 30.511/30.410/30.354 tok/s; about 5.3 ms saved/token, 16.1% median throughput gain. Separate coding 25.966 versus 30.046, +15.7%. Exact output IDs and 126 actual-weight stage checks. High confidence for these ordinary workloads. | Moderate isolated binding/graph/lifecycle work; preserve FP32 collapse, both sandwich norms, gates and ownership. **GO**, target >=5% validated sustained gain. No claim of VRAM savings. |
| MTP use of those same stages | Matched coding stock 40.56–40.68, probe 41.46–42.99; identical IDs and accepted/rejected counts. First graph pair builds extra specializations; later two imply about 5.7%. Prototype conservatively falls back after state exports, so coverage is partial. | Same stage math; added shape/export/fallback validation. Medium confidence; retain only if matched production gates establish benefit and correctness. |
| Engram worker prefetch | Median 26.302 versus 26.116 stock, +0.71%; inline early-prefetch 25.863. Streaming stays enabled. | No convincing end-to-end win; thread/cancellation/ownership complexity disproportionate. **Reject** for production. Eliminating the observed gather time entirely would be only about 3% of a 38 ms ordinary step, using an instrumented estimate, not a proven bound on every context. |
| OpenMP blocktime 0 | Median 26.144 versus 26.116 stock/200 ms, about +0.1%; no ordinary-decode improvement established. | Existing configuration option, no HY4 implementation. Kept constant in matched later comparisons. |
| Fused HY4 Engram GPU composition | Source-verified extra norms/projections/gates; reference composition host cumulative 98.3 ms/32 profiled steps. No isolated end-to-end benefit demonstrated. | New arithmetic/fusion surface, precision/ordering risks and upstream overlap. Defer; do not extrapolate the DeepSeek kernel to HY4. |
| TP / collective optimization | Existing stock TP, no P2P on any pair, Engram owner broadcasts four residual stacks. Layer splitting transfers only at placement boundaries. | No measured need for new IR TP semantics. Baseline topology campaign continues independently; no TP production work is authorized by this GO rationale. |

The scope preserves attention, latent MoE, Engram, DFly, KV/indexer state,
sampling and placement. Reusing unmodified kernels in captured stages removes
dispatch/allocation overhead without changing math or pretending to remove
PCIe/storage/GPU bandwidth limits. Graph stages require fixed weight bindings,
owned scratch, per-shape specialization, serialization, unload invalidation
and fallback before mutation. Unknown modes must remain stock. Graph failure
after entry must propagate rather than retrying mutated state.

Predeclared practical gate for an identity-HC integration: at least 5% sustained
decode improvement in repeated matched trials, exact actual-weight stage parity
and repeatable output IDs, followed by confirmation on both creative and coding
workloads. Smaller gains need a particularly small maintenance surface; broader
ABI/kernel changes are not justified by a marginal noisy gain. A disposable
three-stage Torch CUDA graph probe copies changing inputs and keeps attention,
MoE, Engram, cache and sampling stock. Its first use checks each stage exactly
against the stock primitives. Capture/warmup requests are excluded from rates.
This is feasibility instrumentation, not production HY4 IR support.

### Original phased implementation and rollback criteria

1. Add a self-contained identity-HC stage plan in the native layer, integrated
   through the existing TransformerBlock IR boundary. Reuse stock CUDA kernels
   and the established begin/middle/finish contract. Do not edit architecture,
   Engram, attention, expert, generator or cache algorithms. Validate actual
   weights/logits, changing input storage, B/Q specializations, fallback and
   load/unload. Preserve FP32 intermediate arithmetic and stock output dtype.
2. Measure matched ordinary creative/coding, populated contexts and B2/B3
   batching. Keep only supported shapes with exact stage/full-model checks and
   useful gains; leave TP and unsupported modes stock. Test DFly separately;
   validate exported state and acceptance, never attribute acceptance changes
   to IR speed. Revert unsuccessful scope without disturbing unrelated files.
3. Run existing native IR regressions and representative GLM/Qwen/Nemotron/
   DeepSeek gates. The shared change is registration/lifecycle only; no existing
   opcode/kernel behavior should change. Package using the established wheel
   staging workflow and unchanged compiled extension if only Python graph
   orchestration is needed. Record hashes and preserve the existing wheel for
   rollback. Install with Tabby's Python, no dependency updates, then test
   actual authenticated TabbyAPI HTTP streaming/concurrency/long context.

Success is measured performance with numerical and lifecycle correctness,
not new architecture coverage. Initial branch must be `native-ir/hy4-flash`
(or a unique alternative), based on the recorded development HEAD. No commits,
merges or pushes. Maintain an implementation report with retained/rejected
changes, actual tests, package identity and deployment validation.

### Reproduction

```powershell
$env:CUDA_VISIBLE_DEVICES='2,1,0'
$env:EXL3_NGRAM_STREAM='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$python='D:\tabbyAPI\venv\Scripts\python.exe'
& $python -I util/hy4_research.py facts --output native-results/hy4-flash
& $python -I util/hy4_research.py run --output <fresh-directory> --spec native-results/hy4-flash/short-spec.json
& $python -I util/hy4_research.py run --output <fresh-directory> --spec native-results/hy4-flash/experiment-spec.json --capacity 134144
& $python -I util/hy4_research.py run --output <fresh-directory> --spec native-results/hy4-flash/stage-spec.json
& $python -I util/hy4_research.py run --output <fresh-directory> --spec native-results/hy4-flash/draft-probe-spec.json --drafts 5
& $python -I util/analyze_hy4_research.py native-results/hy4-flash
```

Each later run retains its harness/probe source and invocation; first campaign
predates automatic harness snapshots, with executed settings in its request
JSON and command in the session log. Current harness contains subsequent
diagnostic fixes; the raw failed attempt is not overwritten. Neither cold OS
cache flushing nor storage bandwidth stress tests were performed. PCIe
contention is a platform hypothesis unless established by separate telemetry.
### Completed stock topology checks

The topology campaign completed after the pre-implementation assessment was
saved. Cache capacity 16384, no drafter, 64-token warmup, 256-token measured
requests, mandatory disk Engram streaming:

| Placement (logical CUDA budgets, GiB) | Creative, three trials (tok/s) | Coding (tok/s) |
|---|---|---:|
| Two 96 GB GPUs, `[45,45,0]` | 25.601 / 26.975 / 26.543 | 25.854 |
| All three GPUs, `[35,35,30]` | 22.723 / 21.777 / 21.886 | 24.310 |

The two-GPU split gives no persuasive speed advantage over the earlier
single-GPU baseline; the three-GPU split is slower. These are sequential
placement samples, not interleaved controls proving a precise percentage.
They support using one 96 GB GPU when its capacity is sufficient. Allocation,
host memory and the actual module-to-device map are in each campaign's JSON.

Both TP2 and TP3 load weights and expose four disk-backed Engram owner tables,
but fail generator warmup before producing tokens. The transport guard rejects
the raw tensor at `args[1]['prev_ids']` in `mp_model_forward`: tensors must use
`SMProducer.send` and the shared arena. Raw failure logs and rank evidence are
preserved in `tp2/`, `tp3/` and the corresponding `.log` files. No TP throughput
is claimed. The mask stayed `2,1,0`; TP2 excluded logical 2 through reservation.
HY4 DFly also explicitly rejects TP independently of this transport failure.

The immediate TP issue is token-history transport, not identity-HC arithmetic.
It could be investigated separately in native TP transport without changing
model math, but fixing it would establish execution, not a speed benefit.
The present single-GPU stage opportunity does not justify that additional
scope. Streaming and transport correctness guards were kept enabled.
