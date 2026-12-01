# ExLlamaV3 v1.6.8 integration

Status: validation completed on 2026-12-01. This report accompanies the local
integration merge; no remote push is part of this task.

## Provenance

- Branch: `integration/v1.6.8-native-ir-tp-moe`.
- Base: `91928610083a50d6fb5978c8e617d40013461709`, containing the validated
  v1.6.6 integration, V4.1 carried-HC/projection graphs, OpenMP policy,
  stop-mask/draft-seed changes and WDDM autosplit accounting, plus the latest
  investigation records and explicit TP device selection.
- Official remote: `https://github.com/turboderp-org/exllamav3.git`; fetched
  `v1.6.8` at `b1adc573f4bd0a64d440de05f3122d172334e348`. The merge contains
  115 upstream commits since v1.6.6.
- The 87 preexisting untracked files were copied with hashes into
  `native-results/v1.6.8-integration/premerge`. No validated branch was advanced.
  All 30 preexisting branch heads were checked unchanged in
  `preserved-branches.json`.
- Runtime: TabbyAPI Python 3.13.12, PyTorch 2.9.0+cu128, CUDA 12.8.
  Requested CUDA visibility is `2,1,0` (prefixes for TP1/TP2). CUDA ordinals
  are not assumed to match nvidia-smi indices; runtime evidence records UUIDs.

## Conflicts and compatibility

The upstream update adds HY V4 and Inkling2 architectures, pipelined prefill,
rolling recurrent checkpoints, shared disk-cache budget handling, expanded
draft-model integration, FP32 routing, and substantial attention, residual,
MoE and quantized GEMM/GEMV changes. New upstream architectures retain their
upstream paths; this merge adds no native IR model support.

Textual conflicts were `graph.cuh`, `quant/exl3_gemm_kernel.cuh`,
`modules/block_sparse_mlp.py`, and `version.py`.

- Retained both sets of graph parameter identifiers.
- Preserved the variable-width MGEMM fallback. Upstream's new partial-sum
  slots use the launch tile width in their per-matrix stride; the narrower
  128-column fallback retains the lock path to avoid overlapping slot storage.
- Kept the v1.6.6 fix removing the duplicate atomic grouped-MoE dispatch.
- Adapted native Nemotron assignment and its numerical/HTTP oracles to the new
  second activation-limit and expert-order arguments. Passing no expert-order
  tensor preserves the existing assignment order. Numerical assertions remain
  unchanged. The first suite exposed the missing final argument; the focused
  corrected-source run passes the exact grouped-expert tests.
- Qwen now routes from FP32 logits and no longer materializes int8 projection
  operands. Adapted its existing native block and generic plan to pass absent
  optional int8 operands while retaining the upstream FP32 routing primitive.
  The old guard would have silently disabled single-GPU native Qwen execution.
- Added rejection of upstream identity hyperconnections (`comb=False`) before
  cached HC plans or TP registration can be reused. These semantics retain
  stock execution; this integration does not introduce new native support.
- Updated the grouped-dispatch test double for upstream module metadata.
- Updated the actual-weight DeepSeek oracle to retain the parameter dictionary
  carrying deferred residual updates and flush the final update. The original
  harness discarded it between calls and failed at the first middle stage.
  The corrected reference passed all 414 specializations with unchanged exact
  equality assertions. Qwen's linked-residual test now exercises both old
  weighted-copy and new folded/deferred protocols with exact equality.
- Fixed two upstream disk-cache issues on Windows: close `budget.json` before
  deleting it, and determine process liveness with a non-mutating Windows
  process handle instead of treating every recent declaration as live. Handles
  are always closed; access-denied processes remain conservatively live.
- Upstream's rank-64 attention-residual tile requires 104 KiB of shared memory
  with two pipeline stages, exceeding the 99 KiB workstation GPU limit. Select
  one stage on devices below that requirement, retaining the tile arithmetic.
- Updated the optimizer fixture's absent relative-bias metadata and marked the
  new recurrent cancellation test with its required model role. The separate
  local-Qwen run passed cancellation/retry checkpoint reuse and output equality
  against a fresh page table in 111.73 seconds.
- Applied the existing opt-in OpenMP wait policy when each new upstream prefill
  worker starts. The old model-entry hooks run on the caller and cannot configure
  another thread's OpenMP teams. A new threaded regression failed before the
  hook and passes after it; a real-runtime probe confirms worker blocktime 0 ms
  while the caller remains at 200 ms. An unset option retains the existing no-op.
- Added `pipeline=None` to the queue-drained inference-mode test stub, retaining
  the original assertion that housekeeping runs in inference mode.

## Upstream overlap with custom IR work

The user requested an explicit record of any upstream work that may obsolete
parts of the IR layer. The following are overlap candidates, not yet claims
of equivalent end-to-end behavior or performance:

| Upstream change | Relation to custom work | Integration decision |
| --- | --- | --- |
| Qwen FP32-logit routing replaces its int8-assisted FP16-logit route | The custom requirement that Qwen always supply int8 router operands is obsolete for this architecture | Removed that requirement only for FP32 routing and adapted both existing native executors; FP16 routing keeps its original requirement |
| `BC_BlockSparseMLP.run_bszN_routed` combines routing and fused decode | Overlaps the router/experts portion of single-device Qwen native orchestration; it excludes `tp_reduce` and does not combine the residual/mix boundaries | Preserve IR; measure existing workloads |
| Routed BC eligibility excludes latent input/output projections | Nemotron's optimized assignment path requires latent MoE and R12/R16 | Not a replacement for Nemotron assignment |
| CUDA HC folding now defaults on for small row counts | Fuses pending residual apply and RMSNorm on non-TP paths; the deferred-apply eligibility excludes a TP backend, so it does not replace GLM TP stage graphs | Preserve IR; compare stock/eager/graphs |
| New GatedResidual decode kernels and folded apply | Improves kernels called by both stock and native Qwen paths; stock can fold a predecessor apply | Preserve custom orchestration and validate parity against the changed stock path |
| MultiLinear unequal-width divisor and new MGEMM slot reduction | May avoid some historical variable-width launch shapes through upstream callers | Retain low-level fallback and direct regression coverage; caller avoidance is not a universal kernel fix |
| Pipelined prefill and rolling recurrent checkpoints | New generation/lifecycle behavior, outside the custom single-step orchestration boundary | Retain upstream behavior and run generation/state/lifecycle regressions |

No custom optimization has been removed based on superficial similarity.

Relevant upstream commits are `494edd29` (FP32 routing), `562df601` and
`c35ede46` (routable BC), `13688f12` (CUDA HC folding), `264e9a2a` and
`a2a84c79` (GatedResidual fast paths), and `de3a1e86` (GEMM/GEMV changes).
The existing native boundary still flushes deferred stock residual updates
before consuming streams. HC post-norms and identity combinations remain
outside the supported native contracts and are rejected by guards.

## Evidence

Build, test, baseline and runtime evidence is retained under
`native-results/v1.6.8-integration`. Initial baseline measurements concurrent
with compilation are pilot evidence only; release performance comparisons
must use fresh warmed measurements without compilation contention.
The model correctness runs also overlap the kernel suite; their timing samples
are diagnostic only. Final GLM/Qwen performance controls use idle GPUs and fresh
private tuning caches so correctness-run autotuning cannot bias kernel choices.

The first full-suite attempt stopped at its configured failure limit:
2,934 passed, 374 skipped, 19 failed and 1 setup error. Failures were six disk
cache cases, six attention-residual launch cases, six missing-MoE-argument
cases, and the two fixture issues above. After corrections, the focused run
passed 313 tests with one missing-model skip (`fixes/suite.xml`).
The attention-residual cases also passed separately on Ada: 13 passed
(`attn-res-ada.xml`).

The initial DeepSeek TP2 run passed B1--4 parity but hit a Windows Triton
cache-file replacement/read collision during generation. Validation now uses
private per-rank Triton caches for every TP topology, extending the existing
TP3 isolation mechanism; performance harnesses use the same isolation. This
is a validation-environment correction, not a model arithmetic change.
The V4.1 HTTP harness also now passes an explicit expected device order to its
server, preserving the startup assertion while accepting the requested `2,1,0`
instead of hard-coding the historical `2,0,1` campaign order.

Completed model gates (B1--4): single-device/TP2 gates use exact stock/native
comparisons. TP3 retains the established exact rank-local stage oracles and
checks full-model error against measured stock-repeat reduction-order noise;
TP3 generation requires active local oracles rather than bitwise-identical
end-to-end output. No tolerance or assertion was weakened for this merge.

| Model | Completed topologies | Additional checks |
| --- | --- | --- |
| GLM | TP2, TP3 | MTP, CUDA graphs, generation; unload/reload on TP2 |
| Qwen | Single GPU, TP2, TP3 | MTP and generation; supported native paths active, expected larger-batch MTP stock fallback retained |
| DeepSeek V4 | TP2, TP3 | MTP and generation; isolated per-rank compiler caches |
| Gemma 4 | Single GPU, TP2, TP3 | Generation, two load cycles in each topology |
| Devstral 2 | Single GPU, TP2, TP3 | Generation with native execution active |
| Nemotron 3.5 | Single GPU | Component/state/cache parity; 18 stock/native cohorts covering B1/3/4, shared/independent sessions, MTP, plain/cap8 fallback and reload; arenas released on unload |

These gates verify both equality and native execution evidence; timing collected
in correctness runs is not used as the release performance comparison.

The completed broad run recorded 7,900 passed, 590 skipped, 318 subtests passed
and five failures. One was the queue-drained stub; four were the already-known
Transformers lazy optional-`torchvision` import triggered by unittest's warning
registry traversal after HF tests (also documented in the v1.6.6 integration).
The fresh generator/native-TP/OpenMP run passed 305 tests and 13 subtests, with
46 skips, including all five cases and the new worker-policy regression.
No warning assertions were changed. The opt-in slow run passed seven cases,
skipped 235, and initially exceeded its wait-timeout deadline while other GPU
validation was running. The unchanged case passed on idle GPUs in 60.94 seconds
(`idle-timeout/wait-timeout.xml`), below its original 90-second deadline.

Per-node accounting covers all 8,496 cases: **7,915 passed, 581 skipped, no
unresolved failures and no unrun cases**. This includes the local-Qwen
cancellation test, previously skipped by the default model registry. The
`coverage-summary.json` artifact retains every case's outcome history and input
log hashes; the Qwen result is linked to its JUnit XML hash. This is consolidated
coverage, not a claim that one uninterrupted pytest invocation passed.

## Performance

Fresh sequential controls use the saved previously installed validated 1.6.6
package and the release 1.6.8 package. GLM/Qwen have fresh private GEMM tuning
caches and separate per-rank Triton caches. Nemotron uses the same saved tuning
seed in separate runtime caches. Compilation and warmup are excluded; GLM warms
the entire longest request before measuring. No other GPU test runs concurrently.

GLM TP2+MTP medians (three paired samples, generated tokens/second):

| Generated length | Mode | Validated 1.6.6 | Integrated 1.6.8 | Change |
| --- | --- | ---: | ---: | ---: |
| 128 | Stock | 75.25 | 86.23 | +14.59% |
| 128 | Native eager | 85.36 | 91.97 | +7.74% |
| 128 | Native graphs | 89.82 | 95.94 | +6.82% |
| 1024 | Stock | 85.96 | 86.65 | +0.81% |
| 1024 | Native eager | 97.57 | 91.13 | -6.60% |
| 1024 | Native graphs | 101.33 | 95.00 | -6.24% |

The long-request slowdown was investigated using the recorded execution counts
(`glm-work-analysis.json`). The versions generate different completions from the
same prompt; stock/native/graph output and acceptance remain exact within each
version. For 1024 tokens, accepted/rejected drafts change from 682/344 to 667/404.
Native block executions per rank increase from 15,390 to 16,065 (+4.39%), and
graph replays increase from 30,780 to 32,130. Both have zero new captures during
measurement and the same fallback counts. Time per recorded native execution
increases 2.57% in eager mode and 2.18% with graphs, accounting together with the
additional executions for the observed throughput drop. For the short request,
execution count falls 8.33%, while time per execution rises 1.25%/2.13%.

This normalization is an accounting of the actual generation workload, not a
fixed-token kernel microbenchmark: token/expert choices differ across versions.
The measured long-request slowdown is retained in the report. Native graphs
still outperform the new stock path by about 11% at 128 tokens and 10% at 1024;
the upstream update has narrowed their benefit, not established equivalence.

Qwen TP2+MTP, five paired 128-token samples:

| Mode | Validated 1.6.6 | Integrated 1.6.8 | Change |
| --- | ---: | ---: | ---: |
| Stock | 65.56 | 79.59 | +21.40% |
| Native | 73.71 | 82.64 | +12.11% |

Completions differ across releases; accepted/rejected drafts change from 90/62
to 93/47. Each release retains exact stock/native output and acceptance. The
native advantage relative to stock narrows from 12.44% to 3.83% on this workload.
This is measured overlap with the improved upstream path, not proof of complete
functional/performance equivalence across supported shapes and topologies.
Together with the obsolete int8-router requirement, it is a concrete item for
future IR maintenance review; no path was removed in this integration.

Nemotron MTP3 optimized assignment, median aggregate tokens/second across the
batch (three measured pairs after priming each context/batch):

| Initial context | Batch | Validated 1.6.6 | Integrated 1.6.8 | Change |
| --- | ---: | ---: | ---: | ---: |
| Short prompt | 3 | 194.17 | 201.90 | +3.98% |
| Short prompt | 4 | 228.81 | 234.90 | +2.66% |
| 4096 | 3 | 189.79 | 194.87 | +2.68% |
| 4096 | 4 | 220.50 | 226.25 | +2.60% |
| 16384 | 3 | 186.01 | 197.92 | +6.40% |
| 16384 | 4 | 218.67 | 223.06 | +2.01% |

All stock/native pairs preserve exact output, acceptance and tuning-cache
identity within each release. Cross-release completions can differ here too.
The raw short-prompt B1 baseline varied from roughly 65 to 115 tokens/second;
its apparent large cross-version gain is not treated as reliable evidence.
B1 is outside the assignment optimization's eligibility. The longer B1 control
with 128 warmup rounds, 256 measured rounds and three pairs passed:

| B1 control | Validated 1.6.6 median (range) | Installed 1.6.8 median (range) |
| --- | ---: | ---: |
| Stock | 119.09 (118.92--119.83) | 114.93 (114.73--115.19) |
| Assignment flag on, expected stock fallback | 119.08 (118.20--119.90) | 114.73 (114.62--115.05) |

For the same 256 rounds, accepted/rejected drafts change from 686/82 to 660/108,
so measured generated tokens fall from 942 to 916; time per round rises by about
1%. The resulting 3.5--3.7% throughput reduction is present with either flag.
This does not indicate a lost assignment optimization: that path is ineligible
at B1, and the on/off rates agree within each version. The large apparent gain
in the original tiny windows is not used as release evidence.
`steady-b1-control.json` records the repeat; the full original matrix, sample
ranges and acceptance rates remain in `performance-comparison.json`, annotated
to flag the unreliable original B1 windows.

## Adversarial review

The review followed the changed Python/C++ ABI through both Qwen executors and
the Nemotron expert call, checked MGEMM scratch-slot indexing across unequal
matrix widths, and checked graph parameter identifiers against both parents.
Identity-HC rejection occurs before cached native plans or TP registration can
be used. Stock fallback and native activation evidence are asserted separately
by the model harnesses. The existing generator warmup remains before cache
ownership is claimed; upstream cache-ownership and cancellation rules remain.

The review also checked Windows process-handle cleanup, file-close ordering,
attention shared-memory limits, and the calling-thread scope of the OpenMP
policy. The missing policy hook in new prefill worker threads was found and
fixed during this review. Existing WDDM memory accounting, deferred HC carry,
projection graphs, stop-mask cache and asynchronous draft seeding remain.
No new native-IR architecture support or unrelated optimization project was
added; no remote push is included.

## Wheel

- Version: `1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1`.
- File: `D:\exllamav3\dist\native-ir-tp-moe-1.6.8\exllamav3-1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1-cp313-cp313-win_amd64.whl`.
- SHA-256: `318a3b731dab8adf6c5f0cee0305be2279e258a914dbe920e31c4f39fe00dc60`.
- Extension SHA-256: `fb707b5fc00f78aa2003ffd268b7d2ac9eced81b8ada00556d3d2b989c068bb2`.
- The rebuilt extension contains SM89 and SM120 images (175 each, recorded in
  `cuda-images.txt`). The release payload matches 677 source files in the
  checkout and the validated rebuilt extension (`wheel-source-proof-release.json`).
- Installed into TabbyAPI with `--no-index --no-deps --force-reinstall`.
  `installed-proof.json` verifies the version, package/extension origins,
  required native ABIs, and exact installed payload bytes against this wheel.
- The focused installed-package suite passed **2,039 tests and 305 subtests**
  in 513.61 seconds (`installed-regression/installed-regression.xml`). It covers
  native IR guards/executors, MoE, hyperconnections, recurrent kernels and
  generator failure containment. These are additional verification of already
  counted cases, not 2,039 new unique tests added to the broad-suite total.
- The warmed installed HTTP audit passed eight cohorts, **20 requests, 2,560
  generated tokens and 120 exact same-input numerical oracles**. Both R12/R16
  assignment paths executed, tuning stayed unchanged, the server exited
  normally, and persistent Tabby configuration hashes matched (`http-warmed/result.json`).

The first installed HTTP run completed all eight cohorts and passed its
same-input oracle/native-dispatch checks, but the final tuning-stability
assertion failed: the first cold stock requests at B1/2/3 added tuning entries
missing from the older saved seed. All native cohorts and B4 stock were already
stable. The server exited normally and configuration hashes were unchanged.
The harness now runs and preserves an explicit warmup of the exact audit
workload before the final pass; the original oracle, dispatch, tuning-stability
and shutdown assertions are unchanged. The warmed rerun passed.

### Installed V4.1 validation and checkpoint limitation

The historical 1.68-bpw checkpoint junction is now dangling. The available
`DeepSeek-V4.1-Flash-2.1bpw` checkpoint (target directory ends in `EXL3-2bpw`)
uses the same 40-layer V4.1 architecture, but its Q/KV projection operands are
K4. The existing projection optimization deliberately supports only K3 mul1
operands. It remains unchanged: the available checkpoint must fall back for
projections, while its native carried-HC path remains active.

The harness now accepts an explicit checkpoint, split and expected placement.
A placement-only diagnostic records loading without claiming numerical
validation. Its explicit K4-fallback audit mode first verifies all target
projection metadata are K4, then requires zero projection plans, captures and
replays. Eligible/default K3 audits still require real projection replay.
No supported-shape, numerical or lifecycle assertion was relaxed, and no new
K4 native projection support was added.

The old harness also lacked the existing `EXL3_WDDM_MEMORY=1` option. With the
same 90/90/44-GiB split, CUDA-only free-memory accounting stopped at 39/47
modules; enabling the preserved physical-memory policy loaded all 47. Actual
attention placement was 24 layers on CUDA 0 and 16 on CUDA 1, verified in all
following runs. The third visible device received no attention layers. The
65,536-token cache, MTP3, disk n-grams and 0-ms OpenMP policy were retained.

The installed short-prompt and 64,511-token-prompt audits passed **29,928 exact
carried-HC stage oracles**, with all 40 target and three draft blocks active;
projection-flag toggles preserved output, MTP acceptance and audited logits.
The lifecycle checks passed repeated requests, queued work, cancellation/drain
and forced-EOS boundaries. The separate prefix-cache check passed positive
cache reuse with identical recorded results. Evidence is under `dsv41-k4-*`.

Supported K3 projection graphs were separately exercised by the installed
`tests/test_native_projection.py` suite on all three GPUs: Q1--5, changing input
pointers, exact finite outputs, replay/capture counts, alternate streams,
rebinding, output alias rejection and graph-policy opt-outs. Full-model K3
projection replay could not be rerun because the eligible checkpoint is absent;
this is a remaining validation limitation, not a claim of full-model K3 coverage.

## Final outcome and limitations

The integration review found no remaining known correctness defect. The merge
preserves the existing IR executors, graph replay, TP/MTP paths, Nemotron
assignment, MGEMM fallback, compatibility guards, WDDM policy and stock paths.
The late prefill-worker OpenMP omission was corrected and verified. All
available-model gates and final installed gates described above completed.

The 581 broad-suite skips include platform/feature-specific cases and missing
test-model fixtures. Windows SM89/SM120 is the tested deployment; Linux/ROCm
and full checkpoints for the new upstream architectures were not runtime
validated. The eligible V4.1 K3 full checkpoint is absent, as detailed above.
The pre-existing order-dependent optional-`torchvision` test-environment issue
was handled with unchanged assertions in isolated runs, not by declaring the
original broad invocation clean. Cross-version generation trajectories differ;
the GLM long-request and steady B1 throughput decreases are reported with their
work/acceptance accounting rather than hidden behind aggregate gains.

Detailed commands, failures and reruns remain under
`native-results/v1.6.8-integration`. The final local commit identity and parent
hashes are recorded there in `final-provenance.json` after committing. All 87
original untracked files and 30 preexisting branch heads are preserved.
