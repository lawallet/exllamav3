# GLM performance follow-up after v1.7.2 integration

Status: **PARTIAL performance sign-off**. Existing launch policies restore typical GLM and Qwen throughput, and installed GLM API verification passes. Intermittent slower GLM processes remain unexplained. No production implementation or global default has been changed.

This work is on `native-ir-v172-glm-performance`, created from the completed integration HEAD `64d9189792059793180d21b26d3a1a0606efc5b3`. The integration branch remains at that commit. The original development branch remains at `308a3934945e369dbf95675f3d08973b6b9de08e`. No push or merge back is authorized.

The integration's correctness, build, wheel installation and API verification are complete; its report retains PARTIAL status because performance sign-off is deferred here. The user's follow-up authorizes investigating both stock/native GLM slowdown and evaluating applicable HY4 IR work. Evidence is under `native-results/v1.7.2-glm-performance`.

## Trigger and matched controls

Saved GLM TP2 raw-decode medians changed from 41.80/59.63 tok/s stock/native to 31.49/51.33. Both arms slowed. These are separate from speculative throughput: acceptance differences cannot explain raw one-token decode. Historical reducer/tuning settings are incompletely recorded, so the initial step is a current matched baseline.

The first two controls reuse the existing GLM TP2 gate against the preserved original v1.7.0 package and the frozen final r3 v1.7.2 package. They retain the 3.05bpw checkpoint, logical GPUs 0/1 under `CUDA_VISIBLE_DEVICES=2,1,0`, 65,536-token cache, 256-token prefill, 128 timed decode steps, three alternating timing pairs, B1-4 correctness/generation checks, MTP attachment and unload/reload coverage. Assertions and tolerances are unchanged.

Both arms explicitly use `EXL3_WDDM_MEMORY=1`, `EXL3_NATIVE_PLAN=1`, `EXL3_TP_REDUCE_THREADS=1` and `EXL3_NGRAM_STREAM=1`, with stock/native mode switched by the established gate. Parent/rank/CPU-reducer environments are recorded outside timed regions. Python 3.13.12, Torch 2.9.0+cu128 and CUDA 12.8 remain unchanged. Fresh private tuning/compiler directories and the same production warmup procedure control first-use effects. No diagnostic environment flags or profiler are enabled in these initial controls.

The validation adapter now excludes automatic correctness-only compiler-cache seeding when `--isolated-tuning` is requested. The already-started original-package arm had no matching seed and no cache-provenance file, so it is also unseeded. This is a verification isolation change, not an inference change.

## Upstream policies and HY4 review

- Upstream `284d88d3` adds direct GPU shared-memory all-reduce, selected for eligible TP2 tensors in both stock and native paths. The previous path uses the CPU helper with the established one-thread reduction policy. HY4's retained FP32 latent-reduction guard excludes the new direct path. The fixed-allocation ablation below measures its cost in this GLM configuration.
- GLM already uses native HC stage graphs. Its per-call plan lookup still assembles tensor/scalar signatures in Python. The HY4 binding guard was reviewed but not substituted: it does not preserve GLM's tensor-version/inference-tensor distinction. The existing invalidation contract remains intact.
- HY4's prepared `BC_BlockSparseMLP` allocation ownership is implemented in the shared operator and already benefits other users of that operator, including GLM. The rejected Python expert-storage walk and inconclusive merged receive-region experiment are not candidates to copy as established improvements.

## Results

The preserved original package uses the exact extension binary that produced the historical raw-decode reference (SHA-256 `9da593e2d72143f32f1e485ffd027dfa99acc519cd91dfdd2d44d6bd17dfd776`). The merged arm uses the frozen installed r3 extension (`0ee0bc108087de7a3cd600362171207f820f18ef0e719a2b9d2a01bdcd3ce8a8`). No package is modified by these controls.

| Control | Stock median tok/s | Native median tok/s | Qualification |
| --- | ---: | ---: | --- |
| Historical original package | 41.80 | 59.63 | Historical environment incompletely recorded |
| Current original, initial sanitized environment | 35.85 | 48.87 | OpenMP setting omitted by legacy raw-model adapter |
| Current original, explicit OpenMP blocktime 0 | 44.99 | 61.07 | Exact same cache, raw tokens and final logits as preceding arm |
| Merged, explicit OpenMP blocktime 0 | 28.80 | 37.89 | Automatic allocation differs from original |
| Merged, OpenMP 0, original allocation pinned | 31.51 | 48.80 | Exact allocation equality verified; full gate passes |

Each completed current control includes three alternating stock/native timing pairs and the unchanged B1-4 parity, generation, native-activity and unload/reload checks. These are raw-decode measurements, not the 90-92 tok/s speculative reference.

The established `doc/glm_tp_prefill_investigation.md` explicitly requires `EXL3_OMP_BLOCKTIME_MS=0`. The legacy raw-model adapter sanitized EXL3 variables without restoring it; the MTP adapter separately applies zero. The corrected raw adapter now accepts an explicit setting and records actual OpenMP readback from both ranks and the CPU reducer. All report requested/actual zero, successful application, previous value 200 ms, and unchanged Torch thread count 56. Correcting this omission restores the original binary's current performance to its historical range. It does not resolve the remaining merged-package gap.

The first merged control was interrupted by a server restart before timing completed. It is not counted as a pass or timing result. `merged/glm-two/interruption.json` records the interruption and exact cache hash. Its valid cache records were copied only through an explicit interrupted-cache mode; the subsequent complete merged control has its own evidence and success result.

Identical launch arguments did not guarantee identical placement. The automatic merged plan changes 15 shard/ownership entries across the two GPUs, including two attention head boundaries and the final norm owner. The validation-only `--tp-plan-from` hook checks component identities, units, alignment, extent coverage and complete reconstructed-plan equality before using the saved allocation. `allocation-comparison.json` retains the differences. The fixed-plan run confirms exact original allocation; all 45 blocks per rank execute natively for every measured step, with both HC stage graphs replaying. Fallback does not explain the remaining gap.

The bounded diagnostic controls hold allocation, actual OpenMP policy, package and cached tuning artifacts fixed. They separately select the pre-existing CPU-helper reduction path or main-stream shared-expert execution, followed by the combined configuration. These flags are explicitly allowlisted and recorded, never inherited silently into normal verification.

| Merged package, identical saved allocation | Stock median tok/s | Native median tok/s |
| --- | ---: | ---: |
| Both upstream defaults | 31.51 | 48.80 |
| CPU-helper reduction only | 44.02 | 59.73 |
| Main-stream shared experts only | 31.57 | 62.80 |
| Both policies | 46.45 | 65.06 |

All three policy controls pass their complete parity/generation/reload gates. Default, CPU-helper, main-stream and combined controls finish with the identical cooperative cache SHA-256 `a8f7a27556f4e171316f9ca76b12492880ff1701f33c672aa283837f905a6f55`. All three policy controls reproduce all six default-control token sequences and final-logit hashes exactly. Cross-release sequences differ, so the current original-package numbers remain comparable workload references, not identical-token kernel measurements.

The affected policies originate upstream: direct GPU-SHM all-reduce in `284d88d3`, and auxiliary shared-expert scheduling in `aac7c0fc6258ce782290695db45008c237c3b760`. The merged implementation preserves those paths; comparison against upstream shows no changes to the shared-expert launch/synchronization implementation. Local backend differences preserve HY4 FP32 reduction, resource lifetime and Devstral normalization semantics, and do not implement these GLM scheduling policies. The controlled results identify the upstream default choices as costly in this Windows GLM configuration. They do not establish a general regression on Linux, other GPUs or other architectures.

The combined configuration restores both measured paths without removing an operation, changing arithmetic/tolerances, disabling native execution, changing dependencies or introducing a new kernel. A separate normal automatic-placement run, with no allocation hook or diagnostic override, passes the entire gate and reproduces **46.29/65.06 tok/s stock/native**. Fixed/dynamic MTP and installed TabbyAPI checks subsequently pass, as detailed below. Process-to-process throughput variation remains under investigation; the successful raw gate alone is not a complete performance sign-off. No default is changed globally.

## Selected GLM launch environment

The measured GLM TP2 configuration uses these explicit process settings:

```powershell
$env:CUDA_VISIBLE_DEVICES = '2,1,0'
$env:EXL3_WDDM_MEMORY = '1'
$env:EXL3_NATIVE_PLAN = '1'
$env:EXL3_NATIVE_GLM_BLOCK = '1'
$env:EXL3_TP_REDUCE_THREADS = '1'
$env:EXL3_NGRAM_STREAM = '1'
$env:EXL3_OMP_BLOCKTIME_MS = '0'
$env:EXL3_TP_DIRECT_AR = '0'
$env:EXL3_MOE_SHARED_STREAM = '0'
```

The last two settings choose existing upstream implementations: CPU-helper collectives and main-stream shared experts. They do not remove collective communication or shared-expert computation. Apply this configuration to the GLM process; it is not a recommendation to override every architecture. Both Blackwell GPUs participate as logical devices 0/1, with Ada logical device 2 visible but unused. Model and quantization remain `GLM-5.3-Flash-Uncensored-EXL3-3.05bpw`. Torch thread count remains 56; the explicit one-thread setting controls the TP reducer separately.

The legacy GLM block flag is explicit for serving; the MTP engine fixture switches that same parent-process flag with each stock/native arm. TP target selection is verified independently by every block's execution counters.

## MTP confirmation and process-to-process variation

The original package passes 12 short-context requests, and the first merged control passes 20 short/near-65K requests, including separately labeled warmups. All stock/native pairs have exact tokens, accepted/rejected counts, per-round draft histories and initial calibrator state. Every worker reports OpenMP 0 and Torch threads 56. Every native target block executes, while stock arms do not. Later controls retain the same assertions and identical MTP allocation. No production package is modified.

| Short fixture | Original stock/native tok/s | First merged process stock/native tok/s | Accepted/rejected, original -> merged |
| --- | ---: | ---: | --- |
| No draft | 44.60 / 60.78 | 31.08 / 41.41 | 0/0 -> 0/0 |
| Fixed 3 | 82.06 / 86.98 | 60.67 / 76.15 | 80/64 -> 77/76 |
| Dynamic max 5 | 73.50 / 75.87 | 61.81 / 74.37 | 80/126 -> 80/129 |

The first merged process is slow despite the selected policies. Both no-draft native requests record 5,760 executions and 11,520 graph replays per rank, without new captures; neither acceptance nor fallback explains this gap. The required settings and actual CPU-helper backend are verified, and original/merged MTP allocation plans match exactly.

Three bounded cache controls complete 12 short requests apiece:

| Same merged package and allocation | Raw stock/native | Fixed-3 stock/native | Dynamic-max-5 stock/native |
| --- | ---: | ---: | ---: |
| Compiler cache reused; five common cooperative choices changed diagnostically | 46.10 / 64.96 | 87.60 / 100.76 | 95.75 / 99.62 |
| Same compiler seed; original unmodified cooperative cache | 46.15 / 65.52 | 84.32 / 98.31 | 84.56 / 92.01 |
| Same compiler seed; fresh cooperative cache | 45.99 / 64.59 | 86.58 / 100.79 | 80.78 / 87.83 |

Fixed acceptance is respectively 78/72, 76/80 and 78/72; dynamic acceptance is 87/113, 80/121 and 77/126. Exact stock/native acceptance and output remain required within every pair. Cross-process acceptance differs, so dynamic token rates are not identical-work comparisons. The original unmodified cache and fresh cooperative-cache controls show that the five hand-selected choices are unnecessary. That diagnostic cache is not adopted or installed.

The first merged near-65K fixed/dynamic pairs also pass with acceptance **86/40** and **92/85**, over 42 and 36 verification rounds. Stock/native decode is **71.02/91.63** and **78.56/93.88 tok/s**, respectively. These are ordinary correctness observations, not a matched historical benchmark.

A subsequent cold/cached compiler pair disproves compilation alone as the explanation: uninstrumented native warm requests run at **63.32** and **41.74 tok/s**, respectively. Placement, token sequences and cooperative cache are exact across that pair. Separate instrumented traces have identical compute-kernel names/counts, with native compute activity approximately 870-878 ms per rank in both processes. Rank-0 host CUDA launch time rises from 690 to 1,097 ms; the parent spends substantially longer in collective waits and stream synchronization. Trace durations overlap and are not clean-throughput measurements or proof of a particular OS/driver cause. `compiler-profile-comparison.json` records the comparison. Two short cached restarts of the preserved original GLM binary also pass, at **45.60/62.21** and **44.77/61.97 tok/s** stock/native. They do not reproduce the slow state and therefore do not establish that it predates v1.7.2. The remaining process variation is unresolved; neither cache warming nor a kernel-selection change is claimed as its fix.

The fresh, uninstrumented repeat also passes: raw stock/native **44.30/61.33 tok/s**, fixed-3 native **94.18 tok/s** with 75/84 accepted/rejected over 53 rounds, and dynamic-max-5 native **93.21 tok/s** with 81/109 over 47 rounds. Including the two original-binary restarts, the saved audit reconciles **88 normal requests, 44 exact stock/native pairs, including 22 measured pairs**, with no HC graph recaptures in measured requests. The two bounded Qwen/DeepSeek V4 comparisons complete below. Normal runs contain no profiler or diagnostic policy override. Windows scheduling metadata is recorded only at request endpoints in the normal validation harness; these observations do not change affinity or priority. A separate explicitly labeled diagnostic compares default, distinct-core and restored CPU-set assignment within one process. It uses [Windows thread CPU sets](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadselectedcpusets), preserving and restoring the prior assignment; it is not a production policy or a global system change. All eight diagnostic requests pass with identical tokens and acceptance. Default stock/native is **45.27/63.65 tok/s**, distinct-core placement **41.67/57.52**, and restored placement **44.86/62.52**. Effective CPU-set membership and final restoration are verified for all three workers. This candidate is rejected; it does not explain the intermittent slow process. Its first attempt fails a harness comparison of actual OpenMP 0 with the structured diagnostic setting, corrected to compare the required millisecond field without weakening the actual-value assertion. The failed attempt remains recorded separately. `cpu-scheduling-audit.json` retains all evidence.

## Installed TabbyAPI verification

The installed final r3 wheel completes **12 GLM HTTP requests and 2,944 generated tokens**: warmup, ordinary 512-token generation, fixed-3 MTP warmup and 512-token generation, an 8K prompt, and completed SSE, each in stock/native mode. All paired token IDs, acceptance and draft histories match. Every one of 90 TP blocks executes in native requests, with exactly two stage-graph replays per execution; stock execution counters remain unchanged. Parent, rank and CPU reducer all report the explicit launch environment, actual OpenMP 0 and Torch threads 56. The installed version and extension hash match the final wheel; the server exits normally and persistent TabbyAPI configuration/authentication hashes remain unchanged.

Incidental stock/native ordinary decode is **46.16/64.28 tok/s**. Fixed-3 MTP is **79.07/94.08 tok/s**, with **320 accepted / 256 rejected** drafts and 192 rounds in both arms. The 94.08 native observation is in the historical 90-92 tok/s range or above, but is not presented as an exact matched historical API benchmark. Long-prompt and SSE requests pass; their single short timing observations are not additional performance gates.

Two validation-client errors are retained transparently. The first launch receives HTTP 401 because a newly added environment loop shadows the temporary API-key variable; it provides no inference pass. The corrected retry completes all requests and pairwise assertions, then its final summary reads a nonexistent rank-level graph counter. The corrected read-only `util/audit_v172_glm_http.py` verifies all saved per-block counters and request evidence and writes `installed-http-retry/completion-audit.json` with a pass. The original client exit code/error remain recorded; no request or success exit code is fabricated. The server exits cleanly in both attempts. No TabbyAPI production code or persistent credentials are changed.

## Other flagged TP controls

The existing Qwen TP2 and DeepSeek V4 TP2 gates pass against both the preserved original package and the merged package. These are current matched controls: checkpoint/quantization, logical devices 0/1, cache, inference arguments and final tensor allocation match. The merged arm explicitly pins the reference allocation; this is the only non-path argument difference. All three workers in each run report OpenMP 0, Torch threads 56 and the required WDDM/native/reducer/streaming settings. Neither GLM scheduling override is present. Each binary has a private fresh compiler/cooperative cache. Every ordinary timing pair has exact stock/native tokens and final-logit hashes. `affected-tp-comparison.json` records hashes, configuration checks and qualifications.

| Existing TP2 gate | Current original stock/native | Merged stock/native |
| --- | ---: | ---: |
| Qwen ordinary decode | 43.27 / 47.19 | 33.20 / 42.20 |
| DeepSeek V4 ordinary decode | 14.55 / 15.47 | 21.01 / 20.99 |

DeepSeek V4's merged result exceeds both the current original control and the historical 17.67/19.26 observations. The current original binary is itself slower than that historical run, so the old historical drop cannot be attributed solely to upstream. The matched comparison shows no current merged regression and does not justify another DeepSeek benchmark. This is DeepSeek **V4**, distinct from the separately completed V4.1 native-MTP correctness checks.

Qwen fixed-four MTP is **75.05/77.30 tok/s** stock/native in the original and **67.22/70.48** in the merged package. Original acceptance is **89/67** over 39 target rounds; merged acceptance is **84/92** over 44 rounds. Native round cost improves from **42.46 to 41.27 ms**. Thus the lower MTP token rate does not establish slower verification execution. Ordinary stock decode remains 23.26% lower (native 10.57% lower), so one targeted same-package, same-cache, same-allocation control of the existing CPU-helper/main-stream settings is run. It passes all established checks and restores ordinary stock/native decode to **44.35/48.42 tok/s**, slightly above the current original reference. MTP improves to **70.04/73.04 tok/s** with unchanged 84/92 acceptance; its native round cost is approximately 39.83 ms. All six ordinary token sequences/final-logit hashes and all six MTP completion/acceptance records are exact across the policy change. The cooperative cache hash is unchanged, and the automatically computed allocation already equals the pinned allocation (`qwen-policy-comparison.json`). Thus this is an independently verified Qwen configuration, not an inference from GLM. No global default is changed. This control covers the existing short-context B1-4 gate; the earlier 65K Qwen correctness result used upstream defaults, and the selected policy is not claimed to have received a second 65K or installed-API run.

## HY4 IR applicability

GLM already uses the shared prepared-allocation retention in `BC_BlockSparseMLP`, and its native HC plans already enable stage graphs. The HY4 compiled binding guard could reduce Python signature work, but its current tensor records do not preserve GLM's `_version`/inference-tensor distinction. Substituting it directly would weaken invalidation semantics. The measured performance recovery does not require that additional implementation, so the existing guard, ownership, resource and execution-boundary checks remain intact. HY4-specific latent FP32 reduction and owner-synchronized projections are correctness requirements for that architecture, not a generic GLM optimization to copy.

## Verification and remaining issue

This follow-up completes 13 executions of existing full model gates: eight GLM controls, three Qwen controls and two DeepSeek V4 controls. These repeat established cases and are not added to the integration's unique pytest total of **8,340 passed / 564 documented skips**. The GLM engine audit covers 88 normal requests; the separate diagnostic cohorts contain eight requests in profiling cohorts (four instrumented and four warmups), and eight CPU-placement requests. Installed GLM verification adds 12 actual HTTP requests and 2,944 tokens. All completed correctness gates pass, without weakened assertions or tolerances. Failed/interrupted harness attempts remain explicitly identified and are not counted as completed passes.

The source implementation, compiled wheel and dependencies remain unchanged from the integration. The installed extension SHA-256 remains `0ee0bc108087de7a3cd600362171207f820f18ef0e719a2b9d2a01bdcd3ce8a8`; all 705 production source hashes still match the installed wheel. No rebuild/reinstallation is required for these validation tools and explicit process settings. Both original/integration branch references and all 130 preserved unrelated files remain unchanged. No push or merge back occurs. `preservation-audit.json` and `finalization.json` record the final references and artifact hashes.

The two selected existing settings are `EXL3_TP_DIRECT_AR=0` and `EXL3_MOE_SHARED_STREAM=0`, together with the recovered established `EXL3_OMP_BLOCKTIME_MS=0` and the required device/WDDM/native/reducer/streaming configuration. GLM receives full raw-gate, fixed/dynamic MTP, near-65K correctness and actual installed-API verification under this configuration. Qwen receives its complete existing short TP2 gate, including MTP; its previously completed long-context check uses upstream defaults. DeepSeek V4 improves with upstream defaults and receives no scheduling override. These are explicit model-process configurations, not global package defaults.

The remaining issue is intermittent slow GLM processes under the otherwise validated configuration: the first merged normal engine process and the cached-profile cohort's uninstrumented warm requests are substantially slower. Identical placement/tokens/compute-kernel activity, correct effective settings, actual native execution, and reused HC graphs rule out several candidate explanations. Neither the manually changed cooperative cache nor the tested CPU placement is a justified fix; both are rejected. The original-binary restarts do not reproduce the state. Host submission/collective waits are implicated by the traces, but the cause and upstream-versus-reconciliation attribution are not established. There is no evidence-supported production patch for this remaining issue, and consistent recovery across process launches is not claimed.

**Final follow-up status: PARTIAL.** Typical stock/native performance is recovered, the installed GLM API passes and reaches 94.08 tok/s native fixed MTP, Qwen ordinary decode is recovered, and DeepSeek V4's flagged comparison is resolved. Performance sign-off remains open for the unexplained GLM process variation. Configuration coverage limits are recorded above. The integration branch stays unchanged for review; all follow-up tooling and this report stay on `native-ir-v172-glm-performance`.
