# ExLlamaV3 v1.7.2 native IR integration

Status: **PARTIAL ? performance sign-off deferred to the separately authorized branch.** The merge, established correctness verification, final wheel build/installation and actual TabbyAPI validation are complete. No unresolved build or correctness failure remains. The unexplained raw-decode declines still require matched investigation; this report does not declare performance success.

## Branch and upstream integration

- Original branch: `integration/v1.7.0-native-ir-tp-moe`.
- Original HEAD: `308a3934945e369dbf95675f3d08973b6b9de08e`.
- Dedicated integration branch: `native-ir-v172-integration`, created at that HEAD before the merge or production edits.
- Previous upstream: v1.7.0 plus Windows cuBLASLt link correction, `1a572759cac402190a9a2b4e0d2cd0bed08c0896`.
- Target: v1.7.2, `896a4f1213ce48138cc5837a6417d41cf5d4bf33`; local tag matches `git ls-remote upstream refs/tags/v1.7.2`.
- Cumulative change: 169 commits after the integrated upstream ancestor, across 209 files. This includes v1.7.1 and the subsequent v1.7.2 changes.
- Merge commit: `3c7be9956ceb5122ee976bf441c1fda8dc138277`. Final production-source HEAD: `42e1675f26b0f1790351a6e7203cfaba8902ba71`; subsequent changes are verification utilities and this report. The final integration branch HEAD and report hash are recorded after committing this report in [finalization.json](../native-results/v1.7.2-integration/finalization.json), avoiding a self-referential commit hash.
- Evidence root: `native-results/v1.7.2-integration`.
- `premerge/inputs.json` records all preexisting branch refs and untracked-file hashes, plus installed package/source/binary provenance. The installed baseline matches every development source file; extension SHA256 is `9da593e2d72143f32f1e485ffd027dfa99acc519cd91dfdd2d44d6bd17dfd776`.
- No merge back or push is authorized or performed. The post-merge preservation audit confirms the original branch still points to its recorded HEAD and all 130 snapshot files are byte-identical (129 unrelated files plus the integration's snapshot helper). The final source/preservation audit confirms the same result and verifies all 705 source files against the installed wheel (`final-source-preservation-audit.json`).

The merge uses `git merge --no-commit --no-ff v1.7.2`. Nine files have textual conflicts:

| File | Resolution |
| --- | --- |
| `libtorch/blocksparse_mlp_bc.h` | Keep native prepared-allocation lifetime property and upstream optional auxiliary-stream argument. |
| `model/model_tp.py` | Upstream dispatch API and 60-second steady-state timeout; retain serial native warmup and its 600-second rank compilation timeout. Keep diagnostics. Deduplicate previous-ID transport. |
| `model/model_tp_backend.py` | Keep upstream direct reduction for eligible ordinary paths; preserve HY4 full-FP32 reduction before its latent projection. Exclude that contract from deferred 16-bit-wire reduction. |
| `model/model_tp_fn.py` | Keep OpenMP thread policy, native registration and warmup synchronization alongside upstream deferred-state cleanup. Receive previous IDs once, on the CPU. |
| `modules/attn_residual_triton.py` | Adopt upstream compiled-footprint configuration selection in place of the fixed local one-stage workaround. |
| `modules/block_sparse_mlp.py` | Adopt upstream bounded prefill waves and duplicate-dispatch removal; retain native assignment and HY4 latent ownership/precision boundaries. |
| `modules/mla_attn.py` | Adopt upstream gate/config/tensor serialization, retaining full-head ownership validation, allocation accounting and the existing attention-input precision policy. |
| `modules/ple.py` | Adopt upstream normalization/branch-scale serialization, including contiguous import; retain allocation accounting for those weights. |
| `version.py` | `1.7.2+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.2`. |

Semantic reconciliation also settles `resid_pending_ar` before native entry, and carries Qwen's upstream successor-site hidden-state export through native execution. These preserve existing execution boundaries rather than adding architecture support.

## Overlapping fixes audit

Decisions below combine actual upstream/local code review with the completed targeted and model evidence. Unavailable configurations are recorded explicitly rather than treated as proof of equivalence.

| Local fix | Upstream counterpart | Equivalence/classification | Disposition and evidence |
| --- | --- | --- | --- |
| HY4 previous-token arena transport | `e8c77500394948bce07a8209ce63e210da1603d1` | **Complementary**: same serialization requirement; upstream receives CUDA history while PLE consumes CPU IDs. | Adopt upstream list entry; retain CPU receive as a condition in the common loop. Remove separate local receive and duplicate send. TP2/TP3 lifecycle, history and exact numerical/cache oracles pass. |
| MLA pool mode/keys, sinks, window, table RoPE, head/output gates | `e8c77500` | **Superseded** for serialized content. Upstream stores constructor gate keys rather than deriving them from loaded children. | Use upstream export/import and tensor lists. Roundtrip regression and actual TP2/TP3 HY4 owner-oracles pass. |
| MLA full-head guard and pool/sink allocation accounting | `e8c77500` retains whole-layer allocation, but does not add the local accounting or explicit head-count guard | **Complementary** | Retain. Owner identity alone is not used to weaken the existing full-head invariant. |
| PLE head/value normalization and branch scales | `e8c77500` | **Superseded** for serialized semantics, with upstream contiguous import | Adopt upstream. Remove redundant dictionary entry. Retain head/value/branch-scale storage accounting, which upstream still omits. PLE regression and exact TP2/TP3 model stage/history/cache oracles pass. |
| HY4 FP32 latent-MoE sum before half conversion/projection | `e8c77500`, `284d88d3` | **Independent** of metadata fixes; **conflicting** with eligibility for new direct reductions | Retain reduction-before-projection. Direct reduction uses a 16-bit wire representation and does not replace this guarantee. |
| HY4 input/output owner-synchronized latent projections and replicated shared experts | `e8c77500`, `ee02bf86`, `284d88d3` | **Complementary** | Retain model-specific implementation. Deterministic residual mixing does not synchronize replicated projection results or change latent rounding order. |
| Duplicate grouped-MoE tier dispatch | `598396db` and subsequent bounded-wave prefill | **Superseded**: both remove the repeated else branch, not merely a similar optimization | Adopt upstream branch in full; retain existing exactly-once oracle. This removes the large local deletion outside native IR. |
| Fixed attention-residual shared-memory workaround | `5d757596` compiled-footprint ladder | **Superseded**: upstream probes compiled resource usage and selects a fitting configuration | Remove hardcoded rank-64/106496-byte condition. Existing attention-residual correctness tests pass on this machine. |
| TP cold-start warmup and serial rank compilation | `847bf707` | **Complementary**: upstream increases timeout and drains acknowledgments, but does not serialize identical-device Triton compilation or automatically warm a generator | Retain serial warmup, completion synchronization and per-cache marker; use upstream normal dispatch changes. |
| Native residual input flush | `284d88d3` deferred all-reduce + residual/RMSNorm | **Conflicting**: old flush would add a local partial before its collective | Reconcile by completing pending reduction before addition. Add targeted exactly-once boundary test. |
| Native Qwen block export | `180bd976` / `d3417c97` successor-site export and flattened MTP normalization | **Conflicting**: old native export takes the stream mean | Use successor native mix output for deferred export; adopt upstream MTP input normalization. Targeted export tests and single/TP2/TP3 model gates pass; short/65K TP2 MTP also passes. |
| MLA Q/KV FP16 prefill accuracy policy | `d2dfe3e1` changes upstream test reference to FP16 | **Independent**: changing a reference test does not constrain production INT8 input projections | Retain production precision policy and seeded correctness tests; do not weaken the previous 2% bound. |
| Native captured MoE allocation retention | `aac7c0fc`, `77fd6526` shared-expert auxiliary stream and stale-output fix | **Complementary** | Retain allocation lifetime ownership. Upstream avoids auxiliary stream creation/use during capture and joins before the shared merge. Preserve upstream empty-row fix. |
| HY4 captured DFly correction, index-update and pool-selection regions | `3f98d5d9` wide MLA selection export; `9e6498ac` DFlash2 looped targets/selector softcap | **Complementary** | Upstream selection export now preserves every verification row, including widths beyond the decode limit. Native hooks operate below that exporter and retain upstream history/rewind scheduling. Generic DFlash2 looped-target support does not replace the HY4-specific DFly correction region. |
| Native Nemotron assignment and variable-width MGEMM | New fused MoE kernels/autotuning (`4ab174e8`, `e7a7bf42`) | **Independent** | Retain existing latent-MoE R12/R16 and kernel slice contracts; caller/kernel selection changes are not proof they are obsolete. |
| Existing Qwen replicated-stream rank identity | `d1e58f00` FP16 tensor-core GatedResidual decode | **Conflicting**: architecture-dependent row thresholds and FP16 MMA results break exact mixed-architecture rank identity | Initial full-model TP3 and targeted kernel reproduction fail. Add a mixed-architecture TP deterministic-decode policy shared by stock sites and native plans; homogeneous TP/single GPU retain upstream selection. Corrected build passes all 265 targeted tests, 20 subtests, and the unchanged full Qwen TP3 model gate. |
| Existing Devstral exact stock/native residual-normalization contract | `284d88d3` fused direct reduction/residual/RMSNorm | **Conflicting**: upstream changes squared-sum order while native stages retain canonical RMSNorm | Retain fusion with a Devstral-specific canonical reduction policy. r3 passes 36 focused tests/six subtests and full B1-4 single-GPU/TP2 parity and native-active generation. TP2 logits, state, residual traces and rank identity are exact with normal settings. |
| Windows disk-cache close/liveness fixes, OpenMP thread policy, WDDM physical memory, stop-mask cache | Updated writer priority, CPU host affinity/dispatch, prefill subdivision | **Independent** | Retain: new writer priority does not close the same file or replace process liveness; affinity is not the worker's OpenMP wait policy; subdivision is not WDDM physical-memory accounting. |

Outside native IR, the integration adopts upstream HY4 serialized metadata and PLE branch-scale handling, grouped-MoE duplicate-dispatch removal, and attention-residual resource selection. Native-only ownership, synchronization, allocation and precision guards remain. The corresponding contract, grouped-dispatch, MLA precision, PLE and attention-residual regression tests pass, with completed affected-model gates documented below.

In the four affected shared files (`block_sparse_mlp.py`, `mla_attn.py`, `ple.py`, `attn_residual_triton.py`), the local diff against each release falls from 215 changed lines before integration to 55 after reconciliation. This is a maintenance-diff measure, not a correctness claim or a count of removed capabilities.

Other reviewed changes affecting execution include GDN rewind batching, DFlash2 looped targets and selector softcap, long-prefill subdivisions, QSA quantized prefill and batched graphs, CPU host affinity restoration and asynchronous H2D, MTP-in-TP GPU state transfer, and shared-expert empty-row synchronization.

## Verification

### Environment and procedure

The preserved runtime is Windows, Python 3.13.12, Torch 2.9.0+cu128, CUDA 12.8, with TabbyAPI at `D:\tabbyAPI`. Dependencies are unchanged. `_setmaxstdio(4096)` is applied by the established build/test/bootstrap helpers, including spawned TP workers.

Primary visibility is `CUDA_VISIBLE_DEVICES=2,1,0`: logical 0 and 1 are 96-GB RTX PRO 6000 Blackwell GPUs; logical 2 is the 48-GB RTX 4090 D. `premerge/inputs.json` records their UUIDs.

Relevant processes explicitly use `EXL3_WDDM_MEMORY=1`, `EXL3_TP_REDUCE_THREADS=1`, and `EXL3_NGRAM_STREAM=1`. Native model runs start with `EXL3_NATIVE_PLAN=1`; paired stock/native harnesses explicitly toggle parent and worker modes. The fixture-based pytest suite starts with native mode disabled and exercises its own opt-in/guard cases. Process environment records accompany each run. No diagnostic environment is inherited into the normal verification harness. Explicit oracle instrumentation is identified separately.

The existing collective fixture has a documented device-mask exception: its two-ranks-on-one-physical-GPU case assigns different ordinal lists to the ranks, using `single_device_ranks()` in `tests/testlib/tp_native.py`. Its CPU-only helper has empty CUDA visibility. These are kernel protocol tests, not one-rank TP model inference or alternate deployment placement. Ordinary model/HTTP gates retain `2,1,0`. The established MTP driver reads reduction-thread policy back from workers, while model diagnostics verify rank UUIDs, selected native plans and graph activity.

The established MSVC 14.44 toolchain is present. Visual Studio's LLVM directory contains clang-format/clang-tidy, but no clang-cl compiler. Upstream `EXL3_MOE_CLANG_CL` is optional; unset retains MSVC and ABI-compatible CPU dispatch. All three builds use that existing configuration, and the 45-case CPU-flags gate passes. Clang-specific compilation is unverified because that optional compiler is absent. No compiler/dependency replacement is made just to simplify integration.

The updated cooperative autotuner uses version 7 cache salting, actual-device shared-memory limits, staged shape/grid selection, and allocator-backed L2 thrashing with smaller-buffer/OOM fallback. Cold tuning must occur before graph capture. Native warmup and capture preparation remain in place. Ordinary cold timings are not compared as warmed throughput.

An environment audit found that the runtime harness's cleanup removed the runner's requested `EXLLAMAV3_TUNE_CACHE` unless `--isolated-tuning` was selected. Completed non-isolated runtime gates, and the already-running corrected broad suite, therefore used the library default `%LOCALAPPDATA%/exllamav3/autotune/coop_autotune_v1.bin`, with upstream's version/device salting. Their recorded child environments accurately omit the override; outer campaign records alone are not evidence of the effective cache. Triton caches were private. Subsequent runtime gates explicitly preserve the requested cooperative-cache path (or select a private output-local path), and record the child environment after any per-gate override. This affects warmup/cache qualification, not the required device, WDDM, native, reducer or Engram settings, which were applied correctly. No diagnostic flags are admitted by this correction.

### Recovered established coverage and baselines

`doc/native_plan_v170_integration.md` is the latest applicable report. It records 8,177 passed and 536 skipped cases after targeted fresh-process reruns, plus model/HTTP gates. Historical results are not counted as current passes.

Available checkpoints: GLM 5.3 3.05bpw, Qwen3.8 4bpw, HY4 Flash 4bpw, DeepSeek V4.1 2.1bpw, DeepSeek V4 3.04bpw, Nemotron3.5 4.23bpw, Gemma4 31B 6bpw, Devstral2 123B 4bpw. MiMo/Laguna actual weights are absent; structural/guard tests remain applicable. The historical V4.1 1.68bpw checkpoint is absent, so its 27.34/21.85 tok/s figures are not matched baselines for 2.1bpw.

Established qualifications are preserved: mixed-GPU TP3 uses exact local-stage/rank checks plus the existing stock-repeat error envelope; Qwen batched MTP B2–4 has documented fallback; HY4 TP rejects attached DFly2; TabbyAPI's existing HY4 backend does not attach DFly2. Single-target HY4 DFly2 is verified through the engine harness. No known-good DeepSeek V4.1 model-level CPU-offload fixture was established in the latest integration; CPU kernels/host/dispatch tests remain applicable.

The latest HY4 HTTP native observations in the v1.7.0 report are 52.97/83.75/117.36 tok/s for single-GPU B1/B2/B3, 32.12/61.94/91.11 for TP2, and 31.71/60.95/92.09 for TP3. Its 8,492-token-prompt observations are 37.10/31.56/31.22 tok/s for single/TP2/TP3. These use the same HTTP fixtures scheduled here and the historical aggregate convention `sum((new_tokens - 1) / time_generate)`. They remain single observations with validation overhead, not repeated benchmark estimates. The latest V4.1 2.1bpw short correctness fixture has exact fixed-MTP3 acceptance 38/9 and dynamic-max-5 acceptance 39/15 (accepted/rejected); its cold stock timings are explicitly unsuitable for speedup claims.

The prior GLM one-thread sustained campaign completed only its old-package control before the user's earlier scope revision. There is no completed v1.7.0 candidate result under that matched policy. The present short/65K verification uses the required one-thread policy, and any comparison must retain that historical limitation.

### Build and current verification checkpoint

The existing MSVC/CUDA toolchain compiled all 219 units successfully in 925.403 seconds. The source package and compiled extension are isolated under `package/build/lib.win-amd64-cpython-313`; the build proof hashes every source and verifies no source changed during compilation. Compilation preceded the merge commit, so its recorded Git HEAD is the original parent; the source hashes identify the reconciled payload, not the parent tree.

The wheel's source inventory and extension match that proof exactly. Extension SHA256: `bc40033e1c2494f92f4f7776ac26b71a46088f0e45fa1b9c7ba3b3c847734cce`. Initial wheel SHA256: `f345b9b6d76ae984251822cda0b7c0f863bdd58c13ea7399744411d9ef0dce44`. `wheel-candidate/proof.json` also records the preserved v1.7.0 rollback wheel. This initial artifact was not installed; the final r3 wheel is installed as documented below.

After the Qwen mixed-architecture correction, a second isolated 219-unit build succeeds in 925.031 seconds. `package-r2/build-proof.json` records extension SHA256 `2fa5d2908c16225548fe744ff0a6557679e5f6f5776016d8ae18124dd23b5c9a`; `wheel-candidate-r2/proof.json` records wheel SHA256 `2ace06d549a66ff7bce1e7767551d97ccb661f0716f0c7f8f2c2285817fd373b`. Its 705 source files and binary pass an independent ZIP/metadata/hash audit. PowerShell classified setuptools' deprecation warning on stderr as a shell error; packaging completed its payload assertions, and the independent audit confirms the artifact. This rebuild began before the correction commit, so its recorded HEAD is `5f29597a`; its source inventory identifies the corrected production payload committed in `905ed192`.

The Devstral candidate's isolated r3 build compiles all 219 units in 933.949 seconds. Extension SHA256 is `0ee0bc108087de7a3cd600362171207f820f18ef0e719a2b9d2a01bdcd3ce8a8`; wheel SHA256 is `2942f01c2b240e31710344f42c16ba66efd248cfc656b3438b6187034a81ef60`. All 705 source files, binary and version metadata pass an independent ZIP/hash audit (`wheel-candidate-r3/independent-audit.json`). `package-r3/effective-environment.json` captures the live build process settings and verifies the required environment. This final r3 wheel is installed and validated as documented below.

The first focused run passed 162 tests and six subtests, with two failures in a grouped-MoE test stub that did not accept upstream's new `fhs_ext` keyword. Eight other early failures exposed manually constructed disk-cache and generator fixtures missing the new cache-salt/model-config interfaces. Their targeted rerun passed all 21 tests, including all eight failures. The completed regression results and compatibility corrections are detailed below. No production behavior, assertion, tolerance or correctness gate was changed to accommodate these fixtures.

Installed-wheel validation reuses the HY4 single/TP2/TP3 HTTP procedure and the existing Nemotron MTP B1-4 HTTP audit. The latter pins its existing single-device workload to logical GPU 0 under the required three-device visibility; its staged visibility assertion and Windows bootstrap are adapted accordingly. Audit timings are not performance benchmarks. Persistent Tabby configuration and authentication files are hash-checked around each server run.

Completed model, acceptance, long-context, incidental-timing and actual TabbyAPI evidence follows.

### Broad regression suite

The initial-candidate results below are retained for provenance. The corrected Qwen payload's broad-suite revalidation also completes: **8,327 passed, 573 skipped, 8,900 collected**, with no missing cases or unresolved failures after the unchanged fresh-process warning-test gate. The broad process took 2,933.28 seconds and reported the same four `assertWarns`/missing-`torchvision` import failures; the fresh process passed all 32 tests and 13 subtests in 1.50 seconds. `broad-suite-summary-r2.json` reconciles their identities. The six added cases are the mixed-architecture GR checks.

The corrected payload also passes the eight slow tests, 45 CPU-flags tests, and configured 12K Qwen cancellation/resume test. Their final reconciled total is **8,336 passed and 564 skipped**, with no missing or unresolved cases (`regression-summary-r2.json`). Each GPU passes 390 variable-width MGEMM cases, and the actual DeepSeek V4.1 target/MTP weights pass 215 specializations/860 exact cases in each of eager and graph modes: 1,170 MGEMM and 1,720 hyperconnection parity cases in total. These manual cases are reported separately from pytest identities. The final skip-only audit completes with exact reasons for all 564 remaining skips; its 565-case selection also contains the cancellation fixture already passed under its configured model. That later unconfigured skip does not override the pass (`skip-audit-selection-r2.json`).

The reconciled broad suite has **8,321 passed and 573 skipped**, with no unresolved failures or missing collected cases. `broad-suite-summary.json` reconciles all 8,894 collected test identities across the original journal, interrupted-run continuation, and targeted reruns. The server restart interrupted the original run near 92%; no test process survived. The established resume plugin selected failed and unfinished cases only, with compiler caches admitted only after an exact runtime-payload hash match.

Verification compatibility corrections:

- Grouped-MoE's test stub accepts the new `fhs_ext` keyword; dispatch-count/equality assertions are unchanged.
- Disk-cache and generated-page fixtures initialize the new cache-salt field. Generator stubs supply a model configuration with no CPU workers for upstream decode polling. DFlash2's manually allocated drafter initializes its verifier-parameter dictionary.
- Four native export/error-propagation fixtures initialize hyperconnection fields that real `TransformerBlock` constructors already provide.
- The shared MLA numerical check is separated from the upstream FP16-reference wrapper. The local precision-policy test still enables INT8 for the output projection, requires FP16 Q/KV inputs, and retains both the 0.003 graph/dispatch and 0.02 decode/prefill limits. All four seed/head-width cases pass.
- New upstream CPU-tier tests assumed the last supported variant was the static heuristic. On this MSVC build the list ends in `avx2_sk`, while the documented non-split heuristic is `avx2`. Expectations now exclude split-K variants from the static heuristic, retaining all tier selection, layout, capability, benchmark and live-layer-lock assertions. All 13 targeted fixture/tier checks pass.
- Four unchanged warning tests encounter the previously documented `unittest.assertWarns`/Transformers lazy-import interaction (`torchvision` is absent) after broad-suite imports. The established fresh-process gate passes all 32 tests and 13 subtests, including these four. No dependency change or warning suppression was used.

The separate slow gate passes 8 tests; the CPU-flags gate passes 45; the configured Qwen recurrent cancellation test passes with exact resumed/fresh output. After reconciling overlap, the regression total is **8,330 passed and 564 skipped**, with no unresolved failures or missing cases. Each of the three GPUs passes 390 variable-width MGEMM cases (1,170 manual kernel cases). DeepSeek V4.1's actual target/MTP weights pass 215 hyperconnection specializations and 860 exact cases in each of eager and graph modes (1,720 manual parity cases).

`regression-summary.json` contains every test identity, its final outcome, and exact skip reasons from `gates/skip-audit/skip-audit.xml`. The skip-only audit ran with slow tests enabled, and completed without failures. Remaining skips are:

| Reason | Cases |
| --- | ---: |
| Upstream model-registry fixtures not configured/available | 406 |
| Vision loader requires an upstream model-root fixture | 9 |
| Specific LFM2.5 mul1 ladder checkpoint absent | 8 |
| Linux-only, ROCm-only, or `/dev/shm` requirement on Windows | 99 |
| Inapplicable shape combinations or explicitly duplicated GEMV coverage | 36 |
| HGEMM FP16-accumulation dispatch disabled by the existing configuration (not GatedResidual) | 2 |
| Row-table fixture cannot obtain its required locked-memory headroom | 2 |
| Single-group affinity API inapplicable to this Windows processor-group configuration | 2 |

An unconfigured upstream alias is not a claim that every related architecture's weights are absent. Established local quantizations are exercised by the dedicated model harnesses below, rather than inventing replacements for upstream stub/HF/reference fixtures. The complete per-alias/per-test list is retained in the summary. Subtest events are recorded separately rather than inflating unique test counts. The established available full-model gates are complete.

### Model verification checkpoint

GLM layer-split verification passes exact 256-token stock/native parity and the existing logits, residual, routing, final-hidden, transfer, recurrent-state and position checks, with 45 native blocks selected. It uses logical GPUs 0 and 2. Its incidental 32-token decode samples are 42.86 tok/s stock and 48.62 tok/s native; the preceding v1.7.0 layer-split gate reported 43.86 and 50.09. These brief samples do not show a substantial regression and are not comparable to TP/MTP headline figures.

The first GLM TP2 attempt stopped during cold warmup because the old validator replaced production warmup and changed a module timeout constant. Upstream `847bf707` binds the normal timeout in a function default, so that monkeypatch no longer extended the replacement's calls. The validator now invokes the actual production serial warmup and its explicit 600-second timeout, preserving all model correctness gates and normal inference timeouts. The failed attempt remains under `gates/glm-two`; the successful retry is separately recorded under `gates/glm-two-r2`. This is a validation-harness correction, not a production timeout increase.

GLM TP2 passes both load cycles at B1-4: exact prefill/decode logits, rank traces, recurrent state, generation and acceptance, with native stage graphs active. Across the short generator checks, each mode generates 320 tokens with 224 accepted and 64 rejected drafts (77.78% acceptance). Individual batch/cycle totals are retained in `model-summary.json`; this aggregate is not a sustained-workload acceptance estimate. Incidental 128-token raw-decode medians are 31.49 tok/s stock and 51.33 native. The historical gate's reducer-thread environment was not fully recorded, so its 41.80/59.63 figures are not yet a matched performance comparison. The explicit-policy short/65K MTP gates subsequently pass, as detailed below.

GLM TP3 passes the same B1-4 generation and reload coverage with native execution active. Its exact local-stage checks and existing stock-repeat envelope pass. End-to-end logits, prefill and recurrent-state hashes are not bit-exact, consistent with the previously documented mixed-GPU TP3 qualification. Neither the envelope nor any tolerance was changed.

Qwen single-GPU and TP2 gates pass B1-4 prefill/decode and generation checks. TP2 prefill, decode, rank traces and recurrent state are exact. Native MTP is active at B1; the established TP speculative fallback at B2-4 remains explicit and is not counted as native coverage. The single-GPU generator exercises native execution at B1-4.

The initial Qwen TP2 gate's three short MTP timing pairs have exact within-release completion and acceptance. Each 128-token sample accepts/rejects 85/87 drafts, versus 90/62 in the latest v1.7.0 five-sample control: 43 versus 38 fixed-four verification rounds. Native median throughput is 63.99 versus 75.75 tok/s; approximate round cost is 46.52 versus 44.47 ms (+4.62%). Stock medians are 61.59 versus 73.35 tok/s. Checkpoint metadata, actual allocation, execution layout and device visibility match exactly. The historical reducer environment is not fully recorded, whereas this campaign explicitly sets one reducer thread. More verification work explains most of the token-rate decrease; these short, differently qualified samples do not establish a substantial execution regression. No additional benchmark was launched on this evidence. `qwen-tp2-incidental-comparison.json` retains both historical controls, all source hashes and the qualifications.

Corrected-payload Qwen single-GPU and TP2 reruns also pass every established B1-4 correctness and generation check, with the same native/fallback eligibility. Under the now-explicit private cooperative cache, all three TP2 timing pairs have exact within-release completion/acceptance and 84/92 accepted/rejected drafts: 44 verification rounds. Native median throughput is 68.55 tok/s and approximate round cost 42.44 ms, versus the historical 75.75 tok/s and 44.47 ms. Stock is 61.87 tok/s and 47.02 ms/round. Allocation, layout, checkpoint metadata and visibility still match exactly (`qwen-tp2-incidental-comparison-r2.json`). Different acceptance and more rounds explain the nominal token-rate decline without an unexplained native execution slowdown; this remains an incidental short-run comparison with the cache/reducer qualifications above. The separate 65K correctness verification subsequently passes, as detailed below.

### Targeted raw-decode performance follow-up

Completed corrected-payload model evidence also includes DeepSeek V4 TP3, Gemma single-GPU/TP2/TP3 and Devstral single-GPU. DeepSeek TP3 passes B1-4 rank identity, exact local stages, the unchanged stock-repeat error envelope and native-active generation; complete stock/native generator records are not bit-exact, retaining the established mixed-GPU qualification. Each Gemma topology passes eight B1-4 correctness cases and eight native-active generation cohorts across initial load and reload, with the established mixed-GPU qualification on TP3. Single-GPU and TP2 state and rank traces match exactly. Devstral single-GPU passes B1-4 exact parity and generation. `model-summary-r2.json` retains completed cohorts and their source hashes.

Normal verification's three-sample raw-decode medians are lower than the prior saved gates for Qwen TP2 (24.57% native, 24.49% stock) and DeepSeek V4 TP2 (21.88% native, 18.82% stock). Model/config/weight metadata, device UUIDs, allocation, execution layout and gate arguments match; historical reducer and tuning environments are not fully established. These raw one-token decode results are distinct from MTP throughput and acceptance-normalized measurements. `model-incidental-comparison-r2.json` preserves the source hashes and metadata comparisons.

GLM's initial TP2 raw samples also decline from 41.80 to 31.49 tok/s stock and 59.63 to 51.33 native. The distinct 90-92 tok/s MTP reference does not explain those same-workload drops. The user explicitly requested completing integration tests and wheel/TabbyAPI validation first, then investigating and recovering the prior performance; the queue was not interrupted. The follow-up also authorizes evaluating retained HY4 IR techniques for GLM where their contracts apply. The user requires that investigation and any performance changes to occur on a new branch: `native-ir-v172-glm-performance`, to be created from the completed integration HEAD. This integration branch remains limited to merge reconciliation and verification. Any follow-up change must pass the relevant correctness and matched performance gates, followed by a rebuilt/revalidated wheel when necessary. Neither branch is pushed or merged back without authorization.

Because these differences are substantial across the saved samples, bounded controls for the three affected TP2 models are prepared against the preserved original package, using the same explicit required environment and existing gates. GLM's raw gate will also run on the final corrected payload; Qwen/DeepSeek already have corrected-payload samples. Controls retain MTP attachment, cache capacity, B1-4 configuration, warmup, correctness assertions and the normal three timing pairs, and record rank/CPU-reducer environments outside timed regions. No historical benchmark matrix or unrelated performance campaign is added. `performance-investigation-scope.json` records the trigger and scope. The controls remain pending until the separate performance branch is created after integration finalization; no cause or final performance conclusion is inferred yet.

DeepSeek V4 TP2 passes exact B1-4 prefill/decode/state/trace parity and generation with native execution active. Its short generation accepted/rejected counts are 6/4, 12/20, 18/24 and 24/32 for B1-4, identical in stock/native pairs. Raw 128-token medians are 14.34 tok/s stock and 15.05 native, subject to the investigation above.

### Qwen mixed-architecture correctness investigation

The initial Qwen TP3 gate stops at B2 because the Ada rank's residual hashes differ from both Blackwell ranks. The error envelope and all 1,536 local-stage shadow checks per rank pass, but the independent rank-identity gate fails. Stock execution already has the same first-layer mismatch; this is not confined to the native export reconciliation.

Upstream `d1e58f00` adds FP16 MMA GatedResidual decode. At R=2 it selects MMA on Ada and SIMT on Blackwell; at R>=3, MMA's FP32 outputs also differ slightly across these architectures. A direct same-input, same-weight test at the actual Qwen dimensions (D=2560, rank=320) passes R=1 and fails R=2,3,4,6,8 on the unmodified candidate. R=2 post-gate maximum difference is 0.0000550747; the larger-row post differences are approximately 1-2e-7. These are not acceptable for replicated streams whose rank identity is an existing correctness requirement.

An explicitly labeled `EXL3_GR_DECODE_MMA=0` diagnostic passes all six cases exactly. The first attempted diagnostic was stripped by the normal harness's environment sanitizer and therefore reproduced the default failure; it is retained under `gr-ranks-diagnostic-run` and is not counted as a SIMT control. The direct subprocess under `gr-ranks-simt-direct` records the effective child environment and the six-pass result.

The correction adds an immutable deterministic-GR flag to native plans and an optional equivalent flag to the existing mix primitive. TP-imported GatedResidual sites select it only when participating GPUs have different compute capabilities. The stock call and native TP builder share that site policy. Unused visible devices do not affect homogeneous TP2 selection. No tolerance, rank-identity assertion, architecture support or speculative feature is disabled. The original package/wheel remain immutable. The corrected `package-r2` passes 265 targeted tests and 20 subtests, including all six cross-architecture cases and expanded linked stock/native stage checks.

The full Qwen TP3 rerun under `gates/qwen-three-r2` passes B1-4 rank identity, exact local-stage checks, the original stock-repeat envelope, and generation. B1 uses native MTP; B2-4 retain their documented speculative fallback. Short generator accepted/rejected totals are 10/14, 20/28, 30/42 and 40/56 for B1-4 in both modes. Full generator records are not bit-exact across stock/native runs, consistent with the existing three-rank reduction qualification. No separate generator benchmark is run in this gate. The corrected-payload release-contract gate also passes 186 tests and six subtests; its broad-suite revalidation is complete as recorded above.

### Devstral deferred residual and fused normalization investigation

The corrected-payload model queue stops at Devstral TP2 B1. Prefill and rank identity pass, but decode logits differ by approximately 0.0234-0.0391, and residual/cache hashes differ. Upstream `284d88d3` fuses direct all-reduce, residual addition and RMSNorm. Its squared-sum lane assignment and cross-warp reduction order differ from canonical `norm.cu`, which the existing native Devstral plan uses. The upstream primitive test explicitly allows a normalization rounding difference; Devstral's established full-model parity contract remains exact.

The timing-free `EXL3_TP_FUSED_AR_NORM=0` diagnostic restores exact logits and cache state on the unchanged r2 binary. It also identifies a separate validator issue: stock block traces previously hashed the residual before its deferred MLP contribution was applied. The observer now queues that trace until the successor reaches attention, after normal input normalization consumes the pending update. It does not flush state, insert collectives or change execution. Pending observations must be drained, and no equality assertion is removed. With that observer, the diagnostic passes all four B1-4 parity cases (`gates/devstral-two-trace-diagnostic`); the flag remains diagnostic-only and is not a shipping workaround.

The correction preserves the upstream fused collective and adds an optional canonical FP32-residual normalization reduction within the same kernel launch. Only TP norms belonging to the existing Devstral native registration select it, in both stock and native-enabled configurations. Other architectures retain the upstream default specialization. The optional argument preserves the existing extension call signature. The isolated r3 build passes 36 focused tests and six subtests, including exact residual/normalization equality at the actual hidden width, irregular warp partitions and row-group reuse. One initial failure was a manually constructed test block missing constructor-provided norm fields; supplying those fields resolves it without changing assertions or production behavior.

Normal-setting r3 single-GPU and TP2 gates now pass B1-4 exact parity and native-active generation. TP2 prefill/decode logits, residual traces, cache state and rank identity are all exact, resolving the original failure without disabling fusion. Effective environments contain no fused-normalization diagnostic override. TP3 also passes B1-4 rank identity, exact local-stage oracles, the unchanged stock-repeat envelope and native-active generation. Its complete stock/native outputs retain the established mixed-GPU non-bit-exact qualification. `model-summary-r3.json` records the completed gates.

Normal gate timings show no Devstral slowdown requiring investigation: single-GPU stock/native medians are 15.45/15.50 tok/s versus 15.02/15.03 historically; TP2 is 27.22/26.88 versus 26.23/26.23. Recorded checkpoint metadata, allocation, layout and gate arguments match (`model-incidental-comparison-r3.json`), with the historical environment qualification already described above. These are incidental three-sample observations, not a new benchmark campaign.

Qwen TP2 with 8-bit cache passes B1-4 exact parity, rank identity and generation. Its short generator checks accept/reject 10/14, 20/28, 30/42 and 40/56 drafts, identically in stock/native. B1 executes native MTP; B2-4 retain the existing speculative fallback. Each 128-token timing pair accepts/rejects 81/107 drafts (47 verification rounds), with median stock/native throughput 60.46/64.47 tok/s. This cache configuration and acceptance history are recorded separately from the ordinary-cache or 65K references.

Devstral single-GPU with 4-bit cache also passes B1-4 exact parity and native-active generation.

### Nemotron component and environment checks

The r3 Nemotron component gate passes 240 exact MoE comparisons, six recurrent-state/cache checks, allocation-workspace checks, and real unload/reload with arena release and repeat-exact paired generation. Nine paired cohorts retain exact tokens, logits hashes, cache/state histories, shapes and acceptance. Native MoE dispatch appears at the established R=12/16 shapes; B1, plain decoding and capped-row controls remain intentionally outside that specialization. MTP3 accepted/rejected totals are 89/19, 267/57 and 356/76 for identical-prompt B1/B3/B4; independent-prompt B1/B3/B4 are 89/19, 267/63 and 358/77. The B4 capped-row control is 242/24, and the reload B3 repeat is 267/63.

An environment audit finds that this legacy component harness overrides `EXL3_NATIVE_PLAN=0` and selects its own private tuning cache internally, despite the outer launch environment. Native MoE is selected explicitly per cohort and its dispatch counters prove execution, so these initial component results remain valid; they are not presented as normal `EXL3_NATIVE_PLAN=1` verification. The staged v1.7.2 adapter preserves/asserts the requested setting, records the effective child environment and actual tuning-cache path, and keeps every oracle unchanged.

The corrected-environment rerun passes in 107.33 seconds before installation: all 240 component comparisons, six state/cache checks, workspace checks and nine paired cohorts, including real unload/reload and arena release. Its in-process record confirms native-plan mode and every required environment setting. Current B1 same/independent MTP acceptance is 90/15; B3 same/independent is 267/57 and 267/63; B4 same/independent is 356/76 and 358/77. The capped-row control is 240/26, and B3 reload is 267/63. All paired tokens, logits, state, shapes and acceptance remain exact, with native R12/R16 dispatch observed where eligible (`nemotron-normal-summary-r3.json`). The changed B1/capped-control trajectories are kept separate from the initial environment's observations. The installed TabbyAPI Nemotron audit also explicitly uses native-plan mode.

`regression-summary-r3-targeted.json` reconciles the r2 full suite with both r3 focused attempts: **8,340 passed, 564 skipped, 8,904 unique collected cases**, with no missing cases, unresolved failures or unmapped XML cases. Four new cases cover the canonical primitive, registration policy and trace observer. This is r2 broad-suite plus r3 targeted evidence, not a claim that the entire broad suite was rerun on r3.

### HY4 tensor-parallel verification

Both r3 TP2 and TP3 lifecycle gates pass batch transitions and cache equality, prefill cancellation/resume, decode cancellation, eviction pressure/retry, shared-prefix replacement and unload/reload. The existing HY4 DFly TP restriction is verified explicitly rather than counted as supported speculative coverage.

Both topologies also pass all unchanged deep numerical oracles. Each of the repeated-stock, stock/native and repeated-native comparisons requires 32 exact logits/greedy results, 168 exact block-stage observations for every rank-pair combination, matching previous-token history and 108 identical cache hashes with equal replicas. All 42 blocks per rank use `NativeCapturedBlock`; each rank records 2,688 native block executions and 5,376 graph replays. Evidence is under `gates/hy4-oracles-tp{2,3}-r3/.../verified.json`. These checks support the adopted upstream metadata fixes and retained ownership/FP32 reduction boundaries.

### HY4 single-GPU speculative and long-context verification

All eight short-context stock/native pairs pass: ordinary and DFly B1/B2/B3 audited cohorts plus their 512-token-per-request cohorts. Tokens and acceptance match exactly; the audited pairs also match logits and all 108 cache hashes. These are 16 cohorts containing 28 individual requests. Short DFly accepted/rejected totals for B1/B2/B3 are **312/688**, **691/974** and **1,031/1,494**. The separate audited 8K DFly B2/B3 pairs also pass, with **164/296** and **245/450** accepted/rejected drafts.

Short ordinary native decode is 63.74 tok/s. Native whole-cohort throughput, including prefill, is 62.83 tok/s ordinary and 81.34/114.90/108.98 for DFly B1/B2/B3, versus saved v1.7.0 medians 61.03 and 87.83/103.13/97.68. Prompts and execution settings match, apart from historical repeat/warm-label bookkeeping. B1's nominal decline accompanies 200 verification rounds versus 167 because acceptance changes; approximate native round time improves from 34.07 to 30.79 ms. B2/B3 approximate round costs are 49.16/71.04 versus 55.84/73.35 ms. These are one normal verification sample per arm versus historical medians, with changing trajectories and batch membership, not fixed-token kernel comparisons. No additional HY4 benchmark is warranted by these observations (`hy4-short-incidental-comparison-r3.json`).

All three ordinary long-context pairs pass: the 128K warmup, 131,072-token/512-generated-token gate, and 8,192-token/512-generated-token gate, using the established 134,144-token cache. Native decode is **36.61 tok/s at 128K** and **48.11 at 8K**, versus the latest matched saved 33.49/44.25. Whole-request times are 52.16/12.95 seconds versus 53.15/13.84. Prompts match; cross-release generated trajectories differ, while each current stock/native pair is exact. These remain single observations (`hy4-long-incidental-comparison-r3.json`).

Read-only activity checks additionally verify native execution for every target step: all 42 blocks advance by two graph replays per token throughout the long-context runs, while stock arms advance none. The short ordinary/DFly runs also account for every step using each plan's actual two-graph region or three-graph identity-HC contract. No long-context fallback is concealed by cumulative warmup counters (`hy4-long-activity-r3.json`, `hy4-short-activity-r3.json`). All four Engram tables remain `trellis_disk` with recorded prefetch activity, `EXL3_NGRAM_STREAM=1`, `EXL3_WDDM_MEMORY=1` and the required device order.

### GLM fixed and dynamic MTP

The r3 TP2 gate completes eight requests: exact stock/native pairs for short and 64,504-token prompts, with fixed three-draft and dynamic maximum-five-draft MTP. Each request generates 128 tokens. Tokens, accepted/rejected drafts, per-round draft statistics and initial calibrator state match within each pair. Native block execution increases only in native arms; profiling, tracing and telemetry are disabled. The required visibility, WDDM, native-plan, reducer-thread and Engram settings are recorded, with logical GPUs 0/1 participating.

| Context / MTP | Accepted / rejected | Verification rounds | Stock / native decode tok/s |
| --- | ---: | ---: | ---: |
| Short / fixed 3 | 77 / 76 | 51 | 42.35 / 77.28 |
| Short / dynamic max 5 | 79 / 132 | 49 | 22.39 / 78.37 |
| 65K / fixed 3 | 88 / 32 | 40 | 14.56 / 95.31 |
| 65K / dynamic max 5 | 94 / 76 | 34 | 23.51 / 110.43 |

These are single ordinary verification observations, including their actual warmup/tuning conditions, not matched steady-state performance controls. The raw-decode decline recorded earlier remains unresolved; MTP acceptance and these headline rates do not explain it. `glm-mtp-summary-r3.json` hashes the source observations and records execution deltas. The user-authorized investigation, including possible reuse of HY4 IR work, will start on `native-ir-v172-glm-performance` only after wheel/TabbyAPI verification. No performance implementation changes belong on this integration branch.

### Qwen long-context MTP

The r3 TP2 fixed-four MTP gate passes both short and 64,504-token stock/native pairs, generating 128 tokens per request. Tokens, acceptance and complete per-round draft histories are exact. Accepted/rejected totals are **86/82** for short context (42 verification rounds) and **95/37** at 65K (33 rounds). Native execution deltas are 4,032 and 3,168 block executions, versus zero in stock arms. No profiling, tracing or telemetry is enabled.

Incidental stock/native decode is 17.07/63.17 tok/s short and 16.13/81.20 at 65K. First-use compilation is visible in these requests, including 8.42 seconds of short stock prefill versus 0.22 native; these are not matched warmed comparisons to the historical 102-104 tok/s reference. The separately recorded raw-decode decline still requires its planned matched controls. `qwen-mtp-summary-r3.json` records source hashes, acceptance and execution deltas.

### DeepSeek V4.1 fixed and dynamic MTP

The established 2.1bpw model passes both 64-token stock/native pairs with `EXL3_WDDM_MEMORY=1`, `EXL3_NATIVE_DSV41_PROJECTIONS=1`, the required three-device visibility and FP16 disk-streamed Engram tables. Tokens, acceptance and per-round draft histories are exact. Fixed maximum-three drafting accepts/rejects **38/11** drafts over 24 rounds; dynamic maximum-five accepts/rejects **39/12** over 22 rounds. Confidence filtering produces the recorded shorter verification windows.

Native target/draft graph replay deltas are 2,080/156 for fixed and 1,760/150 for dynamic; both are zero in stock arms. Thus native MTP executes in both target and draft, beyond successful loading. Incidental stock/native decode is 5.09/33.11 tok/s fixed and 28.10/34.93 dynamic. The first stock request includes first-use compilation, and the old 27.34/21.85 reference uses the unavailable 1.68bpw quantization. These are correctness-run observations, not warmed performance comparisons. `ds41-mtp-summary-r3.json` records effective settings, streaming modes, acceptance, execution deltas and source hashes. The earlier 1,720 real-weight eager/graph hyperconnection checks provide separate primitive evidence; model-level CPU expert offload remains unverified for the documented fixture limitation.

### Wheel installation

The r3 wheel is installed into `D:\tabbyAPI\venv` using `--no-index --no-deps --force-reinstall`. `installation-r3/result.json` verifies all 705 installed source hashes, the extension hash, version, actual import locations, Python 3.13.12, Torch 2.9.0+cu128, CUDA 12.8 and enabled native-plan mode. The complete non-ExLlamaV3 dependency inventory is unchanged. The preserved v1.7.0 rollback wheel remains intact.

The installed CPU gate passes **45 tests**, with **nine explicit missing-fixture skips**, in 92.36 seconds. One requires the unconfigured `moe-hybrid` model; eight require the unavailable `lfm2.5-8b-a1b/exl3` ladder checkpoint. `installed-cpu-kernels-r3/summary.json` records every skipped identity and reason. These repeat existing regression identities and are not added to the unique regression total. Actual HTTP inference verification also completes, as detailed below; installation alone is not used as a completion claim.

### Installed TabbyAPI verification

HY4 single-GPU, TP2 and TP3 each pass 18 actual HTTP requests and 4,224 generated tokens: **54 requests and 12,672 tokens in total**. Coverage includes warmup, 512-token ordinary generation, synchronized concurrent B2/B3 generation, an 8,492-token prompt and completed SSE responses. Stock/native token IDs match in every pair, including mixed-GPU TP3; synchronized batches preserve prompt-slot mapping and schedules. Every status snapshot identifies the installed package and final extension hash. All four Engram tables remain disk-streamed, required environment settings are explicit, persistent configuration/authentication hashes are unchanged, and all servers exit normally.

Saved-counter audits prove native activity in all 42 single-GPU blocks, all 84 TP2 rank-local blocks and all 126 TP3 rank-local blocks for each native request, including the long prompt and SSE; stock arms have no native activity. Single-GPU ordinary/long generation records exactly 1,024/256 graph replays per block, and both TP configurations record exactly 512/128 native block executions per rank. `util/summarize_v172_http.py` audits the saved records without issuing additional requests.

Incidental native B1/B2/B3 aggregate decode is **52.85/89.34/124.43 tok/s** single-GPU, **32.41/60.47/90.65** TP2 and **31.83/61.00/91.31** TP3, versus prior API observations **52.97/83.75/117.36**, **32.12/61.94/91.11** and **31.71/60.95/92.09**. These retain the established API metric `(generated tokens - 1) / generation time`; launch arguments, prompts and output lengths match (`http-incidental-comparison-r3.json`). Single-GPU long-prompt decode is 35.46 versus 37.10 tok/s in a single short 128-token observation; the separate sustained 8K/128K engine gates improve. No additional HY4 performance campaign is indicated. HY4 HTTP drafting remains disabled under the existing backend limitation; attached DFly correctness and acceptance are verified by the engine gates above.

The installed Nemotron MTP audit passes eight B1-4 cohorts: **20 requests and 2,560 generated tokens**, following a separately retained warmup of the same size. It records **120 exact same-input native MoE oracles**, native R12/R16 dispatch, stable tuning-cache hashes during the final pass and successful default-stream checks. The actual process reports native-plan mode, the required environment, installed package paths and the final extension hash. Persistent configuration/authentication hashes are unchanged, and shutdown is clean.

| Nemotron API batch | Stock accepted / rejected | Native accepted / rejected |
| --- | ---: | ---: |
| 1 | 92 / 16 | 92 / 16 |
| 2 | 179 / 52 | 179 / 52 |
| 3 | 270 / 72 | 271 / 68 |
| 4 | 362 / 88 | 364 / 80 |

B1/B2 completion text is exact. The independent B3/B4 HTTP cohorts differ in completion text after their admission/shape/input histories diverge; there are zero aligned-prefix logit mismatches. This retains the established qualification in `doc/nemotron_wheel_validation.md`: independently scheduled requests are not full-sequence bit-exact oracles. The unchanged aligned-trace audit is applied to the saved final cohorts, while the fixed-schedule engine pairs above remain exact. `http-nemotron-mtp/summary.json` records this distinction, all acceptance totals and the two phases. API audit timings are not presented as performance benchmarks.

Including the Nemotron warmup, installed validation completes **94 API requests and 17,792 generated tokens**. All seven jobs in `installation-http-run-r3` pass. No server remains running from these gates.

## Remaining issues

The merge, required available regression/model gates, final wheel installation, installed CPU tests and actual TabbyAPI validation are complete. The original development branch and all preserved files remain unchanged. The integration reduces redundant shared-code fixes while retaining native-specific ownership, precision, synchronization and graph boundaries. No dependency upgrade, tolerance reduction, feature-disable workaround, push or merge back is performed.

Remaining qualifications and work:

- Raw-decode observations for GLM, Qwen TP2 and DeepSeek V4 TP2 are below saved historical results. Historical reducer/tuning settings are incompletely recorded, so the cause and matched magnitude remain unverified. The user requests investigating after merge verification, on `native-ir-v172-glm-performance`; no performance implementation is included in this branch. The prepared bounded controls and possible reuse of HY4 IR work belong to that follow-up.
- All 564 regression skips have recorded identities/reasons. Missing MiMo/Laguna weights, LFM2.5 fixtures, unconfigured model registry entries, platform-only cases and the listed shape/capability limits prevent those particular end-to-end checks. Historical DeepSeek V4.1 1.68bpw weights are unavailable; current 2.1bpw evidence is not substituted as a matched historical benchmark.
- DeepSeek V4.1 model-level CPU expert offload has no established validated fixture in the recovered suite and remains unverified. Available CPU kernels, dispatch, real-weight hyperconnection and native MTP paths pass.
- Mixed-GPU TP3 qualifications for GLM/Qwen/DeepSeek/Gemma/Devstral remain explicit; HY4 deep numerical oracles and HTTP tokens are exact. Existing Qwen batched-MTP fallback, HY4 TP DFly rejection and HY4 Tabby attached-DFly limitation remain unchanged. Nemotron independent HTTP scheduling qualifications are documented above; fixed-schedule engine parity passes.
- Optional Windows Clang compilation is unverified because clang-cl is absent. The existing MSVC toolchain builds successfully and installed CPU kernels pass.

**Final integration status: PARTIAL.** Merge reconciliation and correctness/build/installation/API verification are complete, with no unresolved failures in the available required gates. Performance sign-off remains open for the explicitly separate investigation; comparable HY4/Devstral results do not resolve the GLM/Qwen/DeepSeek raw-decode observations. The integration branch is preserved for review, and neither it nor the original development branch is advanced by the forthcoming performance work.
