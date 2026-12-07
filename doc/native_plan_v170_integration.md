# ExLlamaV3 v1.7.0 native IR integration

Status: **CONDITIONAL PASS**, completed 2026-12-07 within the revised scope.
The applicable regression and actual-model checks pass, the verified wheel is
installed, and TabbyAPI single/TP2/TP3 validation passes. No unresolved material
correctness or build regression was found. Unavailable hardware/checkpoints,
existing capability limits and intentionally omitted coverage are listed below.

## Revised completion scope

The user discontinued exhaustive comparative performance benchmarking after
the completed regression and model checks. All completed results are preserved.
No completed campaign was restarted after that revision. Completion work was
bounded correctness, verified wheel installation, TabbyAPI validation,
documentation and the commit.
Only a substantial suspected performance regression warrants further profiling.

**Omitted, not completed:** the remaining GLM one-thread TP2/TP3 release
comparisons, sustained DeepSeek V4.1 and Qwen single/TP2 comparisons, dedicated
CPU-offload performance benchmarks, sustained HY4 TP2/TP3 comparisons, and the
prepared FP16-prefill speculative-acceptance diagnostic. Manifests are retained
for provenance; their existence does not indicate execution or passing results.
The one-thread GLM TP2 baseline finished, but its candidate run was interrupted.
`run5-interrupted.json`, `run5-stop-provenance.json` and
`engine-campaign-run5/results-before-scope-revision.json` record the stop.
`scope-revision.json` records the reduced remaining correctness requests.

The new model-level CPU-offload check was also omitted before execution: the
prior DeepSeek investigation explicitly had no known-good local offload model
configuration (`doc/deepseek_v41_ir_investigation.md`, lines 41–42). It was
additional coverage, not an established model regression. Existing CPU kernel,
packing, dispatch and worker tests passed; end-to-end CPU-offloaded generation
is unverified and is not counted as preserved by a model-level oracle.

Completed timings below remain the performance evidence. Short verification
timings are compared only where checkpoint, topology and measurement conditions
are comparable; there is no matched historical V4.1 2.1bpw baseline for the final
functional checks. Existing completed controls found no substantial native
execution slowdown requiring another benchmark campaign.

## Provenance and constraints

- Original branch: `native-ir/hy4-flash-tp`.
- Original HEAD: `d24983292ebe86870b6568675d1f6d58b6baef54`.
- Actual previous integrated upstream: v1.6.8,
  `b1adc573f4bd0a64d440de05f3122d172334e348` (merge base with master).
- Release tag v1.7.0: `56e52987512477e61531ea52b9faaf2b885b0f8f`.
- Local master: `1a572759cac402190a9a2b4e0d2cd0bed08c0896`, the release
  plus its Windows cuBLASLt link correction. This is the integration target.
- Integration branch: `integration/v1.7.0-native-ir-tp-moe`, following previous integrations.
- Integration merge commit: `9fd61bae3ba50eb040ebb69706a4e1baae5db50a`.
  Its parents are the original native IR HEAD and the unchanged local master
  recorded above. A documentation-only follow-up records this resulting SHA;
  `final-integration-receipt.json` retains final commit and validation provenance.
- No fetch, pull, push, remote change, master modification or merge back.
- Original tracked tree was clean; preserve all preexisting untracked files.
- Corrected prompt requires `CUDA_VISIBLE_DEVICES=2,1,0`. An initial read-only
  environment probe used the superseded `2,0,1`. The final legacy GLM correctness
  check uses that ordering as an explicit controlled-test exception; deployment
  and the other validation retain `2,1,0`.
- Evidence root: `native-results/v1.7.0-integration`, separate from all historical results.

## Initial source audit and integration plan

The authoritative comparison is `git diff b1adc573 master`: 57 files, including
the intervening v1.6.9 changes. The installed environment is Python 3.13.12,
Torch 2.9.0+cu128 and CUDA 12.8. No dependency changes are planned.

| Upstream area | Contract and overlap | Integration/validation plan |
| --- | --- | --- |
| INT8 dense prefill, fused activation/Hadamard, sliced reconstruction | Default CUDA SM80+ path for eligible mul1 weights, K <= 5; new extension bindings and cuBLASLt dependency. Changes arithmetic and scratch allocation. | Rebuild in a fresh directory. Run upstream kernel tests and dense-model parity/performance. Native plans delegate large prefill to shared modules, so inherited benefits must be measured there. Keep decode-native boundaries intact. |
| Wider decode/graph batches | C++ capacity rises from 8 to 32; backend policy remains 8 on ROCm. Attention/GDN remain bounded to 128 rows and q_len <= 16. MoE capacity also limited by 256 routing slots. | Audit native guards against policy/capacity distinction. Preserve existing supported IR shapes rather than widening without parity proof. Test wider stock batches and native fallback. |
| GEMM/GEMV/autotuning | New shapes, K5/K6 unpacking, independent 80/96/112/128-row tuning, version bump and per-device shared-memory attribute caching. | Preserve variable-width MGEMM fix. Fresh tuning caches for matched controls; test both SM89 and SM120. |
| Qwen4 release variants | MoE variants subclass existing Qwen4Exp implementation; dense variant substitutes GatedMLP and has no PLE. New config defaults, indexed_attention alias, optional vision deepstack and token IDs. | Audit inherited registration and explicit MTP architecture guard. Exercise synthetic configs and supported structural guards; no new checkpoint downloads. Dense native support is not implied by inheritance. |
| Deferred residual prefill | Layer-split sections now defer only to the next block within the same section/device and flush at section end. | Check native entry flush and residual lifetime; preserve upstream stock behavior and section-boundary coverage. |
| Generator page-hash collision | A generated page can complete another job's pending prefill page; pipeline flush precedes copy to target/draft caches. | Run generator scheduling, cancellation, cache and speculative regressions. |
| Inkling2 disk cache | Instanced recurrent layer names gain instance suffix; duplicate keys rejected and incomplete old cache files rejected. | Preserve Windows file-close/process-handle fixes. Run disk/recurrent cache tests; unavailable actual Inkling2 checkpoint is a limitation. |
| CPU MoE | Histogram decay applied during promote-on-miss. | Keep native Nemotron assignment and DSV4.1 guards isolated. Run CPU offload tests and actual model controls. |
| QSA/FLA/ROCm | QSA non-power-of-two passthrough lanes, Triton FLA updates, backend-specific dense/decode fixes. | GPU QSA/recurrent tests; ROCm hardware validation unavailable on this NVIDIA machine. |

Expected textual conflict: version metadata; other shared files require semantic
review even if Git merges them automatically. Existing native graph identifiers,
ABI extensions, Windows stdio bootstrap, OpenMP worker policy and HY4 ownership,
padding, Engram and TP exports must remain intact.

Existing architecture contracts are documented by the v1.6.8 report, IR v2/TP
designs, HY4 native execution and TP research reports, DSV4.1 projection report,
and the established regression utilities. HY4 DFly2 is supported for the existing
single-device target; HY4 TP deliberately rejects DFly attachment. This existing
unsupported combination must not be reported as a regression or a passing test.

### Validation sequence

1. Snapshot branch refs, untracked hashes, installed package/extension and source
   correspondence. Discover local checkpoint names and retain exact quantizations.
2. Before merging, run representative native/kernel correctness and fresh matched
   stock/native/graph controls, including GLM TP2 MTP, Qwen and HY4 DFly2.
3. Merge local master on dedicated branch, review conflicts and semantic changes.
4. Build isolated SM89/SM120 extension with CUDA 12.8/MSVC, then verify package and
   binary origins. Never validate new Python against an old extension.
5. Run complete applicable pytest suite, slow tests and established actual-model
   SG/TP2/TP3 gates; fix root causes without loosening tolerances.
6. Original plan, subsequently curtailed by the user: repeat matched performance controls sequentially on idle GPUs. Include long
   contexts, concurrency, fixed/dynamic MTP, HY4 DFly rejection/state rollback,
   DSV4.1 offload and Nemotron recurrent state. Record acceptance and native counters.
7. Run final regression and TabbyAPI HTTP/lifecycle checks with explicit package
   provenance. Preserve persistent Tabby configuration/authentication.
8. Record exact outcomes, unrun/unsupported coverage, performance and memory;
   commit only integration files and leave primary branch/master unchanged.

## Results

Results distinguish completed validation from interrupted or omitted work.
Historical results are reference only and are not current validation.

### Baseline provenance and harness audit

The premerge focused suite completed with **2,819 passed, 6 skipped and 305
subtests passed** in 533.38 seconds (`baseline-gates/installed-regression.xml`).
This is baseline evidence, not a post-integration result.

The installed `.hy4.2` extension SHA256 is
`ad39ea1357d06d97b48b88710ee34cf09a62de3e8624d7a87b8aa0eee43a8b0e`,
matching the final HY4 TP wheel proof. Snapshot verification initially rejected
12 bytewise source mismatches; investigation established that all 12 are solely
CRLF/LF conversion at checkout. `premerge/line-ending-proof.json` records the
text comparisons. This is not an arithmetic/source change or a stale binary.

The required mask maps logical 0 and 1 to 96 GB RTX PRO 6000 Blackwell GPUs,
and logical 2 to a 48 GB RTX 4090 D. UUIDs are in `premerge/inputs.json`.

The inherited HY4 shared runner retains all three visible devices but does not
select explicit participants for its historical `*-two` and GLM benchmark
labels. Current results from that runner must be labeled by actual active rank
diagnostics, not the job name. The new `validate_v170_runtime.py` supplies
explicit TP2/TP3 participants while retaining the full required visibility mask.

Locally available model directories are GLM 5.3 3.05bpw, Qwen3.8 4bpw,
Nemotron3.5 4.23bpw, DeepSeek V4 3.04bpw, DeepSeek V4.1 2.1bpw,
Gemma4 31B 6bpw, Devstral2 123B 4bpw and HY4 Flash 4bpw. The V4.1
1.68bpw checkpoint embedded in some old utilities is absent; new 2.1bpw
measurements must be explicitly identified and never compared as equivalent.

Further semantic audit: HY4 captured regions previously classified rows >8 as
the deterministic wide-MoE path. Upstream now selects BC decode up to its
per-module routing-slot cap (at most 32). Existing captures call the shared
module forward and retain BC handles, so the execution path will change even
without a conflict. Native eager dense submission also uses `MAX_BSZN` from
the rebuilt headers. HY4 B2/B3 DFly verification and allocation ownership must
therefore be rechecked explicitly; preserving a literal threshold is not proof
of preserving the old execution contract.

Nemotron's 22 routed experts cap the enlarged BC path at floor(256/22)=11
rows, so the existing native assignment R12/R16 domain remains above it.
This is an important difference from HY4's small-top-k path; the batch expansion
does not by itself supersede Nemotron assignment.

### Merge and compatibility changes

Merged local master with `git merge --no-commit --no-ff master` after the
baseline suite and representative measured GLM samples. The sole textual
conflict was `version.py`; resolved to
`1.7.0+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.2`.
All conflicts are resolved; the completed release validation is recorded below.

Reviewed the auto-merged Qwen constructor ownership hook, native bindings,
RMSNorm graph input patching, Windows disk-cache fixes, job instrumentation,
WDDM accounting and native MoE/HY4 latent hooks against both parents.
The release MoE Qwen4 names now share the existing native MTP architecture
allowlist. Attachment identity, one-layer head, device placement, query/batch,
state export and rollback-history checks remain unchanged. Dense variants
remain outside that single-device fused MoE MTP contract. Their inherited TP
GR plan still delegates sublayers to upstream code and requires structural
validation; this is not evidence for an actual release checkpoint.

### Build and initial validation history

The baseline GLM TP3 control completed three samples at 1,024 generated tokens:
stock 67.532/67.402/69.604 tok/s, native eager 82.266/78.676/78.397,
and native graphs 87.423/83.019/83.270. The full 128/1,024-token samples,
acceptance, prefill and memory records are in `baseline-gates/glm-bench`.

Qwen TP3 completed B1--4 parity and generation gates. Its MTP generator
correctly reports native activity at B1 and the established fallback at B2--4.
Five measured stock samples were 72.792/69.193/72.119/72.173/71.043 tok/s;
native samples were 73.803/73.897/76.803/74.389/72.766. These are current
pre-integration controls, not candidate results.

All five initial baseline gates completed successfully: focused regression,
GLM TP3 benchmark, Qwen TP3 repeat/parity, Nemotron correctness/reload, and
Nemotron 0/4K/16K B1/B3/B4 paired benchmarks. The final 16K B4 stock samples
were 187.36/187.11/189.56 aggregate tok/s; native samples were
221.09/219.41/224.15. Full token, acceptance and memory records are retained.

The candidate build started after these baseline gates; its output is isolated
under `package/build`. No dependencies have changed. The test wrapper includes
MSVC for upstream tests that JIT-compile their own probes, preserves the requested
CUDA mask and verifies selected Python/extension origins before running gates.
`package/build-inputs.json` records every production source hash before the
210-unit compilation. Completion verified those hashes remained unchanged and
recorded the rebuilt extension hash in `build-proof.json`.

The fresh SM89/SM120 build completed successfully in 903.52 seconds. Its
extension SHA256 is `9da593e2d72143f32f1e485ffd027dfa99acc519cd91dfdd2d44d6bd17dfd776`.
The import probe verified the version, Python package and extension all resolve
to `package/build/lib.win-amd64-cpython-313`. The first focused run passed
**62 tests** (18 new release-boundary tests plus 44 upstream INT8 tests) on
Blackwell; the same **44 INT8 tests** passed on Ada. No production fix or
tolerance change was needed for these tests. Completed broader/model validation follows below.

The extended variable-width MGEMM oracle passed **390 cases per GPU** on all
three logical devices (1,170 total): shapes 1--9 and auto-selection, including
the new 80/96/112/128/144-row cases, prior-output independence and column-slice
boundaries. Actual DeepSeek V4.1 2.1bpw weights passed **215 specializations,
860 exact cases** in each of eager and graph mode, including target and MTP
sites. These results are in `candidate-kernels/passed.json` and per-gate JSON.

The first full-suite attempt (`candidate-suite`) stopped at collection because
`test_openmp_policy.py` loads its subject by a checkout-relative filename;
the isolated harness intentionally contains no shadow production package.
The staged test now resolves that filename inside the explicitly selected
candidate. Its assertions are unchanged. The second attempt
(`candidate-suite-r2`) collected **8,709 tests**; its outcomes and subsequent
fixes are recorded below. This was a
harness packaging issue, not an OpenMP implementation failure.

A wheel candidate was packaged without installation while correctness tests
ran. Every source payload and the extension matched `build-proof.json`; wheel
metadata has the expected version and `cp313-cp313-win_amd64` tag. Its SHA256 is
`cbcc4d12ce975f835b084efa1cf97d28471e41b8cfbf24becad13b35dfcddf7e`.
The previous `.hy4.2` wheel was copied into `wheel-candidate/rollback`, retaining
SHA256 `44cb12ef3353d593ef8b23e4376c672cb90ac5f8c3527642c1074875dd4c0d95`.
This first artifact was superseded by the corrected wheel below and was never installed.

### Regression investigation and final suite coverage

The broad `candidate-suite-r2` run completed in 3,267.03 seconds with **8,112
passed, 590 skipped, 318 subtests passed and seven failures**. Four are the
previously documented unittest warning-registry/Transformers lazy optional
`torchvision` import failure. They require fresh-process reruns with unchanged
warning assertions. Two grouped-MoE tests use a `SimpleNamespace` that lacks
upstream's new `_bszn_max()` method. The fixture now uses an uninitialized real
`BlockSparseMLP` with the same explicit fields, adding its actual top-k of one;
the exactly-once accumulation assertions are unchanged.

The remaining failure is MLA NoPE width 128: decode/prefill relative maximum
error 0.02316265 exceeds the existing 0.02 bound. Graph/dispatch decode passed.
`investigate_v170_mla.py` reuses that unchanged test with recorded random seeds
and explicit FP16/INT8 prefill modes against the preserved baseline and candidate.
This initial failure triggered the controlled investigation below; it was not
counted as passing or addressed by adjusting the tolerance.

Subsequent controls isolated the MLA failure to inherited INT8 prefill
quantization. Eight recorded seeds passed on the preserved v1.6.8 payload;
candidate FP16 reconstruction produced the same errors (0.7156--1.0052%).
Both INT8 implementations produced identical errors and failed four of eight
seeds (1.6794--2.4860%). A process-local affine codebook-offset correction did
not resolve it and was rejected. Selectively restoring FP16 only for query or
output projections also left failures. K/V-only FP16 passed the first eight
seeds but failed seed 57 in a 64-seed check, so that narrower policy was rejected.

Keeping both query and latent K/V projections at FP16 reconstruction precision
passed all 64 seeds. The implemented shared MLA boundary passes a local
`int8_prefill=False` policy only to those input projections; it does not mutate
the caller's parameters. Output projections and feed-forward layers retain the
upstream INT8 path. `LinearEXL3` supports this per-operation policy in both
ordinary and fused eligibility checks. The existing 2% MLA tolerance is intact.
Four seeded regression cases additionally assert that Q/KV use FP16 while O
remains INT8. The targeted run passed **32 fixture/policy tests plus 13 subtests,
six MLA tests, and 62 release/INT8 contracts** (`candidate-fixes`).

The corrected Python payload is `package-r2/lib.win-amd64-cpython-313`.
`package-r2/build-proof.json` verifies every C++/CUDA source and extension byte
is unchanged from the fresh build and records the two Python changes. The first
candidate and wheel remain preserved as superseded evidence. The complete final
suite in `candidate-suite-final` used a cloned correctness-only compiler/tuning
cache; performance runs use fresh private caches.
The corrected wheel in `wheel-candidate-r2` has SHA256
`55898964e7a71eb4ec05159f766d1fdd70c9b26bd5e8a58c4c2142adc796b9af`;
all source payloads and extension bytes were checked against the corrected
proof. This corrected wheel is now installed, with all 690 source payloads and
the extension verified (`installed-proof.json`). The original candidate wheel hash above is
retained only as superseded diagnostic provenance.

The complete corrected run finished in **1,279.22 seconds**: **8,119 passed,
590 skipped, 318 subtests passed and four failures**, all the known optional
`torchvision` warning-registry issue. Both original MLA cases, all four new
precision-boundary cases and both grouped-MoE cases passed in the full run.
The subsequent `candidate-tail` queue reruns warning-policy cases in a fresh
process, validates MLA on Ada, then runs slow, actual-Qwen cancellation and
isolated timeout checks; its completed results follow.

The tail queue passed: 32 fixture/policy cases and 13 subtests; six MLA cases
on Ada; eight opt-in slow cases (235 skipped, 8,470 deselected); the actual
Qwen cancellation/checkpoint test in 194.05 seconds; and the isolated timeout
case in 61.31 seconds. Including the Windows CPU run below, per-node accounting
now covers all **8,713 cases: 8,177 passed, 536 skipped, zero unresolved failures
and zero unrun cases**. `coverage-summary-cpu.json` retains the outcome history and SHA256 of every input
log/XML. This is consolidated final coverage, not a claim that the uninterrupted
broad run avoided the four environment-specific warning-registry failures.

The final skip audit found 54 cases reporting missing AVX2 because upstream's
test helper reads only `/proc/cpuinfo`. On Windows the helper now queries the
existing native CPU dispatch probe, without executing a kernel or initializing
CUDA. The dedicated `cpu-flags` run completed in 95.64 seconds: **45 passed,
nine skipped, 8,659 deselected**. Those nine require missing model fixtures
(including the eight-rate LFM mul1 ladder); none remains skipped for AVX2.
The passing cases exercise CPU ISA tiers, packed-layout repacking/replacement,
worker execution, half rates and wide-row combinations. Other skips include unavailable
registry checkpoints/HF references, Linux-only facilities, Windows processor
group affinity limits and redundant/inapplicable kernel parameterizations.
`skip-reasons-cpu.json` records each remaining skipped node and its actual reason;
an absent registry fixture is not counted as a model correctness pass.

The serial engine campaign began as `engine-campaign-run1`, starting with
preserved-baseline HY4 ordinary/DFly controls. Only results with completed saved
oracles are counted below; the remaining performance queue was discontinued.
These additional baseline measurements occur after the Git merge but execute
the complete preserved pre-integration Python package and extension. They do
not mix new Python with an old binary. The initial GLM/Qwen/Nemotron controls
above were completed before the candidate build; historical figures are not
substituted for these matched measurements.

### HY4 short-context matched results

Both releases passed all **20 stock/native pairs**, including ordinary and
DFly B1/B2/B3 audits, warmups and three measured 512-token pairs per workload.
Within each release, generated tokens and acceptance are exact; audited logits
and all 108 cache hashes are exact, with all 42 native blocks active.

Median cohort throughput below includes prefill and completion of every request
(tokens/s); it is not the sum of independently timed per-request rates.

| Workload | Previous stock | Previous native | v1.7.0 stock | v1.7.0 native | Native change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary B1 | 24.978 | 58.160 | 25.680 | 61.029 | +4.93% |
| DFly B1 | 39.710 | 72.765 | 48.371 | 87.828 | +20.70% |
| DFly B2 | 53.089 | 84.650 | 76.408 | 103.126 | +21.83% |
| DFly B3 | 64.182 | 94.091 | 71.109 | 97.677 | +3.81% |

Cross-release generated tokens differ in all four workloads, and DFly acceptance
also differs. These are matched workload outcomes, not isolated kernel speedups.
In B1, the longest request's verification count drops from 201 to 167 while
approximate native time per round is nearly unchanged (34.34 to 34.07 ms): most
of its throughput gain comes from acceptance. B2 changes from 187 to 173 rounds
and approximately 63.27 to 55.84 ms/round; B3 changes from 207 to 209 rounds and
76.94 to 73.35 ms/round. These normalized costs retain trajectory and changing
batch-membership effects and must not be presented as fixed-token kernel replay.

The checkpoint routes 16 experts/token, so the new BC row cap is 16, not 32:
B2 with six verification tokens fits at 12 rows, whereas B3's full 18-row window
retains the wider path. This is consistent with the different batching effects.
Native process CPU milliseconds/generated token change from 16.876 to 15.961
(ordinary), 18.982 to 15.106 (DFly B1), 15.274 to 13.260 (B2), and 13.255 to
13.214 (B3). These cover whole requests, including prefill and worker threads.
Warm resident PyTorch allocation rises only about 0.010 GiB (78.751/78.752 to
78.761 GiB). Native graphs remain resident during stock arms; cumulative peak
figures are process-wide, not isolated per-mode memory claims. Full samples and
equivalence flags are retained in `hy4-short-comparison.json`.

Diagnostic NVML utilization means (one-second polling, dropping each window's
first/last second) preserve the native-versus-stock utilization advantage:

| Workload | Previous stock/native GPU busy % | v1.7.0 stock/native GPU busy % |
| --- | ---: | ---: |
| Ordinary B1 | 33.7 / 73.7 | 34.4 / 77.1 |
| DFly B1 | 43.3 / 76.1 | 44.5 / 76.1 |
| DFly B2 | 45.4 / 68.3 | 49.0 / 63.6 |
| DFly B3 | 47.9 / 67.0 | 50.6 / 67.2 |

B2's native busy percentage decreases despite better throughput; utilization
alone is not a speed metric. Native SM clocks are comparable: approximately
2,219 vs 2,213 MHz ordinary, 2,153 vs 2,154 MHz DFly B1, 2,183 vs 2,146 MHz B2,
and 2,168 vs 2,162 MHz B3. The candidate is slightly warmer, not advantaged by
higher clocks. NVML steady memory is 84,503 MiB previously versus 83,695 MiB
on the candidate; this includes driver allocations/reservations and differs
from PyTorch's allocated-tensor figure above. Polling is diagnostic evidence,
not a substitute for a CUDA timeline or a fixed-trajectory microbenchmark.

### HY4 long-context results

Both preserved-baseline and candidate ordinary runs passed all three paired
oracles (128K warmup, 128K measured, 8K measured). Generated tokens are also
identical across releases for these workloads. Each measured request generates
512 tokens; these are single sustained samples per arm, not repeated estimates
of a small speed improvement. The same 134,144-token cache remains allocated
for both context lengths.

| Context | Previous stock/native decode tok/s | v1.7.0 stock/native decode tok/s | Previous stock/native wall s | v1.7.0 stock/native wall s |
| --- | ---: | ---: | ---: | ---: |
| 131,072 | 14.968 / 33.037 | 15.185 / 33.493 | 72.733 / 53.750 | 71.867 / 53.147 |
| 8,192 | 18.763 / 43.629 | 18.981 / 44.247 | 29.582 / 14.026 | 29.259 / 13.842 |

At 128K, previous/candidate native prefill is 3,424/3,460 tok/s and TTFT is
38.311/37.920 seconds. At 8K, native prefill is 3,544/3,574 tok/s and TTFT is
2.343/2.321 seconds. End-to-end native/stock speedup is 1.35x at 128K and 2.11x
at 8K in both releases. Native CPU time, including prefill, changes from
109.906 to 113.438 seconds at 128K and 18.547 to 16.016 seconds at 8K; the
single samples do not establish a host-overhead regression or improvement.
The candidate allocates an additional 5,759,488 bytes (5.49 MiB); cumulative
peak increases by the same amount. Retained native graphs affect both arms.
Native GPU busy averages are 73.6/76.7% at 128K and 62.1/64.0% at 8K; native
128K clocks are comparable (1,966/1,955 MHz) at about 80 C in both releases.
Detailed source records and telemetry are in `hy4-long-comparison.json`.

The separately audited 8K DFly B2 and B3 pairs also pass on both releases:
tokens, acceptance, audited logits and cache hashes match within each pair,
with native blocks active. Their 128-token instrumented timings are correctness
evidence only and are excluded from performance claims.

### Dense-prefill matched kernel controls

Synthetic mul1/K4 linears passed the unchanged upstream relative-RMS limit
of 1.5% on both architectures; observed INT8 errors range from 1.158% to
1.219%, identical between the two INT8 implementations per device/shape.
Each arm uses five warmups and five CUDA-event samples of ten calls. Shapes
are `(rows, input, output)`; times below are medians in milliseconds.

| GPU | Shape | Previous FP16 | v1.7.0 FP16 | v1.7.0 INT8 custom | v1.7.0 INT8 cuBLASLt |
| --- | --- | ---: | ---: | ---: | ---: |
| SM120 | 512,4096,4096 | 0.1303 | 0.1297 | 0.1149 | 0.1713 |
| SM120 | 2048,4096,14336 | 1.2242 | 1.2225 | 0.5644 | 0.6780 |
| SM120 | 2048,14336,4096 | 1.2289 | 1.2268 | 0.5977 | 0.5988 |
| SM89 | 512,4096,4096 | 0.1873 | 0.1866 | 0.1103 | 0.1689 |
| SM89 | 2048,4096,14336 | 1.4897 | 1.4788 | 0.6687 | 0.8004 |
| SM89 | 2048,14336,4096 | 1.5405 | 1.5506 | 0.7493 | 0.8067 |

The default custom INT8 path wins against cuBLASLt in these controls and
roughly halves the larger FP16 operations. FP16 remains comparable across
releases. Custom INT8 reduces per-case peak allocated memory versus candidate
FP16 by 18/40/16 MiB for the respective shapes; cuBLASLt uses more workspace
on the larger shapes. Memory counters include live tensors and prior backend
workspace retained in the process, rather than isolated cold-start footprints.
Host submission takes about 0.10--0.12 ms per INT8-custom call versus
0.15--0.19 ms for cuBLASLt in these samples. The smallest Blackwell shape is
near host-submission limits, so this is measured call-path performance, not
an isolated tensor-core throughput claim. Raw samples, errors, import origins,
extension hashes and allocation counters are in each phase's
`extra/dense-prefill/results.json` directory (named `baseline-extra` and
`candidate-extra` under the evidence root).

No dispatch override is needed: upstream's default custom path remains active
where eligible, including shared native prefill sublayers, with the tested MLA
Q/KV precision exception. No dense-model speedup is inferred from these linear
measurements; the local dense checkpoints use MCG and are ineligible.

### GLM TP2 matched eager/graph controls

Explicit devices `[0,1]`, the unchanged local GLM 3.05bpw checkpoint, fixed
three-token MTP, 23-token prompt, fresh private caches, longest-length warmup,
and three alternating samples per length/mode. Both releases pass exact
completion/acceptance parity across stock, native eager and native graph modes;
native counters and graph replays confirm the selected mode actually runs.
Cross-release completion hashes differ, so trajectories are not interchangeable.
Rates retain this established driver's `new_tokens/time_generate` convention.

| Generated tokens | Previous stock / eager / graph tok/s | v1.7.0 stock / eager / graph tok/s | Previous graph wall s | v1.7.0 graph wall s |
| --- | ---: | ---: | ---: | ---: |
| 128 | 78.037 / 81.841 / 86.605 | 79.109 / 84.219 / 89.139 | 2.689 | 2.627 |
| 1,024 | 86.640 / 90.955 / 95.826 | 83.521 / 88.304 / 93.347 | 11.900 | 12.148 |

The 1,024-token graph rate decreases 2.59%, while verification rounds increase
from 352 to 362 (+2.84%): accepted/rejected drafts change from 672/384 to
662/424. Approximate graph time per round is 30.358 versus 30.303 ms; eager
time is 31.984 versus 32.034 ms and stock is 33.577 versus 33.868 ms. This
supports changed acceptance/work as the principal explanation, without claiming
that round-normalized different trajectories are a fixed-token kernel replay.
The 128-token run moves in the other direction: 80/64 to 81/60 accepted/rejected,
48 to 47 rounds, and graph rate improves 2.93%. Its approximate graph round
cost changes from 30.791 to 30.552 ms. The preserved execution advantage remains:
graph/stock decode speedup is 1.106x before and 1.118x after at 1,024 tokens.

Graph prefill takes 1.226/1.175 seconds before/after in the longer run. Per-rank
endpoint allocations total 127,917,895,168/128,012,211,712 bytes (+89.95 MiB,
about 0.074%); reservations increase 84 MiB. These include retained native plans
in all modes and are not isolated mode-specific or peak footprints. Every raw
sample remains in the phase's `tp2-controls/glm-bench/results.json`, with the
matched summary and input hashes in `glm-tp2-comparison.json`.

### GLM TP2 sustained MTP controls: default reduction policy

The separate sustained driver uses the same checkpoint, fixed TP budgets
`[88,88,0]`, actual matching shard plan, 32-token short prompt, 65,536-token cache, 128-token warmups
and three 512-token measured samples per arm. Fixed MTP uses three drafts;
dynamic MTP allows up to five and restores a recorded warmup calibration before
each request. Stock/native trajectories, acceptance and verification windows are
exact within each release. Decode throughput below uses `(new_tokens-1)/time_generate`.
These initial controls inherited the unset CPU reduction-thread policy. They
are retained as a default-policy compatibility comparison; they do not represent
the previously recommended GLM prefill configuration discussed below.

| MTP | Old stock / native tok/s | New stock / native tok/s | Old / new native ms per verification round | Old / new native wall seconds |
| --- | ---: | ---: | ---: | ---: |
| Fixed 3 | 82.005 / 88.413 | 79.054 / 85.961 | 31.242 / 31.287 | 7.062 / 7.207 |
| Dynamic, maximum 5 | 83.587 / 88.897 | 79.024 / 87.001 | 33.227 / 31.749 | 7.019 / 7.116 |

Fixed native decode declines 2.77%, while verification rounds increase from
185 to 190 (+2.70%): accepted/rejected drafts change from 327/228 to 322/248.
Native per-round time changes only +0.15%; stock per-round time is
33.683/34.021 ms. Dynamic native throughput declines 2.13%, while rounds rise
173 to 185 (+6.94%), acceptance changes from 339/256 to 327/229, and native
per-round time falls 4.45%. Dynamic window distributions and calibration differ,
so the latter is not an isolated execution-kernel speedup. These results do not
show a material native per-round slowdown in either short workload.

Native prefill is 1.277/1.259 seconds before/after for fixed MTP and
1.275/1.250 seconds for dynamic. Whole-request CPU-tree time rises
16.984/18.141 seconds and 17.047/17.734 seconds respectively; it includes
prefill and the additional verification work. Summed allocated memory rises
87.07 MiB for fixed and 95.07 MiB for dynamic (under 0.08%), with retained graph
plans included. Native/stock decode speedup is 1.078/1.087 before/after for
fixed and 1.064/1.101 for dynamic.

Both releases also complete all long controls with the same 64,504-token prompt,
zero cached prompt tokens, 128-token warmups and one 512-token measured sample
per arm. All 24 requests per release pass; every measured stock/native pair is
exact, while cross-release tokens and acceptance differ. Dynamic initial
calibrations also differ across releases. The summary verifies identical driver
bytes, model/configuration, placement, prompts and request specifications.

| 65K MTP | Old stock / native tok/s | New stock / native tok/s | Old / new native ms per verification round | Old / new native wall seconds |
| --- | ---: | ---: | ---: | ---: |
| Fixed 3 | 109.627 / 117.101 | 101.367 / 109.541 | 31.852 / 31.952 | 324.314 / 311.722 |
| Dynamic, maximum 5 | 111.232 / 114.700 | 113.388 / 117.007 | 39.778 / 39.702 | 324.176 / 321.375 |

Fixed native throughput declines 6.46%, with rounds increasing 137 to 146
(+6.57%) and accepted/rejected drafts changing 375/36 to 366/72. Native per-round
time changes only +0.31%; stock is 34.024/34.528 ms before/after. Dynamic native
throughput rises 2.01%, rounds fall 112 to 110, and accepted/rejected drafts
change 400/126 to 402/110. Its native per-round time changes -0.19%, with stock
41.018/40.970 ms. Native/stock decode speedup is 1.068/1.081 for fixed and
1.031/1.032 for dynamic. Neither case establishes a material native execution
slowdown; differing trajectories and dynamic windows still qualify normalization.

Native long prefill/TTFT is 319.943/307.049 seconds before/after for fixed and
319.714/316.999 for dynamic, corresponding to 201.611/210.077 and
201.755/203.483 prompt tokens/s. Stock prefill is 317.565/317.275 and
317.686/317.288 seconds. Whole-request CPU-tree time is 910.031/874.125 seconds
for fixed native and 908.656/896.594 for dynamic native. One long sample per arm
does not establish a stable prefill improvement or its cause. Allocated memory
and summed per-rank request peaks each increase 95.07 MiB for fixed and
82.97 MiB for dynamic, below 0.08%; these are allocator metrics, not total NVML
memory. Raw evidence: `baseline-extra/glm-tp-2` and `candidate-extra/glm-tp-2`;
complete comparison and all 48 record hashes: `glm-tp-2-comparison.json`.
A follow-up in `acceptance-diagnostic-campaign.json` was prepared but **omitted
without execution** under the revised scope. No numerical cause for trajectory
or acceptance changes is established. The diagnostic's private GEMM cache was seeded from the completed candidate
default-policy run, with the copy hash retained in
`diagnostics/glm-tp2-fp16-tuning-seed.json`, to avoid independently retuning the
control. This exception is limited to the isolated trajectory diagnostic;
release performance runs retain their matched fresh-cache procedure.

### Preserving the established GLM prefill configuration

A later configuration audit found that the previously validated recommendation
in `doc/glm_tp_prefill_investigation.md`, `EXL3_TP_REDUCE_THREADS=1`, was not in
the inherited environment of the initial controls. That earlier investigation
measured approximately 317/91-second default/one-thread prefill at 64,504 tokens
on its historical placement and attributed the difference to the reduction
helper's worker handoff. Those historical figures are context, not matched
v1.7.0 measurements. The existing AVX2/AVX512 option remains in the native code.

The completed default-policy TP2 comparison above is preserved. The default
TP3 process completed its short controls, then was explicitly stopped during
its first long warmup to replace the remaining GLM measurements with controls
for the established configuration. No correctness assertion failed. Its partial
data remain in `baseline-extra/glm-tp-3`; `run4-interrupted.json`, the verified
process-tree record, and `engine-campaign-run4/results-before-config-restart.json`
document the stop. That incomplete long run is not a pass or a performance result.
High GPU utilization during this interval is not proof of compute saturation:
the existing TP polling kernels can also account for utilization while waiting.

`engine-campaign-resume4.json` / `engine-campaign-run5` was intended to repeat
the 24-request fixed/dynamic short/65K workload with
`EXL3_TP_REDUCE_THREADS=1`. Only the TP2 baseline completed all 24 requests.
The candidate TP2 job was stopped at the user's scope revision. The remaining
GLM TP3, DeepSeek, Qwen, offload and HY4 comparative jobs were omitted.
The new GLM output names end in `-reduce1`; the manifest generator now defaults
to this setting and accepts `--glm-reduce-threads 0` for library-default controls.
No production default or persistent TabbyAPI configuration was changed. There
is no completed one-thread candidate comparison and no claim of preserving
the historical speed benefit based on this interrupted campaign.

The baseline one-thread short stock/native pairs pass exactly, but their
trajectory differs from the earlier default-policy process. A binary cache
audit confirms identical TP plans and different independently tuned launch
settings for 27 of 125 common GEMM keys (`reduction-policy-tuning-audit.json`,
including snapshots of both caches). These two fresh processes therefore do
not isolate the numerical effect of reduction-thread policy alone. The
planned before/after release comparison was discontinued; historical exact-policy
parity is not claimed for these independently retuned runs.

### Qwen TP2 matched controls

Both releases pass B1--4 exact logits, prefill, rank traces and recurrent state,
with zero maximum logit difference in the saved decode checks. Fixed-four-token
MTP generation retains native activity at B1 and explicit stock fallback at
B2--4. Each release has exact completion/acceptance equivalence across all five
timing pairs; cross-release completion text differs. The timing workload uses
the same 25-token prompt, 128 generated tokens, 65,536-token cache and explicit
Blackwell TP2 devices. The additional sustained 512-token and long-context
MTP campaign was omitted under the revised scope.

| Metric (median of five) | Previous stock | Previous native | v1.7.0 stock | v1.7.0 native |
| --- | ---: | ---: | ---: | ---: |
| Decode tok/s | 79.716 | 81.932 | 73.348 | 75.753 |
| End-to-end tok/s | 58.309 | 59.388 | 54.770 | 56.052 |
| Wall seconds | 2.195 | 2.155 | 2.337 | 2.284 |
| Prefill seconds | 0.588 | 0.587 | 0.588 | 0.590 |
| Approximate ms/verification round | 45.877 | 44.636 | 45.924 | 44.466 |

Accepted/rejected drafts change from 93/47 to 90/62: 35 versus 38 verification
rounds (+8.57%). Native token rate decreases 7.54%, while approximate native
round cost decreases 0.38%; stock round cost differs by about 0.10%. The
additional verification work explains the observed token-rate decrease in this
sample without evidence of a native execution slowdown. Different trajectories
remain a limitation of this normalization. Native/stock decode speedup is
1.028x before and 1.033x after. Cumulative peak allocations across both ranks
increase from 73,685,464,064 to 73,784,623,104 bytes (+94.57 MiB, about 0.135%).
These process peaks include the preceding B1--4 correctness cases and warmup,
so they do not isolate memory for an individual timing arm. All five samples,
matched configuration and input hashes are in `qwen-tp2-comparison.json`.

### GLM mixed-GPU TP3 controls and placement qualification

The original shared runner's actual three-rank topology is retained: two
Blackwell GPUs plus the Ada 4090D, with identical device UUIDs, checkpoint
metadata, prompt bytes, cache capacity, software versions and benchmark options
verified by `summarize_v170_glm.py`. Fresh caches, fixed-three-token MTP,
longest-length warmup and three samples per arm match the premerge controls.
The subsequent actual-shard audit found one difference: layer 42 expert 230
moved from the 4090D (logical 2) to Blackwell logical 1. These original controls
therefore are not strictly matched placements, despite identical requested
topology. Their absolute measurements remain useful, but do not establish a
release speedup. `control-placement-audit.json` records the exact difference.
GLM TP2 and both Qwen control allocations are identical across releases.

| Generated tokens | Previous stock / eager / graph tok/s | v1.7.0 stock / eager / graph tok/s | Previous graph wall s | v1.7.0 graph wall s |
| --- | ---: | ---: | ---: | ---: |
| 128 | 66.286 / 76.563 / 84.300 | 76.878 / 83.876 / 95.174 | 2.753 | 2.568 |
| 1,024 | 67.532 / 78.676 / 83.270 | 80.851 / 90.532 / 96.660 | 13.511 | 11.814 |

Unlike TP2, exact completion/acceptance equality across modes and repetitions
does not hold in either release; the established three-rank reduction is
arrival ordered. This benchmark verifies native activity and graph replay but
is not itself an exact-parity gate. The dedicated TP3 logit/state model gates
passed with their established qualifications, as recorded below. Cross-release hashes also differ.

At 1,024 tokens, median stock/eager/graph verification rounds are 372/351/360
before and 364/361/356 after. Approximate milliseconds per round decrease from
40.840/37.107/34.050 to 34.795/31.479/29.760. The gains therefore are not explained
solely by increased acceptance, although trajectory and arrival-order effects
still prevent treating this as a fixed-token replay or attributing the result
to one particular kernel without a separate profile. Observed graph decode
changes by +16.08% and stock by +19.72%; graph/stock speedup changes from 1.233x to
1.196x. The placement mismatch additionally prevents attributing those changes
to the release. These original controls do not collect
per-request GPU telemetry, so a clock-normalized causal claim is not made.

Summed endpoint allocations increase 99.40 MiB (about 0.081%) and reservations
92 MiB. Graph prefill is 1.251/1.234 seconds before/after for the longer request.
All samples and comparison provenance are retained in `glm-tp3-comparison.json`.

### Qwen mixed-GPU TP3 controls

The original Qwen TP3 control completes on the candidate with unchanged
oracles. B1--4 native local-stage shadow checks are exact using the same reduced
inputs, rank traces agree, and forced-token logit errors remain within the
measured stock-repeat envelope. End-to-end logits, prefill and recurrent-state
hashes are not exact in either release. The unchanged envelope is
`native_rmse <= 2 * stock_repeat_rmse + 0.01` and
`native_max_abs <= 2 * stock_repeat_max_abs + 0.1`.

| Batch | Stock-repeat RMSE | Native RMSE | Stock-repeat max abs (prefill + decode) | Native max abs (prefill + decode) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.42094 | 0.41809 | 4.39941 | 5.10938 |
| 2 | 0.36491 | 0.34569 | 6.29846 | 6.26782 |
| 3 | 0.32449 | 0.39256 | 5.58984 | 6.14746 |
| 4 | 0.29934 | 0.30730 | 3.96875 | 7.65625 |

These are preservation of the established noisy three-rank reduction contract,
not a claim of full-logit or cache bit equality. Native generation activates at
B1; B2--4 keep their expected speculative fallback. Eligible generation also
performs exact local-stage checks. Deterministic three-rank reduction remains a
separate follow-up rather than an integration change or a relaxed assertion.

Five 128-token timing pairs use the same checkpoint, prompt, cache and actual
rank UUIDs as baseline. Median stock/native decode rates are 72.119/73.897
before and 70.128/71.796 tok/s after. Native wall time is 2.323/2.371 seconds;
prefill is 0.594/0.590 seconds. Median accepted/rejected drafts change from
90/62 to 89/67, or 38 to 39 fixed-four-token verification rounds. Approximate
native round time is 45.104/45.472 ms (+0.81%); stock is 46.275/47.935 ms.
The native 2.84% token-rate decrease is accompanied by additional verification
work and lies within the observed short-run/trajectory variation: native
samples span 72.766--76.803 before and 69.853--74.077 after. Neither release
has identical completion/acceptance results across all repetitions, so these
medians cannot isolate a small kernel-speed difference. Native/stock decode
speedup remains about 1.024x. Cumulative process peaks increase 88.86 MiB
(about 0.123%). All five samples and provenance are in `qwen-tp3-comparison.json`.

### Nemotron correctness and matched long-context concurrency

Candidate correctness passes all 18 paired generation records, exact R12/R16
component comparisons and six state/cache/settlement cases, including eligible
and fallback shapes. B1, ordinary decode and the explicit eight-row eligibility
limit retain stock fallback. Audited eligible runs record native R12/R16 calls.
Reload releases the assignment arenas, preserves stock/native paired generation,
and exactly reproduces the prior generation after reinitialization.

The benchmark uses the same 4.23bpw checkpoint, logical GPU 0, 81,920-token cache,
three-token MTP, 12 warmup rounds and 48 measured rounds. Three alternating
pairs follow a separate priming pair for each context/batch. Both releases use
private Triton caches and private GEMM tuning files seeded from the same
historical tuning input (SHA256
`8a2a3ca2fe28c0f21beb9db93b1ce72502c4d0550dee5df71cd627ee1ca74fef`).
This seed is not a historical timing baseline; all reported timings are current
matched measurements. Instrumented correctness records are excluded.

| Context / batch | Previous stock/native aggregate tok/s | v1.7.0 stock/native aggregate tok/s | Previous/native round ms | v1.7.0/native round ms |
| --- | ---: | ---: | ---: | ---: |
| Short / 1 | 117.593 / 116.715 | 111.010 / 104.899 | 31.059 | 30.784 |
| Short / 3 | 156.442 / 201.059 | 155.334 / 196.148 | 53.674 | 53.850 |
| Short / 4 | 200.247 / 235.728 | 199.823 / 227.331 | 61.777 | 63.050 |
| 4,096 / 1 | 108.626 / 108.910 | 106.846 / 106.294 | 30.798 | 30.968 |
| 4,096 / 3 | 152.002 / 193.571 | 147.887 / 190.836 | 53.490 | 54.257 |
| 4,096 / 4 | 190.554 / 220.322 | 197.706 / 220.759 | 63.165 | 62.946 |
| 16,384 / 1 | 106.577 / 106.654 | 104.913 / 104.854 | 30.863 | 31.393 |
| 16,384 / 3 | 152.511 / 191.594 | 149.812 / 186.252 | 54.586 | 54.585 |
| 16,384 / 4 | 187.362 / 221.086 | 191.294 / 221.316 | 62.664 | 62.599 |

Here "native" names the enabled control arm; B1 does not activate assignment.
All 27 measured stock/native pairs per release have identical token IDs,
accepted/rejected counts and measured-window boundaries. Across releases the
full signatures differ in eight of nine workloads. For example, short B1
produces 174 versus 155 tokens in the same 48 rounds (126 versus 107 accepted
drafts); its lower output rate is accompanied by a slightly lower round cost.
At 16K/B3, measured tokens change 502 to 488 while round time is essentially
identical. The largest native round-time increase is 2.06% at short B4; the
other cases range from -0.89% to +1.72%. These short fixed-round windows do not
isolate small trajectory, clock or scheduling effects, and do not establish a
material execution regression. Native assignment's paired throughput advantage
remains at eligible B3/B4; at 16K/B4 it is 1.157x on the candidate.

Native prefill times are also comparable: at 16K B1/B3/B4, 4.549/13.641/18.101
seconds before versus 4.556/13.655/18.186 after. Whole-request latency is not
measured by this fixed-round benchmark because the decode window excludes
prefill and 12 warmup rounds. Allocated and measured-window peak memory increase
3.31 MiB in eight cases and 3.56 MiB in short B1. Peak counters reset before each
window. Uninstrumented timing samples omit call-count hooks; actual assignment
activation is established by the separate audited validation and saved resident
workspaces. Details and source hashes are in `nemotron-comparison.json`.

### Additional actual-model correctness gates

The layer-split GLM gate passes 256 exact stock/IR steps on the established
35/10 Pro 6000/4090D placement (logical 0/2), as detailed below. The TP2 graph
gate also passes: eight exact prefill/decode/logit/state/trace cases covering
B1--4 before and after unload/reload, plus eight exact concurrent-generation
cohorts with MTP attached. Every generation cohort reports native active. The
graph wrapper asserts two HC graph replays per native block execution. Final
parent allocation falls from 59,831,610,880 bytes before collecting validation
reference cycles to 79,219,712 bytes after collection; the process then exits.
These are lifecycle endpoint observations, not peak-memory benchmarks.
Evidence: `candidate-models/glm-two`, including both cycles and final unload.

GLM TP3 passes its established B1--4 contract: rank traces agree, native HC
stages are byte-exact against the same upstream inputs, graph replay counts
are enforced, and full-model error remains within the unchanged stock-repeat
noise envelope. End-to-end prefill/logits/state are not byte-identical.
Stock-repeat versus native RMSE is respectively 0.22939/0.21941 at B1,
0.30131/0.27602 at B2, 0.21354/0.20455 at B3, and 0.17691/0.13419 at B4.
All four generation cohorts activate native execution and pass exact local
shadow checks; their end-to-end completions are not identical. This is the
existing three-rank reduction limitation, not an assertion weakened for this
integration. Evidence: `candidate-models/glm-three`.

Qwen single-GPU passes four exact stock/IR prefill/decode cases (B1--4), the
repeated timed-trajectory equality assertions, and four exact generator
completion/logit/summary comparisons with native execution active. This uses
the checkpoint's existing host-resident n-gram table explicitly permitted by
the harness; it is not a claim that all checkpoint data resides in VRAM.
Evidence: `candidate-models/qwen-single`. Incidental timings from this gate
are not used as matched release performance measurements.

The explicit Qwen TP2 gate passes exact B1--4 prefill/logit/state/trace checks,
three paired decode-trajectory checks, four exact generator cohorts and three
paired MTP timing-trajectory checks. B1 MTP generation activates native IR;
B2--4 MTP cohorts correctly report stock fallback only. Those fallback cases
verify compatibility and eligibility, not native MTP throughput at those
batches. Evidence: `candidate-models/qwen-two`; matched performance claims use
the completed separate five-pair controls, not these incidental
correctness-run timings.

The explicit Qwen TP3 gate also passes B1--4 using the existing exact local
shadow checks and stock-repeat error envelope, followed by all four generation
cohorts. B1 MTP is native active; B2--4 are expected stock fallback. This retains
the three-rank qualification described in the matched-control section rather
than claiming byte-identical end-to-end outputs. Evidence:
`candidate-models/qwen-three` (421.86 seconds).

DeepSeek **V4** Flash 0731 3.04bpw TP2 passes exact B1--4 prefill/logit/state/
trace cases, repeated decode-trajectory equality and all four exact generation
cohorts with MTP attached and native execution active. Evidence:
`candidate-models/deepseek-two`. This is distinct from the V4.1 2.1bpw
fixed/dynamic MTP and CPU-offload controls later in the campaign.
V4 TP3 also passes B1--4 local-stage/rank-trace and unchanged stock-repeat
envelope checks, repeated decode checks, and all four generation cohorts with
native execution active. End-to-end three-rank equality is qualified by the
same established reduction behavior as GLM/Qwen. Evidence:
`candidate-models/deepseek-three`.

Gemma4 31B 6bpw single-GPU passes eight exact B1--4 prefill/decode cases across
initial load and reload, repeated timed-trajectory checks, and eight exact
generation cohorts with native execution active (124.66 seconds). Evidence:
`candidate-models/gemma-single`. Its MCG weights remain outside the new INT8
prefill path, so this verifies preservation without implying an INT8 speedup.
Gemma TP2 likewise passes eight exact prefill/logit/state/trace cases and eight
exact native generation cohorts across both load cycles, plus the repeated
decode-trajectory checks. Evidence: `candidate-models/gemma-two`.
Gemma TP3 completes the same two load cycles, with eight passing exact-local/
stock-repeat-envelope cases and eight native-active generation cohorts under
the established three-rank contract. Evidence: `candidate-models/gemma-three`.

Devstral2 123B 4bpw single-GPU passes exact B1--4 prefill/decode cases, repeated
decode-trajectory equality, and all four exact native-active generation cohorts.
The checkpoint reports `Ministral3ForCausalLM` in its actual configuration.
Evidence: `candidate-models/devstral-single`; its MCG weights are not treated as
an eligible INT8 dense-prefill benchmark.
Devstral TP2 passes exact B1--4 prefill/logit/state/trace cases, repeated decode
trajectories and all four exact native-active generator cohorts. Evidence:
`candidate-models/devstral-two`.
Devstral TP3 passes all four local-stage/rank-trace and stock-repeat-envelope
cases, repeated decode checks, and all four native-active generation cohorts.
End-to-end equality retains the established three-rank qualification. Evidence:
`candidate-models/devstral-three`.

Qwen TP2 with Q8 K/V caches passes four exact prefill/logit/state/trace cases,
repeated decode and MTP trajectory checks, and all four exact generator cohorts.
B1 MTP activates native execution; B2--4 retain their expected stock fallback.
This repeats the applicable unquantized-cache contract with quantization enabled
for both target and draft caches. Evidence: `candidate-models/qwen-two-cacheq8`.
Devstral single-GPU with Q4 K/V caches also passes four exact prefill/decode
cases, repeated decode trajectories, and four exact native-active generation
cohorts. Evidence: `candidate-models/devstral-single-cacheq4`. These two gates
validate cache-quantization compatibility; their incidental timings are not
used as matched release performance claims.

HY4 TP2 passes the established ordinary-generation lifecycle gate: shrinking
B3/B2/B1 cohorts have exact tokens and cache hashes against repeated stock;
prefill and decode cancellation retry exactly; cache eviction preserves only
the genuinely shared prefix; native execution and graph replay counters advance;
and unloading/reloading reproduces the reference output. The existing rejection
of DFly attachment to a TP target remains enforced. Evidence:
`candidate-models/hy4-lifecycle-tp2`.
HY4 TP3 passes the same exact-token/cache lifecycle contract, including all
cancellation, eviction and reload checks, with native executions and graph
replays confirmed. Evidence: `candidate-models/hy4-lifecycle-tp3`. Both topologies
retain exactly 20 shared-prefix tokens after full-arena eviction and reject the
unsupported DFly/TP attachment. Runtime is 369.76 seconds for TP2 and 372.93
seconds for TP3, including loads and compilation rather than serving latency.

HY4 TP2 also passes the deep oracle verifier after collection: eager repeat,
stock/native and native repeat each compare 32 exact logit records, 168 exact
block-stage records for every rank pairing, and 108 exact cache hashes with
replica agreement. Every one of 42 blocks per rank uses `NativeCapturedBlock`;
each rank records 2,688 executions and 5,376 graph replays over the two native
32-token requests. Evidence: `candidate-models/hy4-oracles-tp2`, including the
post-collection `verified.json`. Instrumented timings are not performance claims.
HY4 TP3 passes the same deep oracle with all nine rank pairings, 32 exact logit
records and 108 exact cache hashes for each of eager repeat, stock/native and
native repeat. All three ranks record the same 2,688 executions/5,376 replays
and captured block types. Evidence: `candidate-models/hy4-oracles-tp3`.

### Recorded campaign definitions and execution history

The regression suite and its isolated tail are complete as recorded above.
The following describes prepared manifests, **not a list of completed runs**.
Unfinished performance jobs were omitted as specified at the top of this report.
Engine controls are recorded by `util/v170_specs.py` in matching
`baseline-*-queue.json` and `candidate-*-queue.json` manifests:

- `extra`: explicit TP2 GLM/Qwen controls; HY4 ordinary/DFly B1--3 with
  audited short pairs, full 512-token warmups and three alternating measured
  pairs; audited 8K DFly B2/B3; ordinary 8K/128K; synthetic dense prefill.
  The short HY4 specification contains 20 stock/native pairs, including warmups
  and audits. `verify_hy4_engine_pairs.py` must use `--pairs 20` for that file.
- `mtp`: GLM TP2/TP3 and DeepSeek V4.1 layer-split fixed/dynamic MTP at short
  and approximately 65K contexts, with 512-token measured generations.
- `offload`: the same local V4.1 checkpoint with an explicit 32-expert CPU split;
  private expert profiles and assertions that offloading and native execution
  actually activate. Matched timing controls use `EXL3_MOE_CPU_SWAP=0` so expert
  placement remains identical across stock/native requests. Dynamic MTP remains
  enabled in its selected cases; dynamic expert migration is a separate feature
  and is not claimed from these static-placement controls. Endpoint worker job
  counts and occupied CPU slots verify actual offload, and CPU time includes
  expert worker child processes as well as the parent and TP workers.
- `qwen`: single-GPU and TP2 fixed-four-token MTP, short and approximately 65K.
- `hy4-tp`: explicit TP2/TP3 ordinary generation, including B3 independent 64K
  sessions and a matched 200,192-token cache.

Before these sustained TP campaigns begin, their loaders use fixed memory
budgets: `[88,88,0]` GiB for TP2 and `[88,88,42]` for TP3, preserving the required
device order. Candidate runs require identical recorded tensor-shard plans to
their paired baseline before timing; the MTP summarizer also checks these plans.
MTP candidate runs also require matching layer placement, output devices and
CPU-expert offload configuration before timing, including non-TP cases.
The result summarizer additionally requires byte-identical saved benchmark
drivers and records their SHA-256 alongside the individual measurement hashes.
TP memory sums include the parent/output rank (and its attached draft where
present); parent memory is not added again. Reported request peaks sum reset
per-rank allocator high-water marks, which may occur at different instants.
They are not simultaneous NVML device-memory peaks. Raw per-rank and parent
records remain available to audit this distinction.
This prevents incidental free-VRAM changes from silently changing placement,
as happened with one expert in the earlier GLM TP3 controls. Both releases use
the same corrected measurement procedure; no production loader is changed.
HY4 TP additionally enables the existing `--independent-prefixes` option for
both releases, preventing shared-prefix reuse across B3 long-context sessions.
Its staged measurement harness records parent/worker CPU endpoint snapshots
and resets each rank's PyTorch peak counter before each request cohort. These
additions are outside the timed interval. CPU deltas cover processes present
at both endpoints; transient compiler processes are not included. Warmup
cohorts remain excluded from performance summaries.
`summarize_v170_hy4_tp.py` verifies each completed TP timing run before its
wrapper passes: all 42 blocks on every rank must execute once and replay two
graphs per ordinary decode step, while stock cohorts must advance neither
counter. Paired tokens and acceptance remain exact; long-context first pages
must be distinct with zero cached prompt tokens. The final comparison also
requires identical baseline/candidate prompt tokens and shard plans. Separate
HY4 diagnostic-oracle jobs invoke `verify_hy4_tp_oracles.py` after collection,
requiring exact logits, sampled block stages and all 108 cache hashes before
they count as passed.

`run_v170_campaign.py --only NAME` can select a job without rerunning completed
ones; each invocation requires a new output directory. It records commands,
exit codes and endpoint GPU temperature/clocks/memory. HY4 single-device
controls also collect the established telemetry outside their correctness
oracles. Benchmarks run serially without compiler/other GPU workloads.
`util/v170_release_queue.py` assembles these manifests into
`engine-campaign.json` (51 serial jobs), including immediate HY4 pair validation,
the original matched controls, and each actual-model gate. It stops on the first
failure; an exit code alone never replaces inspection of the saved evidence.

After the original matched controls passed, correctness-only model gates may
clone their Triton compiler artifacts into private directories, only when every
Python payload and extension hash exactly matches the completed candidate proof.
Later gates also fill missing compiler keys from the completed TP2 controls and
completed model gates with that same exact payload, retaining existing keys.
Triton's installed compiler keys include source/options, compiler version and
GPU architecture, so unseen shapes/targets still compile. Each such gate writes
`compiler-cache-provenance.json`; incidental timing/startup output from these
gates is not used for performance claims. Matched benchmark jobs are excluded
from this reuse policy. The first layer-split GLM gate started before this
optimization and retains its original fresh cache.

Campaign 1 completed its first 17 jobs before the GLM layer-split gate stopped
in an optional legacy bespoke-backend comparison. That backend requires the
4090D at logical device 1, whereas the required `2,1,0` order places a Blackwell
there. The initial failure occurred
when `three_way_reference` disabled the IR plan, before the stock/IR oracle.
No production eligibility guard changed. The retry stages a harness option to
omit only this unavailable legacy comparison, retaining the original 256-step
byte-exact stock/IR oracle, native activation checks, and fallback assertions.
The original failure and retry scope are retained in `candidate-models/glm-layer`
and `candidate-models/glm-layer-r2`. `engine-campaign-resume1.json` resumes at
that gate and inserts the Windows CPU-feature tests; completed jobs are not
repeated. This is an explicitly unavailable legacy comparison, not a parity pass.

The second attempt then exposed the IR placement guard: it also requires the
Pro 6000 / 4090D hardware pair, although it resolves participating devices
instead of hardcoding ordinals 0/1. The earlier interpretation that it accepted
two Blackwells was incorrect. The third attempt uses budgets `[90, 0, 44]`,
selecting logical 0/2 under the unchanged visibility mask. This preserves the
established 35/10 layer split and all production guards. Its correctness-only
compiler cache comes from the second attempt, with exact payload-hash checking;
compiled kernels are reused, but no failed oracle or timing is counted as a pass.

The third attempt reached native execution but failed the old intermediate
tensor-hash oracle at step zero while the logits and token matched. The checker
reads stock block residuals before a pending hyperconnection update is applied;
native returns the updated residual immediately. `HC_FOLD=1` already exists in
the preserved baseline. The fourth attempt materializes any pending update into
a private cloned residual for diagnostic hashing, using the existing `hc_flush`
operation with a private parameter dictionary. It leaves the live tensor and
pending operation untouched and still compares every logical tensor byte-exactly.
Raw and materialized hashes are retained in `glm-layer-oracle-records.json` to
verify this explanation. This observer correction changes no production code
or tolerance. The fourth attempt passed all **256 steps across 45 native
blocks**, including tokens/logits, every block residual and route selection/
weight, transfer boundaries, final hidden state, positions and six checkpoints
of recurrent/latent-KV/indexer/pooled-key state. All 11,776 deferred observations
(46 sites per step) were on stock execution and differed between raw and
materialized state; every materialized stock record exactly matched native.
`glm-layer-summary.json` records the result. The legacy bespoke comparison
remains unavailable under these ordinals. The following 32-token smoke timing
is not used as a release performance benchmark. Campaign 4 subsequently passed
the remaining model gates; CPU-feature tests completed separately as recorded above.

To cover the historical bespoke comparison as well, a separate controlled
`glm-legacy-reference` job completed under `CUDA_VISIBLE_DEVICES=2,0,1`,
using the same physical Pro 6000/4090D pair at logical 0/1. This invokes the
prompt's explicit exception for a specific test that requires a different
ordering. It retains stock/bespoke/IR exact comparisons and all hardware guards;
the primary campaign and deployment validation keep `2,1,0`. It passed against
the installed wheel in 88.71 seconds, including 256 exact stock/bespoke/IR steps
and the original state/graph oracles. Evidence is in
`candidate-models/glm-legacy-reference` and `final-correctness-run`. Its incidental
32-token stock/native smoke observations were 44.31/50.53 tokens/s; they are not
a matched release-performance comparison.

The candidate actual-model matrix is complete: GLM layer-split/TP2/TP3;
Qwen single/TP2/TP3; DeepSeek V4 TP2/TP3; Gemma and Devstral single/TP2/TP3;
Qwen TP2 Q8 and Devstral single Q4 caches; and HY4 TP2/TP3 lifecycle and rank-local
oracles. Nemotron candidate controls cover 0/4K/16K and B1/B3/B4 cases. All
qualifications, including established three-rank reduction behavior, appear
with the corresponding results above. These completed gates were not restarted.

The verified wheel is installed without dependency changes. V4.1 MTP correctness,
TabbyAPI HTTP single/TP2/TP3 checks and the preservation audit have passed.
No unrun check is counted as passed.

The available dense checkpoints do not exercise the new INT8 dense prefill
eligibility: Devstral 4bpw and Gemma 6bpw both use the MCG codebook. They still
passed their normal native/stock correctness gates. Matched synthetic mul1
linear controls cover eligible prefill shapes on both SM120 and SM89; local
mul1 MoE checkpoints exercise applicable shared/dense sublayers through their
normal upstream prefill path. No dense-model speedup will be inferred from
synthetic linear timings.

## Reproduction

Run from `D:\exllamav3` in the established TabbyAPI environment. The batch
wrappers set MSVC/CUDA 12.8 and preserve `CUDA_VISIBLE_DEVICES=2,1,0`.
Output directories must be new so evidence cannot be overwritten. Replace the
example `REPRO-*` directories with a unique name for each invocation.

```powershell
$candidate = 'native-results/v1.7.0-integration/package-r2/lib.win-amd64-cpython-313'
$version = '1.7.0+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.2'
& .\util\test_v170_integration.bat --package $candidate --version $version --output native-results/v1.7.0-integration/REPRO-suite --isolated-tuning --only suite
& .\util\test_v170_integration.bat --package $candidate --version $version --output native-results/v1.7.0-integration/REPRO-tail --isolated-tuning --only isolated-fixes mla-nope-ada slow-suite qwen-cancel wait-timeout cpu-flags
# First prepare REPRO-engine-manifest.json as described below:
& .\util\run_v170_campaign.bat --spec native-results/v1.7.0-integration/REPRO-engine-manifest.json --output native-results/v1.7.0-integration/REPRO-engine
```

The engine manifest records absolute package paths, checkpoint paths, explicit
TP devices, specs, output locations and tuning-cache locations for every job.
For a fresh reproduction copy the manifest and replace its output/cache paths;
the example outer campaign output alone does not change inner job destinations.
Select particular jobs with `--only NAME` after adapting those destinations.
`util/v170_specs.py` and `util/v170_release_queue.py` document how the original
manifest was constructed. Do not regenerate the recorded manifests in place
when reproducing the original evidence.

```powershell
& D:\tabbyAPI\venv\Scripts\python.exe -I util/summarize_v170_hy4.py --case hy4-short
& D:\tabbyAPI\venv\Scripts\python.exe -I util/summarize_v170_hy4.py --case hy4-long
# Run an MTP summary only after both phase directories contain complete.json:
& D:\tabbyAPI\venv\Scripts\python.exe -I util/summarize_v170_mtp.py glm-tp-2
```

All runs preserve their driver source and package/source hashes. Initial build
commands and source proof are in `package`; the corrected Python-only refresh
is in `package-r2`. Only the corrected `wheel-candidate-r2` artifact is eligible
for installation; `wheel-candidate` is retained diagnostic evidence from before
the MLA precision fix. The corrected wheel is installed; final deployment
validation is recorded separately below.

## Installed wheel and final deployment verification

The corrected wheel was installed into `D:/tabbyAPI/venv` using
`pip install --no-index --no-deps --force-reinstall`. Before installation, ZIP
integrity, version metadata, the extension hash and all 690 source payloads
were checked against the checkout/build proof. After installation, all payloads
and the extension matched again (`preinstall-verification.json`,
`installation.log`, `installed-proof.json`). The successful installed GLM check
also verifies imported package and extension origins under this environment's
`Lib/site-packages`, rather than the checkout or extracted build directory.

The final short V4.1 MTP check initially failed to load, before any request ran.
Its first attempts omitted the established `EXL3_WDDM_MEMORY=1` configuration.
Reducing cache capacity from 65,536 to 4,096 and prefill chunk from 4,096 to 256
did not resolve the failure. Verbose evidence showed CUDA limiting the second
96 GiB Blackwell to about 36.7 GiB after the first device filled. This is the
known Windows cross-device free-memory reporting issue handled by the existing
UUID-mapped physical-memory option, not a reason to change production code.
The final retry enables that option and retains `CUDA_VISIBLE_DEVICES=2,1,0`,
both Blackwells, the local 2.1bpw checkpoint and exact stock/native assertions.
Failed load artifacts are retained in `candidate-correctness/ds41-mtp`, `-r2`
and `-r3`; none is counted as a correctness pass. A malformed PowerShell-generated
resume manifest also failed before launching any job (`final-correctness-run2`);
the corrected JSON manifest did not rerun the completed GLM check.

With `EXL3_WDDM_MEMORY=1`, V4.1 loaded successfully in 28.29 seconds and all
four short requests passed (`candidate-correctness/ds41-mtp-r4/complete.json`).
Each used the existing 177-token fixture and generated 64 tokens. Fixed MTP3
stock/native acceptance was exactly 38 accepted / 9 rejected; dynamic max-5
was exactly 39 / 15. Completion IDs and speculative statistics matched within
each pair. Both target and draft native graph replay counters advanced only
in native mode. The two disk-streamed Engram tables remained `fp16_disk`.

Incidental stock/native decode observations were 4.04/34.01 tokens/s for fixed
and 16.42/35.60 for dynamic; native prefill was 0.260 seconds in each. These
four requests have no dedicated warmup or timing repetitions; the first stock
request is cold. They are correctness evidence, not estimates of native
speedup. Historical V4.1 results use the absent 1.68bpw checkpoint and different
placement, so no cross-release performance percentage is inferred for the
current 2.1bpw checkpoint. Completed comparable release controls elsewhere in
this report remain the evidence for performance preservation.

The preservation audit verifies all 129 preexisting unrelated untracked files
byte-for-byte and all 33 preexisting branch refs unchanged. The snapshot's 130th
file, `util/v170_snapshot.py`, belongs to this integration. Evidence:
`final-preservation-audit.json`.

### TabbyAPI result and historical timing observations

Single-GPU, TP2 and TP3 each passed six stock/native HTTP pairs: warmup,
512-token ordinary generation, synchronized B2/B3 requests with 256 tokens
per request, an 8,492-token prompt with 128 generated tokens, and complete
128-token SSE streaming. In total this is **54 real requests and 12,672
generated tokens**. Every pair has exact generated IDs; SSE content also matches.
Concurrent enrollment, prompt-slot mappings and generation schedules match.

Every TP rank reports all 42 native captured blocks, totaling **56,448 native
executions and 112,896 graph replays per rank**. Stock requests do not advance
native execution counters. All four Engram tables use `trellis_disk`. Package
origin, installed version and extension hash match the installation proof.
All three servers exited with code zero without forced shutdown, and persistent
`config.yml`/`api_tokens.yml` hashes are unchanged. The Tabby model directory is
a junction to the same HY4 checkpoint used in direct validation. Evidence:
`http-single`, `http-tp2`, `http-tp3`, `http-final-run` and `final-http-summary.json`.

The existing historical HTTP fixtures use identical prompt IDs and generated
token counts. Their incidental native decode observations compare as follows
(historical → current aggregate tokens/s):

| Topology | Ordinary B1 | B2 | B3 | 8,492-token prompt |
| --- | ---: | ---: | ---: | ---: |
| Single GPU | 53.49 → 52.97 | 74.38 → 83.75 | 99.67 → 117.36 | 37.35 → 37.10 |
| TP2 | 33.58 → 32.12 | 63.66 → 61.94 | 93.75 → 91.11 | 30.88 → 31.56 |
| TP3 | 33.05 → 31.71 | 63.19 → 60.95 | 94.35 → 92.09 | 31.14 → 31.22 |

Rates use the historical convention: sum `(new_tokens - 1) / time_generate`
over jobs in a cohort. `http-history-observations.json` records raw-file hashes,
versions, identical input fixtures and request-wall observations. It supersedes
the preliminary partial extraction, which included the first generated token
in the numerator. Historical sources are `hy4-native/http-final` and
`hy4-tp/http-final-tp2-v2` / `http-final-tp3-v2` under `native-results`.
These are single validation observations across installations, with diagnostic
overhead and potentially different generated trajectories, not repeated matched
benchmarks. The largest observed slowdown is 4.34%; no substantial suspected
regression warrants further investigation. The larger single-GPU batch gains
are likewise not claimed as stable performance improvements from this table.

## Validation boundaries

- Release Qwen4 configuration/registration and guarded MoE MTP compatibility
  passed structural tests; actual newly released Qwen4 weights were unavailable.
  Dense variants do not gain the single-device fused MoE MTP path by aliasing.
- ROCm hardware, actual Inkling2 weights and other absent registry fixtures
  were not tested. The per-node skip audit lists all 536 skips individually.
- GLM/Qwen/DeepSeek V4/Gemma/Devstral TP3 retain their existing exact local-stage
  and stock-repeat error-envelope contracts; full-model byte identity is not
  claimed. HY4 TP2/TP3 have the separate exact deep-oracle results recorded above.
- HY4 DFly2 is validated directly for its supported single-target configuration.
  TP attachment remains rejected. The existing TabbyAPI backend does not attach
  HY4 DFly2 to its target, so HTTP validation covers ordinary generation, native
  graphs, concurrency, disk Engram operation and streaming rather than DFly2.
- New model-level CPU expert offload and the explicitly omitted performance
  campaigns are not completed coverage. No checkpoint downloads, dependency
  upgrades or speculative implementation work were added to close these gaps.
