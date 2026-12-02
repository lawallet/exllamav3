# HY4 Flash implementation assessment and rollback

## Outcome

**NO-GO for retaining the tested integration.** A guarded identity-HC graph
implementation passed exact stage, full-logit, generated-token and KV/indexer
cache comparisons, but reduced sustained throughput by approximately 6.5-8.2%.
The feasibility gate required at least 5% improvement in repeated ordinary
creative and coding trials. Production changes were therefore reverted.
No wheel was built or installed, and the existing TabbyAPI package remains
unchanged. Research utilities, reports, raw results and the rejected source
snapshot remain available for review.

The earlier disposable probe showed a real opportunity: approximately 16%
ordinary-decode improvement, confirmed on coding. A later same-process check
still showed a 12.5% prototype gain. That prototype did not pay the full cost of
production eligibility/binding/boundary checks or publishing the intermediate
caller residual at the existing IR boundary. The implementation demonstrated
that its extra overhead exceeded the savings. Graph coverage alone was not an
adequate success criterion.

This is a rejection of the evaluated Python-orchestrated graph plan, not proof
that HY4 can never benefit from a compiled IR implementation. A new compiled
identity-HC operation and boundary plan would require another measured
feasibility gate, ABI/binding work and regression campaign. That larger follow-on
is unvalidated and is not presented as a delivered optimization.

## Provenance and completed phases

- Original branch: `integration/v1.6.8-native-ir-tp-moe`.
- Base and final HEAD: `ef5820e6f6e76c9ecbb30909084f1dde475da255`.
- Dedicated branch: `native-ir/hy4-flash`, created only after preserving the GO
  assessment at `native-results/hy4-flash/feasibility-before-production.md`.
- Environment: TabbyAPI Python 3.13.12, Torch 2.9.0+cu128, CUDA 12.8,
  driver 610.88, Windows/WDDM. All Python invocations used
  `D:\tabbyAPI\venv\Scripts\python.exe`.
- Required `CUDA_VISIBLE_DEVICES=2,1,0` and `EXL3_NGRAM_STREAM=1` were applied
  before imports. The existing `util/v166_test_progress.py` stdio bootstrap
  raised the CRT limit to 4096. No new dependencies or environments were added.
- Completed: source/checkpoint/hardware research, stock baseline and topology
  investigation, isolated probes, guarded implementation, focused tests, native
  regression suite, actual-checkpoint parity, repeated matched performance,
  overhead profiles, rejection, source/package restoration verification.
- No commits, merges, pushes, resets or changes to the original branch's ref.

The [feasibility report](native_hy4_flash_feasibility.md) contains architecture,
checkpoint, logical/physical GPU mapping, storage and prior-IR analysis.
All campaigns use the same existing EXL3 checkpoint through its junction.
The directory says 4.00 bpw; the converter metadata records 4.14 bits and its
component overrides. Neither weights nor quantization were modified.

## Evaluated implementation

The attempted source is archived under `native-results/hy4-flash/guarded-v1/`.
It was evaluated through source imports paired with the unchanged installed
native extension; no compiled-kernel or arithmetic changes were made.

| File | Attempted change | Final disposition |
|---|---|---|
| `exllamav3/modules/native_hy4.py` | Bounded identity-HC begin/middle/finish plans, static owned buffers, three captured stages, runtime guards and binding signatures | Removed from production; archived |
| `exllamav3/modules/native_plan.py` | HY4 emitter registration | Reverted |
| `exllamav3/modules/transformer.py` | Registration at the existing IR hook and plan invalidation on load/unload | Reverted |
| `util/native_plan_validation.py` | Clear HY4 plans when switching backend | Reverted |
| `tests/test_native_hy4.py` | Precision, input-storage, boundary, stream and release tests | Archived with rejected implementation |

The three stages captured stock identity mix, RMSNorm and HC apply kernels.
FP32 collapse/residual arithmetic, both post norms and the scale-2 identity
gates were preserved. Attention, latent MoE, Engram, DFly, sampling, KV/indexer
state and placement remained upstream. The caller residual was published at
both middle and finish, preserving the existing IR contract.

Eligibility was limited to exact HY4 module types/configuration, B1-3/Q1-6,
FP32 contiguous residuals with four streams and width 3072, supported norm
weights, matching placement, no TP/offload and supported request modes.
Unsupported requests fell back before mutation. Plans owned their buffers,
were specialized by device/shape/thread/stream, checked changing weight
bindings and rejected incompatible sublayer boundaries. No eager identity-HC
IR implementation or native TP support was added.

## Correctness and regressions

The focused GPU suite passed **38 tests** in 1.46 seconds. It covered all
36 combinations of B1-3, Q1-6 and FP16/BF16 norm weights; each used changing
input storage and ordinary/large FP32 residuals. The large residual case would
detect accidental FP16 collapse before normalization. Additional checks covered
transactional invalid-boundary rejection, wrong-stream rejection, buffer
release, registration and CPU/global-graph-disabled fallback.

The broader existing native IR suite passed **428 tests and 305 subtests** in
66.18 seconds, including those new tests, native MoE guards and assignment tests.
Existing staged pytest dependencies were reused. The initial invocation without
that existing dependency path failed at pytest import; both logs are preserved.
The later guard addition for `skip_mm_embeddings` and validation-helper cache
clearing was exercised by the actual-model campaign, but the entire broad suite
was not repeated after those small edits. All of them have now been reverted.

Actual checkpoint audit: six stock/native pairs, B1/B2/B3 crossed with zero/five
draft tokens, 18 output tokens per session. Each native execution compared
begin, middle, published middle residual and finish against the stock math
using the actual attention/MLP outputs and actual weights. All **168 distinct
block-stage labels** were exercised in each native audit. Full output-logit
tensor SHA256 sequences and full initialized KV/indexer/pool tensor SHA256
maps matched exactly. Caches were zeroed before each paired audit to make
unused/padded storage deterministic. Generated IDs and accepted/rejected draft
counts also matched exactly. These slow shadow-audit timings are excluded from
performance conclusions.

All completed matched timing pairs also produced identical token sequences and
draft acceptance/rejection counts. A saved comparison script asserts these
properties; `implementation-single/comparisons.json` records the results.
Native snapshots showed all 42 blocks active. Six actual-model B/Q
specializations per block had been captured by the performance phase, totaling
756 stage captures; that count stayed constant through measured requests.
Intermediate Q2-5 shapes were covered by the focused arithmetic tests, not
claimed as separate full-model audits.

These checks do not establish all production readiness. Actual model reload,
long-context native parity/performance, native split-device validation and
current-checkpoint GLM/Qwen/Nemotron/DeepSeek integration runs were not pursued
after the performance gate failed. No claims of those validations are made.
Shared edits were reverted instead of shipping partially validated behavior.

## Matched performance

`implementation-single/` is the principal controlled campaign. One logical
CUDA 0 RTX PRO 6000 96 GB GPU, max batch three, max prefill chunk 2048, FP16 MLA
cache capacity 16384 and history six. Target and five-layer DFly were loaded
throughout, including ordinary requests that disabled drafting. Native plans
also remained resident during paired stock requests. Native on/off was toggled
between requests; all other settings and prompts were identical. Sampling was
greedy, seed 1234, no stop strings/EOS stopping, no n-gram speculation, upstream
graphs enabled and OpenMP blocktime zero. Engram was always `trellis_disk`.

Three repetitions per single-session workload used 512 output tokens each,
with the middle repetition reversing stock/native order. Concurrent ordinary
trials used two repetitions of 256 tokens per independent session. Warmup and
audits preceded timing. Prompt histories were populated: 67 tokens for creative
and each concurrent session, 66 for coding, zero cached prompt tokens.

| Workload | Stock tok/s | Guarded IR tok/s | Absolute change | Change |
|---|---:|---:|---:|---:|
| Creative, no drafts | 28.695 | 26.449 | -2.247 | -7.83% |
| Coding, no drafts | 28.680 | 26.328 | -2.352 | -8.20% |
| Creative, five drafts | 28.985 | 27.008 | -1.977 | -6.82% |
| Coding, five drafts | 43.572 | 40.603 | -2.969 | -6.81% |
| Two sessions, no drafts, aggregate | 47.513 | 44.444 | -3.069 | -6.46% |
| Three sessions, no drafts, aggregate | 65.652 | 61.399 | -4.253 | -6.48% |

Entries are medians, including the midpoint of two concurrent trials.
Per-session B2 rates were about 23.76 stock versus 22.22 native; B3 about
21.88 versus 20.47. Aggregate is summed decoded intervals divided by the
longest generation interval. Single-session rate is
`(new_tokens-1)/time_generate`. No cumulative retained improvement exists.

Timing requests allocated approximately **78.584 GiB** on logical 0; logical
1/2 had no model allocations. Host RSS was approximately **3.41 GiB**. These
matched runs retained graph caches on both sides, so they do not isolate the
graph plan's incremental memory cost. There is no claimed memory saving.
Raw records retain exact allocations/reservations, TTFT, prompt timings,
arrival intervals and CPU time. Ordinary execution consumed about one CPU-core
equivalent; five-draft runs about 1.19-1.36. Draft output arrives in bursts, so
iteration-gap timing is not single-token compute latency.

Absolute rates differ from earlier independent stock campaigns. Those used
different draft residency/cache history and ran at different times. The table
uses only interleaved, same-process controls; it does not mix those baselines.

### Direct prototype/production overhead check

A fresh process without the drafter, otherwise the same short-cache settings,
warmed each mode before a 256-token request:

| Mode | Decode tok/s | Versus stock |
|---|---:|---:|
| Stock | 26.550 | control |
| Disposable stage prototype | 29.869 | +12.50% |
| Guarded implementation | 24.416 | -8.04% |

This single diagnostic triplet is not a substitute for the repeated campaign.
It establishes that the earlier prototype advantage did not simply disappear
between process launches. Both native versions captured the same mathematical
work, but only the implementation paid its full guarding/boundary contract.

Separate 32-step CPU/CUDA profiles show 84 graph launches per stock step and
210 per guarded/prototype step. More graph coverage therefore did not predict
throughput. Guarded `get_native_block` accumulated about 205 ms for 1344 calls;
stage `_validate` accumulated about 117 ms for 4032 calls. The guarded trace
also contains 1344 more tensor `copy_` calls than the prototype, matching one
extra intermediate residual publication per block and step. Instrumentation
substantially changes timing and nesting; these totals are diagnostic evidence,
not additive unprofiled latency or a promised saving from removing checks.

The CUDA trace's GPU-activity unions were approximately 359 ms stock, 394 ms
guarded and 368 ms prototype over their respective profiled spans. Neither
those ratios nor profiler throughput is used as steady-state GPU utilization.
The existing independent telemetry helper sampled the diagnostic triplet at
about one-second intervals. Approximate request windows gave median GPU busy
36% stock, 34% guarded, 40% prototype, with SM clocks near 2250 MHz throughout.
Memory busy was 19/18/22%, power roughly 143/137/149 W. These small samples
corroborate host-dispatch sensitivity; they do not prove bandwidth saturation.
Full GPU, host, PCIe and counter metadata remain in `overhead/telemetry/`.

The production guards were not removed to recreate prototype performance.
A compiled implementation could potentially amortize this overhead, but the
existing compiled IR lacks HY4's identity-HC plus post-normalization semantics.
That is a separate implementation/validation surface, not a configuration fix.
The current approach failed its declared gate, so no further production scope
was retained on the basis of a theoretical gain.

## Streaming, context and topology

All successful loads verified four `NGramEmbedding` tables with
`mode='trellis_disk'`, `on_disk=True` and disk-backed stores. TP rank evidence
also showed four owner tables before its warmup failure. Environment presence
alone was not treated as proof. Exact logits/cache/generation comparisons
exercised the actual retrieval integration; isolated random table-row oracles
were unnecessary because no retrieval code was changed.

The pre-implementation Engram worker-prefetch probe produced only about +0.7%
median ordinary throughput; inline early prefetch was slower. It was rejected.
OpenMP blocktime zero gave about +0.1% in its matched probe. Neither is retained
or reported as an HY4 native IR gain. Windows small gathers remain synchronous
at the Python call boundary; earlier scheduling does not automatically overlap
them with GPU work.

Stock populated-context tests completed twice each at 8192/32768/65536/131072
tokens, with 128 output tokens and cache capacity 134144. Decode rates were
approximately 16.90/16.86/16.79/13.34 tok/s. Prefill at 32K/64K/128K was about
9.40/19.01/38.62 seconds. Native long-context work was stopped after the short
gate failed; these are **stock** measurements, not a native comparison.

Two-GPU layer splitting worked at about 25.6-27.0 creative tok/s; three-GPU
splitting at about 21.8-22.7. TP2/TP3 both loaded with streaming but failed before
generation: `prev_ids` was a raw tensor in the native worker command rather
than shared-arena transport. DFly also independently excludes TP in current
source. No native TP or speculative TP performance is claimed. The feasibility
report and raw logs contain placement, memory and exact failure evidence.

## Restoration, packaging and serving

After archiving the candidate, its new production module/test were removed and
the three existing-file edits were reversed individually. No unrelated files
were reset, stashed, deleted or overwritten. `git diff HEAD` is empty. Both the
dedicated branch and original development branch still reference the original
base commit. The dedicated branch remains selected to preserve the investigation
context; there are no retained production edits on it.

`restoration-proof.json` verifies that **every checkout package Python file is
byte-identical to the installed TabbyAPI counterpart**, the compiled extension
hash still matches the initial environment, the original branch ref is intact,
CUDA enumeration is correct and `_getmaxstdio()` returns 4096. Installed package:
`D:\tabbyAPI\venv\Lib\site-packages\exllamav3`, version
`1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1`. Unchanged extension SHA256:
`fb707b5fc00f78aa2003ffd268b7d2ac9eced81b8ada00556d3d2b989c068bb2`.

The existing `util/package_wddm_wheel.py` staging workflow was reviewed: verify
the prior wheel, reuse unchanged compiled components only when source matches,
run Tabby's Python `setup.py build_py bdist_wheel --skip-build` with the established
build configuration, verify payload hashes, preserve rollback and install with
`--no-deps`. The candidate failed before packaging, so **wheel filename,
installation command and new-package HTTP validation are not applicable**.
No installation occurred and no installed-package rollback was necessary.
Actual TabbyAPI HTTP creative/coding/concurrency/long-context validation was not
run for the rejected candidate. Internal backend results are not labeled HTTP
results. Persistent TabbyAPI configuration was not changed.

## Reproduction and remaining work

Raw evidence root: `native-results/hy4-flash/`. Important directories are
`single`, `experiments`, `stage-probe`, `draft5-probe`, `split2`, `split3`,
`tp2`, `tp3`, `implementation-single`, `overhead`, and `guarded-v1`.
The failed first drafter harness and first pytest invocation are also preserved.
`final-comparisons.json`, `telemetry-summary.json`, `restoration-proof.json`,
JUnit XML, logs and saved harness/spec/invocation files provide the audit trail.

```powershell
$env:CUDA_VISIBLE_DEVICES='2,1,0'
$env:EXL3_NGRAM_STREAM='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$python='D:\tabbyAPI\venv\Scripts\python.exe'
& $python -I util/compare_hy4_research.py native-results/hy4-flash/implementation-single
& $python -I util/analyze_hy4_research.py native-results/hy4-flash/overhead
& $python -I util/finalize_hy4_research.py
```

Original candidate run command, requiring the archived source to be restored
in an isolated review checkout first:

```powershell
& $python -I util/hy4_research.py run --output <fresh-directory> `
  --spec native-results/hy4-flash/implementation-spec.json --drafts 5 `
  --native --package <review-checkout>
```

`guarded-v1/tracked.patch` records existing-file changes; the archive also holds
the new module/test and exact changed-file snapshots. Apply only in a compatible
isolated checkout of the recorded base. The harness now refuses `--native` when
the archived HY4 module is absent, preventing a silent stock run from being
misreported as validation. The disposable probe remains diagnostic only.

For current execution, one 96 GB GPU with streaming is the simplest validated
placement. Five-draft DFly helps the measured coding workload considerably;
creative gains are much smaller. Ordinary batching improves aggregate throughput
while reducing each session's rate. Long-context storage/PCIe conclusions remain
limited by unflushed storage caches, sparse counter sampling and no independent
bandwidth stress test. No precise attribution of multi-GPU overhead is claimed.

Future work should start with a cheap, correctly guarded compiled identity-HC
prototype and remeasure its full overhead before deployment work. TP history
transport is a separate correctness investigation. There are no retained HY4
production changes to merge, no new runtime dependencies and no upstream model
implementation divergence from this investigation.
