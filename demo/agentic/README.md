# Verified agentic optimisation — Phase 0 harness (Plan P)

`docs/plans/PLAN_P_VERIFIED_AGENTIC.md` is the design. This
directory is its Phase 0: a **scripted mutator** (no LLM)
enumerates transform proposals per workload; `agentic_harness`
drives each through the real Semantic Leases pipeline and
executors, oracle-checks every accepted execution, and records
a verdict per proposal:

- `ACCEPTED` (with `profitable` flag; unprofitable accepts are
  labelled `legal_unprofitable` in the reason field)
- `REFUTED_RUNTIME:<reason>` — evidence refuted the claim on
  this data (region rejected, FP plan unmeetable / stream
  budget exhausted, executor fail-closed, backend unavailable)
- `INVALID:<reason>` — schema/range violation (closed keys)
- `ORACLE_VIOLATION` — execution completed but breaches the
  oracle/bound. **Gate: must stay 0.**

Proposal kinds (Phase 0): `fp_plan` (rel_tol/abs_ulps/
stream_budget/deterministic_cross_device), `parallelise`
(mode auto/cf/atomic/staged/sequential), `backend`
(cpu/metal/nvptx), `window` (size). Tolerances in proposals
are clamped to contract values when the contract sets them
(proposals may spend budget, never raise it). Wavefront,
density and fuse kinds are schema-reserved for later phases.

## Build and run

```bash
bash scripts/build_llvm_plugin.sh
bash demo/agentic/run_phase0.sh   # contracts + harness + grids + summary
```

Workloads: `fp_uniform`, `fp_zipf` (fp-certified generator
shape), `fp_cancel` (stream-budget demo pattern), `int_cf`
(distinct-in-window), `int_dup` (duplicate-heavy). Contracts
are pass-generated from `compiler/tests/positive/indirect_add`
(int) and `fp_indirect_add` (FP).

## Phase 0 results (2026-12-13, WSL2 x86_64 + RTX 5090)

65 proposals (15 FP x3 workloads, 10 int x2). **Oracle
violations: 0** (gate met). Summary per workload:

| workload | accepted | profitable | refuted | invalid | best speedup |
|---|---:|---:|---:|---:|---:|
| fp_uniform | 9 | 0 | 4 | 2 | 0.08x |
| fp_zipf | 9 | 0 | 4 | 2 | 0.07x |
| fp_cancel | 9 | 0 | 4 | 2 | 0.10x |
| int_cf | 6 | 3 | 2 | 2 | 1.56x |
| int_dup | 6 | 3 | 2 | 2 | 6.28x |

Behaviour notes (all verdicts oracle-checked):
- **Mode adaptation by data**: explicit `cf` accepted on
  int_cf, refuted (`executor_not_started`) on int_dup;
  explicit `atomic` vice-versa. `auto` profitable on both.
- **FP certified proposals accepted but unprofitable** vs the
  bare sequential loop at n=200k (pipeline/executor overhead
  dominates; the certified win is vs the legacy submit path,
  28-38x in `--fp-certified`, not vs a bare loop).
- Adversarial: tolerance 1e-12 refuted (region rejected);
  negative tolerance and unknown kind `INVALID`; metal
  backend refuted unavailable off-macOS; legacy proposal
  (no fp_plan) refuted `legacy_tree_ignores_caller_deltas`.
- NVPTX-backend proposals accepted but transfer-bound at
  these scales (0.25-0.36x int, ~0.00x FP).

Two runtime findings from Phase 0, both fixed same-day:
1. **Multi-window FP soundness**: executor preflight planned
   every window against the initial state; when a destination
   accumulates across windows, planned bounds underestimate
   (harness oracle violations pre-fix). Fixed by simulating
   execution on a scratch copy during preflight
   (`fp_apply_segment_plan` shared between backends and
   executor); regression test `test_fp_multiwindow_growth`.
2. **Legacy tree kernels ignore caller deltas** (recompute
   `work()` deltas): executor now fails closed when
   uncertified + caller deltas are combined instead of
   silently misexecuting.

## Phase 1 results: feedback policy vs random search (K3)

`policy.py` (reason-directed repair) + `run_policy.py`
(budget 12 evals/workload, separate verdict caches per arm,
samples-to-first-win primary metric, censored at 13):

| workload | policy outcome | policy steps | random steps-to-profitable | random best |
|---|---|---:|---|---:|
| int_cf | profitable | 2 | [3,1,1] median 1 | – |
| int_dup | profitable | 2 | [3,1,1] median 1 | – |
| fp_zipf | exhausted (no profitable exists) | 5 (first accept at eval 2) | first-accept [1,3,1] | – |

**K3 verdict (pre-registered: beats random search on median
steps-to-first-win): NOT met** on these small proposal
spaces — random samples land on profitable proposals
immediately with decent probability, while policy starts
deliberately wrong. Policy value shown instead: deterministic
bounded repair (profitable in exactly 2 steps from a refuted
start on both int workloads; guaranteed termination with a
diagnosed outcome). K3 should be re-measured in Phase 3's
larger transform space, where random hit-rates fall (cf.
ComPilot's 36% runnable rate). Measurement caveats (cache
separation, censoring) are in `run_policy.py`.

## Phase 2 smoke: session-LLM proposals

One-shot proposals by the session agent from Phase 0/1
verdicts (`llm_proposals.py`), judged by the same verifier:
- Round 1 (windows 8192/16384): **0/4 accepted** — all
  `region_rejected`: window sizes exceed the contract
  evidence budget (4096). The verifier caught what the
  proposer missed; the Phase 0 grid had shown this already.
- Round 2 (window 4096): **4/4 accepted**, int_cf cf 1.56x
  profitable, int_dup atomic 3.20x profitable, both FP
  certified-legal (unprofitable vs bare loop at this scale,
  as in Phase 0). 0 oracle violations throughout.

Single-session smoke only — not a benchmark. External-model
comparison (frontier vs flash-class vs open-weights) under
the identical protocol is future work.

## Phase 3 results: fused dual-output execution (2026-12-13)

New `dual_fp` workload (two FP outputs, one shared index
stream) and `fuse` proposal kind (`run_phase3.sh`). Fused =
one pipeline/evidence pass shared by both outputs (second
output's certs via `evaluate_window`), per-output bounds
simulated and certified separately; unfused = two full
pipelines + two executions. Totals include pipeline time.
7 proposals, **0 oracle violations**:

| proposal | total ms | vs unfused |
|---|---:|---:|
| unfused cpu | 44.28 | 1.000 |
| fused cpu | 41.71 | **0.942** |
| unfused nvptx | 12861.9 | 1.000 |
| fused nvptx | 13233.8 | 1.029 |

Phase 3 gate (a clone-transform family with measured wins
under the verifier): **met on CPU** (one pipeline pass saved;
~6% at this scale where execution dominates), not on NVPTX
(transfer-bound; fusion does not amortise managed-memory
migration). Note: the "adversarial" tol=1e-12+fuse proposal
was *accepted* — correctly: with abs_ulps=4 the allowance
is dominated by the ulp term and Fp64Accum certifies it
(oracle-verified). The mutator's expectation was wrong, not
the verifier. IR-level body fusion (pass-constructed clones)
remains future work; executor-level fusion captures the
evidence/traversal saving measured here.

## Phase 4 results: confirmation acceptance + split (2026-12-13)

`run_phase4.py`: proposals must be profitable/legal on a
*calibration* stream (seed 424242) **and** on a *holdout*
stream (seed 777777, different data) to count as wins.
Splits: A = {int_cf, fp_uniform} (reference), B = {int_dup,
fp_zipf, fp_cancel, dual_fp} (held-out). Harness timings are
median-of-3 (single sub-ms runs on this host proved
noise-dominated — an early Phase 4 run failed int_dup on a
timing spike; median-of-3 fixed it).

| workload | split | policy outcome | steps | holdout speedup | random median steps |
|---|---|---|---:|---:|---:|
| int_cf | A | win | 2 | 1.478 | 1 |
| fp_uniform | A | win (accepted) | 2 | 0.040 | 1 |
| int_dup | B | win | 2 | 2.369 | 1 |
| fp_zipf | B | win (accepted) | 2 | 0.059 | 1 |
| fp_cancel | B | win (accepted) | 2 | 0.100 | 1 |
| dual_fp | B | win (accepted) | 1 | 0.027 | 1 |

- **Split gate PASS**: policy holdout-speedup geomean
  (profitable-mode int workloads) A=1.478, B=2.369 >= 0.8*A.
  (Single-workload geomeans — small-n caveat applies.)
- **K3 (median steps-to-first-win beats random): still not
  met** — random median is 1 everywhere in these small
  spaces; policy's deterministic bound is <=2 steps from
  deliberately bad starts, random worst-case is censored
  (13) on some seeds. Re-measure where random hit-rates are
  low (Phase 3b IR-fusion space) before claiming more.
- **K4 tax**: confirmation costs exactly 1 extra evaluation
  per candidate win (0.3-8.4 ms at harness scale); exceeds
  10% of a *single* run's saving but amortises to ~0 over
  repeated executions of an accepted proposal (the
  deployment case). Reported both ways, per the gate text.

## Phase 3b results: IR-level loop fusion (2026-12-13)

New `indirect-update-fuse` pass (function pass, opt-in via
`-passes=...`, never in EP): fuses adjacent dual-scatter
loops on promoted IR when trip counts/index expressions
match (SCEV), outputs are AA-disjoint, no load in either
loop may alias the other loop's output, single-store
straight-line bodies, no escaping SSA values. Shared
exit/header block shape handled. The fused loop is then
recognised as two regions by the indirect-update pass.

Gates (`compiler/tests/run_tests.sh`, LLVM 18 WSL2; plugin
also compile-verified under MSYS2/LLVM 23):
- `dual_scatter` (restrict): **fused**, runtime equivalence
  vs unfused binary PASS (identical checksum).
- `dual_alias` (no restrict): refused.
- `dual_diff_trip`: refused.
- `dual_cross` (second loop reads first output): refused.
- Full LLVM suite 79 PASS.

This is the larger transform space K3 needs: random search
must now also hit the narrow legality conjunction (trip +
index + disjointness + no cross-loads), where policy-style
repair from reason codes has something to work against.

## LLM arm via headless OpenCode (session model)

`run_llm_arm.py` drives `opencode run --model <m>` in a
dedicated archived session per workload chain (session ids
match `^ses…`; the caller's session is never reused or
disturbed). Default model is the session model
(`opencode-go/muse-ember-1.1-free`), overridable via
`--model`. Prompt carries the schema, verdict semantics,
and history; proposals are parsed from `part.text` events
and judged by the same confirmation-holdout rules.

Wiring lessons (all diagnosed from raw output): session ids
must match `^ses`; without explicit machine-protocol framing
the headless agent treats prompts conversationally and asks
clarifying questions instead of emitting JSON; refuted
rounds must not feed back bogus speedups (executor never
started). With verdict-semantics guidance in the prompt:

| workload | outcome | rounds-to-win | holdout speedup |
|---|---|---:|---:|
| int_dup | win | 1 | 6.77x |
| int_cf | win | 1 | 1.56x |
| dual_fp | win (fused) | 1 | accepted (0.006x vs seq) |

Single-sample arm (one chain per workload): the LLM beats
policy (2 steps) and random (medians 4/3/3) on
steps-to-first-confirmed-win here, *with full schema +
verdict-semantics briefing* — cold-start behaviour is the
Phase 2 smoke rounds (refuted first, accepted second).
External-model benchmarking (other providers via `-m`)
remains future work; the driver is model-agnostic.

## Pattern-specialised executors: prefetch experiment (2026-12-13)

Lookahead prefetch added to the CPU CF scatter loops
(AVX2 + scalar fallbacks) in `backends.cpp`, distance via
`SL_PREFETCH_DIST` env (default **off**). Measured with the
interleaved A/B bench (`run_prefetch_bench.sh`, span 1M
destinations, 4M iterations, median-of-3 interleaved):
CF off 32.2 ms vs auto 34.1 ms — **no defensible benefit**
on this contended host; an earlier sequential A/B suggested
a win that interleaving exposed as drift. Prefetch in the
atomic loop measurably *hurt* (cacheline bouncing) and was
removed. Mechanism retained opt-in for quieter hardware /
larger spans; default-off is the honest shipping posture.
Executor suite unchanged (165 PASS; prefetch is hint-only
and bounds-checked, correctness invariant).

## K3 re-test in the enlarged space (2026-12-13)

`run_k3.py`: budget 20 samples, 5 random seeds, separate
caches per arm, confirmation holdout required for wins.
Win = confirmed profitable (int) / confirmed fused-accepted
(dual_fp). Random space enlarged (legacy tolerances,
unavailable backends, over-budget windows all sampled):

| workload | policy steps | random median steps | random list | K3 |
|---|---:|---:|---|---|
| int_dup | 2 | 4 | [9,4,2,2,11] | PASS |
| int_cf | 2 | 3 | [7,3,2,2,10] | PASS |
| dual_fp | 2 | 3 | [5,5,3,3,2] | PASS |

**K3 now met** (policy deterministic 2 steps via reason-code
repair vs random medians 3-4 with censored tails to 11).
First attempt at int_dup cycled on a confirmation timing
spike (sub-ms single-run noise); harness timings hardened
to median-of-5 and policy window escalation capped at the
contract budget, then clean pass — both fixes disclosed in
HANDOFF. Session-LLM arm (knowledge-loaded from Phase 0-3
verdicts): dual_fp fused proposal accepted first shot;
int workloads took 2 rounds in the Phase 2 smoke (round 1
region_rejected on over-budget windows). LLM steps-to-win
ties policy (2) on int, wins round 1 on dual_fp.

## K3 at scale (2026-12-13, `run_k3scale.py`)

20 random seeds/workload, bootstrap 95% CI on the median.
Int workloads at n=400000 (sub-ms confirmations at n=60000
proved noise-fragile; evaluator now retries holdout once
on the same stream, cache-bypassed):

| workload | policy steps | random median [CI95] | K3 |
|---|---:|---|---|
| int_dup | 2 | 9.5 [4.5, 12.0] | PASS (below CI) |
| int_cf | 2 | 3.5 [2.0, 6.5] | PASS |
| dual_fp | 2 | 3.0 [1.5, 5.0] | PASS |
| fp_zipf | 2 | 1.0 [1.0, 1.0] | FAIL (saturated metric) |
| fp_cancel | 2 | 1.0 [1.0, 1.0] | FAIL (saturated metric) |

FP accepted-mode saturates (nearly every valid random sample
is certified-accepted, median 1) — no discrimination possible
there; K3 verdicts apply to the profitable/structural wins.
First int_dup attempt exhausted via a holdout timing spike
chain-dead-end; retry + larger n fixed it (both disclosed in
HANDOFF). Policy is deterministic (one chain/workload);
random CIs are over seeds, ComPilot-style bootstrapping.

## Publication scale-up (2026-12-14, `run_k3pub.py` + `run_llm_arm_rep.py`)

K3 rerun at 50 seeds/workload, budget 30, fresh seed offsets
(9100+s; disjoint from the 3100+s scale run), same streams /
evaluator / win definitions. Bootstrap median CIs use 5000
resamples; win-rate CIs are Wilson. **K3-strong** = policy steps
at or below the random median CI lower bound.

| workload | policy steps | random median [CI95] | win-rate [Wilson] | K3 / K3-strong |
|---|---:|---|---|---|
| int_dup | 2 | 5.0 [3.0, 6.5] | 50/50 [0.93, 1.00] | PASS / PASS |
| int_cf | 2 | 3.0 [2.0, 3.0] | 50/50 [0.93, 1.00] | PASS / PASS |
| dual_fp | 2 | 3.0 [2.0, 5.0] | 50/50 [0.93, 1.00] | PASS / PASS |
| fp_zipf | 2 | 1.0 [1.0, 1.0] | 50/50 [0.93, 1.00] | FAIL (saturated metric) |
| fp_cancel | 2 | 1.0 [1.0, 1.0] | 50/50 [0.93, 1.00] | FAIL (saturated metric) |

Random search always finds a win within budget 30 (win-rate
saturates); steps-to-win remains the discriminating metric.
FP accepted-mode saturation unchanged (median 1: nearly every
valid random fp_plan sample is certified-accepted).

LLM arm repeated (`run_llm_arm_rep.py`, session model, 3 fresh
chains/workload, round cap 4, unchanged single-chain driver):
9/9 chains won - int_dup rounds-to-win [1, 1, 2], int_cf
[1, 1, 1], dual_fp [1, 1, 1]. Consistent with the earlier
single-sample round-1 wins (int_dup 6.77x, int_cf 1.56x, dual
fused), now with repetition.

## External model arm via OpenCode Go (2026-12-14)

Same repeated protocol (`--model opencode-go/gpt-6-luna`, chosen
for family diversity vs the session model and US hosting;
DeepSeek V4 Pro was the first pick but is region-blocked by the
org privacy setting for China-hosted models - enabling "Allow
models hosted in China" in the OpenCode Go console would unlock
that family):

| workload | session model wins/rounds | gpt-6-luna wins/rounds | gpt-6-luna win speedups |
|---|---|---|---|
| int_dup | 3/3, [1,1,2] | 3/3, [1,1,1] | 3.75x, 5.73x, 1.56x |
| int_cf | 3/3, [1,1,1] | 3/3, [1,1,1] | 1.50x, 1.56x, 1.48x |
| dual_fp | 3/3, [1,1,1] | 3/3, [1,1,2] | fused (win) |

Both models: 9/9 chains won, median rounds-to-win 1 on every
workload. The guidance-loaded machine protocol (schema +
verdict semantics in the prompt), not model choice, is the
discriminating factor at this task size; the executor's
confirmation-holdout gate kept every accepted win honest
across 18 chains total.
