# Plan P - Verified Agentic Optimisation: Proposals with Runtime Proofs

Status: concept expanded 2026-12-13 (user-selected next feature).
**Phase 0 DONE 2026-12-13** (`demo/agentic/`: harness +
mutator + summarizer; 65 proposals, 0 oracle violations;
surfaced and fixed two runtime issues - multi-window FP
preflight simulation and the legacy-delta fail-closed guard).
**Phase 1 DONE 2026-12-13** (reason-directed repair policy:
profitable in 2 steps from refuted starts on both int
workloads; K3 not met on median steps-to-first-win in these
small spaces - random median 1 - recorded honestly in the
demo README; re-measure in Phase 3's larger space).
**Phase 2 smoke DONE 2026-12-13** (session-LLM one-shot
proposals: round 1 0/4 region_rejected on window>budget,
round 2 4/4 accepted, 2 profitable, 0 violations).
**Phase 3 DONE (scoped) 2026-12-13**: executor-level fusion
(`fuse` proposal kind on the dual_fp harness workload) -
CPU fused/unfused total 0.942x (gate met), NVPTX 1.029x
(no win, transfer-bound), 0 oracle violations. IR-level
body fusion deferred.
**Phase 4 DONE 2026-12-13**: confirmation-holdout acceptance
(calibration + unseen-seed streams), split A/B (B geomean
2.369 >= 0.8*A PASS, single-workload geomeans caveated),
K3 re-measured in enlarged space - still not met on median
steps (random median 1; policy bounded <=2).
**Phase 3b DONE 2026-12-13**: IR-level dual-scatter loop
fusion pass (`indirect-update-fuse`, promoted IR, proved
legality conjunction; fused loop emits 2 regions; runtime
equivalence gated; LLVM 18 suite 79 PASS + MSYS2/LLVM 23
compile-verified). **K3 re-test DONE 2026-12-13**: enlarged
space (fuse kind, legacy tolerances, unavailable backends,
over-budget windows) - policy 2 steps vs random medians
4/3/3 on int_dup/int_cf/dual_fp, K3 PASS (first attempt
timing-noise cycle diagnosed and fixed via median-of-5
timings + escalation cap). **K3 at scale + fusion extensions
DONE 2026-12-13**: 20 seeds x 5 workloads with bootstrap CIs
(policy 2 steps vs random medians 9.5/3.5/3.0 on the
discriminating workloads; FP accepted-mode saturates);
fusion pass extended to FP bodies and multi-block CFG
cloning (LLVM suite 82 PASS, LLVM 23 compile-verified).
**Publication scale-up DONE 2026-12-14**: K3 at 50 seeds x 5
workloads, budget 30, fresh seed offsets (`run_k3pub.py`) -
policy 2 steps vs random medians 5.0/3.0/3.0 on the
discriminating workloads, K3 PASS and K3-strong (policy at or
below the random median CI lower bound) on all three; FP
accepted-mode still saturates (median 1); random win-rate
within budget saturates at 50/50 everywhere (Wilson lower
bound 0.93), so steps-to-win stays the discriminating metric.
LLM arm repeated 3 chains/workload (`run_llm_arm_rep.py`):
9/9 wins, rounds-to-win int_dup [1,1,2], int_cf/dual_fp all
round 1. **External-model arm DONE 2026-12-14**: same repeated
protocol with `opencode-go/gpt-6-luna` (OpenCode Go; DeepSeek
V4 Pro region-blocked by org privacy setting for China-hosted
models): 9/9 wins, int_dup [1,1,1] (3.75x/5.73x/1.56x), int_cf
[1,1,1], dual_fp [1,1,2] - statistically indistinguishable
from the session model (also 9/9, median round 1 everywhere);
the prompt protocol, not the model, discriminates at this
task size. External benchmarking under the Plan P protocol is
complete for one external model; additional families unlock
once the China-hosting console toggle is enabled.
Kill criteria in section 5 are pre-registered; shadow-mode
only until the Phase 2 gate passes (the PLAN_I precedent).

## 1. Concept in detail

### 1.1 The bottleneck in agentic compiler optimisation

A fast-moving literature now uses learned agents to *propose*
loop optimisations and lets a compiler check them:

- **ComPilot** (PACT 2025, Merouani et al.): an LLM proposes
  Tiramisu schedule sequences; a lightweight validity check then
  a polyhedral legality check (Tiramisu) filters them; legal
  schedules are compiled, timed, and the speedup reported back
  as feedback over up to 30 dialogue iterations. Results:
  geometric-mean speedup 2.66x over unoptimised code on
  PolyBench (150 instances), 3.54x best-of-5 runs. But only
  **36.1% of proposals are runnable** (31.4% invalid, 32.5%
  illegal; ~60% illegal at iteration 1, falling with feedback);
  kernels with complex dependences (cholesky, durbin, ludcmp)
  drop below 5% runnable and show ~1x speedup. The authors'
  own conclusion: roughly two-thirds of propositions are
  unproductive attempts.
- **Pearl** (ICS 2025): a deep-RL agent selects transform
  sequences inside Tiramisu (56 actions: parallelise, unroll,
  tile, skew, interchange, reverse per AST branch). 3.16x
  geomean over unoptimised code on its benchmark table,
  2.02x over the Tiramisu autoscheduler. The binding
  constraint is training cost: each experiment takes weeks,
  mitigated by legality/execution memoisation and actor-critic
  pre-training. Generalisation to unseen programs is the
  headline claim.
- **LOOPRAG** (ASPLOS 2026): retrieval-augmented LLM
  generation over SCoPs with a 4-round feedback loop
  (compilation / testing / performance ranking). Correctness
  of generated code is established by **mutation, coverage and
  differential testing** - empirical equivalence checking, not
  proof. Reports up to 11.20x/14.34x/9.29x over compilers on
  PolyBench/TSVC/LORE.

Common structure: a proposer (LLM/RL) explores a transform
space; a checker rejects most proposals; the survivors are
timed. The checker is always *static* (polyhedral legality) or
*empirical* (differential testing). Neither can certify the
transform classes this system exists for (section 1.3), and
both waste the majority of the search budget on proposals a
stronger checker could have decided - or decided *profitably*
- instead of merely rejecting.

### 1.2 Core thesis: ML proposes, verification disposes

**Thesis.** Give the agent a *runtime proof system* as its
checker instead of a static legality check. A proposal is a
machine-checkable claim ("this loop may execute with
conflict-free stores", "this FP segment may use Partial4",
"this nest may run level-by-level"); the Semantic Leases
evidence layer discharges or refutes the claim **per window,
on the actual data**, with the existing fail-closed machinery:
bounds proved, distinctness proved, alias obligations checked,
level geometry verified, FP bounds certified against contract
tolerance. Accepted proposals execute through the normal
leased executors; rejected ones fall back to the untouched
sequential loop. The agent never needs to be right - it needs
to be *worth checking*.

This generalises the lesson of PLAN_I (branch
`semantic-leases-ml/`, stopped at its kill gate): learned
components must not sit inside the trusted computing base;
"ML proposes, verification disposes" was that plan's proposed
deployment shape. Plan P is that deployment shape with the
roles made explicit and the proposer moved *outside* the
runtime (LLM, RL policy, scripted mutator, or human expert -
the protocol is proposer-agnostic). No learned component is
ever trusted; every claim is discharged by evidence.

### 1.3 Why static legality is insufficient for our transform class

The transforms where Semantic Leases already wins are exactly
those a polyhedral/static checker must refuse or cannot
express:

1. **Data-dependent destinations.** `A[idx[i]] += w[i]` with
   idx loaded from memory: legality (distinctness) is a
   property of the *values*, decidable only at run time.
   Polyhedral analysis cannot accept it; LOOPRAG-style
   differential testing can only sample it. Our inspector
   proves or refutes it per window (measured: PIC windows
   switch ConflictFree<->Atomic automatically as contention
   changes - the same binary adapts per window, zero source
   changes).
2. **Aliasing unknowns.** Index/output overlap is a runtime
   byte-range obligation (`index_output_alias: required`),
   discharged against the caller's actual buffers - including
   the ranked-materialisation subtlety where the verdict must
   be taken on the caller's stream, not the materialised copy.
3. **Dependence-carrying nests.** Wavefront/GS stencils are
   illegal to parallelise naively (ThreadSanitizer-proven
   races in our demo corpus) and legal only level-by-level.
   The contract carries dependence offsets/width/min-distance;
   the runtime verifies the level property per window before
   executing any diagonal. Static schedulers express this via
   skewing+tiling when shapes are affine and static; dynamic
   widths, widened residuals (+-32 rows, margin-proven
   columns), and flattened-dynamic forms are runtime-discovered
   facts, not static ones.
4. **Certified FP reassociation.** Changing accumulation order
   is a *numeric* transform with an error budget. SEG-CERT
   plans prove per-segment bounds (gamma ladder) against
   contract tolerances - including the stream-budget credit
   invariant (per-destination cumulative bounds <= cumulative
   allowances). No agent system today proposes FP
   reassociation with a certificate; static legality simply
   forbids it, differential testing can only sample it.
5. **Profitability is empirical.** A legal transform can still
   lose (PIC sweep: leased scatter is 4-6x *slower* than
   sequential at every tested scale, overhead ~54ns/particle
   vs 1-15ns work). Static checkers accept legality and hope;
   our verifier includes the calibrated cost model and can
   measure the realised stage breakdown (SL_PROFILE: prep /
   evidence / validation / scheduling / apply) and reject
   legal-but-unprofitable proposals. Acceptance therefore
   means *proved legal and measured profitable*, the two
   conditions ComPilot's pipeline checks separately (legality
   oracle, then timing) collapse into one evidence-gated
   decision with a bounded tax (leases ~0.04ms of a ~40ms
   window breakdown; evidence capped by contract budgets).

### 1.4 The proposal language

Proposals are JSON documents, schema-versioned alongside the
contract schema (COMPILER_ABI.md rules: additive fields,
validator accepts current+previous). A proposal names a target
(region id / function+loop fingerprint from the pass) and a
transform descriptor. Initial transform kinds (each maps to
machinery that already exists):

| kind | parameters | discharged by |
|---|---|---|
| `parallelise` | mode hint (cf/atomic/staged/seq), window size | inspector (bounds/distinct/coverage) + scheduler |
| `wavefront` | width (static/dynamic), min_distance | level-geometry verification |
| `fp_plan` | tolerance rel/abs-ulps, stream budget on/off, ladder restrictions (cross-device determinism) | SEG-CERT planner bounds + deep validation |
| `backend` | cpu/metal/nvptx, staged on/off | capability probes + cost model |
| `density` | theta | density measurement (Plan E) |
| `window` | window size | evidence budgets (may cause refutation -> fallback) |
| `fuse` | region set sharing an index stream | per-region verification (Phase 3+) |

Example:

```json
{"proposal_version": 1,
 "target": {"function": "deposit", "region": 1},
 "transforms": [
   {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0,
    "stream_budget": true},
   {"kind": "parallelise", "mode": "auto"},
   {"kind": "backend", "prefer": "nvptx"}],
 "rationale": "free text, ignored by the verifier"}
```

Rules: unknown fields/kinds are rejected (closed schema, like
the contract validator); the verifier never trusts numbers in
the proposal (tolerances are *requests* checked against the
contract's own bounds - a proposal cannot widen a contract
tolerance, only select within it); every proposal is logged
with its verdict for the metrics harness.

### 1.5 The verifier: three gates, one verdict taxonomy

Gate 1 - **Syntactic/schema.** Proposal parses, kinds and
parameters in range, target exists. Failure: `INVALID`
(ComPilot's first category; our validator is the closed-key
contract validator extended to proposals).

Gate 2 - **Static.** The pass recognisers re-derive the loop
shape (alias NoAlias facts, trip counts, container exactness);
contract obligations (bounds required, alias required) are
checked against the proposal's demands. Failure:
`ILLEGAL_STATIC` with a reason code (e.g. `alias_same_storage`,
`index_expr_unrecognised`, `trip_unknown`).

Gate 3 - **Runtime evidence + cost.** The normal pipeline:
evidence inspection (bounds/distinct/level), independent
validation, scheduling, cost-model choice, lease issue,
execution, wait. Outcomes:
- `ACCEPTED` with measured stage breakdown + speedup vs the
  sequential baseline on the same window stream;
- `REFUTED_RUNTIME:<reason>` - evidence failed for this data
  (e.g. `duplicate_in_window`, `bounds_unproved`,
  `level_geometry`, `fp_no_mode_meets_bound`,
  `stream_budget_exhausted`); execution already fell back to
  sequential for that window, so refutation is *safe by
  construction* - correctness never depended on acceptance;
- `LEGAL_UNPROFITABLE` - proved legal, measured slower than
  baseline beyond a margin (the PIC regime); reported with
  the stage breakdown so the agent learns the overhead shape.

This refines ComPilot's five feedback categories (invalid /
illegal / solver failure / compiler crash / success+speedup)
with two categories static pipelines cannot produce:
runtime-refuted (data-dependent illegality, per-window) and
legal-but-unprofitable (measured). It also eliminates the
"compiler crash" category: proposals are data for the
verifier, never code fed to a compiler - a malformed proposal
is a JSON error, not a crash (fuzz-gated, section 3).

### 1.6 Execution and fallback semantics

Acceptance is per-window and revocable: the evidence layer
re-decides every window (this is already how CF<->Atomic
adaptation works in PIC). There is no commit point after
which a bad proposal can hurt results - worst case is
sequential execution plus bounded inspection overhead
(contract budgets cap `max_inspected_elements` /
`max_certificate_bytes`). The A1 automation transform
(preheader dispatch over the retained original loop) is the
existing primitive for "propose at compile time, decide at run
time"; Phase 3 generalises it from one canned proposal
(parallelise) to agent-supplied descriptors. Kill switches
already exist (`SEMANTIC_LEASES_DISABLE=1` runs the original
loop; `INDIRECT_UPDATE_AUTOMATE=0` disables automation).

### 1.7 Architecture

```
 agent (LLM / RL / mutator / human)
   |  proposal JSON (untrusted)
   v
 +-------------------+   verdict JSON (reason codes, stage ms,
 |  proposal queue    |   speedup, bound margins, accepted mode)
 |  + memoisation     | ------------------------------+
 |  (Pearl-style:     |                               |
 |   loop fingerprint |                               v
 |   x proposal hash) |                         agent policy
 +---------+----------+
           v
 +-------------------+     +---------------------------+
 | verifier          |---->| leases pipeline           |
 | gate1 schema      |     | evidence/validation/sched |
 | gate2 static      |     | executors (CPU/Metal/     |
 | gate3 runtime     |     |  NVPTX) + FP planner      |
 +-------------------+     +---------------------------+
           | accepted contract (HMAC-signed, as today)
           v
     execution (per-window re-verification, seq fallback)
```

Memoisation matters economically: Pearl needed it to make RL
training feasible; ComPilot re-asks the LLM for schedules the
compiler already rejected. Our verdict cache keyed by
(loop fingerprint, proposal canonical hash, data-stream
witness digest - the same digests the F2 plan cache uses)
turns repeated proposals into table lookups. Cache entries
are per-process (no cross-run trust), consistent with the
plan-cache correctness argument (identical key == identical
inputs == identical verdict).

### 1.8 Trust and security

Proposals are untrusted input in the same threat class as
forged contracts (THREAT_MODEL.md T1-T12). The TCB is the
verifier + executors; the agent has no execution path except
through it. Specifics: closed-schema parsing (no eval anywhere);
budgets on proposals/sec and total verification work (DoS);
accepted contracts keep the existing HMAC signing, so a
compromised agent cannot mint capabilities the contract
forbids; tolerances in proposals are clamped to contract
values (the agent may *spend* error budget, never *raise* it).
A malicious/buggy agent degrades to sequential performance,
never to incorrect results - the same guarantee as a forged
contract today.

### 1.9 Relation to PLAN_I and to the CASCADE framing

PLAN_I asked whether *learned predictions inside the runtime*
could beat hand-tuned policies; its kill gate (fact recall
0.75 < 0.95) stopped it at shadow mode. Plan P inverts the
trust direction: learning lives entirely outside, inside a
protocol where every claim is discharged. The two compose:
a PLAN_I-style predictor may *rank* proposals (advisory only),
never accept them.

For the CASCADE proposal context: the advert's core complaint
is that toolchains discard semantic information and hardware
re-infers it speculatively. An agent proposing transforms is
another source of semantic claims about the program; verified
acceptance is the mechanism that lets the system *trust*
those claims (and eventually pass them onward as hints).
"ML proposes, verification disposes" is the software-side
analogue of the verified-descriptor thesis in
SEMANTIC_HINTS_SURVEY.md.

## 2. Implementation phases

### Phase 0 - Schema + scripted mutator + offline harness (no LLM)
Deliverables: proposal JSON schema + validator (extends
`tests/validate_contracts.py` closed-key style); a mutator
that enumerates proposal grids per corpus loop (kinds x
parameter values); a harness driving the existing pipeline/
executors per proposal and emitting the verdict taxonomy +
stage breakdowns; oracle checking every accepted execution
(bitwise for int, certified-bound for FP).
Exit gate: verdict table over the LLVM+MLIR corpora and PIC;
**zero incorrect accepts**; acceptance rates by transform x
corpus reported; static-only ablation baseline measured
(recognizer-only accept/reject vs full verifier).

### Phase 1 - Feedback loop (search policy)
Consume reason codes: constraint-directed repair (bounds fail
-> smaller window / sequential; duplicates -> atomic mode;
FP bound fail -> stream budget on / tolerance within contract;
level fail -> narrower width) plus a bandit/greedy policy per
loop shape; verdict memoisation cache.
Exit gate: iterations-to-first-profitable-acceptance beats
random search over the same space on held-out loops
(pre-registered metric, section 5 K3); legal-but-unprofitable
rate reported (PIC regime must be *detected*, not looped on).

### Phase 2 - LLM agent behind the protocol
Agent-agnostic CLI/JSON protocol (stdin proposal -> stdout
verdict); any LLM or human drives it. ComPilot-style metrics:
runnable/invalid/illegal/refuted rates vs iteration, single-run
and best-of-k geomean speedups vs sequential and vs expert
hand-written contracts.
Exit gate: beats Phase 1 policy on held-out loops *or* matches
it with fewer iterations; zero incorrect accepts over the
full dialogue corpus.

### Phase 3 - Compiler-frontier transforms via gated clones
Proposals that need new code shapes (tiling orders, fused
bodies, distribution) are applied as A1-style clones behind
the preheader dispatch: original loop retained, clone runs
only when the verifier accepts for this window. This extends
the proposal space beyond what the current executors express
without ever endangering the original semantics.
Exit gate: at least one clone-transform family (fusion of
adjacent scatter regions is first candidate) shows measured
wins under the verifier that the direct executor path did not.

### Phase 4 - Cost-aware acceptance + generalisation split
Accept only provably-legal *and* holdout-profitable proposals
(calibrated cost model + measured confirmation window);
tune policies on corpus split A, report on unseen split B
(Pearl-style generalisation claim, tested honestly).
Exit gate: geomean speedup on split B >= split A - 20%
(no catastrophic overfit); overhead tax <= 10% of realised win
on accepted kernels.

## 3. Test suite

- **Schema/fuzz:** proposal validator corpus (valid + invalid);
  mutation fuzzing of proposals (10^5+ cases, nightly tier):
  zero crashes, zero false accepts - proposals are adversarial
  input by design.
- **Oracle equivalence:** every accepted execution in every
  harness run checked against the sequential oracle (bitwise
  int; within certified bound FP; charge conservation PIC) -
  the same oracles the existing suites use.
- **Adversarial proposals:** generated from the negative
  corpora (aliased indices, OOB destinations, FP tolerances
  below achievable bounds, wavefront dependence violations,
  ranked shapes with dynamic trip): all must be REFUTED with
  the expected reason code, none accepted.
- **Fallback integrity:** for every refuted proposal, output
  equals the sequential original exactly (fallback is the
  retained loop, not a reconstruction).
- **Regression:** agent layer is additive and default-off;
  existing suites (LLVM 74, MLIR, executor 159, NVPTX 67,
  contract gate) unchanged and green.

## 4. Interactions with the other plans

- **PLAN_I (ML):** complementary; Plan P is the deployment
  protocol PLAN_I's shadow-mode predictors would plug into.
- **Plan D SEG-CERT:** `fp_plan` proposals are first-class;
  stream-budget credit is an agent-selectable knob with a
  proved invariant.
- **Plan B DISTANCE:** wavefront width/min-distance proposals;
  runtime level verification is the discharge.
- **Plan E DENSITY:** theta proposals.
- **Automation (A1):** the dispatch primitive Phase 3
  generalises; kill-switch semantics reused.
- **THREAT_MODEL:** proposal channel added as a new untrusted
  input class with budgets and clamping (section 1.8).

## 5. Kill criteria (pre-registered)

- **K1 (value):** Phase 0 full-verifier acceptance+speedup
  does not beat the static-only ablation on held-out loops
  -> the runtime evidence adds nothing; stop.
- **K2 (soundness):** any incorrect accept in the fuzz or
  adversarial suites -> stop; fix the verifier before any
  further phase (no exceptions, no tuning around it).
- **K3 (feedback):** Phase 1 iterations-to-first-win does not
  beat random search over the same proposal space -> the
  verdict taxonomy carries no usable signal; redesign or stop.
- **K4 (economics):** median verification overhead > 10% of
  realised win on accepted kernels -> the checker costs more
  than the search earns; stop.

## Appendix - Performance benefit estimation (method and results)

Method (mirrors the SEG-CERT appendix): baselines are the
plain sequential loop, hand-written OpenMP atomics where
applicable, and expert-written contracts (the current
corpora). Datasets: LLVM/MLIR positive corpora, PIC harness,
showcase demo, wavefront + FP-certified harnesses - all
already oracle-checked. Primary metrics: acceptance rate by
verdict category, iterations-to-first-win, realised geomean
speedup (accepted kernels only, and end-to-end including
rejected-proposal overhead), false-accept count (must be 0).

Expected ranges, grounded in measured system behaviour and
the cited literature: ComPilot reaches 2.66x geomean on
dense PolyBench with a 36% runnable rate - our transform
class is disjoint (indirect/FP/wavefront-by-contract), where
measured wins already exist in isolation (wavefront 2.4-2.7x
end-to-end on Apple M4; FP adaptive plans ~28-38x vs the
legacy submit path at equal certified bounds, 0 violations
over 100k randomised configs; zero-change automation CF=500
windows). The open question Plan P answers is whether an
agent can *find* these accepts without expert guidance, and
at what search cost - Phase 0 measures exactly that with a
scripted mutator before any LLM is involved.

## References (academic papers)

- Merouani, Kara Bernou, Baghdadi: ComPilot -
  Agentic Auto-Scheduling (PACT 2025; arXiv:2511.00592).
- Agarwal et al.: Pearl - Automatic Code Optimization Using
  Deep Reinforcement Learning (ICS 2025; arXiv:2506.01880).
- Zhi et al.: LOOPRAG - Retrieval-Augmented LLM Loop
  Transformation Optimization (ASPLOS 2026; arXiv:2512.15766).
- LOOPer: learned polyhedral optimisation (PACT 2025).
- Tiramisu / Pluto: polyhedral baselines used above.
- Internal: `docs/THREAT_MODEL.md`, `docs/COMPILER_ABI.md`,
  `docs/EVIDENCE.md`, `docs/plans/PLAN_I_ML.md`,
  `SEMANTIC_HINTS_SURVEY.md`.

## Completion roadmap (2026-12-13) - steps to done

1. Phase 0 schema + mutator + harness; verdict table; K1/K2
   evaluation. (First build step; no LLM, no runtime changes
   beyond a harness binary and validator extension.)
2. Phase 1 feedback policy + memoisation; K3 evaluation.
3. Phase 2 LLM agent via the JSON protocol; ComPilot-style
   metrics; K4 evaluation.
4. Phase 3 gated-clone transforms (fusion first).
5. Phase 4 cost-aware acceptance + generalisation split;
   write-up against EVIDENCE.md regimes R1-R3.
