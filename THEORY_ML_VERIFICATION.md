# ML in Verification — Theory and Starting Point

Scope: where machine learning can legitimately sit inside a
verified compiler/runtime (our Semantic Leases architecture:
pass → contracts → inspector → leased executor), what the
theory says its limits are, why our branch experiment behaved
as it did, and the concrete first experiment this theory
prescribes. Companion: `docs/plans/PLAN_I_ML.md` (plan),
`ml-work/RESULTS.md` (measured branch outcome).

---

## 1. Taxonomy: four established roles for ML near proof

| Role | Canonical examples | Checker remains authoritative because |
|---|---|---|
| **Heuristic inside a complete search** | Learned branching in CDCL SAT solvers (Graph-Q-SAT); RL proof guidance (TRAIL) | Solver still decides SAT/UNSAT itself; heuristic only orders exploration — errors cost time, never soundness/completeness |
| **Premise/fact selection for a prover** | MaSh-style premise selection; LeanPremise (neural, 2025) | ATP/proof assistant re-checks every proof; unselected premises only lose proofs, never create false ones |
| **Invariant/candidate guessing (CEGIS)** | ICE learning (decision-tree invariants), Daikon-style inference | Guessed invariant must still be proved inductive by the verifier; counterexamples refine the guess |
| **Selective prediction / deferral** | Conformal prediction, selective conformal (2026), Learning-to-Defer with H-consistency bounds | Coverage/risk guarantees are statistical and conditional; deferral target (here: the exact inspector) remains exact |

**Our setting is the runtime analogue of roles 1+2+4 fused:**
the inspector is the complete prover (exact re-derivation),
the model is premise selection over runtime facts, and
skipping a predicted-false check is deferral to baseline
execution. Verified Learning for Compiler Optimization
(arXiv'26) is the compile-time cousin (LLM proposes rewrites,
Alive2 disposes); premise selection is the historical template
(2011–2025, still the clearest statement of the pattern:
*learning ranks, proving decides*).

## 2. Formal model

**Objects.** A region invocation presents an index/data stream
`x` (window of size N). A set of boolean **facts**
`θ = (θ₁..θ_m)` (distinct, bounded, density≤θ₀, distance≥d…)
determines which executor modes are legal. Facts are *unknown*
until measured; measuring fact i costs `c_i` (inspector scan).
Committing mode a yields payoff `g(a, θ)` (time saved vs
baseline; `-∞`/forbidden if a requires untrue facts).

**Predictor.** ML produces `p(θ|x̂)` from cheap features `x̂`
(sampled statistics). It may *order tests* and *rank modes*.

**Safety invariant (the licence).** Mode a may execute only
when every fact it requires has been *exactly discharged*
(posterior collapsed by measurement, not by prior):

> ∀ model output (incl. adversarial): executed mode's
> required facts are inspector-verified. Hence correctness
> is independent of predictor quality — formally, the
> system's correctness proof quantifies over all predictors.

**Efficiency objective.** Choose test order + commit rule
minimising expected total cost = E[test costs + execution
time]. This is exactly the **value-of-information** problem
from medical decision-making (select next test maximising
expected certainty gain per cost; nonmyopic VoI is hard,
greedy is standard) — with the twist that our "tests" are
exact (outcome = θ_i revealed), making the problem a finite
adaptive testing tree rather than a noisy-observation one.

**Regret decomposition.** Total regret vs oracle =
prediction regret (wrong ranking/skips) + verification cost
paid. The predictor's job is minimising the *sum*, which is
why recall-only gates mislead: skipping a true fact costs the
missed speedup; checking a false fact costs one scan. The
branch gate (recall≥95% + ≥20% scan savings) is this
decomposition operationalised.

## 3. Fact taxonomy by certificate structure (where ML can/cannot help)

| Fact class | Examples | Proof cost | Refutation | Sampling theory |
|---|---|---|---|---|
| **Exhaustive-proof facts** | distinctness, bounds | O(N) scan (must see all) | 1 witness (duplicate pair / OOB element) | Sample refutes only; clean sample ⇒ posterior update via collision model (§4), never proof |
| **Estimable facts** | density, span class, trip regime | O(N) exact; O(k) statistical | — | Hoeffding: density estimate within ε w.p. 1−δ needs k ≥ ln(2/δ)/2ε² samples (ε=0.05 ⇒ ~600) |
| **Structural facts** | stride regularity, distance ≥ d | O(N) | 1 violating adjacent pair | Adjacent statistics decisive (regularity is a local property — §5) |
| **By-construction facts** | association order, level legality | 0 (executor enforces) | n/a | ML irrelevant to correctness; ranking use only |

**Key consequence:** ML triage helps most where (i) refutation
is cheap and likely (dense collisions), or (ii) estimation
concentration is fast (density). It helps least where proof is
exhaustive and facts are usually true (skip-decisions then
rarely fire). Verification budgets should be allocated per
fact class, not uniformly — the model should predict *per-fact*,
and the policy should be *per-fact-class aware*.

## 4. Sample-complexity facts (distinctness, worked)

Window N over span S, uniform model:
- P(no collision in k samples) ≈ exp(−k²/2S) (birthday).
  k=64, S=65536: ≈0.97 — a clean 64-sample is nearly silent.
- Exactly one duplicate pair in N: P(sample of k misses it)
  = C(N−2,k)/C(N,k) ≈ (1−k/N)². k=64, N=4096: ≈0.97.
  **Random sampling is weak against rare collisions** — the
  only cure is *targeted* sampling where collisions
  concentrate (ML's job: predict hot regions), or exhaustive
  structure (deterministic patterns — next section).
- Adjacent sampling changes the exponent: stride/clustered
  structure makes collisions *local*, so consecutive-element
  samples have detection probability driven by local density,
  not global birthday odds.

## 5. Diagnosis: why the branch's stride fold failed (theory-validated)

Our `ml_extract_features` sampled 64 *evenly spaced* elements.
For a stride stream (`idx[i] = 7i mod S`), adjacent differences
are constant — the defining regularity — but evenly spaced
samples (every ~65th element) alias it away (differences of
455 mod S, pseudo-random). The feature map was not a
sufficient statistic for the family; no classifier on those
features can separate stride-distinct from uniform-distinct
under leave-one-family-out. Simulation (numpy, 8 reps/family):

| Family | global-64 distinct (current) | adj-64 distinct (v3) | adj modal-diff (v3) |
|---|---|---|---|
| stride (distinct) | 1.000 | 1.000 | **1.000** |
| uniform S=16M (false) | 1.000 | 1.000 | 0.016 |
| uniform S=64k (false) | 0.998 | 1.000 | 0.016 |
| clustered (false) | 0.998 | 0.645 | 0.052 |
| collide (false) | 0.633 | 0.646 | 0.054 |

Adjacent modal-difference separates stride perfectly
(1.000 vs ≤0.058). This is the theory predicting the fix:
**match the sampling geometry to the fact's certificate
structure** — local facts need local samples.

## 6. Conformal/deferral layer (statistical honesty)

For skip decisions we want P(fact true | skipped) ≤ α
*within a family*. Selective conformal prediction gives
finite-sample coverage conditional on selection under
exchangeability; covariate-shift variants (2026) relax it
with density-ratio weighting. Practical translation for us:
- Calibrate thresholds **per family** (Mondrian conformal):
  predict-positive iff score exceeds family quantile.
- Unseen family ⇒ no calibration ⇒ **abstain** (run exact
  checks; collect labels; this is the LOPO stride situation
  handled honestly instead of silently).
- Report: coverage, skip rate, and cost saved — the three
  numbers any deferral claim needs (Learning-to-Defer
  literature's standard evaluation shape).

## 7. Starting point (2-week experiment, branch `semantic-leases-ml`)

**Hypothesis (from §5):** two-scale features + non-linear head
fix fact recall without hurting dispatch.

1. **Feature v3** in `ml_extract_features`: adjacent-64 block
   (distinct ratio, modal-diff fraction, mean |diff|) +
   existing global-64 stats. Pre-execution measurables only.
2. **Export v3 rows** (`--ml-export`, same generators/seeds,
   1600 rows) — features now 9-dim.
3. **Models:** GBM (`sklearn HistGradientBoosting`, venv) vs
   current linear heads, same LOPO protocol, thresholds tuned
   on train folds for 95% recall; report per-fold recall +
   skip rate + dispatch regret (expect dispatch ≤0.15 as now).
4. **Gate (unchanged):** LOPO recall ≥0.95 AND skip-rate ≥20%
   AND dispatch regret ≤ prior×1.05. Pass ⇒ Step 3 of
   PLAN_I_BRANCH (live triage). Fail ⇒ branch records stand;
   dispatch-only ML (no fact triage) is the fallback proposal.
5. **Stretch (week 3):** targeted-refutation sampling —
   ML predicts collision-hot subranges; sample there first;
   measure refutations found per sample vs uniform sampling
   (§4 predicts the gain concentrates in clustered/zipf).

**Why this starting point:** it tests the theory's sharpest
prediction (geometry-matched sampling fixes the failing fold)
with the cheapest possible change, keeps every prior result
comparable (same rows/gates), and produces a publishable
either-way outcome: positive ⇒ verified-triage mechanism;
negative ⇒ a clean characterisation of where sampled-feature
fact prediction breaks (rare-collision regime), which is
itself the honest boundary the field needs.

## 8. Prior-art positioning (updated after this sweep)

- The *pattern* (learned ranking inside a complete verifier)
  is established: premise selection (2011–), Graph-Q-SAT,
  ICE invariants, Verified Learning (arXiv'26).
- Selective-conformal deferral (2026) supplies the statistical
  machinery for skip decisions under shift.
- **Unoccupied, as far as searched:** runtime *data-fact*
  triage for compiler executor dispatch, with per-fact-class
  certificate-structure-aware sampling (refutation vs proof
  vs estimation) and family-conditional abstention.
  The contribution is the composition + the sampling-geometry
  insight (§5), not "ML for verification" in the abstract —
  that broader claim would not survive review, and the plan
  does not make it.
