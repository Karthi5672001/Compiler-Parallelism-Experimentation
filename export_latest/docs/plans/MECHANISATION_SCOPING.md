# Mechanisation Scoping — lease lifecycle semantics (P6)

Status: 2026-12-13 (scoping; no production semantics changed).
Companion: `docs/THREAT_MODEL.md` §4 T7/T8 (what is being protected),
`docs/FULL_COMPILER_PLAN.md` P6 (exit gate: *proof/checker artifacts
in repo + CI runs the checker*).

## 1. Question

How far should the lease lifecycle rules be mechanised beyond the
current exhaustive C++ models, and what is the cheapest checker
that (a) cannot silently drift from production `LeaseManager`, and
(b) satisfies the P6 exit gate?

## 2. Current state (measured 2026-12-13)

`semantic-leases-v5_16/src/formal_model.cpp`, run via
`contract_test --formal-model` (all counts freshly re-verified):

| Sub-model | States | Transitions | Real violations | Weakened violations |
|---|---:|---:|---:|---:|
| Lease FSM (2 leases, generation/revocation/use) | 692 | 2,010 | 0 | 240 (no generation check at use) |
| Plan safety cross-check (`verify_plan` vs spec predicate) | 864 cases, 20 accepted | — | 0 | 20 (no alias check) |
| Lifecycle (submit/complete/retire, 2 leases) | 144 | 552 | 0 | 247 (expiry of in-flight) |
| WP1 lifecycle audit (production `LeaseManager` vs model, §5) | 30,940 sequences | 121,186 steps checked | 0 mismatches | deadline variant: 182 seqs, 0 mismatches |
| Deadline/cancel (1 lease, abstract clock) | 9 | 12 | 0 | 5 (submit-after-deadline, cancel/expire in-flight) |

Invariant catalogue:

- **INV1** a revoked lease is never Active again. **INV2** parallel
  use only when every lease was Active, generation-matched, never
  revoked at that moment. **INV3** parallel use requires
  Atomic-or-stronger permission. **INV4** recorded use implies
  execution completed. **INV5** a lease carrying a revocation cause
  is Revoked. **INV6** component-failure revocation applies only to
  component 1.
- **INV7** Submitted ⇔ in flight. **INV8** Completed reachable only
  from Submitted after execution. **INV9** expiry never retires a
  Submitted lease. **INV10** retired ⇒ Completed and never
  resubmittable.
- **Deadline/cancel:** submit only before deadline; cancel and
  expiry only from Issued (never in-flight).
- **Plan safety predicate:** accepted plan ⇒ hash + window match,
  bounds Proved, alias Proved, and (for conflict-free mode)
  distinctness Proved.

Every weakened variant is correctly rejected, so the checkers are
known to have teeth. The plan cross-check is the strong pattern:
it *calls the production `verify_plan`* over all enumerated
combinations and compares against the spec predicate — drift
between spec and implementation fails the test by construction.

## 3. The gap: three of four models are uncoupled hand mirrors

The lease-FSM, lifecycle, and deadline models re-implement the
transitions by hand. Production `LeaseManager`
(`semantic_leases.hpp`, header-implemented) exposes 16 operations
— `issue`, `is_usable`, `submit`, `complete`, `fail`, `cancel`,
`consume`, `expire_window`, `expire_any_component`,
`expire_invocation_scoped`, `expire_all`, `revoke_window`,
`revoke_stale`, `revoke_ownership_loss`,
`revoke_component_failure`, `revoke_migration` — over orthogonal
fields (`state`, `active`, `revoked`, `consumed`, `in_flight`,
`scope`, `actions`, deadline, generations, hash). Concrete
abstraction mismatches a projection must resolve (WP1 findings,
not yet adjudicated):

1. **Revocation is a flag in production, a state in the models.**
   `revoke_stale`/`revoke_window` clear `active` on in-flight
   leases whose `state` stays Submitted (completion remains legal);
   the lifecycle model captures this as `LRevokedSubmitted`, the
   FSM model treats Revoked as terminal. One projection must cover
   both models.
2. **`consume()` (legacy one-shot) and `expire_window` (no scope
   check, unlike `expire_any_component`)** have no model
   counterpart: model them, or exclude with written rationale.
3. **`is_usable` side effects** (deadline check mutates `active`
   and counters; `reused` counter on consumed leases) and the
   `actions` bitmask guard have no model counterpart. The deadline
   model abstracts the wall clock to 2 phases; soundness rests on
   clock monotonicity, which must be stated as an assumption.
4. **Executor-level properties are unmodelled:** completion-gated
   retirement ordering under async backends, pipelined batch
   submission, the ownership-lock TOCTOU discipline, and
   FP-preflight-before-any-lease ordering. These are covered
   behaviourally by stage-6 tests only.
5. **`--formal-model` was not wired into `make gate`** (manual
   invocation only) — fixed as WP0 below.

Out of scope for this mechanisation: backend kernels (CPU/Metal/
NVPTX), FP segment error bounds (empirically validated, 100k
configs), wavefront level safety (runtime-verified per window),
and the compiler passes' static analyses (trusted per proposal
WP1; translation validation is a separate extension).

## 4. Options assessed

**A. CBMC over a table-driven C model.** Generate a small C FSM
from a single transition specification; bounded model checking
asserts INV1–10 + deadline invariants with weakened variants as
negative controls. Pros: independent checker, industry-standard,
CI-friendly (state spaces are tiny: ≤932 states; BMC depth ≈
graph diameter). Cons: CBMC must be pinned in CI (apt `cbmc` on
Ubuntu 24.04, or a pinned container); C model is a second
artefact unless generated from the shared spec.

**B. Lean 4 inductive semantics.** Define transitions inductively
and prove invariants by induction. Pros: proof-grade evidence.
Cons: weeks of effort for lifecycle alone; extraction back to C++
is not automatic, so drift risk inverts (proof about a spec nobody
executes); toolchain install in CI (elan) is heavy. Reserve for
the optional executor-equivalence statement (WP4), not the
lifecycle gate.

**C. Single-source transition specification + implementation-in-the-loop
audit (recommended first).** Write the op×guard matrix once
(projection π from production lease fields to abstract states);
extend the existing plan-checker pattern to the lifecycle: drive
the real `LeaseManager` through enumerated operation sequences
(depth-bounded, systems-size is small) and compare π-images
against model transitions on every step. Pros: drift fails tests
by construction; reuses proven pattern; no new toolchain. Cons:
same-language checker (not independent evidence in the CBMC/Lean
sense) — acceptable as the *first* gate tier.

**Recommendation:** C (WP1) → A (WP2) → B only for WP4 statement
work. This matches the proposal's own staging (checked argument
first, mechanisation before safety claims *beyond testing*).

## 5. Work packages

**WP0 — wire the existing checker into the gate (done 2026-12-13).**
`make` target `formal` runs `contract_test --formal-model`;
added to `gate` dependencies, so CI (which runs `make gate`)
executes it on every push.

**WP1 — projection spec + lifecycle audit: DONE 2026-12-13.**
Implemented as `audit_lease_lifecycle` in `formal_model.cpp`
(run by `--formal-model`, hence by `make gate`): drives the real
`LeaseManager` through all 13-operation sequences to depth 4
(30,940 sequences, 121,186 steps) plus a deadline-pressure variant
(depth 2), projecting each step via the π defined in code
(`project_lease`) and checking successor/reachability against the
lifecycle model. Initial run found exactly four mismatch shapes,
all model-completeness gaps (no production unsoundness), now
adjudicated by extending the real-model successors:

1. `cancel()` transitions Issued→Failed were missing from the
   lifecycle model (only the deadline model had them).
2. `cancel()` also succeeds from Expired/RevokedIssued projections
   (production guards only `state==Issued && !in_flight`, not
   `active`) — terminal-to-terminal, INV7–10 unaffected. Noted
   wart: cancel on an inactive lease records failed/revoked
   counters; tightening the guard is a maintainer decision, not
   made here.
3. `fail()` from a revoked-in-flight lease (LRevokedSubmitted →
   LFailed) was missing.
4. Expire/consume after a keep-completion retires in place
   (LCompleted → LCompleted/retired) was missing.

Post-fix: lifecycle counts 144 states / 552 transitions (weakened
391 / 1,454 / 247 violations), audit 0 mismatches, `make gate`
green in WSL2. Original WP1 scope text follows for reference.

**WP1 (original scope, for reference).**
Define π and the op×guard matrix for all 16 operations; adjudicate
§3 mismatches (model `consume`/`expire_window` or exclude with
rationale; unify revoked-flag vs revoked-state via π). Add an
audit test beside `check_plan_implementation`: enumerate op
sequences over a real `LeaseManager` (2 leases, both components,
generation flip, deadline past/future via injected clock seam if
needed — production reads `Clock::now()` in `is_usable`, so a
test seam or clock abstraction may be required; flag as the main
WP1 risk) and assert every observed π-transition exists in the
model and every model transition is either reachable in production
or explicitly marked abstract-only. Exit: audit green in `make
gate`; mismatch list empty or documented.

**WP2 — CBMC harness over generated C model: DONE 2026-12-13.**
`scripts/mechanisation/lifecycle_spec.py` is the single source:
it BFS-replicates `explore_lifecycle` and asserts the counts
(144/552/0 real, 391/1454/247 weakened) match `formal_model.cpp`
exactly, then generates `lifecycle_fsm.{c,h}`. The harness
(`lifecycle_harness.c`, depth-32 nondeterministic op sequences
over two leases, INV7/8/10-shaped assertions + bad-transition
assertions) verifies under CBMC 5.95.1
(`VERIFICATION SUCCESSFUL`); the `-DWEAKENED` build is refuted
with a counterexample. Deadline rules are covered by the C++
deadline model + WP1 deadline audit variant (the CBMC harness
asserts the lifecycle subset; clock abstraction stays in C++).

**WP3 — drift gate: DONE 2026-12-13** (with WP2). Three-way
agreement enforced in CI: WP1 audit in `make gate` (per-push,
macOS+Linux), spec-count assertion inside `run_cbmc.sh` (fails
if Python spec and C++ model counts diverge), and a per-push
`mechanisation` CI job running CBMC (`ci.yml`, ~10 s locally).
Generated C is checked in and regenerated on every run.

**WP4 — executor equivalence statement: DONE 2026-12-13 (Coq).**
`scripts/mechanisation/coq/DeltaEquivalence.v` (Coq 8.18 stdlib
only, no Mathlib) formalises the delta-application claim over
integer updates `(iteration, destination, delta)`:
`fold_apply` (pointwise sum characterisation),
`fold_perm_eq` (final state independent of update order),
`grouped_fold_eq` (level-grouped execution ≡ sequential),
`batch_fold_simultaneous` (distinct-destination batch ≡
simultaneous update), and `fold_perm_mod64` (mod-2^64 corollary).
All three headline theorems are axiom-free
(`CheckAssumptions.v`: "Closed under the global context");
`run_coqc.sh` gates this in the per-push `mechanisation` CI job.
Scope honesty: the model is over unbounded integers (modular
corollary by congruence), bounds/ownership are preconditions
outside the algebra, and there is no production coupling — this
is the statement-level artifact WP4 scoped, not a verified
executor.

## 6. Exit gate (P6)

Met when: spec + audit + CBMC harness are in the repo, `make gate`
runs the audit (WP0/WP1), and CI runs the checker (WP2/WP3).
Current status: WP0–WP4 done (2026-12-13).
Threat model: `docs/THREAT_MODEL.md` (done 2026-12-13).
