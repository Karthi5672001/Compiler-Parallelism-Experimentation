# Semantic Leases: Software Prototype Technical Report

## 1. Idea in one paragraph

A compiler or runtime derives **semantic requirements** for a loop
region (e.g. an indirect update `A[index[i]] += f(i)`). A bounded
runtime evaluator establishes evidence about the actual input data,
an independent validator checks per-window **certificates**, and a
lease manager issues scoped, expirable, revocable **permissions** to
execution components whose guarantees match the requirements.
Scheduling (profitability) is kept separate from legality
(evidence) and eligibility (component guarantees). If evidence is
disproved or unknown where a permission needs it, no lease is
issued and the region either takes a weaker graded permission or
the conventional sequential fallback — never an unsafe execution.

## 2. Architecture (as implemented, V5.4)

```
LLVM pass ──emits──▶ requirements JSON
                         │
runtime evaluator ──▶ certificates ──▶ independent validator
                         │                    │
                         └────▶ permission determination
                                      │
                              component eligibility
                                      │
                              lease manager (issue/expire/revoke)
                                      │
                              scheduler (profitability only)
                                      │
        ┌───────────────┬─────────────┴──────────────┐
   CPU conflict-free  CPU atomic            near-memory staged
   (OpenMP)           (OpenMP atomics)      (software model, V5.2+)
```

Separation enforced in code (`contract_test_v5_4.cpp`):
requirements ≠ evidence ≠ permission ≠ eligibility ≠ scheduling ≠
mechanism. Key types: `SemanticRequirements`, `EvidenceStatus
{Proved, Disproved, Unknown}`, `Certificate`, `Permission
{None, ConflictFreeParallel, AtomicReduction,
SequentialConventional}`, `Lease`, `Component`, `LeaseManager`,
`ScheduleDecision`.

Evidence budgets (`max_inspected_elements`,
`max_certificate_bytes`) produce `Unknown`, never false disproofs.
Certificates are deterministically serialised; their measured byte
size (~224 bytes/window at window 4096) is budget-checked and
reported. Leases are identified by `(region, window, component)`,
expire after their window executes, and are revoked when object
generations go stale; execution holds an ownership mutex and
re-checks generations per window under it (a software model of
synchronised invalidation).

Graded permissions for the indirect update:

| Evidence | Permission |
|---|---|
| bounds Proved, distinct Proved | conflict-free parallel |
| bounds Proved, distinct Disproved/Unknown, `preferred` | atomic reduction (or near-memory staged if eligible) |
| bounds Proved, distinct not Proved, `required` | sequential conventional |
| bounds Disproved/Unknown | none — whole region rejected before any application work |

## 3. Compiler contribution (V5.3, hardened in V5.4)

`compiler/indirect_update_pass.cpp` is a new-PM LLVM plugin pass.
It recognises the `A[index[i]] += delta` IR pattern and emits the
requirements JSON. The compiler statically establishes the access
structure, the integer-addition reduction
(`semantics: integer_modular`), and whether non-intrinsic calls
exist. Bounds and distinctness are emitted as **runtime
obligations**, not claimed proofs.

V5.4 hardening: 32- and 64-bit index loads accepted; bases are
resolved through casts and O0 alloca load/store chains to the
underlying argument; index/output bases resolving to the same
underlying value are rejected as potentially aliasing.

### LLVM test suite (`compiler/tests/run_tests.sh`, 9 / 9 pass)

| Test | Expected | Actual |
|---|---|---|
| `positive/indirect_add` | emit | emit, fields correct |
| `positive/indirect_add_cast` (i64 index) | emit | emit, fields correct |
| `positive/indirect_add_variable_names` | emit | emit (role-based names) |
| `negative/direct_index` | none | none |
| `negative/unknown_call` | none, or `unknown_calls=true` only | emitted only with `unknown_calls=true` |
| `negative/unknown_call_elsewhere` | as above | as above |
| `negative/unsupported_reduction` (multiply) | none | none |
| `negative/conditional_update` | none, or unchanged obligations | emitted with unchanged obligations |
| `negative/potentially_aliased` | none | none (rejected by underlying-base resolution) |

### Optimisation robustness (`compiler/tests/run_opt_levels.sh`)

| Level | Contract emitted | Requirements correct |
|---|---|---|
| O0 | yes | yes |
| O2 | yes | yes |
| O3 | yes | yes |

For this simple loop the pattern survives optimisation; the
script's invariant is that any emitted contract is checked field
by field, so a future pattern miss degrades to "no contract"
(conventional execution), never to an unjustified claim.

## 4. Correctness evidence

- Six workload patterns (`unique`, `mixed`, `collide`,
  `out_of_bounds`, `boundary_collision` at every boundary,
  `repeated_indices`) compared against a sequential reference;
  whole-loop OpenMP used only for `unique`.
- Adversarial suite (`--adversarial-tests`, 24 checks): forged
  bounds/distinctness certificates rejected even with corrected
  serialised sizes; genuine accepted; stale leases revoked after
  generation mutation with execution prevented and fallback
  correct; insufficient evidence yields `Unknown` and no lease;
  `required` conflict-free never degrades to atomic; strict
  reduction-semantics gating; lease identity; ineligible atomic
  falls back sequentially; concurrent mutation **during**
  execution cannot interleave (ownership mutex, sequenced after
  the in-lock execution point); mutation **before** execution
  revokes and blocks; near-memory staged reduction correct on
  duplicates.
- `out_of_bounds` always: whole region rejected,
  `application_work_started = false`, zero leases issued.

## 5. Performance methodology and findings

Benchmark (`--benchmark`): 5 warm-up + 20 measured trials per
configuration; patterns × windows {256, 1024, 4096, 16384} ×
threads {1, 2, 4}; mean/median/stddev/min/max reported for
`version5_4`, `sequential`, `openmp` (unique only), and an
`inspector_executor` baseline (interleaved validate/execute, no
whole-region guarantee). Single-run measurements consistently show
evidence+validation+lease establishment is a substantial fraction
of total time (roughly a third to a half in mixed workloads at
window 4096) — the cost of establishing permission is itself a
measured research quantity.

### Conflict-density sweep (`--conflict-sweep`, N = 200,000)

Densities {0, 1, 10, 25, 50, 75, 100}% of windows colliding ×
windows {256, 1024, 4096, 16384} × threads {1, 2, 4}, comparing
the near-memory staged backend against CPU atomics on identical
windows (3 warm-up + 10 measured trials). Representative rows
(window 4096, threads 4, total = validation + execution):

| Density | Near-memory mean | CPU atomic mean | NM staging | NM merge |
|---|---|---|---|---|
| 0% | 1.62 ms | 1.59 ms | 0 | 0 |
| 50% | 2.72 ms | 1.67 ms | 1.21 ms | 0.05 ms |
| 100% | 3.81 ms | 1.73 ms | 2.20 ms | 0.09 ms |

**Finding:** in this *software* model, near-memory staging never
beats CPU atomics. Staging (sequential hash-map accumulation) is
the dominant cost; merge/commit is small. At density 0% the two
implementations are identical (no atomic windows exist). This is
the expected result for a software stand-in: it identifies staging
cost as the quantity a hardware near-memory reducer would need to
beat, and it quantifies the crossover question for any future
gem5/hardware model. It is not evidence about real near-memory
hardware performance.

## 5b. V5.5 cost-aware scheduling

V5.5 asks whether the runtime can *choose* between legal
backends by estimated cost: `Legal(c,w) ∧ Profitable(c,w) ⇒
Schedule(c,w)`, where profitability never overrides legality and
the CPU path remains the fallback when estimates are unavailable
or unfavourable.

**Staging sub-costs.** The modelled near-memory backend now
separates allocation, accumulation, and merge. Allocation is
negligible (~0.03 ms per 1M mixed iterations); accumulation — the
sequential local-reduction loop including `work()` — dominates.
V5.5 also adds a dense direct-addressed staging strategy
(buffer indexed by `destination − destination_min`, using new
footprint-span certificate evidence, validator-checked) beside
the V5.4 hash-map strategy.

**Estimator.** Analytical model calibrated from V5.4 sweeps
(CPU atomic ≈18 ns/iter/thread; dense staging ≈10 ns/iter +
1 ns/distinct merge; hash staging ≈19 ns/iter), applied only
when a window is already legal and eligible, with a configurable
margin (`near_memory_margin`, default 0.9).

**Findings (N=200,000, window 4096).** Dense staging improves
the modelled near-memory path substantially (at density 100%,
4 threads: total 2.57 ms vs 3.81 ms for hash staging in V5.4),
but CPU atomics still lead there (1.78 ms). The cost-aware
scheduler matches the better backend within noise at 4 threads
(1.80 ms, correctly selecting CPU atomics; single-run behaviour
flips to near-memory at 1 thread as the model predicts). At
1 thread the estimator slightly mispredicts (near-memory chosen,
measured 2.58 ms vs CPU 2.52 ms): the 18 ns/thread atomic
parameter, calibrated under parallel contention, overestimates
single-thread atomic cost. The inspector–executor baseline
remains fastest in these configurations (~1.44 ms at density
100%, 4 threads), quantifying the certificate/lease machinery
overhead at roughly 20–25% versus interleaved validation.

**Post-review recalibration (N=1,000,000 sweep).** At full scale
the estimator missed a real near-memory win at window 1024
(measured 14.3 ms vs CPU 17.1 ms at density 100%, 4 threads):
per-window parallel-for overhead (~8 µs/window, fitted from the
1024-vs-4096 execution gap) dominates CPU cost at small windows.
The estimator now models CPU cost as
`iters · 8.2ns · threads^-0.45 + 8000ns/window` and near-memory
dense staging at 9 ns/iter + 0.5 ns/distinct merge. It also
gates near-memory lease issuance on actually executing staged
(meeting the scheduling threshold), and lease expiry no longer
depends on guessing the issuing component (a full-vector scan
per window in the pre-fix code inflated the window-256
near-memory-labelled rows, where both backends in fact execute
sequentially). With these fixes, selection at window 1024 /
4 threads chooses near-memory and at window 4096 chooses CPU
atomics, matching measured optima; the 16384 rows remain the
fallback control (identical timings across implementations).

## 5c. V5.6 experimental validity

V5.6 adds no backends; it tests whether V5.5's conclusions hold.

- **Estimator hold-out** (calibration-only fit, evaluated on
  unseen configurations): 5/5 decisions correct with zero regret,
  but 10–30% absolute prediction error and calibrated parameters
  far from the deployed ones. Ranking generalises on this small
  hold-out; absolute costing does not yet.
- **Validation profile**: evidence ≈ 50%, independent certificate
  validation ≈ 49%, lease issuance < 1%. The validator's second
  sort is the bottleneck, not lease management.
- **Span sensitivity**: at window 1024, compact destinations favour
  near-memory (3.09 vs 3.43 ms; cost-aware 2.90 ms) while wide
  destinations favour CPU (9.31 vs 7.20 ms; cost-aware 6.80 ms).
  The operating region depends on destination span, not only
  conflict density.
- **Work-cost sensitivity**: at 8× work per iteration, staging cost
  grows to ~35 ms at window 4096 while the parallel CPU path stays
  ~11 ms; cost-aware selects CPU.
- Limitations: the hold-out set has only 5 configurations, the
  near-memory backend remains a software model, and the dense
  staging buffer's memory footprint is bounded by the span rule
  (`span <= max(4096, 4*iterations)`) rather than measured against
  physical capacity.
- Corrections after review: dense/hash thresholds were unified
  behind one function used by backend, estimator and feature
  extraction (previously the backend used `span <= 1Mi elements`
  while the estimator used the span rule above, so wide sweeps at
  N < 1M never exercised hash staging); the fitted model is now
  installed into the scheduler and exported/loadable
  (`cost_model_fitted.json`); the estimator is work-scale-aware;
  and the benchmark asserts estimator/backend staging agreement
  (`staging_classification_mismatches=0`). Repeated expanded
  hold-out runs kept validation regret at zero and test mean
  regret ≤2.2% (one borderline decision at 13.2%), with CPU /
  near-memory prediction errors around 10–20% / 6–17%.

## 5d. V5.7 parallel validation and O(n) validator

V5.6 is preserved as `contract_test_v5_6_checkpoint.cpp`. V5.7
changes only the validation mechanism:

- Windows are validated independently, so the certificate
  validation loop now runs across the OpenMP team with a
  deterministic failure-count reduction; the accept/reject decision
  is identical to the serial loop.
- The validator re-derives distinctness with a dense byte bitmap
  when the validated span is bounded (the same span rule as
  staging), retaining the sort path for wide spans. This is O(n)
  and is a different algorithm from the evaluator's sort, which
  strengthens independence rather than weakening it.

Measured (`--validation-profile`, N = 1,000,000, window 4096,
4 threads, mean of 10 trials, two alternating runs):

| Stage | V5.6 | V5.7 |
|---|---|---|
| Evidence evaluation | 1.8–2.5 ms | 1.8–2.2 ms |
| Certificate validation | 1.8–2.5 ms | 0.34 ms |
| Permission/scheduling | ~0.02 ms | ~0.03 ms |
| Total validation | 3.6–5.0 ms | 2.2–2.5 ms |
| End-to-end (`mixed`) | 8.4–10.2 ms | 6.5–6.9 ms |

The remaining bottleneck is now evidence evaluation (~83–85% of
validation time); it is still serial and is the natural next target
if further overhead reduction is pursued. Correctness is unchanged:
the full adversarial suite, all workload patterns, and the
staging-classification assertion pass.

## 5e. V5.8 parallel evidence and estimator accuracy

V5.7 is preserved as `contract_test_v5_7_checkpoint.cpp`. V5.8
makes two changes.

**Parallel evidence evaluation.** `evaluate_region()` now evaluates
windows across the OpenMP team. Each iteration writes only its own
certificate slot, so the output is deterministic and identical to
the serial loop. Measured (`--validation-profile`, N = 1,000,000,
window 4096, 4 threads, 10 trials, two runs):

| Stage | V5.7 | V5.8 |
|---|---|---|
| Evidence evaluation | 1.8–2.2 ms | 0.6–0.9 ms |
| Certificate validation | 0.34 ms | 0.35–0.55 ms |
| Permission/scheduling | ~0.03 ms | ~0.03 ms |
| Total validation | 2.2–2.5 ms | 1.0–1.5 ms |

End-to-end single runs remain execution-dominated and noisy
(alternating V5.7/V5.8 medians 7.5 vs 6.5 ms, overlapping ranges).

**Estimator accuracy.** The hold-out now has 18 configurations
(7 calibration, 4 validation, 7 test), with no workload triple
shared across splits, and the near-memory fit estimates dense
staging, hash staging and merge coefficients separately (3×3 least
squares) instead of assuming a 2.1× hash/dense ratio. The CPU fit
adds a thread-scaled window-overhead term
(`t = a·N·threads^-b + c·W + d·W·threads`), because the previous
fixed overhead was calibrated at 4 threads and overestimated
1-thread cost by ~72%. Regret distributions are now reported
(median, p90, maximum, and the count of decisions with regret
above 5%).

Across the final run: validation decisions 4/4 correct with zero
regret; test decisions 6/7 correct with mean regret 1.8%, p90
regret 0, and maximum 12.9% (one wide-distribution case where
near-memory was slightly better). Absolute prediction errors
remain 8–29% for CPU and 4–26% for near-memory, so the estimator
ranks reliably on this hold-out but does not predict absolute
times accurately.

## 5f. V5.9 structure, second workload family and reuse

V5.8 is preserved as `contract_test_v5_8_checkpoint.cpp`; the
pre-optimisation V5.9 is `contract_test_v5_9_pre_optimisation.cpp`.

**Structure.**
- Leases are stored in a hash map keyed by
  `(region_id, window_id, component_id)` (O(1) lookup).
- The validator fuses bounds and span into one pass and re-derives
  distinctness with a thread-local epoch-stamped open-addressing
  table (O(1) reset, O(n) checks, a different structure from the
  evaluator's bitmap).
- The evaluator uses an O(n) bitmap over the destination span for
  bounded spans (sort retained for wide spans).
- A span-based locality term was added to the cost model, fitted at
  1.4 ns/iter, but held-out regret did not improve (mean 2.2% vs
  1.8%, maximum 15.3% vs 12.9%, within noise), so it was **removed**
  again rather than kept without evidence.

**Second compiler workload family.** The LLVM pass traces the index
*expression* (peeling integer arithmetic) rather than requiring a
bare load, with new tests for a scaled index and sparse
`y[col[j]] += x[j]` (suite 11/11), and a matching runtime
`scaled_index` workload.

**Parallel staged reduction.** The near-memory backend uses
per-thread private staging buffers (dense or hash) merged once at
commit. Parallel staging is enabled only above 4096 iteration-units
of work: at window 1024 the parallel-region fork/join exceeded the
staging work and made it slower (4.44 ms vs 2.09 ms after the
threshold fix).

**Batched parallel windows.** Consecutive conflict-free windows are
executed in one parallel region when their certificate destination
ranges are pairwise disjoint (checked before batching) and the batch
is at most 65,536 iterations.

**Certificate + lease reuse.** `RegionCache` reuses certificates and
schedule decisions while region identity, size, window size and
object generations are unchanged. Measured over three invocations at
N = 1,000,000: pipeline time 0.015–0.02 ms on cache hits vs 1.63 ms
on the first miss; total 12.3 ms vs 15.1 ms uncached (1.23×).
A generation change revoked all 245 leases and blocked execution
with no application work.

**Measurements (N = 1,000,000, 4 threads, CI95 = 1.96·sd/√20).**
Window 4096, `mixed`: 4.34 ms (±0.06) vs inspector–executor
6.11 ms (±0.05) vs sequential 8.38 ms (±0.01). `unique` at window
4096: 3.62 vs 5.38 vs 8.67 ms. Window 256, `mixed`: 10.31 ms vs
10.94 ms (inspector) vs 8.29 ms (sequential). Across all
configurations the medians are effectively tied (10.30 vs
10.27 ms), so the advantage is configuration-dependent. Validation
is ≈0.8–1.0 ms, split ≈36% evidence / ≈60% certificate validation /
≈4% permission and scheduling.

## 5g. V5.10 maintainability refactor (no behaviour change)

V5.9 is preserved as `contract_test_v5_9.cpp`. V5.10 makes the
separation structural instead of relying on shared mutable state:

- `g_cost_model` is removed. The cost model is an explicit
  parameter of `estimate_costs()`, `near_memory_profitable()`,
  `run_v5_pipeline()`, the trial functions and each experiment
  mode; `main()` owns the loaded model.
- `g_work_scale` is removed. Work scale is an internal knob of
  `SemanticRequirements` and an explicit argument of the execution
  helpers.
- The duplicated window-accounting switch statements in the
  single-run and benchmark paths are unified in
  `account_decisions()`, which returns a `DecisionAccounting`.

Verified behaviour-identical to V5.9: adversarial suite passes,
all nine patterns across N = 1, 4097 and 100,000 pass, the
`mixed` run yields the same 183 conflict-free / 61 atomic /
0 near-memory / 1 sequential decisions, `staging_classification_mismatches=0`,
and certificate+lease reuse still measures ~1.25x with correct
revocation on generation change. The remaining planned step is the
mechanical split into modules (runtime / components / workloads /
tests) with a build system.

## 5h. V5.11 modular split

V5.10 is preserved as `contract_test_v5_10_checkpoint.cpp`. The
implementation is split into `semantic-leases/` with a shared header
(`include/semantic_leases.hpp`) and seven modules: `evidence.cpp`
(evaluator, certificate serialisation, independent validator,
permission determination), `leases.cpp` (requirements loading,
components, cost model, scheduling), `execution.cpp` (work function,
the three backends, workload generation, inspector–executor),
`pipeline.cpp` (whole-region pipeline and cache/reuse),
`experiments.cpp` (benchmarks, sweeps, hold-out, profile),
`adversarial.cpp` (the adversarial suite) and `main.cpp` (CLI). Both
a `Makefile` and `CMakeLists.txt` are provided; both were built and
the resulting binaries passed the full equivalence battery:
adversarial suite, all nine patterns at N = 1/4097/100000, identical
`mixed` decisions (183 conflict-free / 61 atomic / 0 staged /
1 sequential), `staging_classification_mismatches=0`, reuse 1.23×
with correct revocation, and an unchanged validation profile
(≈0.8 ms total). This is a pure code-organisation change.

## 5i. V5.12 embedded metadata, formal model and permission lattice

V5.11 is preserved in `semantic-leases/`; V5.12 lives in
`semantic-leases-v5_12/`. The three changes were applied in order.

**1. Embedded versioned metadata.** The LLVM pass now also emits, per
recognised region, a record `SEML | u32 version | u32 length | JSON`
as a global in the `__DATA,__sem_leases` Mach-O section (`sem_leases`
on ELF). The runtime reads the section (`contract_test ... embedded`)
and parses the record; a binary without the section reports no
metadata and uses the conventional JSON path, and unknown magic or
version is ignored. Demonstrated end-to-end: the runtime binary
contains the record emitted by the pass for the demo region and
executes correctly from it; `contract_test_no_metadata` shows the
backward-compatible fallback.

**2. Formal lease model.** `--formal-model` exhaustively explores the
reachable states of a two-lease abstract machine (issue, revoke,
expire, generation mutation, parallel and conventional use) and checks
INV1 (revoked never Active), INV2 (parallel use implies active,
generation-matched, never-revoked leases at use), INV3 (parallel use
requires an atomic or conflict-free permission) and INV4 (use implies
completion). Results: the real model has 232 reachable states, 660
transitions and 0 violations; a deliberately weakened model without
the generation check at use has 304 states and 72 violations, so the
checker is demonstrably sensitive rather than vacuous.

**3. Permission lattice and set-based matching.** Permissions form a
total order `None < SequentialConventional < AtomicReduction <
ConflictFreeParallel` with `permission_join`, `permission_meet` and
`permission_allows`. Components advertise a `guaranteed` requirement
mask and a `max_permission`; eligibility is
`Required(R,π) ⊆ Guaranteed(H)` plus a lattice check, replacing the
previous ad-hoc `switch`. All previous behaviour is preserved (the
full workload, adversarial, benchmark and reuse batteries pass,
including zero staging-classification mismatches), and new adversarial
checks verify the lattice ordering, join/meet and that set matching
distinguishes the CPU from the near-memory component.

## 5j. V5.13 validation modes, numerical semantics and kernel families

V5.12 is preserved in `semantic-leases-v5_12/`; V5.13 is
`semantic-leases-v5_13/`. Three additions, applied in order.

**1. Trusted-evaluator vs independent-validator.** A `validation_mode`
knob lets the pipeline skip the independent certificate check (trusted
evaluator) or run it (default). `--validation-compare` measures both
(N = 1M, 10 trials, 4 threads): independent validation costs
0.86–0.93 ms versus 0.29–0.38 ms trusted (about 3x), for total times
of 3.7–5.7 ms versus 3.1–5.2 ms, with 10/10 correct results in every
row. The assurance difference is explicit: a forged bounds certificate
is REJECTED by the independent validator and ACCEPTED by the trusted
evaluator, which performs no check. Trusted-evaluator mode is faster
but enlarges the trusted computing base.

**2. Numerical modes.** With `double` data, strict floating-point
reduction forbids reassociation: conflict-free parallel execution
remains bitwise exact (each address is updated at most once per
window), but atomic or staged reductions on duplicate destinations are
only legal when the numerical mode is relaxed. `determine_permission`
now enforces this (strict FP + duplicates → SequentialConventional;
integer-modular or relaxed → AtomicReduction remains legal), and the
adversarial suite checks all three cases. `--numerical-modes` runs the
experiment: conflict-free parallel matches the sequential reference
bitwise, while atomic and staged reductions are not guaranteed to. In
the tested workload they happened to be bitwise equal as well, because
the chosen magnitudes round identically under every association; that
is exactly why "observed equal" cannot substitute for a semantic
guarantee.

**3. Sparse/graph kernel families.** `csr_spmv` (hub-skewed rows from a
triangular degree distribution) and `bfs_frontier` (one BFS level per
window over a bounded vertex slice) are now first-class workload
patterns alongside `graph_scatter`. They are synthetic index streams
with sparse/graph characteristics, not full kernel implementations.

Full regression passes: adversarial suite (with the FP-permission
checks), formal model, all eleven patterns at N = 1/4097/100000,
benchmark with zero staging mismatches, embedded metadata execution, and
the LLVM suite (11/11) with O0/O2/O3 robustness.

## 5k. V5.14 activity accounting and revocation causes

V5.13 is preserved in `semantic-leases-v5_13/`; V5.14 is
`semantic-leases-v5_14/`.

**Data-movement / activity accounting.** `NearMemoryStats` now
records staged bytes, merged bytes, peak staging-buffer bytes and CPU
atomic updates, reported by `--activity-report` (a proxy for
energy-related activity, not joules). At N = 1,000,000, window 4096,
4 threads, with cost-aware scheduling: `mixed` uses 61 near-memory
windows and 77,466 atomic updates; `collide` 244 windows and 431,196
atomic updates; `csr_spmv` 244 windows and 374,064 atomic updates;
certificate bytes total ~62 KB per 1M-iteration region. With staging
forced, `collide` stages 8.0 MB, merges 4.0 MB and peaks at 64 KB of
staging buffer.

**Revocation causes.** Leases can now be revoked by generation
change, ownership loss, component failure (per component) or
migration, each counted separately. Adversarial checks verify that
ownership loss revokes leases and blocks execution, component failure
revokes only that component's leases, migration revokes leases, and
generation-change revocations are attributed correctly.

Full regression passes: adversarial suite (all causes), formal model,
all eleven patterns at N = 1/4097/100000, benchmark with zero staging
mismatches, embedded metadata execution, and the LLVM suite (11/11).

## 5l. V5.15 extended lease model and reproducible reductions

V5.14 is preserved in `semantic-leases-v5_14/`; V5.15 is
`semantic-leases-v5_15/`.

**Extended formal model.** The checked state machine now includes
cause-specific revocation (generation change, ownership loss,
component failure, migration) and the invariants INV1–INV6:
a revoked lease is never active; a parallel use requires active,
generation-matched, never-revoked leases; parallel use requires an
atomic-or-stronger permission; use implies completion; a lease with
a revocation cause is revoked; component-failure revocation applies
only to the failed component. The real model explores 692 states and
2,010 transitions with zero violations; the deliberately weakened
model (no generation check at use) explores 932 states and produces
240 violations. A generation-staleness invariant was deliberately
*not* kept as a state invariant: with a two-value generation it is
violated by mutating the generation back, which is a modelling
artefact, not a bug; staleness is guarded by the transition and
checked at use by INV2.

**Reproducible reductions.** The permission lattice gained a tier
between atomic and conflict-free:

```
None < Sequential < AtomicReduction < ReproducibleReduction < ConflictFree
```

`ReproducibleReduction` certifies that a reduction's association order
is fixed by the data (a fixed pairwise tree per destination, committed
in destination order) and therefore independent of thread count,
scheduling and repetition. It permits reduction work that is
deterministic without claiming bitwise equality with the strict
sequential order. Regions may require it
(`requires_reproducible_reduction`), which is matched as a requirement
token: the CPU (no such guarantee) becomes ineligible for atomic
execution while the reproducible engine remains eligible; without the
requirement the CPU stays eligible. The numerical experiment reports a
reproducible row alongside atomic and staged reductions and compares
repeated runs. In the tested workload all three happened to agree
bitwise with the sequential order, and both atomic and reproducible
reductions were stable across five repeats; the difference is that the
reproducible tier *guarantees* stability, whereas atomic reductions do
not.

Full regression passes: extended formal model, adversarial suite,
all eleven patterns at N = 1/4097/100000, benchmark with zero staging
mismatches, and embedded metadata execution.

## 5m. V5.16 differential fuzzing and lease scope/actions

V5.15 is preserved in `semantic-leases-v5_15/`; V5.16 is
`semantic-leases-v5_16/`.

**Differential fuzzing.** `--fuzz [cases] [contract] [seed]` generates
deterministic pseudo-random small regions (N ≤ 300, window ≤ 64,
duplicates and occasional out-of-bounds indices) and compares, per
window, the evaluator's certificate against a brute-force oracle
(bounds, distinctness, destination min/span, footprint); checks that
genuine certificates validate and that generation, footprint and span
mutations are rejected; and cross-checks the dense staging, hash
staging and leased execution backends against a sequential reference,
plus whole-region rejection against brute-force bounds. 3,000 cases
(over two seeds, ~32,000 windows) pass with zero failures. A
`make sanitize` target builds with AddressSanitizer and
UndefinedBehaviorSanitizer; the fuzz, adversarial and formal-model runs
are clean under it. The fuzzer's first version flagged a false
positive (the footprint field is only a validated claim when
distinctness is established), which was corrected in the harness.

**Lease scope and actions.** Leases now carry a `LeaseScope`
(`Window`, `Invocation`, `Process`) and an authorisation mask
(`LeaseCompute`, `LeaseStageData`, `LeasePrefetch`, `LeaseOwnObject`).
Window-scoped leases expire at window completion, invocation-scoped
leases at the end of the region invocation, and process-scoped leases
only on revocation or explicit release. Near-memory leases carry
compute plus stage-data authority; staged execution refuses a lease
that authorises compute only. Adversarial checks cover scope expiry
semantics and the action gate.

The action work exposed a real reporting bug: `application_work_started`
was set before the per-window lease/action re-check, so an execution
that was blocked still reported having started. It is now set only when
a window reaches execution, and the pre-check itself verifies the
action required by each scheduled mode.

Full regression passes: fuzz, formal model, adversarial suite (32
checks), all eleven patterns at N = 1/4097/100000, benchmark with zero
staging mismatches, and embedded metadata execution.

## 5n. MLIR front-end

`mlir/` adds an out-of-tree MLIR pass (`semantic-leases`) on
`func.func` and a minimal `mlir-opt`-style driver
(`semantic-leases-opt`) built against the Homebrew MLIR 23 toolchain.

Recognition operates on structured IR: inside `scf.for` or
`affine.for` it walks all blocks and nested regions to match a
`memref.store` of an i64 `arith.addi` that reloads the stored address,
whose store index traces (through peelable integer arithmetic and
casts) to a `memref.load` from a different memref. Reloads may reach
the same element through `memref.cast` and index-width casts. The
index-array subscript is classified as `offset`, `scaled`, `affine` or
`unknown` and recorded as `index_expression`. Index and output bases
are resolved through views; if they share a buffer the region is
refused. Unknown calls are recorded per loop rather than per function.

Because loop bounds are available, the emitted requirements derive the
evidence window (`min(4096, trip count)`), inspection budget and
parallel threshold from the trip count instead of defaulting them;
`-1` denotes an unknown bound and `0` an empty loop. Bounds and
distinctness remain runtime obligations. Emission is one document
always, with a `regions` array plus the first region's legacy fields
at top level, so the V5.16 runtime consumes it unchanged. Both
frontends run the recognition at module scope: every function's
regions are collected before the single document is written, and each
region records its owning function. The LLVM and MLIR frontends are
held together by the cross-frontend equivalence suite in
`tests/equivalence/` (fixed pairs plus randomized affine subscripts).

Tests (`mlir/tests/run_tests.sh`, `FileCheck`): positive indirect
update, `affine.for`, `affine.load`, affine/scaled subscripts, nested
regions/loops, cast-normalized read-modify-write, negative aliased
bases and direct index, per-loop call scoping, and empty-loop trip
count. Limitations: reduction recognition is i64 addition only, and
alias analysis is conservative through view bases (general dynamic
offsets without an affine relation remain refusals).

## 6. Limitations and next steps

- LLVM pass: pattern recognition remains shape-based (i64 addition,
  GEP index loads), but now uses LoopInfo/ScalarEvolution for region
  membership and trip counts, AA-based alias refusal, records index
  expressions, and emits every matched region in one document.
  Dynamic trip counts still fall back to conservative default budgets;
  bounds/distinctness remain runtime obligations by design.
- Near-memory backend is a CPU software model (dense or hash-map
  staged reduction, optionally parallel across threads), not
  hardware; gem5 evaluation is postponed until the software
  semantics stabilise (per roadmap: robust LLVM suite, enforced
  requirements, reproducible heterogeneous cost model — all now in
  place, so gem5 is the natural next stage).
- V6.0 adds an executor interface and an explicit in-flight lease
  lifecycle (submission, completion/failure). V6.1 adds a real Metal
  conflict-free adapter, verified on an Apple M4: a conflict-free region
  matched the sequential oracle, the 200k mixed run used Metal for 36
  windows and the CPU for 13 atomic windows, and the result was correct.
  V7.0 extends the Metal path with integer device atomics (exact for
  integer-modular addition), persistent span-bounded buffers, and
  cost-model mechanism choice (`--metal` picks per batch by estimated
  cost, `--metal-force` is unconditional) and staged (near-memory)
  execution via a device staging buffer; the Stage 6 asynchronous test
  backend remains a test double. The NVPTX adapter (PC Stages 18–20; Mac Stages 15–17
  cover CI/hybrid/speculation on the Metal branch)
  executes conflict-free, integer-atomic and staged windows on an
  NVIDIA RTX 5090 (sm_120) via embedded PTX JIT-compiled by the host
  driver, with cost-aware CPU/NVPTX mechanism choice calibrated by
  `--nvptx-sweep` and 2-stream pipelining; broader accelerator
  evaluation (gem5, pre-Hopper PTX targets) remains future work.
- The Linux build is supported by the Makefile, CMake project and
  bash scripts (no Apple framework dependency outside `APPLE` guards)
  and was executed in an ARM64 Ubuntu 24.04 VM (`verify_linux_vm.sh`,
  LLVM 18: plugin/runtime/executor/stage5/gate pass, Metal SKIPs).
  Native x86_64 hardware is now run via Docker on a Windows PC
  (Ubuntu 24.04, LLVM 18: full suite passes; NVPTX passes on the
  host RTX 5090 through GPU passthrough). The WSL2-on-Windows path is also exercised natively
  (tarball-imported Ubuntu distro; full suite and NVPTX gate
  pass); native MSVC/PE is unsupported.
- Revocation is synchronised in software (ownership mutex);
  hardware-enforced invalidation remains future work.
- Numerical scope is strict integer-modular addition
  (`uint64_t`); floating-point strict/relaxed semantics are
  represented in the type system and eligibility checks but have
  no workload yet.
- Lease reuse exists (V5.9) but is scoped to unchanged object
  generations within one process; cross-process persistence and
  hardware-enforced scope remain future work.

## 7. Reproduce

```bash
# LLVM suite + optimisation levels
bash compiler/tests/run_tests.sh
bash compiler/tests/run_opt_levels.sh

# Full LLVM + MLIR + equivalence/fuzz + end-to-end suite
bash tests/run_tests.sh

# Runtime (current modular build, V5.16 + V6.x)
make -C semantic-leases-v5_16 gate
./semantic-leases-v5_16/contract_test --adversarial-tests contract_from_llvm.json
# NVPTX hardware gate + run (GPU container or WSL2 only; SKIP elsewhere)
./semantic-leases-v5_16/contract_test --nvptx-tests
./semantic-leases-v5_16/contract_test 200000 mixed contract_from_llvm.json --nvptx-force
OMP_NUM_THREADS=4 ./semantic-leases-v5_16/contract_test --benchmark 1000000 contract_from_llvm.json
OMP_NUM_THREADS=4 ./semantic-leases-v5_16/contract_test --conflict-sweep 1000000 contract_from_llvm.json
OMP_NUM_THREADS=4 ./semantic-leases-v5_16/contract_test --estimator-holdout 200000 contract_from_llvm.json
```

Build commands for the pass and runtime, including the Linux/WSL2
prerequisites and overrides, are in `README.md`,
`semantic-leases-v5_16/README.md` and `HANDOFF.md`. The Linux build was
executed in an ARM64 VM (`scripts/verify_linux_vm.sh`); physical
hardware claims cover the macOS/Metal build and the RTX 5090 NVPTX
build (the latter through Docker GPU passthrough on a Windows PC).
