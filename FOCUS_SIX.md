# Focus: D, B, E, N, J, C — Sequenced Roadmap

Active set narrowed 2026-12-12 (A, F, G, H, I, K, L, M, O parked
behind their gates; see `IMPLEMENTATION_OUTLOOK.md`).
Detail: `docs/plans/PLAN_D_SEG_CERT.md`, `docs/plans/PLAN_B_DISTANCE.md`,
`docs/plans/PLAN_E_DENSITY.md`, `docs/plans/PLAN_N_CERTIFIED_WRITE_STREAMS.md`,
`docs/plans/PLAN_J_MEMORY_SEMANTICS.md`, `docs/plans/PLAN_C_PREFETCH.md`;
tests: `TEST_SUITE_PLAN.md` (rows for these six apply verbatim).

## Order and rationale

| # | Plan | Why here | First spike | Gate to continue |
|---|---|---|---|---|
| 0 | **Shared substrate** | certv3 + fused inspector unblock all six; done once | Field layout + one-scan inspector skeleton (`evidence.cpp`, `hpp:174`) | Legacy certs byte-identical; gate green |
| 1 | **D SEG-CERT** | Strongest contribution; Phase 1 is standalone (no frontend/substrate wait) | `fp_segment.cpp`: one-sort plan, bounds, ladder + randomized harness | 0 bound violations ≥10⁴ configs; promotion ≤25% @1e-5 (else workshop-only) |
| 2 | **B DISTANCE** | Largest measured CPU win (2.27× tiled DP) | Hand-contract tiled executor in experiments mode | ≥2× @4096² through real pipeline; bitwise oracle |
| 3 | **N CWS** | Smallest cert consumer; validates substrate end-to-end | Coverage disposition + staging-model bytes | Exactness corpus + ≥20% traffic reduction modeled |
| 4 | **E DENSITY** | Largest conditional win (4.8× @1%) | Phase 0 rerun ≥8× cache, then compact mode | ≥2× @≤5% incl. scan; signed-zero corpus |
| 5 | **J MEMORY** | Parser/evidence cheap; policy model after N | Schema+parser, advisory classes only | Garbage-class safety; legacy identical |
| 6 | **C STREAMPAIR** | Benefit unproven — measurement decides | Phase 0 rerun @≥256 MB only | ≥1.3× @large footprint or stop |

Parallelism: substrate (0) → D-library and B-evidence can run
in parallel tracks; N/E/J consume certv3 once frozen; C's
measurement is independent anytime (days).

## Status (2026-12-12, first implementation pass)

- Step 0 substrate PARTIAL: certv3 + coverage fields landed
  (fused into existing scan, validator re-derives; legacy
  byte-compatible via new suffix). B/D/E/J fields still to add
  in the same bump series.
- D Phase 1 DONE: `src/fp_segment.cpp` (one-sort plan, bounds,
  ladder) + stage6 harness (400 configs, 0 violations).
  Tolerances parsed (absent = legacy).
- D Phase 2 DONE (2026-12-12): `FpExecutionRequest` deltas+plan;
  CPU backend per-segment mode kernels; executor tests pass
  (planned execution within bounds; null-plan legacy bitwise).
  Remaining D: Phase 3 executor preflight/cert fields, Phase 4
  Metal modes, Phase 5 evaluation.
- B Phase 1 LITE DONE: `--wavefront` in-tree tiled DP:
  0.45x @512, 1.47x @2048, 2.13x @4096, bitwise correct.
- D Phase 3 DONE (2026-12-12): executor preflight builds+
  deep-validates plans for all windows before leases
  (fail-closed, started=false on unmeetable tol, tested);
  FP cert fields + internal consistency in validator.
  Remaining D: Phase 4 Metal modes, Phase 5 evaluation.
- D Phase 4-5 DONE (2026-12-12): Metal per-segment kernels
  (two-kernel split); FINDING: Apple Metal compiler reassociates
  FP adds (Partial4 AND Neumaier regroup despite volatile/
  barrier attempts) - cross-device bitwise unattainable there;
  deterministic contracts fail closed on Metal (tested), Metal
  certified execution bound-compliant vs oracle (tested).
  `--fp-certified` eval: 0 violations all tolerances; adaptive
  2.5ms vs legacy-tree submit 69ms (plan build excluded);
  promotion exceeds 25% gate only at rel_tol=1e-5 (uniform 26%,
  zipf 44%; at 1e-4: 2.5%/13.7%).
- N consumption DONE: staging-model coverage_saved_bytes +
  `--write-coverage` (100% modelled RFO elision on current
  generators; sparse-span corpus still owed).
- B Phase 2 DONE (2026-12-12): LLVM recognizer v1 (2-D stencil
  constant-width + 1-D constant-distance; heuristic emission,
  runtime verification authoritative). Corpus: wavefront_gs (W64),
  wavefront_1d (d=4), wavefront_bad ((1,-1) correctly refused).
  Runtime smoke: emitted contract parses, dist=proved:1:127:64.
  Remaining B: Phase 4 eval vs OpenMP DOACROSS; Metal spike.
- B Phase 1 FULL DONE: WavefrontParallel permission (rank 2 +
  equality guard in verify_plan), distance cert fields +
  evaluate_wavefront_window + validator (bitmap-per-level),
  schedule_window branch, leased level-ordered executor path
  (CPU inline levels; Metal falls to sequential submit).
  Remaining B: LLVM recognition (Phase 2), evaluation vs
  OpenMP DOACROSS (Phase 4), Metal spike (optional Phase 3).
- N certificate half DONE (coverage evidence + forgery test);
  staging-model consumption pending.
- Next: B Phase 1, D Phase 2 (deltas + CPU modes).

- J Phase 1 DONE (2026-12-12): `memory_classes` grammar in
  schema + parser (closed class set, duplicate/output/window
  rules fail-closed; absent = legacy). Advisory only so far;
  exact verification (Phase 2) pending.
- Test results artifact: `RESULTS_2026-12-12.md`; README gained
  a Focus-6 section (certv3, SEG-CERT, DISTANCE, CWS, Metal
  reassociation finding, ML branch stopped).

- Seventh pass (2026-12-12): B dynamic width DONE for nested-GEP
  form (symbolic row multiplier; runtime sqrt inference when
  square; flattened-dynamic deferred). J Phase 3 emission DONE
  (LLVM memory_classes from args/store targets; MLIR pending).
  E Phase 1-lite DONE: `--density` elementwise 3.30x@1%/
  1.98x@5% (zero-fill counted), accumulation shape measured
  losing (0.79x) - executor mode remains experiments-only.
- Next-six pass (2026-12-12): (1) C Phase 0 FAIL - prefetch
  pipeline 1.06x @256MB < 1.3x gate; STREAMPAIR stopped.
  (2) N sparse corpus: 0% coverage on sparse spans (honest).
  (3) D campaign 20000 configs, 0 violations (~1s).
  (4) J Phase 2 DONE: disposition verification (read-only via
  alias proof, private via generations, handoff via window
  order) + validator re-derivation + forgery/garbage tests.
  (5) E Phase 0 @64M: 4.50x @1%, 2.69x @5% incl. scan - gate
  PASS; executor mode next.
  (6) B Phase 4-lite: per-diagonal baseline 293ms vs tiled
  9.4ms @4096^2 (diag_correct=yes).

- Completion pass (2026-12-12): D campaign tier (`make
  campaign`, 100k) + tightened Partial4 bound (uniform
  promotion 26%->21.3% @1e-5; zipf 44%->41% recorded) + Tree
  ladder rung + contract-driven FP e2e test; B window-boundary
  test + flattened-dynamic detection; E executor compaction in
  inspector path (+test) and frontend density emission; N
  sector coverage (certified + forgery/tested); J MLIR emission
  (+null-defining-op crash found/fixed). Checkpoints per step
  in `_focus6_checkpoints/` (D_a, D_b, B_E, N_sectors, J_MLIR).

- Completion pass (2026-12-12): all six roadmaps executed to
  their close-out criteria or documented decisions (see each
  PLAN_* Completion roadmap). Metal Tree-ladder regression
  found+fixed via supports_fp_tree capability filter.

- Mac completion pass (2026-12-12): mutation fuzz scaled to
  200k trials (0 accepted); gem5 absent (HW phases blocked,
  documented); DOACROSS taskloop-depend decided against
  (barrier form is the baseline). Remaining work is PC-side
  (NVPTX merge, native x86, hosted CI) and hardware modelling.

## Shared substrate contract (step 0, locked decisions)

1. **certv3** carries all six plans' fields in one bump:
   B distance fields, D FP fields, E density/list fields,
   N coverage fields, J class dispositions. Audit hardcoded
   byte sizes once (`adversarial.cpp`, `fuzz.cpp`).
2. **One fused inspector scan** per window computing: bounds,
   distinctness/span (existing), segment stats (D), distances/
   levels (B), density/list (E), coverage (N), index ranges +
   generations (J). Per-plan overhead measured against the
   combined scan (INTEGRATION_PLANS §8 scan-stacking rule).
3. **Executor preflight shape** (shared): build all plans →
   attach cert fields → independent validation → issue leases →
   submit. Failure ⇒ nothing executed.
4. **Permission lattice:** add `WavefrontParallel` (B); others
   reuse existing permissions with new cert evidence. No rank
   weakening.

## Completion roadmaps (2026-12-12)

Each plan file ends with a "Completion roadmap" section:
numbered remaining steps to done, with a close-out criterion.
Headlines: D(6 steps: campaign tiering, promotion-bound
tightening decision, contract-driven FP regions, optional
Metal tree-only + binned mode, results freeze) ·
B(5: flattened-dynamic, window-boundary correctness, full
DOACROSS eval, MLIR optional, Metal spike optional) ·
E(5: executor integration decision, cert fields, frontend
emission, structure/value split, GPU optional) ·
N(4: sectors, row-width, Metal accounting, gem5 later) ·
J(4: executor enforcement, MLIR emission, reuse-precision,
gem5) · C closed (revival condition recorded).

## Per-plan first steps (concrete)

- **D1:** `src/fp_segment.cpp` (new) + tests in `stage6_tests.cpp`
  (goldens + harness). No header contract changes yet.
- **B1:** `evaluate_wavefront_window` + validator in
  `evidence.cpp`; level partitioner + tiled submission in
  `execution.cpp` (tile ≥64, persistent pool — never per-diagonal
  fork, measured fatal); `--wavefront` experiments mode.
- **N1:** coverage fields + validator; staging-model consumption
  (`NearMemoryStats`); `--write-coverage` mode.
- **E1:** density sampling in fused scan (exact count near θ);
  compact-stream execution mode; signed-zero corpus.
- **J1:** `memory_classes` grammar + parser (advisory only
  effect), then exact read-only/private/handoff discharge.
- **C0:** standalone measurement rerun (no code changes) at
  256 MB / 1 GB working sets, D sweep.

## Decision points

- After D1: promotion ≈100% ⇒ D shrinks to machinery paper;
  effort to B/E.
- After B1: <2× @4096² ⇒ B executor-only; D becomes lead.
- After C0: <1.3× @256 MB ⇒ C stops (documented negative).
- After N1: substrate validated ⇒ E/J proceed at full speed;
  failures here pause all cert-dependent work to fix substrate.

## Test focus (from TEST_SUITE_PLAN.md, these six rows)

D: bound campaign + fail-closed + CPU≡Metal. B: random-schedule
equivalence + trace completeness + violated-distance fallback.
E: signed-zero + clustered-adversarial + stale-list. N: coverage
exactness + forged cert. J: class exactness + garbage-class
invariance. C: bitwise-all-D + OOB safety + Metal-off assertion.
Shared: cert mutation fuzz (wrong-result count = 0), TOCTOU
generation races, `make gate` + sanitizers per phase.
