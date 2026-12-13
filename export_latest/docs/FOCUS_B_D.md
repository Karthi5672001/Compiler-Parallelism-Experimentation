# Focus: B (DISTANCE) + D (SEG-CERT) — Combined Roadmap

Status: narrowed scope (A GUARD and C STREAMPAIR parked — see
`INTEGRATION_PLANS.md` §9 ranking; both remain documented for later).
Date: 2026-12-12. Detail: `docs/plans/PLAN_B_DISTANCE.md`, `docs/plans/PLAN_D_SEG_CERT.md`.

## Why these two, in this order

| Order | Plan | Measured benefit | Differentiation |
|---|---|---|---|
| 1 | B. DISTANCE | 2.27× @4096² DP (tiled, CPU) | systems (runtime-verified distance bounds) |
| 2 | D. SEG-CERT | 1.5× vs uniform-Fp64 / 2.1× vs current Tree, at bound compliance | strongest conceptually (adaptive per-segment certified FP) |

B first because its benefit is already measured end-to-end on a
prototype (tiled wavefront), while D's Phase-1 promotion-rate
measurement is still the open empirical question. If they run in
parallel by two tracks, D's Phase 0/1 (spec + segment library)
is independent of B's Phase 1 (evidence + level executor) except
for the shared substrate below — lock that first, then parallelise.

## Shared substrate (build once, both tracks consume)

1. **Unified certificate design (do this before either track
   touches `Certificate`).** B needs distance fields, D needs FP
   fields. Design one serialization bump (`certv3`) carrying both
   sets (empty/zero when unused), update `serialize_certificate`
   (`evidence.cpp:17`) and audit hardcoded-size tests
   (`adversarial.cpp`, `fuzz.cpp`) once — not twice.
2. **One fused inspector scan.** A single pass over a window's
   index stream computing: bounds, distinctness/span (existing),
   segment grouping stats (D), dependence distances/levels (B).
   Per-plan overhead budgets are measured against this *combined*
   scan (INTEGRATION_PLANS §8 scan-stacking rule). API sketch:
   `inspect_window(req, index, begin, end, deltas?, initial?)`
   returning a struct both tracks extend privately.
3. **Executor preflight pattern (shared):** build all window
   plans → attach cert fields → independent validation → issue
   leases → submit per level/segment. Failure anywhere in
   preflight ⇒ no window executed (`application_work_started`
   stays false). B and D both plug into this shape.
4. **Permission lattice:** add `WavefrontParallel` (B) without
   disturbing existing ranks; SEG-CERT reuses
   `ReproducibleReduction` permission with FP certificate fields
   (no lattice change needed for D).
5. **Delta generalisation (D prerequisite, B-neutral):**
   `FpExecutionRequest::deltas` (null = legacy `work()`), Phase 2
   of Plan D. B's indirect-distance measurement also needs the
   generated address stream — same materialisation helper.

## Track B — DISTANCE (first)

1. **B1 (wks 1–4):** evidence (`evaluate_wavefront_window` +
   validator re-derivation), permission, tiled level executor on
   CPU pool (tile ≥64, persistent pool, inline-sequential small
   levels — per-diagonal fork measured fatal, never build it).
   Hand-built contracts only.
   *Gate:* DP/GS bitwise vs sequential; ≥2× at 4096² (re-measure
   through the real executor, prototype was standalone OpenMP).
2. **B2 (wks 5–10):** LLVM recognition (SCEV + MemoryDependence,
   GCD/Banerjee bounds ≤2-D; MLIR-affine pivot decision at start).
   Runtime verification makes frontend bugs safe (degrade to
   sequential), so recognition can be aggressive.
   *Gate:* corpus recognised ≥50%, end-to-end oracle-correct.
3. **B3 (optional spike):** Metal persistent-kernel wavefront —
   kill unless ≥ CPU tiled at 4096². Per-level launches rejected
   by measurement (217 ms vs ~1 ms CPU).

## Track D — SEG-CERT (second, parallelisable after substrate)

1. **D0 (wk 1, parallel with B1 substrate):** freeze mode
   definitions + bound formulas (literature-verified Neumaier
   bound), legacy baseline capture.
2. **D1 (wks 2–5):** `src/fp_segment.cpp` — one-sort segment
   plan, stats, ladder selection with backend-capability filter
   (CPU: Partial4→Fp64Accum→Neumaier; Metal: no Fp64Accum —
   emulation or CPU promotion). Randomized bound-soundness
   harness vs double-double oracle + mpmath goldens.
   *Gate:* zero bound violations in ≥10⁴ configs; promotion
   ≤25% at rel_tol=1e-5 on mixed suites (else stop: no benefit).
3. **D2 (wks 6–8):** delta generalisation + CPU mode kernels.
4. **D3 (wks 9–12):** contract fields + certv3 FP fields +
   executor preflight + validator.
5. **D4 (wks 13–18):** Metal modes (per-segment kernels,
   CPU≡Metal bitwise gate), `--fp-certified` evaluation.

## Combined test strategy

- Shared: sequential-oracle bitwise harness (integer/exact),
  double-double FP oracle (D), randomized differential fuzzers
  per track feeding `fuzz_corpus_out/` only, forged-certificate
  tests for *both* new field sets (one audit pass), ASan/UBSan,
  `make gate` after every phase, Linux-VM CPU verification.
- B-specific: violated-distance corpus must fall back sequential
  and stay correct in preflight (nothing executed).
- D-specific: bound-never-violated campaign; Metal
  Fp64Accum-required tolerance must fail closed or emulate —
  never silently downgrade.
- Interaction corpus (both tracks): FP Gauss–Seidel under a
  SEG-CERT contract claims *bound*, not bitwise (composition
  rule, Plan B §4 / Plan D §4) — one combined test pins this.

## Decision points

- **After B1:** if tiled executor <2× at 4096² through the real
  pipeline, B shrinks to executor-only result; D becomes #1.
- **After D1:** if promotion ≈100% at useful tolerances, D
  becomes certification-machinery-only (workshop), freeing
  effort to B2/B3.
- **Parked:** A (GUARD) needs its demonstrator gate; C (STREAMPAIR)
  needs its 256 MB Phase-0 gate. Neither blocks B/D.
