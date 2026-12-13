# Plan D — SEG-CERT: Error-Certified Deterministic Scattered FP Reduction

Standalone plan (work from this file alone). Full original:
`docs/SEG_CERT_PROPOSAL.md` — this file is the updated, condensed
executable version incorporating measured mode costs and the
Metal fp64 impossibility. Benefit evidence:
`docs/INTEGRATION_PLANS.md` §0.4/§7. Devices: **ARM64 CPU ✓ ·
x86-64 CPU ◐ expected · Apple GPU ◐ (no fp64) · discrete GPU ◐**.

---

## 1. Concept in detail

### 1.1 The pattern

```c
for (i = 0; i < N; i++) out[idx[i]] += delta[i];   // float
```

Scattered FP accumulation is everywhere in scientific codes
(SpMV rows, particle deposition, FEM assembly) and is
numerically treacherous when parallelised: atomic float adds
are nondeterministic (order varies run to run), and even
deterministic trees have errors that grow with segment length
and cancellation. Libraries offer three bad choices: slow
sequential, nondeterministic atomics, or deterministic-but-
uncertified trees. Nobody offers: *"meet this error bound,
deterministically, on any backend — or refuse."*

### 1.2 The contract: an error bound as a lease obligation

The caller states tolerance in the contract:

```
allowed_abs(segment) = rel_tol · |exact_result|
                     + abs_ulps · u32 · S        (S = Σ|operands|)
```

For each destination segment, the runtime inspects three
quantities it can measure exactly from the input streams —
segment length `n`, scale `S`, and (via compensated fp64) the
exact result magnitude — then picks the **cheapest accumulation
mode whose proven error bound** (Higham γ-model formulas) fits
the allowance. The certificate records modes used, promotion
rate, and the claimed bound. If no mode fits: fail closed, no
execution (the feature, not a bug). Results are bitwise
identical CPU↔GPU *per mode* because association is fixed by
the contract and FMA contraction is forbidden in certified
kernels (pure adds/subs/selects only).

### 1.3 The mode ladder — corrected by measurement

Uniform-mode timings (N=2M, 8192 segments, ill-conditioned
deltas, single-thread CPU, segments pre-sorted):

| Mode | ms | Bound form |
|---|---|---|
| Partial4 fp32 | 0.32 | γ_{⌈n/4⌉+2}(u32)·S |
| Sequential fp32 | 0.54 | γ_n(u32)·S |
| **Fp64Accum** | **0.59** | final rounding + γ_n(u64)·S |
| Tree fp32 (current) | 0.83 | γ_{⌈log₂n⌉+1}(u32)·S |
| Neumaier fp32 | 1.41 | [γ₂(u32)+n·u32²]·S (verify in Phase 0) |

Two corrections to the original proposal follow. **(1) Ladder
order on CPU: Partial4 → Fp64Accum → Neumaier** (fp64 accumulate
is cheap on CPU; Neumaier's data-dependent compensation branch
costs 4.4× Partial4). **(2) On Metal the ladder loses Fp64Accum
entirely: MSL has no `double` type (verified compile error).**
GPU ladder: Partial4 → Neumaier → two-float emulation kernel
(measured ≈fp32 throughput in a compute micro-kernel) or
promotion of those segments to the CPU backend via the existing
hybrid split. Backend capability (`fp64_accumulate_supported`)
must be queried by the selector; a tolerance only Fp64Accum can
meet, submitted to a Metal-only backend, fails closed.

### 1.4 Architecture (one shared plan)

Today both FP backends re-sort `(dest, iter)` pairs per
submission (`backends.cpp:786`, `metal_backend.mm:1521`) — the
sort costs more than the arithmetic. SEG-CERT builds **one**
segment plan in executor preflight (sort + stats + mode per
segment + bounds), attaches summary fields to certificate
copies, validates independently, then hands the plan to the
backend. Legacy path (`plan == nullptr`, or tolerances absent)
is today's tree execution, bitwise unchanged — every existing
FP test is the regression guard. Prerequisite fix: the FP
delta is currently hard-wired to `float(work(i))·2⁻¹⁰`
(`backends.cpp:794`); generalise `FpExecutionRequest` with an
optional `deltas` array (null = legacy work(), bitwise).

## 2. Implementation phases

**Phase 0 — Spec freeze + audits (1 wk).** Freeze mode
associations (exact pseudocode), bound formulas with literature
verification (Ogita–Rump–Oishi for Neumaier; Higham ASNA ch.4),
fail-closed list (non-finite, overflow scale, `ku≥1`, subnormal
results ⇒ bound ∞). Audit build flags for FP contraction
(current: none). Capture legacy `--metal-fp-repro` baseline.
Checkpoint.

**Phase 1 — Segment plan library, CPU-only (3–4 wks).** New
`src/fp_segment.cpp`: plan build (sort once), stats (n, S,
compensated-fp64 exact), bound formulas, ladder selection with
backend-capability filter. Tests: mpmath golden vectors +
≥10⁴-config randomized bound-soundness harness (prototype mode
kernels in test code vs double-double oracle). **Gate: bound
never violated; promotion-rate-vs-tolerance curves recorded**
(if promotion is ~100% at useful tolerances, stop — no benefit).

**Phase 2 — Delta generalisation + CPU modes (3 wks).**
`FpExecutionRequest` gains `deltas*` + `plan*`;
`CpuFpBackend::submit_fp` dispatches per segment to
Partial4/Neumaier/Fp64Accum kernels behind `plan!=nullptr`;
legacy path untouched. Per-mode bitwise oracle tests.

**Phase 3 — Contract/certificate/executor (3–4 wks).**
`SemanticRequirements`: `error_tolerance_rel`,
`error_tolerance_abs_ulps`, `deterministic_cross_device`
(parsed in `leases.cpp` numerical block; absent = legacy;
reject negative/NaN). `Certificate`: `fp_certified`, segment
counts, mode histogram, max bound; serialization `certv3`
audit. `execute_region_fp` preflight: build all plans, attach,
`validate_fp_certification` (independent re-derivation),
*then* issue leases — failure ⇒ nothing executed. Schema JSON.

**Phase 4 — Metal modes (4–6 wks).** Per-segment kernels
(thread-per-segment; long-segment serialisation documented,
Tree retained for long benign segments), delta-buffer upload,
branched finish (Fp64Accum absent ⇒ emulation or CPU-split via
hybrid backend). CPU≡Metal bitwise per mode as hard gate.

**Phase 5 — Evaluation (3–4 wks).** `--fp-certified` experiments:
W1 uniform, W2 Zipf-hot, W3 CSR-like, W4 adversarial
(2⁴⁰/1/−2⁴⁰), W5 benign; baselines sequential/tree/uniform-
Fp64Accum/atomics; sweep tol × N; metrics incl. violations
(must be 0), promotion %, bound tightness, plan overhead %.

**Phase 6 — Optional:** binned/indexed mode for segments no
mode can certify; tolerance injection in driver wrapper.

## 3. Test suite

- **Bound soundness (core):** ≥10⁴ randomized configs (pattern,
  exponent spread, signs, tol ∈ {1e-3…1e-6}): selected mode's
  true error (double-double oracle in C++; mpmath golden vectors
  offline) ≤ claimed bound ≤ allowed. Any violation = stop.
- **Per-mode oracle bitwise:** each mode vs independent reference
  implementation, CPU; then CPU≡Metal memcmp per mode.
- **Fail-closed:** NaN/Inf deltas, overflow scale, unmeetable
  tolerance, forged certificate bound/bytes, negative tolerance
  in JSON, Fp64Accum-only tolerance on Metal-only backend
  (must emulate-with-oracle or refuse — never silently downgrade).
- **Legacy regression:** `--metal-fp-repro`, `--numerical-modes`,
  full `make gate` outputs bitwise identical to Phase-0 baseline.
- **Fuzz:** certified FP windows in fuzz campaigns, oracle =
  double-double per segment; sanitizer build clean.
- **Performance gates:** promotion ≤25% of iterations at
  rel_tol=1e-5 on W1/W2 with ≥1.5× vs uniform Fp64Accum (CPU);
  benign W5 within 10% of fastest uniform mode; plan overhead
  ≤10% at N=1e6 (plan replaces a backend sort — should hold).

## 4. Interactions with the other three plans

- **× DISTANCE (negative, managed):** SEG-CERT modes change FP
  association deliberately; DISTANCE's bitwise GS claim requires
  sequential per-cell order. Composition rule: loops under both
  contracts claim *bound*, not bitwise equality, for FP;
  integer/exact loops unaffected. Combined-corpus tests assert
  bound compliance, not equality, on FP overlaps.
- **× GUARD (negative, managed):** GUARD-selected reassociating
  bodies must be excluded from certified regions (guard predicate
  includes `!certified`), or certificates issued per body-id
  with that body's bound. Default: exclusion — simpler and safe.
- **× PREFETCH pipeline (synergy):** one shared segment plan
  serves both (sort once); prefetch follows plan order. Rule:
  STREAMPAIR consumes `FpSegmentPlan.order`, never re-sorts.
- **× existing leases:** plans attach before lease issue;
  lease lifecycle unchanged. Inspector scan stacking is the
  shared risk across all plans — see master doc §8: one fused
  inspection pass computing bounds+segments+distances+addresses.

## 5. Kill criteria

Bound violated in harness (after one conservative-inflation
retry for Neumaier), or promotion ~100% at useful tolerances,
or adaptive <1.5× vs uniform Fp64Accum at equal bound on
W1/W2 → publish certification machinery + negative perf result;
do not tune tolerances post-hoc to manufacture the win.

## Appendix — Performance benefit estimation (method and results)

**Method (Exp4, Apple M4, clang -O3 -march=native, single
thread, median of 5 reps):** scattered FP accumulation,
N=2,000,000, 8192 destinations (mean segment ≈244), deltas with
mixed conditioning (70% unit-scale, 20% ×10⁴, 10% ×10⁻⁴, random
signs). Segments pre-sorted once (sort cost excluded from all
modes equally — in the real system the segment plan *replaces*
the per-backend sort, so exclusion is conservative). Modes are
uniform (same mode all segments) reference implementations.

**Results (ms):** Partial4 fp32 **0.32** · Sequential fp32 0.54 ·
Fp64Accum **0.59** · Tree fp32 (current) 0.83 · Neumaier fp32
1.41. GPU check (Metal): an fp64 kernel **fails to compile —
MSL has no `double` type**; a two-float emulation micro-kernel
measured ≈fp32 throughput (0.82 vs 0.86 ms, compute-bound
1M×200 FMA) — emulation is viable, native fp64accum is not.

**Extrapolation (adaptive benefit):** adaptive time ≈
Σ (iteration share per mode × mode time). At a tolerance where
promotion ≤25% of iterations: ≈0.75·0.32 + 0.25·0.59 ≈ 0.39 ms →
**1.5× vs uniform Fp64Accum, 2.1× vs current Tree** at equal
bound compliance. If conditioning forces 100% promotion the
benefit is 1.0× (bound compliance only) — promotion rate is
therefore the Phase-1 measurement that decides. **Confidence:
high for CPU mode costs and ladder order (measured); medium for
adaptive mix (distribution-dependent); GPU ladder restriction
(no fp64) is certain (compile-verified).**
Devices: ARM CPU ✓ · x86 CPU ◐ expected · Apple GPU ◐ no-fp64 ·
discrete GPU ◐ rate-dependent.

## References (academic papers)

1. Ahrens, Nguyen, Demmel, Li (2020). *Algorithms for Efficient
   Reproducible Floating Point Summation.* ACM Trans. Math.
   Software — Reproducible (indexed/binned) summation independent
   of order/processor count; dense-reduction foundation SEG-CERT
   extends to scattered segments. (Also: Demmel et al., ReproBLAS
   line of work.)
2. Chohra, Langlois, Parello (2017). *Reproducible, Accurately
   Rounded and Efficient BLAS.* LNCS. DOI:10.1007/978-3-319-58943-5_49
   — ReproBLAS results/context for reproducible kernels.
3. Ogita, Rump, Oishi (2005). *Accurate Sum and Dot Product.*
   SIAM J. Scientific Computing — Error bounds for compensated
   (Neumaier/Kahan-family) summation; Phase-0 derivation source.
4. Higham, N. J. (2002). *Accuracy and Stability of Numerical
   Algorithms*, SIAM, ch. 4 — γ_k rounding-error model used by
   every bound formula in this plan.
5. Baranowski, Briggs, Chiang, Gopalakrishnan, Rakamaric (2017).
   *Rigorous Floating-Point Mixed-Precision Tuning.* POPL —
   FPTuner: static expression-level precision allocation under
   error bounds; SEG-CERT differs by runtime, per-segment,
   scattered-loop setting.
6. Becker et al. (2022). *Verified Compilation and Optimization
   of Floating-Point Programs in CakeML.* ECOOP (RealCake) —
   Verified fast-math with accuracy guarantees; mechanised-proof
   end of the spectrum SEG-CERT's empirical bounds contrast with.
7. Saiki, Brough, Regehr (2025). *Target-Aware Implementation of
   Real Expressions.* ASPLOS. DOI:10.1145/3669940.3707277 —
   Chassis: target/impl selection at expression level; nearest
   recent neighbour on "choose implementation under accuracy".
8. *Towards Verified Compilation of Floating-Point Optimization
   in Scientific Computing Programs* (2025). arXiv:2509.09019 —
   Translation validation of FMA optimisation (Vellvm); shows
   current verified-FP frontier is single-expression scale.
9. P4016R0 (2026). *Canonical Parallel Reduction: A Fixed
   Expression Structure for Run-To-Run Consistency.* C++ standards
   proposal — Language-level deterministic dense reduce; SEG-CERT
   is the scattered, bound-carrying counterpart. (Industry:
   NVIDIA CCCL Reproducible Floating-point Accumulator, GTC 2024 —
   exponent-binned GPU dense reduction; cite as deployed prior art.)

## Completion roadmap (2026-12-12) — steps to done

Status: Phases 1-5 implemented (library, CPU+Metal execution,
preflight certification, `--fp-certified` eval). Remaining:

1. **Campaign tiering.** Move SEG_CERT_CAMPAIGN=100000 (~5 s) from
   manual to the nightly/release tier in CI (TEST_SUITE_PLAN L4);
   keep 400-config harness in the per-commit gate.
2. **Promotion gate @1e-5.** Measured 26% (uniform) / 44% (zipf)
   vs 25% gate. Options, in order: (a) tighten Partial4 bound
   using actual per-accumulator partial-sum magnitudes from the
   plan (bound currently uses global S); (b) add Tree rung to
   ladder for long benign segments; (c) formally accept the
   measured limit and amend the gate with rationale. Decision
   after (a) measurement - do not tune tolerance post-hoc.
3. **Contract-driven FP regions.** Wire `delta_kind: array` FP
   contracts end-to-end (frontend emission of tolerances +
   executor deltas from the contract path), with an e2e test.
4. **Metal deterministic option (optional).** Tree-only ladder
   for deterministic contracts on Metal via existing tree-round
   kernels over plan order; only if a workload needs it.
5. **Binned mode (optional Phase 6).** Only if unmeetable-segment
   rate in corpus is non-trivial; otherwise record as rejected.
6. **Freeze results table** for the paper: mode costs, promotion
   vs tolerance curves, bound tightness (claimed vs achieved),
   Metal reassociation finding with reproducer.
Close-out: steps 1-3 done + results frozen; 4-5 explicitly
decided (implement or document-reject).
