# SEG-CERT — Error-Certified Deterministic Scattered Floating-Point Reduction

Status: proposal + implementation plan (no code yet). Date: 2026-12-11.
Baseline: Semantic Leases Stage 17 / `semantic-leases-v5_16` (see `HANDOFF.md`).
Relationship to other documents:

- **Independent of VERITAS** (the hardware-hint proposal): no ISA or
  microarchitecture changes, no hint instructions. Pure compiler +
  runtime software. Different claim (accuracy/determinism
  certificates vs. performance hints), different evaluation
  (ulp error and bound soundness vs. predictor energy).
- **Implements a sharpened subset of `FEATURE_LIST.md`**: F2.1 (FP
  association modes), F2.2 (Neumaier), F2.5 (mixed precision) —
  but adds the element none of those had: a *contract error bound*
  with per-segment selection and a certificate. F2.3 (Blelloch
  scan) and F2.4 (FP frontend recognition) remain separate,
  optional follow-ons (Phase 6).

---

## 1. One-liner and thesis

For indirect floating-point loops

```c
for (i = 0; i < N; ++i) out[idx[i]] += delta[i];
```

the compiler cannot statically know how many updates each
destination receives (segment lengths) or how much cancellation
occurs inside a segment — both are properties of runtime data.
SEG-CERT therefore:

1. lets the caller state an **error tolerance in the contract**
   (relative term + absolute floor, §3.3);
2. measures per-destination segment statistics at runtime during
   the inspection the runtime already performs;
3. chooses, **per segment**, the cheapest association/precision
   mode whose proven error bound meets the tolerance;
4. records the claimed bound, modes used, and promotion rate in
   the lease certificate, and executes **bitwise-identically on
   CPU and GPU**;
5. **fails closed** (no execution) if no mode can meet the bound.

Thesis: error certification converts "fast-math on faith" into an
auditable contract term — the same philosophy as the existing
lease system, applied to numerics instead of legality.

## 2. Prior-art positioning (checked against 2024–26 literature)

| Prior work | What it covers | Gap SEG-CERT occupies |
|---|---|---|
| ReproBLAS / Ahrens–Demmel et al., TOMS 2020 ("Algorithms for Efficient Reproducible Floating Point Summation") | Order-independent reproducible *dense* summation; indexed/binned accumulators with tunable accuracy | Dense 1-D reduce only; no scatter/indirection, no compiler contract, no per-segment adaptivity |
| NVIDIA CCCL/CUB Reproducible Floating-point Accumulator (GTC 2024, tech blog 2025) | Exponent-binned (default 3 bins) architecture-independent GPU dense reduction | Dense reduce; uniform binning policy; no user error bound, no certificate, no CPU≡GPU bitwise story for scattered updates |
| C++ proposal P4016 "Canonical Parallel Reduction" (2026) | Language-level fixed expression structure for `reduce`/`scan` determinism | Dense algorithms; fixed structure; no error bound; no indirect/scattered pattern |
| TensorFlow unsorted-segment determinism, NVIDIA Warp deterministic mode | Deterministic segmented reduction as a library workaround (sorting/coloring) | Pays sort cost unconditionally; no bound, no adaptivity, no certificate; application-level, not compiler/runtime |
| MDPI 2024 "Bitwise Reproducibility for the Unstructured Computational Motif" | Temp arrays + coloring + reproducible reductions per application motif | Hand-applied per kernel; no compiler recognition, no bound selection |
| FPTuner (POPL 2017), Rosa, Chassis (Saiki et al. 2024), RealCake (ECOOP 2022) | Accuracy-aware / verified precision allocation for FP *expressions* | Static, expression-level; cannot know runtime segment lengths or conditioning of indirect loops; single kernel, no cross-device determinism |
| "Towards Verified Compilation of FP Optimization" (arXiv 2509.09019, 2025) | Translation validation of FMA rewrite in Vellvm | Single-expression FMA only |
| Herbie (PLDI 2015– ) | Rewrites FP expressions for accuracy | Accuracy only; not parallel determinism, not scatter, not bounds vs. contract |

**The unoccupied combination:** (a) recognition of the scattered
pattern in ordinary C/C++ loops, (b) runtime per-destination
evidence (segment length, scale Σ|xᵢ|, cancellation), (c) adaptive
per-segment association/precision selection against a contract
error bound, (d) bitwise cross-device (CPU≡Metal) determinism per
mode, (e) the bound carried in the lease certificate.

Crowded neighbouring spaces deliberately avoided: sparse
format+schedule autotuning (Insum, FuseFlow — ASPLOS '26; WACO;
AutoSparse; SparseAuto), tile-level e-graphs (Trinity, SmoothE —
ASPLOS '26/'25), LLM kernel generation (KernelBench; AccelOpt,
MLSys '26), ML compiler autotuning (CGO '25), Transform dialect (CGO '25).

## 3. Problem statement and exact semantics

### 3.1 Pattern and operands

One window `[begin, end)` of iterations. For each destination
`d`, the **segment** is the subsequence of iterations `i` with
`index[i] == d`, in iteration order. Operands per segment:
`x₀ = initial[d]` (the current output value), `x₁..xₙ = delta[i]`
for the `n` iterations of the segment. The exact mathematical
result is `x₀ + Σ xᵢ` over the reals. All error claims are
against this exact value.

Scope v1: floating-point **addition only**, fp32 storage. The
existing FP path's delta is the fixed `float(work(i,scale))·2⁻¹⁰`
(`backends.cpp:794-796`, Metal kernel `metal_backend.mm:315`);
generalising to a caller-supplied `delta[]` array is Phase 2 and
a prerequisite for real workloads.

### 3.2 Modes (association + precision), exact definitions

All modes compute a segment total from the deltas, then combine
with `x₀` exactly as stated. "Bitwise CPU≡Metal" is a requirement
per mode, not an aspiration: no FMA contraction in any certified
mode (all mode kernels are pure adds/subs/selects, so contraction
cannot silently appear; build flags audited in Phase 0 —
current `CXXFLAGS` is `-O2` with no fast-math,
`semantic-leases-v5_16/Makefile:32`).

| Mode | Association (exact) | Precision | Finish |
|---|---|---|---|
| `Sequential` | left fold in iteration order | fp32 | running sum starts at `x₀`, folds each delta |
| `Tree` (current) | fixed pairwise rounds over deltas (offsets 1,2,4,…), then one add | fp32 | `fl32(x₀ + total)` |
| `Partial4` | 4 accumulators by `pos mod 4` within segment, each a left fold; combine `fl(fl(a₀+a₁)+fl(a₂+a₃))` | fp32 | `fl32(x₀ + total)` |
| `Neumaier` | Neumaier compensated left fold over deltas (sum `s`, compensation `c`); total `fl32(s + c)` | fp32 | `fl32(x₀ + total)` |
| `Fp64Accum` | left fold over deltas in iteration order, operands converted fp32→fp64 exactly | fp64 accumulate, fp32 store | `fl32(fl64(x₀) + total64)` (single final rounding) |
| `Binned` (Phase 6, optional) | ReproBLAS-lite exponent-sliced accumulator, 3 bins | indexed fp32 | convert + one rounding |

`Sequential`/`Tree` exist as baselines and for callers who pin an
association. The **auto ladder** (cheapest first) is
`Partial4 → Neumaier → Fp64Accum → (Binned)`, with one cost
correction: for very long segments on Metal, `Tree` (ping-pong
rounds) may be cheaper than a thread-per-segment loop, so the
selector takes segment length into its cost estimate (§5.3).

### 3.3 Error-bound definition (the contract)

Let `u32 = 2⁻²⁴`, `u64 = 2⁻⁵³`, `γₖ(u) = ku/(1−ku)` (Higham's
standard model, valid for `ku < 1`). Per segment, scale
`S = |x₀| + Σ|xᵢ|`. Claimed absolute bound per mode (engineering
bounds, to be re-derived/verified against Ogita–Rump–Oishi and
Higham in Phase 0, then validated empirically — §9):

| Mode | Claimed bound (absolute) |
|---|---|
| Sequential | `γₙ(u32)·S` |
| Tree | `γ_{⌈log₂n⌉+1}(u32)·S` |
| Partial4 | `γ_{⌈n/4⌉+2}(u32)·S` |
| Neumaier | `[γ₂(u32) + n·u32²/(1−n·u32)]·S` ×safety (see §11) |
| Fp64Accum | `u32·|result| + γₙ(u64)·S` (dominated by the one final rounding) |

Contract tolerance (both terms required; either may be 0):

```
allowed_abs(segment) = rel_tol · |exact_result|
                     + abs_ulps · u32 · S
```

- `rel_tol` — relative accuracy demand vs. the exact result.
  Cancellation makes this hard: a heavily-cancelled segment
  (`Σ|xᵢ| ≫ |result|`) forces promotion regardless of mode
  cheapness. This is the scientifically meaningful term.
- `abs_ulps` — absolute floor in ulps *of the segment scale S*.
  Without it, a segment whose exact result is ~0 would demand
  exactness no rounded mode can certify.

Certificate records per window: claimed `bound_abs` (max over
segments), achieved `bound_rel = bound_abs / max(|exact|, tiny)`,
mode histogram, promotion rate. The claimed bound is computed
conservatively: `exact_result` is itself estimated by the
inspector in compensated fp64 (error ≤ `γₙ(u64)·S`, added to the
claim), and all bound arithmetic is done in fp64 with a final
`nextafter` upward step.

**Fail-closed conditions** (certified mode only): any non-finite
delta or initial value; `S` overflow; no mode's bound ≤
`allowed_abs` for some segment; `ku ≥ 1` for a bound formula.
Legacy path (tolerances absent/zero) is completely unchanged.

## 4. Architecture

```
contract JSON ──► parse_requirements (leases.cpp)
   numerical: { mode, error_tolerance_rel, error_tolerance_abs_ulps,
                deterministic_cross_device }
                     │
evidence (evidence.cpp evaluate_window)   ── index-only, unchanged:
                     │                      bounds/distinct/span certs
                     ▼
execute_region_fp preflight (execution.cpp)
   ├─ materialise deltas (caller array, or legacy work() if null)
   ├─ build_fp_segment_plan()        (NEW src/fp_segment.cpp)
   │     sort (dest,iter) once ─► segments ─► per-seg stats:
   │     n, S, |exact| (compensated fp64), mode, bound_abs
   │     if any segment unmeetable ─► FAIL before any window runs
   ├─ attach FP fields to cert copies (fp_certified, histogram,
   │     max bound) BEFORE lease issue; re-measure cert bytes
   └─ validate_fp_certification()    (NEW, evidence.cpp)
                     │
        FpExecutionRequest { index, deltas*, plan*, output, begin,end }
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
 CpuFpBackend               MetalFpBackend
 (backends.cpp)             (metal_backend.mm)
 per-mode segment kernels   per-mode segment kernels
 (plan workloads shared)    (plan arrays uploaded once/window)
```

Design decisions locked by this plan:

1. **One shared segment plan.** Today each FP backend re-sorts
   `(dest, iter)` pairs per submission (`backends.cpp:786-791`,
   `metal_backend.mm:1521`). The plan is built once in the
   executor preflight and consumed by stats, selection, and the
   backend — removing a duplicate sort on the certified path and
   making inspector overhead measurable (§10).
2. **Evidence stays index-only.** `evaluate_window`
   (`evidence.cpp:98`) has no delta/output values; FP statistics
   are a second-stage attachment in the executor, validated by a
   new function, not by widening every `evaluate_window` call site.
3. **Legacy path is the null plan.** `FpExecutionRequest::plan ==
   nullptr` ⇒ today's exact behaviour (`fp_tree_apply_range` /
   ping-pong kernels), bitwise unchanged. This is the regression
   guard for all existing FP tests and modes.
4. **Per-window plans.** Plans are per certificate window,
   matching the existing per-window submit/lease lifecycle
   (`execution.cpp:1482-1596`); preflight builds *all* window
   plans before issuing *any* lease, so certification failure
   means `application_work_started == false`.

## 5. Implementation plan by phase

Effort assumes one developer, part-time alongside maintenance.
Gate after every phase: `make gate` green (Stage-5 tests,
executor tests, Metal tests) + sanitizer build compiles.

### Phase 0 — Spec freeze and audits (1 week)

- [ ] Freeze §3 definitions in this document: mode association
      pseudocode, bound formulas, contract fields, fail-closed list.
- [ ] Verify Neumaier bound formula against literature
      (Ogita–Rump–Oishi 2005; Higham ASNA ch. 4); record the exact
      cited bound + chosen safety factor. **Exit criterion:** a
      written derivation, not a guess.
- [ ] Audit build flags for FP contraction/fast-math
      (`Makefile:32` CXXFLAGS, CMake `CMAKE_BUILD_TYPE=Release`
      defaults, experiments' OpenMP flags). Confirm certified
      kernels are contraction-free; grep for `-ffast-math`/`-ffp-contract`
      anywhere in build scripts.
- [ ] Baseline capture: record current `--metal-fp-repro` output
      and FP test results as the legacy regression oracle.
- [ ] Checkpoint: `_segcert_checkpoints/pre_phase1/` (copy of
      `semantic-leases-v5_16`).

### Phase 1 — Segment plan, statistics, selection (CPU library only) (3–4 weeks)

New file `src/fp_segment.cpp` (Makefile wildcards `src/*.cpp`
automatically, `Makefile:101`; CMakeLists needs the new file
added to its source list).

- [ ] Header additions (`semantic_leases.hpp`, near the FP slot
      at lines 921–970):

```cpp
enum class FpMode { Sequential, Tree, Partial4, Neumaier, Fp64Accum, Binned };

struct FpSegmentPlan {
    std::vector<std::uint32_t> order;       // iter indices, grouped by segment
    std::vector<std::uint32_t> seg_starts;  // size = segments+1
    std::vector<int>           seg_dest;
    std::vector<FpMode>        seg_mode;
    std::vector<double>        seg_scale;   // S per segment
    std::vector<double>        seg_bound_abs;
    std::vector<double>        seg_exact_abs;
    std::uint32_t max_segment = 0;
    long long segment_count = 0;
    long long promoted_iterations = 0;      // iterations not in Partial4
    bool certified = false;
};

// Builds segments+stats+mode selection for [begin,end).
// delta_of(i) abstracts legacy-work() vs caller array during dev;
// final API takes const std::vector<float>* deltas (nullptr = legacy).
bool build_fp_segment_plan(const SemanticRequirements& req,
                           const std::vector<int>& index,
                           const std::vector<float>* deltas,
                           const std::vector<float>& initial,
                           long long begin, long long end,
                           FpSegmentPlan& plan, std::string& why);

double fp_mode_bound(FpMode mode, long long n, double S,
                     double exact_abs);  // +inf if formula invalid
```

- [ ] Statistics per segment: `n`, `S`, compensated-fp64 exact
      sum (Neumaier in double over exact fp32 operands).
- [ ] Selection: cheapest mode in ladder with
      `fp_mode_bound ≤ allowed_abs(segment)`; length-aware cost
      tweak for Metal-long-segments vs Tree (§3.2) behind a
      documented constant, tunable by experiment.
- [ ] Tests (new `test_fp_segment_plan()` in `stage6_tests.cpp`
      so `--executor-tests` covers it on every platform):
  - golden vectors generated offline with Python/mpmath
    (exact sums + bounds) committed as test data;
  - randomized bound-soundness harness (also exposed as
    `--fp-bound-check` experiment): ≥10⁴ random configurations
    (pattern, N, exponent spread, signs, tol) — assert
    `|computed_mode_result − exact| ≤ claimed_bound` for the
    *selected* mode, computed by a small CPU reference kernel
    in the test.
- [ ] **Exit criteria:** bound never violated in harness; legacy
      paths untouched (`git`-less diff review: only new file +
      header additions + test additions).

### Phase 2 — Delta generalisation + CPU certified modes (3 weeks)

- [ ] `FpExecutionRequest` (`semantic_leases.hpp:923-929`) gains
      `const std::vector<float>* deltas = nullptr;` and
      `const FpSegmentPlan* plan = nullptr;`. Null deltas =
      legacy `work()` deltas; null plan = legacy backend behaviour.
- [ ] `backends.cpp`: `CpuFpBackend::submit_fp` (line 853):
  - plan present → gather sorted partials once (reuse
    `plan.order`), dispatch per segment to mode kernels:
    `partial4`, `neumaier`, `fp64accum` (sequential/tree kernels
    already exist as `fp_tree_apply_range`, lines 783–816);
    finish exactly per §3.2 table.
  - plan absent → current code path, byte-identical.
- [ ] `run_cpu_fp_reproducible` / `run_metal_fp_reproducible`
      signatures unchanged (legacy free functions); certified
      entry points go through the backend slot only.
- [ ] Tests: per-mode CPU oracle bitwise tests (each mode vs a
      straightforward reference implementation in the test);
      deltas-array path vs legacy path equivalence on
      work()-generated deltas.
- **Exit criteria:** `--executor-tests` green incl. new tests;
  `--metal-fp-repro` output bitwise identical to Phase-0 baseline.

### Phase 3 — Contract, certificate, executor integration (3–4 weeks)

- [ ] **Contract** (`SemanticRequirements`, lines 102–103 area):
  ```cpp
  double fp_error_tolerance_rel = 0.0;        // 0 = uncertified legacy
  double fp_error_tolerance_abs_ulps = 0.0;   // ulps of segment scale S
  bool   fp_deterministic_cross_device = false;
  FpMode fp_association_override = ...;       // internal experiment knob
  ```
  Parsed in `parse_requirements` (`leases.cpp:414-415` numerical
  block) from optional `requirements.numerical.error_tolerance_rel`
  / `.error_tolerance_abs_ulps` / `.deterministic_cross_device`;
  absent ⇒ 0/false (legacy documents unchanged). Reject negative
  tolerances and NaN at parse (fail-closed, same style as the
  hash checks at `leases.cpp:245-253`). Add fields to
  `schema/semantic_requirements.schema.json`. Check whether the
  requirements-hash computation must include them (hash is
  doc-supplied and verified canonical-16-hex; if any code
  *recomputes* it, include the new fields there).
- [ ] **Certificate** (`Certificate`, lines 174–203): add
  `bool fp_certified`, `long long fp_segments`,
  `long long fp_promoted_iterations`, `double fp_max_bound_abs`,
  `double fp_max_bound_rel`, `std::string fp_mode_summary`
  (e.g. `"partial4=900,neumaier=80,fp64=20"`), claim token
  `"fp_error_bound_certified"`. Serialization
  `serialize_certificate` (`evidence.cpp:17-48`) becomes
  `certv3` with an `|fp=…` suffix; `measure_certificate_bytes`
  automatically follows. Audit tests with hardcoded byte counts
  (`adversarial.cpp`, `fuzz.cpp` forge tests recompute via
  `measure_certificate_bytes` — verify none hardcode).
- [ ] **Executor** (`execute_region_fp`, `execution.cpp:1482`):
  preflight builds all window plans (materialising legacy deltas
  into a temp array when `deltas==nullptr` and certification is
  requested), attaches FP fields to the cert copies, calls the
  new validator, *then* issues leases as today. Any failure ⇒
  `expire_all`, return false, no window executed.
- [ ] **Validator**: new `validate_fp_certification(cert, req,
  plan, deltas, initial)` in `evidence.cpp` — re-derives segment
  stats from `plan.order`+deltas independently (different loop
  structure from the builder, mirroring the existing
  evaluator/validator split at `evidence.cpp:484-566`), checks
  every `seg_bound_abs ≤ allowed_abs`, histogram totals, and
  cert fields match. Called from executor preflight; optionally
  also wired into `validate_certificate` via defaulted-nullptr
  parameters if call-site churn is acceptable (decide in Phase 3,
  default: separate function).
- [ ] **Stats**: extend `AcceleratorStats` (lines 978–986) or a
  small `FpCertStats` returned via the experiment layer:
  segments, per-mode counts, plan-build ms.
- **Exit criteria:** certified run through `execute_region_fp`
  on CPU matches per-mode oracles; tampered-cert test (forge
  `fp_max_bound_abs`) rejected; uncertified contracts behave
  bitwise as before; stage5 tests green (parser/validator changes).

### Phase 4 — Metal certified kernels (4–6 weeks)

In `metal_backend.mm`, legacy kernels (`sl_fp_partial` :309,
`sl_fp_gather` :318, `sl_fp_tree_round` :327, `sl_fp_segment_finish`
:344) stay untouched for the null-plan path.

- [ ] Generalise the partials kernel: new buffers for caller
      deltas when present (upload slice `[begin,end)`), else
      current work()-computed partials.
- [ ] New per-segment kernel `sl_fp_seg_mode`: one thread per
      segment per mode-class dispatch (three dispatches max,
      gid = segment index, early-out on mode mismatch); loops
      over `order[start..start+len)` applying Partial4 /
      Neumaier / Fp64Accum exactly as §3.2. Fp64Accum writes a
      `double` totals buffer.
- [ ] New finish kernel branching on `seg_mode`: fp32 modes
      `output[key] = fl32(output[key] + total)`; Fp64Accum
      `output[key] = fl32(fl64(output[key]) + total64)`.
- [ ] `MetalFpBackend::submit_fp` (line 1769): plan present →
      upload plan arrays (`order`, `seg_starts`, `seg_mode`,
      dest keys), dispatch per above; absent → current path.
      Non-Apple stub (`metal_backend_stub.cpp`) unchanged except
      it must still compile against the new header (it returns
      null factory today, line 46).
- [ ] **Known limitation (documented, v1):** thread-per-segment
      makes very long segments serial on GPU. Mitigations already
      in selection (Tree for long segments when bound allows);
      full fix = Blelloch/segmented-scan work (FEATURE_LIST F2.3),
      out of scope here.
- [ ] Tests: extend `test_fp_reproducible` / `test_fp_executor_slot`
      (`metal_tests.cpp:587,646`) with per-mode CPU≡Metal bitwise
      checks over the plan path; adversarial exponent patterns.
- **Exit criteria:** `--metal-tests` green; CPU≡Metal bitwise for
  every mode incl. Fp64Accum final rounding; legacy FP outputs
  bitwise identical to Phase-0 baseline.

### Phase 5 — Evaluation harness and sweeps (3–4 weeks)

New experiment mode `--fp-certified` in `experiments.cpp`
(following `run_metal_fp_repro` at line 2169 as the template),
CSV output, median-of-5 timing:

- [ ] Workloads (index + delta generators):
  - **W1 uniform:** bins=4096 as in `--metal-fp-repro`, deltas
    log-uniform exponents in [−30,30], mixed signs (cancellation
    varies by segment).
  - **W2 Zipf hot destinations:** 10% of destinations receive
    ~90% of updates (long segments).
  - **W3 CSR-like:** pre-sorted segments, power-law lengths,
    deltas = products (SpMV-shaped).
  - **W4 adversarial:** repeating `{2⁴⁰, 1, −2⁴⁰}`-style triples
    (fp32-scaled analogue of the `numerical.cpp` 1e16 pattern).
  - **W5 benign:** single-sign, narrow exponent range — expect
    ~0% promotion; adaptive must not lose to the fastest uniform mode.
- [ ] Baselines per workload: `Sequential` fp32, legacy `Tree`
      fp32, uniform `Fp64Accum`, OpenMP atomic fp32
      (nondeterministic reference), adaptive certified (CPU and
      Metal). Sweep `rel_tol ∈ {1e-3,1e-4,1e-5,1e-6}`,
      `N ∈ {1e5, 1e6, 1e7}`.
- [ ] Exact oracle: double-double (compensated fp64) per-segment
      exact sums in the harness; metrics per run: median ms,
      max achieved abs/rel error, claimed bound, bound violations
      (must be 0), promotion % (iterations), plan-build overhead
      % of total, CPU≡Metal bitwise per mode.
- [ ] FP variant of `--real-kernels` patterns (csr_scatter/bfs
      shapes with caller deltas) if time permits in Phase 5,
      else Phase 6.
- **Exit criteria:** full CSV artefacts committed under a
  results directory; pre-registered criteria (§10) evaluated.

### Phase 6 — Optional extensions (4+ weeks, only if Phase 5 warrants)

- [ ] `Binned` mode for segments failing all bounds (ReproBLAS-lite).
- [ ] Restore the fail-closed→promote behaviour: if Phase 5 shows
      frequent unmeetable segments, Binned becomes the paper's
      third contribution instead of optional.
- [ ] Frontend: FP recognition emitting uncertified contracts is
      FEATURE_LIST F2.4; SEG-CERT needs only that a caller *can*
      set tolerances — driver/CLI flag in `scripts/semantic-leases-clang.sh`
      to inject tolerance fields into emitted JSON.
- [ ] Pipeline integration: pass deltas/initial through
      `evaluate_window` so certificates are FP-certified from the
      pipeline stage (replacing executor-side attachment).

## 6. Contract example

```json
"numerical": {
  "mode": "relaxed",
  "error_tolerance_rel": 1e-5,
  "error_tolerance_abs_ulps": 2.0,
  "deterministic_cross_device": true
}
```

Semantics: every segment's claimed bound must satisfy
`bound ≤ 1e-5·|exact| + 2·2⁻²⁴·S`. Absent fields ⇒ legacy
uncertified tree behaviour, bitwise as today.

## 7. Testing and verification plan

| Layer | What | Where |
|---|---|---|
| Bound soundness (randomized) | ≥10⁴ configs: selected mode's true error (vs double-double exact) ≤ claimed bound; also ≤ allowed_abs or fail-closed triggered | Phase-1 harness + `--fp-bound-check` |
| Golden vectors | mpmath-generated exact sums/bounds for named cases (1e16-style, subnormal-adjacent, single-element, empty segment, all-zero) | committed test data, Phase 1 |
| Per-mode correctness | each mode vs independent reference impl, CPU | `stage6_tests.cpp` (`--executor-tests`) |
| Cross-device bitwise | CPU≡Metal per mode, incl. Fp64Accum rounding | `metal_tests.cpp` (`--metal-tests`) |
| Fail-closed | NaN/Inf delta, overflow scale, unmeetable tolerance, forged cert bound/bytes, negative tolerance in JSON | executor + stage5 tests |
| Legacy regression | `--metal-fp-repro`, `--numerical-modes`, full `make gate` bitwise-identical to Phase-0 baseline | every phase |
| Sanitizers | ASan/UBSan build (`make sanitize`), TSan for executor path | Phases 3–4 |
| Portability | Linux build with stub Metal backend compiles + CPU tests pass (ARM64 VM script) | Phase 4 exit |
| Fuzz | extend fuzz campaign shapes with certified FP windows (index+delta generators), oracle = double-double | Phase 5 |

Honesty note: bound *formulas* are standard-model engineering
bounds validated empirically at scale, **not** mechanised proofs.
The paper must say so (cf. F5.1 in FEATURE_LIST for the mechanised
follow-up). Relative-bound checking uses the inspector's
compensated-fp64 estimate of `|exact|` with its own error term
folded into the claim — the one place where "proven" means
"proven up to a rigorously-bounded 2⁻⁵³-level estimate", stated
explicitly.

## 8. Pre-registered success / kill criteria (Phase 5)

Success:
1. **0 bound violations** across all suites + randomized harness.
2. Adaptive ≥ **1.5× faster than uniform Fp64Accum** at
   `rel_tol=1e-5` on W1/W2, with ≤25% of iterations promoted.
3. On W5 (benign), adaptive within **10%** of the fastest uniform mode.
4. CPU≡Metal bitwise in every mode; plan overhead ≤10% of total
   at N=1e6 (the plan replaces a backend sort, so this should hold).

Kill/pivot conditions (decided before seeing results):
- If (2) fails because scatter is latency-bound (fp32 vs fp64
  indistinguishable): publish the certification machinery +
  overhead/bound-tightness results as a workshop paper; drop the
  performance claim. Do not tune tolerances post-hoc to manufacture (2).
- If (1) fails for Neumaier: inflate its bound by the measured
  factor, re-run; if violations persist, drop Neumaier from the
  ladder (Partial4/Fp64Accum remain) and report why.

## 9. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Bounds too conservative → ~100% promotion → no speedup | Medium | Phase-1 promotion-rate sweep *before* Metal work; kill criterion above |
| Metal fp64 throughput very poor (Apple GPU) | High | Ladder order puts Neumaier-fp32 before Fp64Accum; promotion rate is the metric to watch; Binned (fp32-vectorised) is the Phase-6 escape |
| Long-segment serialisation on Metal (thread-per-segment) | High on W2 | Tree mode for long segments in selector; document; Blelloch is follow-up work |
| Neumaier bound formula wrong/subtle (overflow in compensation, `n·u²` terms) | Medium | Phase-0 derivation from literature + safety factor + 10⁴-config empirical validation; drop-mode fallback |
| Cross-device divergence via compiler contraction | Low | Pure-add kernels; flag audit Phase 0; bitwise tests per mode |
| Certificate `certv3` breaks stored/forged-cert tests | Low | Certificates are recomputed in-process; audit hardcoded sizes Phase 3 |
| Inspector float scans slow the *uncertified* path | None | Plan built only when tolerances > 0; legacy path untouched |

## 10. Timeline

| Phase | Weeks (cum.) | Deliverable |
|---|---|---|
| 0 Spec/audits | 1 (1) | frozen §3, baseline oracle, checkpoint |
| 1 Segment plan + bounds (CPU lib) | 3–4 (5) | `fp_segment.cpp`, soundness harness green |
| 2 Deltas + CPU modes | 3 (8) | CPU certified execution per mode |
| 3 Contract/cert/executor | 3–4 (12) | end-to-end certified CPU runs, fail-closed |
| 4 Metal parity | 4–6 (18) | CPU≡Metal bitwise, `--metal-tests` green |
| 5 Evaluation | 3–4 (22) | `--fp-certified` CSVs, criteria verdict |
| 6 Optional (Binned/frontend) | 4+ (26+) | only on Phase-5 evidence |
| Paper writing (overlaps Phase 5–6) | 4 (26) | submission draft |

## 11. Paper plan

Structure: (1) scattered FP updates in scientific codes are
nondeterministic or uncertified today; (2) segment evidence model;
(3) modes + bounds (derivation appendix); (4) selection +
certificates + fail-closed semantics; (5) evaluation vs.
pre-registered criteria; (6) limitations (thread-per-segment
Metal, engineering vs mechanised bounds).

Venues: CGO/CC 2027 as primary target (best fit: compiler+runtime,
artifact-friendly, realistic scope); ASPLOS workshop → main track
if Phase 5 exceeds criteria; PLDI is a stretch (would need the
frontend story, F2.4, and stronger bound theory). Check actual
deadlines at submission time — do not rely on this document.

Artifact: `make gate`, `--fp-certified` sweeps, `--fp-bound-check`,
golden vectors, this proposal + results CSVs.

## 12. Non-goals

- No hardware/ISA changes (that is VERITAS, separately).
- No fp16/bf16 storage, no sub-fp32 emulation, no TF32/tensor cores.
- No non-addition FP ops (mul-accumulate patterns are F2.4+).
- No mechanised proof of bounds (empirical + cited derivations;
  mechanisation is FEATURE_LIST F5.1 follow-up).
- No changes to integer paths, lease lifecycle semantics, or
  frontends in Phases 0–5.

## Appendix A — Bound derivation notes (to verify in Phase 0)

- Standard model: `fl(a∘b) = (a∘b)(1+δ)`, `|δ| ≤ u`. γₖ bound for
  recursive summation of length k (Higham, ASNA §4): error ≤
  `γ_{k}·Σ|xᵢ|`. Tree depth replaces k by ⌈log₂k⌉ (+1 for the
  final add of x₀ in our finish formulation).
- Neumaier (1974): compensated summation error bound commonly
  cited as `≤ (2u + O(nu²))·Σ|xᵢ|` (see Ogita–Rump–Oishi,
  "Accurate sum and dot product", SIAM J. Sci. Comput. 2005, for
  the precise form incl. growth terms). Phase 0 must pin the
  exact statement, its preconditions (no overflow/underflow in
  compensation), and choose the safety factor; Phase 1 then
  validates empirically at 10⁴+ configurations including
  adversarial exponent spreads.
- Fp64Accum: conversions fp32→fp64 are exact; accumulation error
  `γₙ(u64)·S` with `S ≤ 2⁵³·(smallest ulp ratio)` — use the
  formula bound, not the approximation, in code.
- Underflow/subnormals: bounds assume gradual underflow with the
  standard model; segments producing subnormal results get
  `bound = +inf` ⇒ promotion or fail-closed. (Apple GPU/CPU both
  handle subnormals; the *bound model* is what refuses.)

## Appendix B — File-change inventory

| File | Phases | Change |
|---|---|---|
| `semantic-leases-v5_16/include/semantic_leases.hpp` | 1–3 | `FpMode`, `FpSegmentPlan`, req fields, cert fields, request fields, decls |
| `semantic-leases-v5_16/src/fp_segment.cpp` | 1 | NEW: plan build, stats, bounds, selection |
| `semantic-leases-v5_16/src/backends.cpp` | 2 | CPU mode kernels behind plan!=null; legacy untouched |
| `semantic-leases-v5_16/src/metal_backend.mm` | 4 | delta upload, `sl_fp_seg_mode`, branched finish; legacy kernels untouched |
| `semantic-leases-v5_16/src/metal_backend_stub.cpp` | 4 | compile-only (header compat) |
| `semantic-leases-v5_16/src/execution.cpp` | 3 | preflight plan build + attach + validate before lease issue |
| `semantic-leases-v5_16/src/evidence.cpp` | 3 | `certv3` serialization, `validate_fp_certification` |
| `semantic-leases-v5_16/src/leases.cpp` | 3 | parse new numerical fields, reject bad values |
| `semantic-leases-v5_16/src/experiments.cpp` | 5 | `--fp-certified`, `--fp-bound-check` |
| `semantic-leases-v5_16/src/stage6_tests.cpp` | 1–3 | segment/bound/CPU-mode tests |
| `semantic-leases-v5_16/src/metal_tests.cpp` | 4 | per-mode CPU≡Metal bitwise tests |
| `semantic-leases-v5_16/CMakeLists.txt` | 1 | add `fp_segment.cpp` (Makefile needs nothing) |
| `schema/semantic_requirements.schema.json` | 3 | optional numerical tolerance fields |
| `scripts/semantic-leases-clang.sh` | 6 | optional tolerance injection flag |
