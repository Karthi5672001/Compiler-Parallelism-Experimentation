# Integrating Compiler-Knowledge Mechanisms — Benefit Assessment + Plans

Status: assessment + plans (2026-12-12). All timings measured on
Apple M4 (10-core CPU, Arm NEON, clang -O3 -march=native, OpenMP
10 threads; Metal via custom kernels, median of reps). x86-64
figures are instruction counts from cross-compiled disassembly
(no native x86 timing — no claim made). Benefit first, as requested:
each mechanism gets a verdict *before* its plan.

Companions: `SEMANTIC_HINTS_SURVEY.md` (loss taxonomy §9),
`GUARD_PROPOSAL.md`, `DISTANCE_PROPOSAL.md`, `SEG_CERT_PROPOSAL.md`.

## 0. Benefit assessment (measured)

### 0.1 GUARD (in-band guard dispatch) — benefit: SMALL for parallelism, UNMEASURED for NT bodies
Triad sweep (sequential auto-vectorised vs OpenMP-parallel, same binary):

| n | seq ms | par ms | oracle |
|---|---|---|---|
| ≤65,536 | ≤0.016 | 0.024 (fork overhead) | sequential |
| 262,144 | 0.067 | 0.051 | parallel 1.31× |
| 1,048,576 | 0.130 | 0.117 | parallel 1.11× |
| 4,194,304 | 0.499 | 0.491 | parallel 1.02× (memory-bound) |

Oracle-best dispatch geomean over the sweep ≈ **1.05×** over
always-sequential. The dispatch benefit is real but small; GUARD's
larger upside (non-temporal-store / prefetch bodies) is *not*
measured here — on ARM, NT stores (`stnt1`) have weak/uncertain
wins; on x86 (`vmovntps`) streaming-store wins are documented
elsewhere. **Verdict: proceed only via the Phase-1 demonstrator
kill criterion in `GUARD_PROPOSAL.md` (≥1.3× geomean required).**

### 0.2 DISTANCE (wavefront) — benefit: REAL on CPU at scale, NEGATIVE naive on GPU
Edit-distance DP, sequential vs anti-diagonal wavefront:

| N | seq ms | per-diagonal (omp/threadpool) | tiled-64 wavefront |
|---|---|---|---|
| 512 | 0.26 | 26 ms (barrier-dominated) | 0.48 ms (0.54×) |
| 2048 | 4.6 | 117 ms | 2.78 ms (1.66×) |
| 4096 | 19.2 | 266 ms | 8.46 ms (**2.27×**) |

Correctness bitwise-equal in all tiled cases. Skinny fronts lose
(as predicted). **GPU (Metal): per-diagonal launches 217 ms for
N=1024; tile-per-thread 16 ms — both lose to CPU sequential
(~1 ms).** GPU wavefront needs a persistent-kernel design with
grid synchronisation; naive level-per-launch is dead on arrival.
**Verdict: CPU-first mechanism. GPU only via blocked/persistent
design in a later phase; benefit claim is 2.3× CPU at large square
DP, not width/threads.**

### 0.3 Verified-pairing software prefetch pipeline (CPU) — benefit: SMALL here, likely larger beyond cache
Random gather, 8M elements, 32 MB working set (largely L3-resident
on M4 — worst case for prefetch benefit):

| Variant | ms | vs naive |
|---|---|---|
| Naive scalar gather | 14.5 | 1.0× |
| SW prefetch pipeline D=128 (`prfm` ahead) | 12.0 | **1.20×** |
| Sorted-order execution (sort excluded!) | 48.1 | 0.30× (scatter writes dominate) |

Sorted execution is a *loss* on CPU once scatter-write cost is
paid — inspector sorting only pays when reads dominate and writes
are dense-by-construction (segmented reductions), not here.
**GPU: sorted+coalesced gather 9.1 ms vs naive 6.3 ms (0.70×)** —
occupancy hides latency on GPU, prefetch/sort benefits vanish.
**Verdict: CPU-only, small measured benefit at cache-resident
sizes; must re-measure at ≥8× cache before committing. The
verified pairing's real value is enabling the pipeline *safely*
after inspection, not the sort.**

### 0.4 SEG-CERT mode ladder — benefit: ACCURACY, not speed, on CPU; ladder differs on GPU
Uniform-mode timings, N=2M, 8192 segments, mixed-sign/conditioning
deltas, single thread CPU (segments pre-sorted, cost excluded):

| Mode | ms | note |
|---|---|---|
| Partial4 fp32 | 0.32 | fastest |
| Sequential fp32 | 0.54 | |
| **Fp64Accum** | **0.59** | only 1.09× seq — fp64 accumulate is *cheap on CPU* |
| Tree fp32 | 0.83 | ping-pong rounds cost |
| Neumaier fp32 | 1.41 | 4.4× Partial4 — branchy compensation is expensive |

Corrections to `SEG_CERT_PROPOSAL.md` ladder from this data:
CPU order should be **Partial4 → Fp64Accum → Neumaier** (not
Neumaier before Fp64Accum). **GPU: MSL has no `double` type at
all (verified compile error)** — Fp64Accum cannot run on Metal;
GPU ladder is Partial4 → Neumaier → two-float emulation, or
promote segments to the CPU backend. Two-float emulation kernel
measured ≈ fp32 throughput on M4 GPU (compute-bound micro-kernel),
so emulation is viable but adds code.
**Verdict: benefit is bound compliance at ≤1.1–1.8× cost over the
fastest mode on CPU when promotion is selective; on GPU the
promoted-mode menu shrinks (no fp64).**

### 0.5 GPU-vs-CPU fact differences (summary — applies to every plan below)

| Fact | CPU (ARM/x86) | GPU (Metal/Apple; discrete GPUs worse) |
|---|---|---|
| FP64 | Cheap-ish accumulate (1.09× measured) | **Absent in MSL**; on CUDA/ROCm usually 1:2–1:64 throughput |
| Latency hiding | Prefetch/sort pays (1.2× measured, cache-bound) | Occupancy hides latency: prefetch & sort *lose* (0.70×) |
| Launch overhead | Thread-pool task ~µs | Kernel launch ~10–100 µs sync; per-level launches fatal for wavefront |
| Memory | Cache-resident gathers already fast | Coalescing by thread-id is king; random gather still 6.3 ms/8M |
| Sorting | Scatter-write penalty kills sorted gather | Same penalty + extra pass |
| Atomics | `lock xadd`/CAS or `ldadd`, moderate | FP atomics nondeterministic; int atomics contended |
| Transfers | — | Discrete GPUs: PCIe/NVLink per window dominates small N (existing cost model: launch ≈260 µs fitted) |

## 1. Plan A — GUARD (in-band guards)

*Benefit verdict [ARM CPU ◐ · x86 CPU ◐ · GPU host-only/absent]: small for dispatch alone (~1.05× geomean oracle,
≤1.31× at crossover); NT/prefetch bodies unproven on ARM. Proceed
only through demonstrator kill-gate.*

- **Compiler integration:** new LLVM pass in `compiler/` beside
  `indirect_update_pass.cpp`; reuse LAA runtime-check predicates;
  clone bodies with baked unroll/NT/prefetch parameters; fallback =
  original loop. Facts: trip (SCEV), alignment, pointer ranges,
  write-only liveness (MemorySSA).
- **Runtime integration:** none (that's the point) — guards are
  inlined scalar predicates; no sidecar, no leases. Executor
  untouched except experiments harness.
- **Phases:** (0) oracle best-body tables per parameter; (1) hand-
  written demonstrator, kill if <1.3× geomean over single-body -O3
  across sweep or any point <0.9× best single body; (2) pass;
  (3) sweep vs LLVM LoopVersioning diff audit.
- **Test suite:**
  - *Correctness:* bitwise vs scalar oracle per body (NT bodies are
    value-preserving; reassociating bodies only under relaxed
    contracts); guard-predicate unit tests (misaligned, aliasing,
    tiny-trip inputs must select fallback).
  - *Differential:* randomized parameter fuzz (n, sizes, alignment
    offsets, aliasing layouts) — output always equals sequential
    oracle; selected body recorded via remarks and checked against
    predicate truth table.
  - *Performance regression:* sweep geomean + per-point floor
    (≥0.9× best single) as gate-comparable metrics in experiments
    mode; code-size ≤3× assertion on corpus.
  - *Platform:* ARM64 native + x86-64 cross-compile instruction
    audit (no timing claim); Linux VM build via existing scripts.

## 2. Plan B — DISTANCE (wavefront, CPU-first)

*Benefit verdict [ARM CPU ✓ · x86 CPU ◐ · Apple GPU ✗ · discrete GPU ?]: 2.27× CPU at 4096² DP (tiled), losses below
2048² and on skinny fronts, catastrophic naive GPU. CPU-only v1.*

- **Compiler integration:** LLVM SCEV+MemoryDependence recogniser
  in `compiler/indirect_update_pass.cpp` (second pattern family):
  affine carried dependences → distance lower bounds (GCD/Banerjee
  for ≤2-D); indirect recurrences → `measured` contracts. MLIR
  affine pull-forward option at Phase-2 gate.
- **Runtime integration:** `Permission::WavefrontParallel`;
  `evaluate_wavefront_window` + independent validator in
  `evidence.cpp`; level partitioner + **tiled** wavefront in
  `execution.cpp` (tile ≥64 cells, persistent pool — never
  per-diagonal fork/join, measured fatal); levels below width
  threshold execute inline sequential. Metal: deferred; if
  attempted, persistent-kernel design only, with per-diagonal
  launch explicitly rejected by cost model.
- **Phases:** (1) evidence+CPU executor on hand contracts;
  (2) frontend; (3) Metal persistent-kernel spike (timeboxed,
  kill if not ≥ CPU tiled at 4096²); (4) evaluation vs sequential
  and hand-written OpenMP DOACROSS.
- **Test suite:**
  - *Oracle:* DP integer bitwise; FP Gauss–Seidel bitwise vs
    sequential (anti-diagonal operand-freshness argument tested,
    not assumed); blocked-recurrence exact vs sequential.
  - *Randomized differential:* random DPs/GS sizes incl. skinny,
    odd sizes, tile-boundary sizes — always equals sequential
    (fallback included).
  - *Fail-closed:* violated-distance corpus (runtime-measured
    distance < claimed) must fall back sequential, result correct,
    `application_work_started==false` when preflight fails.
  - *Forged evidence:* tampered distance/certificate bytes rejected
    by validator (reuse certv3 audit pattern).
  - *Performance:* tiled speedup at 4096² ≥2× gate; small/skinny
    within 0.9× of sequential (fallback correctness perf-side);
    inspector overhead % reported.
  - *Sanitizers/gate:* ASan/UBSan build, `make gate` green,
    Linux VM CPU-only run (Metal stub path exercised).

## 3. Plan C — Verified software-prefetch pipeline (CPU-only)

*Benefit verdict [ARM CPU ✓ · x86 CPU ◐ · GPUs ✗]: 1.20× at cache-resident gather (pessimistic
sizing); sorted execution is a loss (0.30× CPU, 0.70× GPU) and is
rejected. GPU: no benefit (occupancy) — CPU-only by design.*

- **Compiler integration:** existing indirect pass gains
  `prefetch_distance` contract field when it recognises
  gather/RMW streams (index stream feeding a data load). No new
  pass; annotation added to current contract emission.
- **Runtime integration:** inspector (evidence.cpp) already scans
  the index stream; add optional address-stream materialisation
  for the window (indices are already loaded — compute
  `&A[idx[i+D]]` stream, verify bounds already proved), executor
  CPU backend issues `__builtin_prefetch`/`prfm` D ahead inside
  the sequential/CF loops. Distance D selected by existing
  cost model / autotune sweep, per window size. Metal backend:
  explicitly no prefetch pipeline (measured loss); cost model
  must not select it there.
- **Phases:** (0) re-measure at ≥8× cache working set to confirm
  benefit ≥1.3× before building; (1) CPU backend pipeline +
  experiments; (2) contract field + pass emission; (3) sweep.
- **Test suite:**
  - *Correctness:* prefetch is architecturally inert — oracle
    equality trivially, but test that distance selection never
    reads out of bounds (prefetch of valid-but-untouched addresses
    only; `prfm` faults never architectural, still assert no
    index OOB via existing bounds evidence).
  - *Differential:* random gather/RMW streams, all D values,
    results identical to no-prefetch run (bitwise).
  - *Performance:* benefit gate ≥1.3× at large-footprint sizes on
    CPU; *negative* assertion on GPU path (pipeline disabled,
    measured in metal tests that selection stays off).
  - *Regression:* existing `--real-kernels` patterns (csr_scatter,
    bfs) before/after; inspector overhead accounting.

## 4. Plan D — SEG-CERT (error-certified FP modes)

*Benefit verdict [ARM/x86 CPU ✓ accuracy · Apple GPU ◐ no-fp64 · discrete GPU ◐ rate-dependent]: accuracy-bound compliance at 1.1–1.8× CPU cost
over fastest mode when promotion selective; GPU ladder loses
Fp64Accum entirely (no double in MSL). Full plan in
`SEG_CERT_PROPOSAL.md`; deltas from this assessment below.*

- **Ladder correction (measured):** CPU Partial4 → Fp64Accum →
  Neumaier. GPU Partial4 → Neumaier → two-float emulation or
  CPU-promoted segments (hybrid backend split by mode).
- **Compiler integration:** contract tolerance fields (existing
  plan); frontend FP recognition is Phase 6 there, unchanged.
- **Runtime integration:** segment plan + selector (existing plan);
  backend capability query must report `fp64_accumulate` support
  per backend (Metal: false) — selector filters ladder by backend
  capability, fail-closed if bound unmeetable on that backend.
- **Test suite:** as in `SEG_CERT_PROPOSAL.md` §7, plus:
  - *Backend-capability:* Metal run with Fp64Accum-required
    tolerance must either emulate (bitwise vs CPU emulation
    oracle) or fail closed — never silently downgrade precision.
  - *Bound soundness:* ≥10⁴ randomized configs vs double-double
    oracle (CPU); GPU mode-parity bitwise per mode.
  - *Promotion metrics:* promotion rate vs measured mode costs
    (Partial4 0.32 / Fp64 0.59 / Neumaier 1.41 ms reference) —
    assert selector picks Fp64Accum before Neumaier on CPU.

## 5. Cross-cutting test infrastructure (all plans)

- **Oracle harness:** sequential reference + double-double exact
  FP oracle (shared), bitwise comparison utilities (memcmp).
- **Randomized differential fuzzer:** shape generators per plan
  (sizes, alignments, aliasing, distances, tolerances) feeding
  `make fuzz-campaign`-style runs into `fuzz_corpus_out/` only.
- **Forged-certificate tests:** tamper each new cert field, assert
  validator rejection (pattern exists in adversarial/fuzz tests).
- **Gate integration:** new tests land in `--executor-tests`
  (CPU, all platforms) and `--metal-tests` (Apple only, stub-safe);
  `make gate` + sanitizers + Linux-VM CPU run per phase.
- **Performance gates as tests:** each plan's pre-registered
  thresholds recorded in experiments CSVs; a plan whose benefit
  evaporates on re-measurement is documented negative, not tuned
  post-hoc to pass.

## 6. Sequencing recommendation

1. **Plan C Phase 0 re-measurement** (cheapest, decides a CPU-only
   feature on existing machinery) — days.
2. **Plan B Phase 1** (largest measured CPU benefit, 2.27×; tiled
   design now evidence-based) — weeks.
3. **Plan D** per its own document with corrected ladders.
4. **Plan A** only if Phase-1 demonstrator clears its kill gate;
   measured dispatch-only benefit (~1.05×) does not justify the
   pass alone.

## 7. Device benefit matrix (summary of §0 measurements)

Legend: **✓ benefit measured** · **◐ partial/expected** (reason given)
· **✗ no benefit / measured loss** · **— not applicable**

| Mechanism | ARM64 CPU | x86-64 CPU | Apple GPU (Metal) | Discrete GPU (CUDA/ROCm)* | Near-memory model |
|---|---|---|---|---|---|
| Existing leases (baseline, shipped) | ✓ | ◐ SSE2-baseline penalty until `-march`/FMV added | ✓ cost-aware dispatch (Stage 9+) | — no backend yet | ✓ modelled |
| **A. GUARD** in-band versioning | ◐ ~1.05× dispatch oracle; NT bodies unproven on ARM | ◐ expected larger (NT-store bodies; instruction-count evidence only, no timing) | ✗ host-side only; device executes one kernel anyway | ◐ host-side kernel-variant selection only | — |
| **B. DISTANCE** wavefront | ✓ 2.27× @4096² DP (tiled) | ◐ expected ✓ same barrier economics with persistent pool; unmeasured | ✗ per-diag 217 ms, tiled 16 ms vs CPU seq ~1 ms | ? persistent-kernel design required; unproven | — |
| **C. SW-prefetch pipeline** | ✓ 1.20× @32 MB gather (expect more ≫cache; re-measure Phase 0) | ◐ expected ✓ (`prefetcht0` analogue; unmeasured) | ✗ occupancy hides latency; sorted variant 0.70× | ✗ same occupancy argument | — |
| **D. SEG-CERT** FP modes | ✓ accuracy at 1.1–1.8× fastest-mode cost; Fp64Accum cheap | ◐ expected ✓ (fp64 accumulate cheap; AVX-512 masks help Partial4) | ◐ Partial4/Neumaier ✓; **Fp64Accum impossible (no `double` in MSL)** → emulation or CPU promotion | ◐ Neumaier ✓; Fp64Accum rate varies 1:2 (datacenter) to 1:64 (consumer) | — |

\* Discrete-GPU column is inference from architecture characteristics
only — no CUDA/ROCm hardware exists in this workspace (`CUDA_BACKEND_NOTES.md`);
no timing claims are made for it. x86-64 ◐ marks likewise rest on
instruction-count evidence, not native timing.

**Per-plan device tags (one line each):**

- **A. GUARD — benefits: x86-64 CPU (expected) > ARM64 CPU (small); Apple/discrete GPU: host-side only.**
- **B. DISTANCE — benefits: ARM64 CPU ✓ measured; x86-64 CPU ◐ expected; GPUs ✗ as-is.**
- **C. Prefetch pipeline — benefits: ARM64 CPU ✓ measured small; x86-64 CPU ◐ expected; GPUs ✗ measured.**
- **D. SEG-CERT — benefits: ARM64/x86-64 CPU ✓ (accuracy); Apple GPU ◐ (no fp64); discrete GPU ◐ (rate-dependent).**

## 8. Cross-plan interference: can one negatively affect another?

Yes — three real risks, all manageable with composition rules
(each plan above repeats its own rows):

| Pair | Risk | Severity | Rule |
|---|---|---|---|
| GUARD × DISTANCE | GUARD's streaming/NT classification computed pre-transform is wrong after level reordering; NT body could bypass cache lines the wavefront reuses | Medium (perf; correctness only if body also reassociates) | GUARD outermost; classify on final body or exclude NT bodies from wavefront loops |
| GUARD × SEG-CERT | GUARD reassociating body invalidates SEG-CERT bound/bitwise claims | **High if composed naively** | Certified regions exclude reassociating GUARD bodies (guard includes `!certified`) |
| DISTANCE × SEG-CERT | Wavefront bitwise-GS claim vs SEG-CERT association changes | Medium | FP overlaps claim *bound*, not bitwise; integer overlaps unaffected |
| DISTANCE × PREFETCH | Prefetch stream in program order useless under level order; uncoordinated prefetch evicts current-tile data | Medium | Prefetch in execution order or disabled in levels; cross-level prefetch only as designed+measured phase |
| GUARD × PREFETCH | Two owners of prefetch distance/logic | Low | PREFETCH owns pipelining; GUARD only selects distance parameter |
| SEG-CERT × PREFETCH | Duplicate sorts/scans | Low (synergy if shared) | One `FpSegmentPlan`; prefetch consumes its order |
| All × inspector | **Scan stacking**: each plan adds an O(N) pass over the index stream (bounds, segments, distances, addresses) — combined overhead could exceed any single benefit | **High — the main systemic risk** | One fused inspection pass computing all statistics in a single sweep over the window; per-plan overhead budgets in §0 measured against the *combined* scan, not each plan's own |
| All × code size | GUARD clones × DISTANCE bodies × SEG-CERT modes = combinatorial icache blowup | Medium | Composition cap (≤4 bodies per loop region total across plans); hot body fall-through |

Net assessment: no pair is fundamentally incompatible — the
semantics compose if contracts are explicit about which claims
(bitwise vs bound, streaming vs reused) survive composition.
The two rules that carry the most weight: **(1) transforms
compose in a fixed order with classifications recomputed, never
inherited across a reordering transform; (2) one fused inspector
scan serves all plans.** Both are already reflected in the
per-plan interaction sections.

## 9. Recommended implementation order (most performant first)

Ranked by measured/estimated speedup at equal correctness,
largest problem sizes, CPU unless stated (method details in each
plan's Appendix):

| Rank | Plan | Estimated benefit | Basis |
|---|---|---|---|
| 1 | **B. DISTANCE** | **2.27×** @4096² DP (tiled, CPU) | measured, exact oracle |
| 2 | **D. SEG-CERT** | **1.5×** vs uniform Fp64Accum, **2.1×** vs current Tree (adaptive, ≤25% promotion) | measured mode costs + adaptive mix estimate |
| 3 | **C. STREAMPAIR prefetch** | **1.20×** measured @cache-resident gather; 1.3–2× hypothesised ≫cache | measured (pessimistic sizing); Phase-0 gate |
| 4 | **A. GUARD** | **1.05×** geomean dispatch oracle; ≤1.31× pointwise | measured; NT upside unproven |

Rationale: B has the largest *proven* speedup on a real kernel
class. D's speedup is baseline-dependent (it buys bound
compliance; vs the bound-meeting uniform-Fp64Accum baseline it
is ~1.5×). C is proven small at tested sizes with credible
upside at DRAM-bound sizes, and is by far the cheapest to build
— if effort-weighted sequencing is preferred, swap C ahead of D
(days vs weeks) without changing the performance order.
A is last: its measured dispatch benefit (~1.05×) does not clear
its own Phase-1 kill gate (1.3×) on current evidence; the NT-body
upside must be demonstrated on x86 or ARM before the pass is built.

Effort to first measurable benefit: C (Phase 0: days) < D
(Phase 1: ~4 wks) ≈ B (Phase 1: ~4 wks) < A (gate + pass: 8+ wks).

## 10. References index

Per-plan bibliographies (verified via Crossref/OpenAlex/arXiv,
with DOIs and relevance notes) live at the end of each plan:
`docs/plans/PLAN_A_GUARD.md` (multi-versioning, alias-analysis waste,
cache-bypassing, speculative runtimes) ·
`docs/plans/PLAN_B_DISTANCE.md` (DOACROSS/taskloop, SC'23 loop-carried
composition, wavefront diamond blocking, Tiramisu, SpTRSV
level scheduling, LoopFrog) · `docs/plans/PLAN_C_PREFETCH.md` (Mowry'92,
Luk'96, GRP'03, ATP'20, Prodigy'21, Magellan'25, Tyche'24,
pattern classification) · `docs/plans/PLAN_D_SEG_CERT.md` (reproducible
summation, Ogita/Higham bounds, FPTuner, RealCake, Chassis,
verified-FP translation validation, P4016).
Cross-cutting survey with mechanism taxonomy:
`SEMANTIC_HINTS_SURVEY.md`.

## 11. Plan E — DENSITY (sparsity-adaptive compaction), added later

Runtime-verified compaction for dense loops whose arrays are
sparse at runtime: measured 4.8× @1% density and 2.8× @5%
(scan included, CPU), crossover ~15–20%, losses above (dense
fallback). Full plan: `docs/plans/PLAN_E_DENSITY.md`. Device marks:
ARM CPU ✓ conditional · x86 ◐ · GPU ◐ expected (unmeasured).
Conditional benefit exceeds B/D when density is low; placement
in the §9 order depends on workload density prevalence —
treat as parallel track gated by its Phase 0.

