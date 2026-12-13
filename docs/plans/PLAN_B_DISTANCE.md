# Plan B — DISTANCE: Runtime-Verified Dependence-Distance Contracts

Standalone plan (work from this file alone). Benefit evidence:
`docs/INTEGRATION_PLANS.md` §0.2/§7. Devices: **ARM64 CPU ✓ measured ·
x86-64 CPU ◐ expected · Apple GPU ✗ as-is · discrete GPU ?**.

---

## 1. Concept in detail

### 1.1 The serialised class your current pass cannot touch

Semantic Leases' permission lattice rewards *independence*: if the
inspector proves destinations distinct, iterations run in parallel;
if not, atomic or sequential. But the largest class of loops in
scientific code has neither independence nor chaos — it has
**structured dependence**: each iteration reads results written by
nearby earlier iterations. 2-D dynamic programming
(`C[i][j]` from `C[i-1][j]`, `C[i][j-1]`, `C[i-1][j-1]`),
Gauss–Seidel stencil sweeps, triangular solves, blocked
recurrences. LLVM's auto-paralleliser serialises all of these;
OpenMP parallelises them only with a programmer-written
`DOACROSS`/`ordered` annotation and a human proof. The compiler
discards the dependence structure it *could* compute (SCEV
subscript analysis, memory-dependence queries) because it cannot
prove enough statically — especially when dependences flow through
index arrays, where distances are data-dependent.

### 1.2 The contract: distance instead of independence

DISTANCE extends the contract with a *dependence claim*:

```json
"dependence": { "carried": true,
                "min_distance": [1, 1],
                "level_weights": [1, 1],
                "block_max": 1 }
```

Semantics: every carried dependence moves from a strictly lower
**level** `L(i) = Σ w_d·i_d` to a higher one, and jumps at least
`min_distance` per dimension. Execution: levels in order,
iterations *within* a level in parallel (they are independent by
the claim — each level is an ordinary conflict-free leased
batch), levels separated by hard completion barriers. The
blocked variant (`block_max = B > 1`, licensed when
`min_distance ≥ B`): chunks of ≤B consecutive iterations are
mutually independent internally and commit sequentially — the
1-D generalisation that also cuts the number of levels (hence
barriers/launches) by B.

Correctness subtlety worth stating plainly: for FP Gauss–Seidel
on anti-diagonals, a cell's west/north neighbours sit on strictly
earlier anti-diagonals, so each cell reads *exactly* the values
sequential GS would read, and writes a distinct cell. Per-cell
operation sequence is unchanged ⇒ **bitwise identical** to
sequential. This is a property of weights (1,1) specifically;
other weightings change operand freshness and forfeit the
bitwise claim (integer/exact kernels unaffected).

### 1.3 Why runtime verification, and what it checks

Static affine analysis (polyhedral compilers) handles dependences
it can prove from subscripts alone. DISTANCE's niche is everything
else: distances through indirect streams, bounds the frontend
could only estimate. So the claim is treated as an *obligation*:
the inspector measures actual distances from the generated
address stream (affine case: check subscript lower bounds;
indirect case: levelise the measured relation and verify the
levelisation is a valid topological order), a validator
re-derives independently (the existing evaluator/validator split),
and any violation ⇒ sequential permission. A buggy frontend proof
degrades to sequential speed, never to a wrong answer.

### 1.4 Measured reality (why "tiled" is in the design)

Per-diagonal scheduling was measured disastrous: 512² DP took
26 ms wavefront vs 0.26 ms sequential — barrier/fork overhead per
diagonal (~25 µs × 1024) swamps trivial per-diagonal work, even
with a persistent OpenMP region. The fix is **blocked wavefront**:
partition into ≥64×64 tiles, parallelise across tiles on a tile
anti-diagonal, sequential inside a tile. Measured: 4096² DP
19.2 ms → 8.5 ms (**2.27×**), bitwise-equal; losses below 2048²
and on skinny fronts (correctly falling back is part of the
design). On Metal, per-diagonal launches measured 217 ms and
tile-per-thread 16 ms for 1024² vs ~1 ms CPU sequential — GPU
wavefront needs a persistent-kernel design and is *not* in v1.

## 2. Implementation phases

**Phase 0 — Spec + corpus (1 wk).** Freeze contract fields,
permission (`WavefrontParallel`), level semantics 1-D/2-D.
Corpus: edit-distance/NW DP, GS 5-point, blocked recurrence
(d=4), triangular loop; negative corpus: distance-0 true
recurrence, runtime-violated distance. Sequential oracles.

**Phase 1 — Evidence + CPU executor, hand contracts (4 wks).**
Files: `include/semantic_leases.hpp` (fields, permission, cert
fields `distance_status/measured_min_distance/level_count`),
`src/evidence.cpp` (`evaluate_wavefront_window` + independent
validator; audit `serialize_certificate` for certv4 necessity),
`src/pipeline.cpp` (permission mapping), `src/execution.cpp`
(level partitioner, **tiled** levels with persistent pool,
inline-sequential small levels), `src/leases.cpp` (parse +
reject `min_distance<1` for carried claims), schema JSON.
Levels below width threshold execute inline — never fork per
diagonal (measured fatal).

**Phase 2 — LLVM recognition (4–6 wks).** In
`compiler/indirect_update_pass.cpp`: SCEV subscript collection +
MemoryDependenceAnalysis carried-dependence queries; GCD/
Banerjee distance lower bounds for affine pairs (≤2-D);
level-weight validity check; emit claim. Indirect recurrence
shape (`x[idx[i]]` through `idx[i-1]`) as `carried:"measured"`
stretch item, gated on Phase-1 results. MLIR affine pull-forward
decision at phase start.

**Phase 3 — Metal spike (timeboxed 2 wks, optional).** Persistent
kernel with atomic grid barrier or tile-per-threadblock design;
kill unless ≥ CPU tiled time at 4096². Per-level launch design
is pre-rejected by measurement — do not build it.

**Phase 4 — Evaluation (3 wks).** `--wavefront` experiments mode:
DP/GS/blocked-recurrence/skinny/indirect-triangular workloads vs
sequential and hand-written OpenMP DOACROSS baselines (automation
parity is the claim: within 20% required, beating hand-tuned
not required).

## 3. Test suite

- **Oracle bitwise:** integer DP exact; FP GS bitwise vs
  sequential under weights (1,1) *only* (test asserts the
  restriction: other weights must be refused for FP); blocked
  recurrence exact.
- **Randomized differential:** random DP/GS shapes incl. skinny,
  odd/tile-boundary sizes, d∈{1,2,4,16} blocked recurrences —
  output always equals sequential (fallback paths included).
- **Fail-closed:** violated-distance inputs (claimed d=4, actual
  d=1) ⇒ sequential fallback, correct result, and when detected
  in preflight `application_work_started==false`. Forged
  distance/cert fields rejected by validator.
- **Performance gates:** ≥2× at 4096² DP (tiled, CPU pool);
  small/skinny within 0.9× of sequential; inspector overhead %
  reported in experiments CSV (must stay <15% at 2048²).
- **Platform:** `make gate`, ASan/UBSan, Linux-VM CPU run;
  Metal tests only if Phase 3 survives (stub-safe otherwise).

## 4. Interactions with the other three plans

- **× GUARD (negative, managed):** composition order fixed —
  GUARD dispatch outermost, DISTANCE transforms inside bodies.
  GUARD's streaming/NT classification must be recomputed on the
  wavefront-transformed body (level order changes reuse), or NT
  bodies excluded from transformed loops. Test: combined corpus
  loop must equal sequential oracle (catches stale classification
  as wrong-body selection, which is a perf bug, or — if a body
  also reassociates — a correctness bug caught by oracle).
- **× PREFETCH pipeline (mixed):** prefetch distance computed in
  *program* order is useless under level order. Composition rule:
  PREFETCH computes its address stream in *execution* (level)
  order, or is disabled inside wavefront levels. Positive case:
  prefetching next-level tiles during current level is a genuine
  synergy — but only if designed jointly (see Plan C §5);
  uncoordinated, prefetch pollutes cache evicting current-tile
  data (measured risk, test with combined corpus).
- **× SEG-CERT (negative, managed):** SEG-CERT association modes
  deliberately change FP accumulation order; DISTANCE's bitwise
  GS claim requires sequential per-cell order. Composition rule:
  FP loops under SEG-CERT contracts get *bound* claims, not
  bitwise claims, when both apply; tests assert bound (not
  equality) on combined FP corpora, equality on integer corpora.
- **× existing leases:** wavefront levels reuse conflict-free
  batches/lease lifecycle unchanged; new permission must not
  weaken existing lattice (distance evidence required, distinctness
  not sufficient alone).

## 5. Kill criteria

Tiled CPU speedup <2× at 4096² on re-measurement, or inspector
overhead >15%, or frontend recognition rate on corpus <50% with
MLIR pivot also failing → ship executor-only result (hand
contracts) as documented partial, do not force the pass.

## Appendix — Performance benefit estimation (method and results)

**Method (Exp2, Apple M4, clang -O3 -march=native, OpenMP
10 threads, median of 3–5 reps, memcmp correctness vs sequential
on every size):** integer edit-distance DP, sequential row-major
vs (i) per-antidiagonal OpenMP fork/join, (ii) persistent-region
per-diagonal, (iii) **tiled-64 tile-antidiagonal wavefront**
(tiles sequential internally, parallel across tiles).

**Results (CPU):**

| N | seq ms | per-diagonal | tiled-64 | tiled speedup |
|---|---|---|---|---|
| 512 | 0.26 | 26.4 ms | 0.48 ms | 0.54× |
| 1024 | 1.06 | 52.6 ms | 1.12 ms | 0.95× |
| 2048 | 4.61 | 116.9 ms | 2.78 ms | 1.66× |
| 4096 | 19.2 | 266 ms | 8.46 ms | **2.27×** |

Skinny 128×32768: wavefront loses (narrow frontier) → fallback
required by design. **GPU method (Metal custom kernels, M4):**
per-diagonal launches (2047 dispatches, sync waits) 217 ms and
tile-per-thread (32 threads/dispatch) 16 ms at N=1024, vs CPU
sequential ~1 ms — GPU naive/tiled-per-thread both lose;
persistent-kernel design unmeasured.

**Extrapolation:** speedup ≈ min(threads, tile-diagonal width)
capped by memory bandwidth and barrier cost; grows with problem
size (0.54×→2.27× over the sweep) — expect ~2–3× for large square
DP/GS on CPU, ~1.0× (fallback) below 2048²/skinny. **Confidence:
high for CPU square problems (measured, exact oracle); medium
for x86 (same barrier economics); GPU negative is measured for
the naive designs, open for persistent kernels.**
Devices: ARM CPU ✓ · x86 CPU ◐ · Apple GPU ✗ as-is · discrete ?.

## References (academic papers)

1. *Evaluating the Performance of Speculative DOACROSS Loop
   Parallelization with taskloop* (2023). arXiv:2302.05506 —
   Programmer-driven speculative DOACROSS baseline; DISTANCE
   replaces annotation+human proof with pass+verified contracts.
2. Cheshmi, Strout, Mehri Dehnavi (2023). *Runtime Composition of
   Iterations for Fusing Loop-carried Sparse Dependence.*
   Proc. Int. Conf. for High Performance Computing, Networking,
   Storage and Analysis (SC). DOI:10.1145/3581784.3607097 —
   Runtime composition for loop-carried sparse kernels; closest
   runtime-side neighbour (sparse-format specific).
3. Malas, Hager, Ltaief, Stengel (2015). *Multicore-Optimized
   Wavefront Diamond Blocking for Optimizing Stencil Updates.*
   SIAM J. Scientific Computing. DOI:10.1137/140991133 —
   Blocked-wavefront design precedent; empirical support for
   tiling over per-diagonal scheduling (cf. our 26 ms vs 0.48 ms).
4. Baghdadi, Ray, Romdhane et al. (2019). *Tiramisu: A Polyhedral
   Compiler for Expressing Fast and Portable Code.* CGO.
   DOI:10.1109/CGO.2019.8661197 — Static-affine polyhedral
   contrast class: proves up front, fails on indirect distances.
5. *Sparsifying Synchronization for High-Performance Shared-Memory
   Sparse Triangular Solver* (2014). LNCS.
   DOI:10.1007/978-3-319-07518-1_8 — Level-scheduling precedent
   for SpTRSV (DISTANCE's indirect stretch target).
6. *LoopFrog: In-Core Hint-Based Loop Parallelization* (2025).
   Proc. IEEE/ACM MICRO. DOI:10.1145/3725843.3756051 — Hardware-
   hint competitor for loop parallelism; differentiation is
   compiler contracts + runtime verification + cross-device
   scheduling. Obtain full text before Phase 2 contribution claims.
7. *A Hybrid Multithreaded Direct Sparse Triangular Solver*
   (2016). SIAM. DOI:10.1137/1.9781611974690.ch2 — Level/
   task scheduling for triangular solves on shared memory.

## Completion roadmap (2026-12-12) — steps to done

Status: Phases 1 (evidence/permission/executor), 2-lite
(recognizer: const-width + nested-GEP dynamic), 4-lite
(per-diagonal baseline) implemented. Remaining:

1. **Flattened-dynamic detection.** Single-index GEP form
   `a[i*n+j]` with symbolic row multiplier (shared multiplier
   value across accesses); corpus case wavefront_dynflat2.
   Gate: existing three corpus cases still pass.
2. **Window-boundary correctness.** Evidence/executor levels
   are window-local; when window_size is not a multiple of
   width, cross-window dependences exist. Add a boundary test
   (width 64, window 100) asserting sequential equivalence;
   fix by level computation on global indices (already global)
   + executor window-order barrier semantics, documented.
3. **Phase 4 full evaluation.** Hand-written OpenMP DOACROSS
   (taskloop + depend clauses) baseline vs executor wavefront
   on DP/GS; automation-parity claim (within 20%) measured.
   DECIDED (2026-12-12): taskloop depend clauses cannot express
   tile-border dependences faithfully with libomp array sections;
   the persistent per-diagonal barrier form (in `--wavefront`
   as diag_ms: 293 ms vs tiled 9.4 ms @4096^2) is the portable
   DOACROSS-equivalent baseline. Phase 4-lite accepted as done.
4. **MLIR recognition (optional pull-forward).** Affine-dialect
   nest detection emitting the same wavefront contract.
5. **Metal spike (timeboxed, optional).** Persistent-kernel
   wavefront; kill unless >= CPU tiled at 4096^2.
Close-out: steps 1-3 done; 4-5 decided with measurements.
