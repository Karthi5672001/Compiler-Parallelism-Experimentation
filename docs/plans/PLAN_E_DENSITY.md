# Plan E — DENSITY: Runtime-Verified Sparsity-Adaptive Compaction

Standalone plan (work from this file alone). Devices: **ARM64 CPU ✓
measured (conditional) · x86-64 CPU ◐ expected · GPUs ◐ expected
larger (unmeasured here)**. Sibling plans: `PLAN_B_DISTANCE.md`,
`PLAN_D_SEG_CERT.md` (synergies §5).

---

## 1. Concept in detail

### 1.1 The pattern

Scientific codes routinely loop over dense arrays whose *runtime*
contents are mostly zeros: thresholded physics fields, FEM
assembly residuals, sparse activations/gradients, masked
particles, truncated series. The compiler cannot know the density
statically — it is a property of the data, not the program — so
it compiles the dense loop and every invocation pays full price
for elements that contribute nothing. Sparse tensor compilers
(TACO/FIJI lineage) solve this only when the programmer *declares*
a sparse format in a DSL or library call; plain C loops over
dense arrays get nothing.

### 1.2 The mechanism: measured density chooses the loop

A pass recognises loops where skipping zero inputs is provably
semantics-preserving under stated conditions (§1.3) and emits a
**density contract**: `{zero_identity: add0|mul0|store0|skip_element,
density_max: θ}`. At runtime the inspector *measures* density
(strided sample first; exact count if building the list) and:

- density ≤ θ (~15% measured crossover): build a compact index
  list of nonzeros (one O(N) scan), execute the loop body over
  the list only — zeros are never touched;
- density > θ: execute the original dense loop unchanged.

The list is bound to the input generation (existing lease
machinery): if the array's structural generation changes, the
list is rebuilt. A later phase may split "structure generation"
from "values generation" (fixed sparsity pattern, changing
values — the classic CSR situation): list reuse across
invocations is then licensed by the structure stamp alone, with
a cheap verification scan of listed positions optionally.

### 1.3 When skipping zeros is legal (pass obligations)

The pass must prove, per matched loop, one of:

- **Accumulation identity:** body is `acc[idx] += f(A[i])` (or
  max/min/reduction forms) with `f(0) = 0` *exactly*, so zero
  inputs contribute nothing. FP signed-zero corner: adding
  `+0.0` to `-0.0` yields `+0.0`; skipping preserves `-0.0`.
  Segments whose every delta is zero and whose initial value
  is `-0.0` therefore need special handling (treat `−0.0`
  deltas as nonzero for list purposes if initial may be −0 —
  the inspector can decide from the actual initial values,
  since it sees them).
- **Dead-store overwrite:** body stores `f(A[i])` to `out[i]`
  with `f(0)=0` and `out` pre-zeroed/defined over the compacted
  set — requires a memset/fill the compiler can hoist or prove
  redundant; costed honestly (fill is O(N) bandwidth, usually
  cheaper than the saved compute).
- **Elementwise independence:** no loop-carried dependences
  except the accumulation itself (same independence evidence
  as the existing indirect pass). DENSITY refuses carried
  loops — those are DISTANCE's territory.

Anything unprovable ⇒ no contract, dense loop stands.

### 1.4 Measured benefit (method in Appendix)

8M-element loop, expensive per-element work (20-step FP chain),
densities swept: dense-with-zero-branch 17.0 ms at all densities;
compaction **including the O(N) scan** 3.5 ms @1% (**4.8×**),
6.1 ms @5% (2.8×), 17.2 ms @20% (0.99×), loses ≥50%. Prebuilt
list (structure-stable reuse): 0.35 ms @1% (48×), 1.0 ms @5%.
Crossover ≈15–20% density. The inspector's sample-first design
means dense cases pay only the sample, not a full scan.

## 2. Implementation phases

**Phase 0 — Benefit gate at scale (days).** Re-measure across
work shapes: elementwise-expensive (above), cheap elementwise
(work=1 step — scan may never pay), and reduction-accumulation
shape (`out[idx[i]] += delta[i]` with 99% zero deltas — the
SEG-CERT-overlapping case). Kill if no shape shows ≥2× at
density ≤5% including scan.

**Phase 1 — Runtime compaction executor, CPU (2–3 wks).**
`evidence.cpp`: density sampling + exact list build (fused into
the shared inspector scan per FOCUS_B_D substrate rules);
`execution.cpp`: compact-stream execution mode (iterate list,
gather body operands); dense fallback path untouched. Hand
contracts first (no frontend).

**Phase 2 — LLVM pass (3–4 wks).** Recognise elementwise/
accumulation loops with provable zero-identity (SCEV + MemorySSA
+ scalar-evolution of f(0)); emit density contract; refuse
carried loops. Signed-zero corner handled by construction (§1.3).

**Phase 3 — GPU path (optional, after CPU).** Prefix-sum
compaction on GPU (standard scan) + compact kernel; measure vs
dense GPU kernel at densities {1%,5%,20%}. Expected larger win
(GPU dense launches N threads regardless) — *expected*, not
measured; gate on measurement.

**Phase 4 — Evaluation.** `--density` experiments: density ×
work-cost × shape sweeps; oracle = dense loop bitwise (integer/
exact paths) or bound-equal (FP accumulation with zero-skip is
exact — adding exact zeros does not change sums except the
signed-zero corner, tested explicitly).

## 3. Test suite

- **Oracle equivalence:** bitwise vs dense loop across densities
  {0%, 0.1%, 1%, 5%, 20%, 100%} incl. all-zero and all-nonzero
  edges; FP signed-zero corpus (`-0.0` initials, `+0.0`/`−0.0`
  deltas) must match dense bitwise.
- **Randomized differential:** random densities/patterns
  (clustered zeros — inspector sampling must not be fooled:
  strided sampling over clustered data is the adversarial case;
  exact count required before committing to compact path if
  sample is near θ).
- **Fail-closed:** density > θ ⇒ dense path (assert via
  mode counter); mutated array between list build and execute
  (generation bump) ⇒ rebuild or dense, never stale list;
  refused shapes (carried loops) emit no contract.
- **Performance gates:** ≥2× at ≤5% density incl. scan (CPU);
  ≥0.95× at ≥50% density (fallback overhead bounded);
  crossover θ measured and recorded, not assumed.
- **Platform:** ARM64 native; x86-64 instruction audit; GPU
  tests only if Phase 3 happens (Metal compaction kernel +
  bitwise vs CPU compact).

## 4. Prior-art audit

| Prior art | Delta |
|---|---|
| Sparse tensor compilers (TACO/FIJI format abstraction, PACMPL '18) | Formats are programmer-declared in a DSL; DENSITY detects sparsity *dynamically in unmodified dense C loops* and adapts per invocation |
| SparseRT (PACT '20, GPU unstructured sparsity inference) | GPU inference graphs with declared/pruned sparsity; DENSITY is general C loops, CPU-first, contract-verified |
| Sparse BLAS inspector-executor (MKL etc.) | Library routines with given CSR structure; DENSITY starts from dense arrays, no format exists yet |
| Dynamic sparsity in ML frameworks (activation sparsity detection) | Framework-specific tensor ops; no compiler contract/pass |

**Verdict: medium differentiation** — the components (compaction,
prefix sums, sparsity detection) are classical; the unsolved
combination is pass-recognised dense loops + runtime density
measurement + verified zero-identity conditions + adaptive
dense/compact dispatch with fallback. Strongest when framed
as inspector-executor for *density*, parallel to B's inspector
for *distance* and D's for *segment conditioning*.

### Deeper prior-art check (scoop-hunt, 2026-12-12)

Targeted searches on dynamic sparsity detection, dense→sparse
runtime conversion, zero-skipping, and inspector-executor lineage
surfaced closer neighbours than the first audit:

| Prior art | Overlap with DENSITY | Remaining delta |
|---|---|---|
| **Loop and data transformations for sparse matrix code** (PLDI '15, DOI:10.1145/2737924.2738003) | Compiler transformations + *runtime inspection derives transformed representations and code* for sparse matrix computations | Starts from sparse loop nests/formats; DENSITY starts from *dense* C loops with no format, detects density, and chooses dense-vs-compact per invocation |
| **PIT: Optimization of Dynamic Sparse Deep Learning Models** (SOSP '23, DOI:10.1145/3600006.3613139) | Dynamic (runtime-unknown) sparsity in DL; preprocessing overhead is its central problem | DL/GPU-specific tensor ops; DENSITY is general scalar C loops, CPU-first, with a measured crossover rule |
| **Seer: Predictive Runtime Kernel Selection for Irregular Problems** (CGO '24, DOI:10.1109/CGO57630.2024.10444812) | Runtime selection among kernels measured properties (decision-tree selector) | Selects among pre-written GPU kernels for irregular problems; DENSITY's selectand is a *generated compact stream* from a dense loop, chosen by measured density vs threshold |
| SpMV runtime specialization/autotuning line (TACO '16; ICPP '17 matrix-adaptive SpMV optimiser) | Runtime inspection-first: identify matrix properties, specialize SpMV | CSR-in/CSR-out library setting; DENSITY's input is a dense array + elementwise/accumulation loop, output is compaction or dense fallback |
| MLIR sparse tensor compiler support (TACO '22, DOI:10.1145/3544559) | Sparsity as a tensor property lowered by compiler | Requires declared sparse tensors in MLIR; DENSITY needs no declaration — density is measured |
| Classical inspector-executor (Saltz et al.) | Runtime inspection of sparsity structure, executor consumes it | The founding principle itself; DENSITY is an application to *densely-written* loops with zero-identity proof obligations and signed-zero corner handling |

**Revised verdict: LOW-MEDIUM differentiation** (downgraded from medium).
The inspector-executor principle and runtime-derived
representations are established; PIT proves runtime-unknown
sparsity is a recognised hard problem in DL. DENSITY's
defensible remainder: (1) starting point is *dense* general C
loops (no sparse format anywhere in the source), (2) the
zero-identity legality conditions (incl. FP signed-zero) as
pass obligations with fail-closed fallback, (3) measured
density-threshold dispatch with the crossover characterised
(§Appendix: ~15–20% on M4 for compute-bound bodies), (4) shared
fused-inspector substrate with B/D (one scan serves
bounds/segments/distances/density). Positioned honestly, this
is a solid systems/integration contribution and a strong
*component* of the B/D programme; as a standalone concept
paper it would face the PLDI'15/PIT prior-art wall. Its
conditional speedups (4.8× @1%) remain the practical argument.

References added by this check: PLDI'15 above; PIT SOSP'23
(DOI:10.1145/3600006.3613139); Seer CGO'24
(DOI:10.1109/CGO57630.2024.10444812); MLIR sparse support TACO'22
(DOI:10.1145/3544559); SpMV autotuning runtime
specialization, ACM TACO 2016 (DOI:10.1145/2851500).

## 5. Interactions with B and D

- **× SEG-CERT (synergy, one corner to manage):** compacting a
  delta stream before segmentation is natural (zero deltas
  contribute nothing — §1.3 signed-zero caveat applies to
  segments). Shared segment plan consumes the compact list
  directly; one sort instead of two. Combined test: FP
  scattered corpus at 99% zero deltas must match dense bitwise
  *except* documented −0.0 segment handling.
- **× DISTANCE (mostly disjoint):** DENSITY refuses carried
  loops; DISTANCE targets them. Overlap shape: stencil sweeps
  over sparse fields — composition rule: DENSITY compacts the
  *iteration stream*, DISTANCE contracts must then be stated
  over the compacted stream with index mapping back (distance
  in original grid ≠ distance in compacted order). Default:
  refuse composition v1 (each pass opts out when the other's
  contract is present), revisit if a workload demands it.
- **× GUARD/PREFETCH (parked plans):** GUARD could select
  compact-vs-dense as a guarded body choice — but density is a
  runtime scan fact, not an argument fact, so it stays with the
  inspector (DENSITY), not GUARD. PREFETCH: compact list is
  itself a prefetch-friendly stream (sequential indices) —
  synergy, no conflict.
- **× leases substrate:** density/list fields join the unified
  certv3 design (FOCUS_B_D substrate) — add `Edensity` fields
  in the same bump, not a v4.

## Appendix — Performance benefit estimation (method and results)

**Method (measured, Apple M4, clang -O3 -march=native, median
of 3):** N=8M floats; per-element work = 20-step dependent FP
chain (compute-bound elementwise loop, `y[i]=f(A[i])` for
nonzeros else 0); densities {1,5,20,50,90}% random positions.
Variants: dense with zero-branch; compact *including* the O(N)
list-building scan and list iteration; compact with prebuilt
list (structure-stable reuse bound). Correctness vs dense
oracle checked (one prototype artifact at 90%: a generated
value exactly 0.0f entered the prebuilt list — inspector-built
lists from actual values are immune by construction).

**Results:** dense 17.0 ms (all densities); compact-incl-scan
3.5 ms @1% (**4.84×**), 6.1 ms @5% (**2.81×**), 17.2 ms @20%
(0.99×), 38.0 ms @50% (0.45×); prebuilt-list 0.35 ms @1%
(48×), 17.5 ms @90% (0.97×). Crossover ≈15–20% density.

**Extrapolation:** benefit ≈ (dense work)/(scan + density·work)
— grows as density→0 and as per-element work grows; vanishes
for cheap elementwise bodies (scan-bound). GPU: expected ≥ CPU
benefit (dense GPU pays full launch/thread cost for zeros),
**unmeasured** — Phase 3 gate. **Confidence: high for CPU
compute-bound shapes at measured densities; medium for cheap
bodies (Phase-0 gate decides); low for GPU until measured.**
Devices: ARM CPU ✓ conditional · x86 CPU ◐ expected · GPUs ◐
expected larger, unmeasured.

## Completion roadmap (2026-12-12) — steps to done

Status: Phase 0 gates passed twice (8M: 4.84x@1%; 64M: 4.50x@1%,
2.69x@5%, scan included); `--density` experiments mode;
compaction live in the inspector-executor path (tested).
Remaining:

1. **Executor integration decision.** Inspector-executor path
   is the current integration point. Decide: promote density
   compaction into `execute_region_v5` (needs delta-array
   plumbing already present there) or document inspector-path
   as the supported integration. Measure both on Array-delta
   workloads before deciding.
2. **Certificate fields.** Density/list summary in certv3
   (fraction, list size, theta, disposition) + validator
   re-derivation; forged density rejected.
3. **Frontend emission.** Pass proof obligations for
   zero-identity (accumulation f(0)=0 incl. signed-zero rule;
   elementwise overwrite with provable pre-zeroed output);
   refuse carried loops. Corpus + negative cases.
4. **Structure/value generation split.** List reuse across
   invocations when sparsity structure is stable (stamp =
   structure generation; values re-read each time).
5. **GPU compaction (optional).** Prefix-sum compact kernel +
   dense fallback; measured vs dense GPU kernel.
Close-out: steps 1-3 done; 4-5 decided with measurements.
