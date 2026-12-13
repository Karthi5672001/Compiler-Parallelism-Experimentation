# Plan C — STREAMPAIR: Verified-Pairing Software Prefetch Pipelining (CPU)

Standalone plan (work from this file alone). Benefit evidence:
`docs/INTEGRATION_PLANS.md` §0.3/§7. Devices: **ARM64 CPU ✓ small
measured · x86-64 CPU ◐ expected · GPUs ✗ measured — CPU-only.**

---

## 1. Concept in detail

### 1.1 The pattern and why hardware prefetcher miss it

Indirect accesses — `y[i] = A[idx[i]]`, `out[idx[i]] += delta[i]`,
SpMV's `C[row] += A.val[k] * x[A.col[k]]` — dominate sparse
scientific computing and defeat hardware prefetchers for a
structural reason: the *consumer* address (into `A`) is data-
dependent on a *producer* load (from `idx`). A stride prefetcher
sees random addresses; a temporal prefetcher needs recurrence
that irregular streams lack. The compiler, however, knows the
**pairing structure** statically: which load feeds which address.
That pairing is a compiler fact lost in lowering (in the binary
there are just two loads with a register between them), and it is
exactly the fact ATP (TACO '20) and Prodigy (HPCA '21) exploit
with metadata instructions/DIGs feeding *new hardware* prefetchers.

### 1.2 The different mechanism here: no new hardware

STREAMPAIR uses the same verified-pairing knowledge but spends
it differently — on **software pipelining with existing prefetch
instructions** (`prfm` on ARM64, `prefetcht0` on x86-64) inside
the executor's existing loops, on existing CPUs:

```
for i:  prfm &A[idx[i+D]]        // issue D iterations early
        y[i] = A[idx[i]] * x[i]  // data likely in L1/L2 by now
```

The index load for iteration i+D is issued early (it's in cache
or streaming), its dependent data prefetch is issued D iterations
ahead of demand, and by the time iteration i+D executes, the
line has arrived. Timeliness is the whole game: too early wastes
cache residency, too late is useless — distance D is chosen from
measured latency/throughput (autotune sweep), not guessed.

### 1.3 Why "verified" matters (vs ATP/Prodigy-style assertion)

ATP/Prodigy descriptors are *asserted* by the compiler and
trusted by their prefetcher hardware; a wrong descriptor wastes
bandwidth at worst. STREAMPAIR's pairing is consumed by a
correctness-bearing executor path (the same index stream drives
RMW updates), so the pairing claim rides on evidence the runtime
already verifies: bounds over the whole stream (inspector scan),
generation binding between check and use. Practically: the
prefetch stream is generated from the *inspected* index array —
if indices were mutated after inspection, generation/digest
checks catch it before execution (existing lease machinery), and
a prefetch of a stale-but-in-bounds address is architecturally
harmless anyway. The honest claim: verification costs nothing
extra here because the bounds scan already happens; it licenses
aggressive distance selection without a correctness tail risk.

### 1.4 What was measured, and what was rejected

Random gather, 8M elements, 32 MB working set (M4, largely
L3-resident — pessimistic for prefetching):

- naive scalar gather: 14.5 ms
- SW-prefetch pipeline, best D=128: 12.0 ms (**1.20×**)
- sorted-order execution (sort cost excluded): 48.1 ms (**0.30×**)
  — sorting indices makes reads sequential but writes scatter;
  on CPU the write penalty dominates. **Sorting-to-execute is
  rejected** for gather shapes generally (it remains right for
  segmented reductions, where writes are per-segment totals).
- GPU (Metal): naive gather 6.3 ms beats sorted+coalesced+scatter
  9.1 ms (0.70×) — occupancy hides latency; **no GPU variant**.

Benefit is expected to grow when the working set ≫ cache (prefetch
is then hiding DRAM latency, not L3 hits) — Phase 0 re-measures
at 256 MB before any building is committed.

## 2. Implementation phases

**Phase 0 — Benefit gate at scale (days).** Re-run the gather/
RMW microbenchmark at working sets {32 MB, 256 MB, 1 GB} on CPU:
naive vs pipeline D∈{16,64,256,1024}, plus index-stream load
costs. **Kill if <1.3× at the largest size** — below that, the
contract/plumbing complexity is unjustified.

**Phase 1 — Executor pipeline, CPU backend (2–3 wks).** In
`src/backends.cpp` CPU loops (sequential + CF): optional
prefetch distance from `SemanticRequirements` (new internal knob
`prefetch_distance`, default 0 = off); issue
`__builtin_prefetch(&A[idx[i+D]], 0, 3)` guarded by bounds
already proved. No contract change yet (experiments only).

**Phase 2 — Contract + frontend emission (2 wks).** Add
`prefetch_distance` (0 = auto/off) under
`requirements.dependence` in schema + `parse_requirements`;
existing indirect-update pass emits distance = 0 (auto) for
recognised gather/RMW patterns; autotune (`--autotune` mode)
selects D per shape and caches via inspector cache keying.

**Phase 3 — Evaluation (2 wks).** `--real-kernels`
csr_scatter/bfs/graph_scatter patterns at large footprint,
before/after; distance sweep per pattern; interaction check with
`-march` x86 cross-compile instruction audit (no x86 timing claim).

## 3. Test suite

- **Correctness:** prefetch is architecturally inert, but test
  the *plumbing*: bitwise equality vs no-prefetch runs for all D
  on randomized gather/RMW streams (catches index-stream
  lifetime bugs introduced by pipelining, e.g. reading idx[i+D]
  past window end — guard must be `i+D<N` exact).
- **Bounds safety:** mutated/OOB index streams must be rejected
  by existing bounds evidence before any prefetch issue (test
  with forged certificates); prefetch addresses derived only
  from inspected streams.
- **Differential fuzz:** random streams × D values; output
  identical to sequential oracle bitwise (RMW integer path).
- **Performance gates:** ≥1.3× at ≥256 MB footprint CPU (Phase-0
  gate, re-asserted in Phase 3); **negative assertion** that
  Metal backend selection never enables the pipeline (existing
  executor-mode tests + a targeted dispatch test).
- **Regression:** `--real-kernels` CSVs before/after committed;
  `make gate` green; ASan clean (prefetch past allocation is
  legal on ARM/x86 but ASan-instrumented builds must not flag
  the *index* loads — test under sanitize build).

## 4. Interactions with the other three plans

- **× DISTANCE (negative if uncoordinated):** prefetch distance
  computed in program order is meaningless under level order.
  Rule: inside wavefront levels, either disable STREAMPAIR or
  compute the prefetch stream in execution (level) order.
  Designed synergy (later phase only): issue next-level tile
  prefetches during current level — must be measured against
  cache-pollution risk, not assumed.
- **× SEG-CERT (synergy):** SEG-CERT's segment plan already
  materialises a sorted order array; prefetching delta/data
  along that order is natural and free of extra scans. Rule:
  one shared plan (sort once), STREAMPAIR consumes its order.
- **× GUARD (duplication risk):** GUARD bodies may want their own
  prefetch intrinsics. Rule: STREAMPAIR owns in-loop pipelining;
  GUARD may select distance as a baked parameter, never emits
  competing prefetch logic.
- **× existing leases:** none negative; inspector scan is shared
  (bounds evidence already computed). Added cost is index-stream
  materialisation per window — must be fused into existing scan,
  not a second pass (see §5 of master doc: scan stacking).

## 5. Kill criteria

Phase 0 <1.3× at 256 MB, or Phase 3 benefit <1.2× on real-kernel
patterns, or inspector+pipeline overhead consumes >30% of the
gain at production sizes → document negative, leave distance 0.

## Appendix — Performance benefit estimation (method and results)

**Method (Exp3, Apple M4):** random gather `y[i]=A[idx[i]]`,
N=8M, |A|=8M floats (32 MB), uniform-random indices, median of
5 reps. CPU variants in one -O3 -march=native binary: naive
scalar; software-pipeline (`__builtin_prefetch` of
`&A[idx[i+D]]`, D ∈ {8,32,128,512}); sorted-order execution
(order precomputed — sort cost *excluded*, i.e. an upper bound
for any sorting scheme). GPU variants in Metal: naive gather vs
sorted-coalesced read + scatter-back write (sort excluded).

**Results:** CPU naive 14.5 ms; best pipeline D=128 **12.0 ms
(1.20×)**; sorted-order 48.1 ms (0.30× — scatter writes dominate).
GPU naive 6.3 ms; sorted+coalesced+scatter 9.1 ms (**0.70×**).

**Extrapolation and caveats:** 32 MB working set is roughly
L3-resident on M4, so most "misses" the pipeline hides are L3
latency, not DRAM — the measured 1.20× is a *pessimistic* bound
for DRAM-bound gathers, where hiding ~100 ns latency at distance
D should pay more (hypothesis: 1.3–2× at ≥256 MB, **unproven**
until Phase 0 measures it). Sorted execution is rejected on
both devices (measured). **Confidence: high that benefit exists
but is ≤1.2× at cache-resident sizes and absent on GPU; low for
the large-footprint extrapolation until Phase 0.**
Devices: ARM CPU ✓ small · x86 CPU ◐ expected · GPUs ✗ measured.

## References (academic papers)

1. Mowry, Lam, Gupta (1992). *Design and Evaluation of a Compiler
   Algorithm for Prefetching.* ASPLOS. DOI:10.1145/143365.143488 —
   Origin of compiler-inserted software prefetching; distance/
   timeliness analysis lineage for STREAMPAIR.
2. Luk, Mowry (1996). *Compiler-Based Prefetching for Recursive
   Data Structures.* ASPLOS. DOI:10.1145/237090.237190 —
   Compiler analysis for irregular/indirect structures.
3. Wang, Burger, McKinley (2003). *Guided Region Prefetching: A
   Cooperative Hardware/Software Approach.* ISCA.
   DOI:10.1145/859618.859663 — Compiler hint bits regulating a
   hardware prefetcher incl. indirection hints; classic coop design.
4. *Informed Prefetching for Indirect Memory Accesses* (2020).
   ACM Trans. Arch. Code Optim. DOI:10.1145/3374216 — ATP:
   compiler metadata instructions configure an array-tracking
   prefetcher (2.17× avg). Direct competitor; STREAMPAIR's
   differentiation is verified pairing spent on existing-hardware
   SW pipelining, not new prefetcher hardware.
5. Talati, May, Behroozi et al. (2021). *Prodigy: Improving the
   Memory Latency of Data-Indirect Irregular Workloads Using
   Hardware-Software Co-Design.* HPCA.
   DOI:10.1109/HPCA51647.2021.00061 — DIG-in-binary competitor
   (0.8 KB, 2.6×/1.6× energy). Must benchmark against.
6. Fu, Xia, Yin et al. (2025). *Magellan: A High-Performance
   Loop-Guided Prefetcher for Indirect Memory Access.* ISCA.
   DOI:10.1145/3695053.3731054 — Current loop-guided SOTA handling
   limited iterations/nested IMA that SW prefetchers struggle with.
7. Ayers, Litz, Kozyrakis, Ranganathan (2020). *Classifying Memory
   Access Patterns for Prefetching.* ASPLOS.
   DOI:10.1145/3373376.3378498 — Access-pattern taxonomy any
   pairing/distance scheme should cover.
8. *Software Prefetching for Indirect Memory Accesses: A
   Microarchitectural Perspective* (2019). ACM Trans. Computer
   Systems. DOI:10.1145/3319393 — Analysis of when SW prefetch of
   indirect accesses pays (distance, MLP limits); required reading
   for Phase-0 expectations.
9. Xue, Han, Li et al. (2024). *Tyche: An Efficient and General
   Prefetcher for Indirect Memory Accesses.* ACM Trans. Arch.
   Code Optim. DOI:10.1145/3641853 — HW-only dependency-chain
   inference baseline (the runtime-reconstruction alternative).

## Completion roadmap (2026-12-12) — CLOSED (documented negative)

Status: Phase 0 gate FAILED at scale and Phase 1 not built.
Measured: 1.20x @32MB working set, **1.06x @256MB** (best D)
vs 1.3x gate - benefit shrinks with footprint because OoO
execution already hides the latency the pipeline targets;
sorted execution measured losing on CPU and GPU (0.30x/0.70x).

Remaining (only if revisited):
1. Revival condition: hardware with weaker latency hiding or an
   explicit prefetch API where the 1.3x gate re-measures pass.
2. If revived: executor `prefetch_distance` knob (already
   designed in §2 Phase 1), contract field, Metal-off assertion.
No further work planned; this section is the close-out record.
