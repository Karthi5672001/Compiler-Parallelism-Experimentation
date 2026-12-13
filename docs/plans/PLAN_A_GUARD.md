# Plan A — GUARD: In-Band Guard-Embedded Loop Versioning

Standalone plan (work from this file alone). Companion analysis:
`docs/INTEGRATION_PLANS.md` §0.1 (benefit), §7 (device matrix).
Devices: **ARM64 CPU ◐ small · x86-64 CPU ◐ expected larger ·
GPUs host-side only.**

---

## 1. Concept in detail

### 1.1 The problem being solved

A production compiler computes rich facts about every loop —
alias sets, trip-count bounds, alignment, access classification
(streaming vs reused), branch frequencies — uses them to pick
*one* compiled body, then throws the facts away. That body is
optimal for the parameters the cost model imagined. But loops in
scientific codes are invoked with parameters spanning orders of
magnitude: the same stencil runs at n=64 during warmup and n=16M
in production; the same triad runs on aligned fresh buffers and on
offset views. One body cannot be right for all of them, and the
compiler, having discarded its facts, cannot adapt.

### 1.2 The carrier: knowledge as control flow

Every other mechanism in this project family stores knowledge
*out-of-band* (sidecar records, descriptors, hints) and needs a
reader that trusts or re-checks it. GUARD stores knowledge
**in-band**: as guard branches and cloned, specialised loop
bodies in the instruction stream itself. A guard is a cheap
scalar predicate over invocation arguments — trip count, buffer
sizes, pointer alignment, pointer-range disjointness — evaluated
in ~10 instructions once per invocation. The specialised body
behind a passing guard is legal *because* the guard just
established its preconditions; a failing guard selects the next
body or the original scalar loop. There is no checker to trust
and nothing to forge: the verification is the branch.

### 1.3 Worked example

```c
// streaming triad: out is write-only, never read in this nest
for (long i = 0; i < n; i++) out[i] = a[i] * s + b[i];
```

- **Today:** one body, chosen for imagined `n`. If `n` is small,
  vector prologue/runtime checks dominate; if large and streaming,
  normal stores pollute cache with dead lines.
- **GUARD version:** the pass recognises (via MemorySSA liveness:
  `out` write-only; via LAA: stride-1 accesses; via SCEV: trip is
  the argument `n`) that three bodies are profitable in disjoint
  parameter regions, and emits:

```
if (aligned64(a,b,out) && ranges_disjoint(a,b,out,n) && n >= 4096)
    BODY_STREAM: wide vector loop, non-temporal stores, SW-pipelined
else if (n >= 64)
    BODY_VEC: vectorised loop, normal stores, unrolled x4
else
    BODY_SCALAR: original loop unchanged
```

The predicates are the compiler's own facts, preserved: alignment
from pointer attributes, disjointness from LAA runtime-check
machinery (reused, not reinvented), the streaming classification
is compiled in by the existence of BODY_STREAM. Hardware consumes
this for free: the guard branch is near-perfectly predictable per
invocation pattern, the hot body falls through, and the NT-store
opcode in BODY_STREAM encodes "dead after write" to the cache
hierarchy using an instruction that already exists.

### 1.4 What is *not* claimed

GUARD does not beat LLVM's LoopVersioning at its own game
(legality-of-vectorisation versioning). Its claim is narrower and
empirical: *profitability* facts (trip regime, streaming vs reuse,
alignment) deserve the same preservation treatment, and dispatch
among schedule-specialised bodies beats any single body across a
parameter-varying workload. §0.1 measurement: parallel-vs-scalar
dispatch alone is worth ≤1.31× at the crossover, ~1.05× geomean —
hence the hard kill gate in §3 Phase 1.

## 2. Benefit evidence (measured, M4)

Triad dispatch oracle (best of sequential-auto vs OpenMP-parallel
per n): crossover at n≈262k (1.31×), 1.02× at n=4M (bandwidth-bound).
NT-store body benefit on ARM is *unmeasured* and expected weak;
on x86 it is the main hoped-for term. Device tags: ARM ◐ small,
x86 ◐ expected, GPU host-side only (guard selects kernel variant
on host; device benefit indirect).

## 3. Implementation phases

**Phase 0 — Oracle tables (1 wk).** Corpus: triad/stencil (NT
crossover), indirect-update (sequential/parallel crossover —
reuse project patterns), short-trip loops (scalar/vector
crossover). For each, measure best-body-per-parameter offline
(n, alignment offset, sizes). Deliverable: oracle tables that
Phase 1 must match.

**Phase 1 — Hand demonstrator + KILL GATE (2 wks).** Hand-write
guarded multi-body versions in C++ (arch ifdefs for NT stores:
x86 `vmovntps` intrinsics, ARM `stnt1` asm/intrinsics, prefetch
distance bodies). Measure guard overhead by disassembly
(instructions per invocation), selection accuracy vs oracle,
speedup vs best single `-O3` body across sweeps. **Kill if:**
geomean <1.3× over single-body, or any swept point <0.9× best
single body. No pass is built before this gate passes.

**Phase 2 — LLVM pass (4–6 wks).** New pass in `compiler/`
(same plugin as `indirect_update_pass.cpp`). Steps: (i) recognise
candidate loops (stride-1/indirect stores, write-only or
streaming-classified via MemorySSA+LAA, scalar predicates from
SCEV/args); (ii) build guard predicates reusing LAA runtime-check
code (`RuntimePointerChecking`, alignment checks); (iii) clone
bodies via LoopVersioning-style cloning with baked parameters
(unroll, NT flags via `!nontemporal` metadata/intrinsics,
prefetch distance, tile size); (iv) emit opt remarks citing the
producing analysis per guard. Cap versions ≤4, hot body
fall-through.

**Phase 3 — Evaluation (3 wks).** `--guard` experiments mode:
parameter sweeps reporting chosen body, guard cost, time vs
single-body -O2/-O3 and vs Phase-1 hand version; diff guard sets
against LoopVectorize's own versioning on same loops (audit that
schedule facts, not just legality, are what's added).

## 4. Test suite

- **Correctness (bitwise):** each body vs scalar sequential oracle
  on all corpus loops; NT/prefetch bodies are value-preserving by
  construction — test, don't assume. Reassociating bodies only
  under explicit relaxed contracts.
- **Guard truth-table unit tests:** misaligned pointers, aliasing
  buffers, tiny trip, n=0 — each must select fallback; assert via
  remark/body-id instrumentation hook in test builds.
- **Randomized differential fuzz:** random (n, sizes, alignment
  offsets, alias layouts, strides) × corpus kernels; output must
  always equal sequential oracle regardless of selected body.
- **Performance gates (as recorded metrics, not asserts):**
  per-point ≥0.9× best-single floor; sweep geomean reported;
  guard instructions/invocation from disassembly ≤ ~25.
- **Code size:** ≤3× growth on transformed loops asserted in
  corpus test (prevents icache blowup going unnoticed).
- **Platform:** ARM64 native run; x86-64 cross-compile + objdump
  audit (instruction selection differs; no timing claim);
  ASan/UBSan clean; `make gate` unchanged (pass is opt-in plugin).

## 5. Interactions with the other three plans

- **× DISTANCE (negative, managed):** GUARD clones bodies;
  DISTANCE transforms loop order inside a body. Composition order
  must be GUARD-outermost (dispatch) → DISTANCE-transformed
  bodies inside. Risk: a BODY_STREAM classified "streaming" by
  GUARD may, under wavefront order, reuse data across levels —
  NT classification must be recomputed on the transformed body,
  or NT bodies excluded from wavefront-transformed loops.
  Mitigation: pass pipeline order fixed; streaming classification
  taken from MemorySSA of the *final* body, asserted in tests.
- **× PREFETCH pipeline (synergy + duplication risk):** both want
  to own prefetch distance. Rule: PREFETCH plan owns in-loop
  software pipelining; GUARD bodies may *select* a distance as a
  baked parameter but must not emit their own prefetch logic.
- **× SEG-CERT (negative, managed):** a GUARD-selected
  reassociating vector body changes FP association; SEG-CERT
  certificates must record body-id and bound must be the bound
  *of the selected body*. Composition rule: SEG-CERT contracts
  disable GUARD FP-reassociating bodies (guard predicate includes
  `!certified_fp_region`), or certificates are issued per body.
- **× existing leases:** none at runtime (GUARD is compile-time
  only); indirect-update loops transformed by both passes must
  choose one owner — existing pass wins for RMW loops (it has
  runtime evidence; GUARD guards cannot scan indices cheaply).

## 6. Kill criteria recap

Phase-1 demonstrator <1.3× geomean, or any point <0.9× best
single body, or code growth >3× without matching win → stop,
document negative result, do not build the pass.

## Appendix — Performance benefit estimation (method and results)

**Method (Exp1, measured on Apple M4, clang -O3 -march=native):**
triad kernel `c[i]=a[i]*s+b[i]` compiled once; two bodies timed
in the same binary — sequential auto-vectorised (single thread)
vs OpenMP `parallel for` (10 threads) — over
n ∈ {64 … 4,194,304}, median of 7–15 reps. "Oracle dispatch" =
best body per n (upper bound for any guard mechanism selecting
between these bodies). Guard overhead itself (~10 scalar
predicates/invocation, est. <0.1 µs) is not in these numbers and
is negligible except at n≤1024 where sequential wins anyway.

**Results:** sequential wins n≤65,536 (parallel loses to fork
overhead ~24 µs); parallel wins 1.31× @262k, 1.11× @1M, 1.02×
@4M (memory-bandwidth bound). Oracle geomean over the sweep
≈ **1.05×** over always-sequential; max pointwise gain 1.31×.

**Extrapolation:** dispatch benefit concentrates near the
crossover and vanishes at bandwidth-bound sizes — expect
1.0–1.3× in practice, not more, for the parallelism term.
The NT-store/prefetch body term is *unmeasured* (ARM `stnt1`
helpfulness uncertain; x86 `vmovntps` documented elsewhere):
this is upside, not evidence. **Confidence: high for the
dispatch term (measured), low for NT term (Phase-1 gate decides).**
Devices: ARM CPU ◐ measured small · x86 CPU ◐ expected larger ·
GPU host-side only.

## References (academic papers)

1. Lazcano, Madroñal, Juarez et al. (2020). *Runtime multi-versioning
   and specialization inside a memoized speculative loop optimizer.*
   Proc. 29th Int. Conf. on Compiler Construction (CC).
   DOI:10.1145/3377555.3377886 — Closest prior multi-versioning
   work; differentiation: it learns/fingerprints parameters over
   repeated invocations for speculative parallelisation, GUARD is
   static compiler-fact guards for schedule selection. Read before
   claiming a new contribution.
2. Colin, R. (2025). *Automatic Multi-Versioning of Computation
   Kernels.* HAL (preprint). — Recent direct neighbour; obtain full
   text and diff mechanism before Phase 2.
3. Chitre, Kedia, Purandare (2022). *The road not taken: exploring
   alias analysis based optimizations missed by the compiler.*
   Proc. ACM Program. Lang. (PACMPL). DOI:10.1145/3563316 —
   Evidence that alias facts compilers derive are systematically
   underused/discarded: motivates preserving them as guards.
4. Mittal, S. (2016). *A Survey of Cache Bypassing Techniques.*
   J. Low Power Electronics & Applications 6(2).
   DOI:10.3390/jlpea6020005 — Rationale and prior evidence for
   non-temporal/streaming bodies (GUARD's BODY_STREAM).
5. Yiapanis, Rosas-Ham, Brown et al. (2013). *Optimizing software
   runtime systems for speculative parallelization.* ACM Trans.
   Arch. Code Optim. DOI:10.1145/2400682.2400698 — The rollback-
   based alternative GUARD avoids by construction (guards, not
   speculation).
6. LLVM Project. *LoopVersioning* (class documentation) and
   LoopVectorize runtime alias checks — engineering baseline
   (software reference, not a paper): versioning for legality
   only; GUARD's claim is schedule-selection versioning. Diff
   against this in Phase 3 as planned.

