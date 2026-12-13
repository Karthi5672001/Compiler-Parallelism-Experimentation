# Plan F — DEFER: Deferred Lowering of Hot Regions from Embedded IR

Standalone plan. Born from the theme analysis below. Devices:
**all CPUs (benefit grows with target diversity) · GPUs via
kernel-recompilation on driver JIT where available.**

---

## 1. Common themes across the surveyed PhD proposals (and our plans)

Reading Hallou (binary runtime vectorisation), Hildenbrand /
Majlesi-Kupaei (runtime binary rewriting), Castañeda Lozano
(optimal backend lowering), Srinivasan (machine-code synthesis),
Priyadarshan et al. (disassembly without compiler metadata),
Xu et al. (runtime specialization for SpMV), Wang (dynamic-
language JIT compilation), BOLT (post-link optimisation), and
our own A–E plans, six themes recur:

1. **Decisions are made at the wrong time.** Compilers optimise
   with static facts and discard both facts and alternatives;
   the information that settles the decision (actual trip
   counts, density, sparsity structure, target SIMD width)
   exists only later. Every successful proposal moves the
   decision later, preserves the information, or both.
2. **Hybrid static+runtime is the dominant architecture.**
   Speculative polyhedral (APOLLO), runtime specialization,
   inspector-executor, our leases: static analysis proposes,
   runtime measurement disposes. Pure static and pure dynamic
   both lose.
3. **Recovery is lossy; preservation is faithful but costly.**
   Binary lifting (Hallou, GTIRB lineage) reconstructs an IR
   that is *wrong* in recoverable ways (no types, no alias
   facts); compiler-emitted IR is exact but large and trusting
   it at load time is a security decision.
4. **Trust is the spectrum nobody prices.** Profile/asserted
   hints (cheap, sometimes wrong) → measured facts (scan cost)
   → verified contracts (our leases: re-derivation). Where a
   proposal sits on this spectrum determines what hardware/
   runtime actions it may safely license.
5. **Target specificity is the renewable advantage.** Hardware
   diversity (SIMD widths, cache sizes, GPU vs CPU) means the
   *same* binary recompiled for the actual target beats any
   generic lowering — Hallou, Xu, and BOLT all monetise this.
6. **Loss itself is measurable and budgeted.** Priyadarshan et
   al. show some loss is information-theoretic (stripped
   binaries); the rational design question is which facts are
   worth preserving, per byte of binary size / compile cost.

Our five plans occupy: preserve facts as data (B, D, E),
preserve facts as control flow (A), preserve pairing facts for
existing instructions (C). None preserves the *representation*
from which facts can be re-derived with *new* analyses at all.

## 2. The gap this exposes

Deferring lowering is done today only where compilation was
never finished (JIT languages — Wang) or rebuilt lossily from
machine code (Hallou, Hildenbrand). Nobody ships, inside an
AOT binary, **compiler-faithful IR for hot regions, to be
lowered at first execution with runtime-measured facts, with
the AOT body retained as fallback**. Themes 1+3+5 combined:
decision moved to runtime (1), faithful representation instead
of lifted approximation (3), target+data specificity (5),
with producer signing (already in this codebase, Stage 16)
answering the trust problem (4) and AOT fallback answering
compatibility.

## 3. Concept in detail

### 3.1 What the binary contains

For each hot region (selected by profile or heuristics at
compile time), the pass emits **three** artefacts:

1. **AOT body** — today's normal compiled loop (fallback,
   also the correctness reference). Binary runs correctly with
   this alone on any machine, forever.
2. **IR blob** — the region's LLVM IR (or MLIR affine/scf
   subset), embedded as a signed section (HMAC producer
   signing already implemented for contracts). Size-bounded:
   only hot regions, only until a compiled-specialisation
   cache exists.
3. **Fact signature schema** — which runtime facts the
   specialiser may condition on: trip-count range bucket,
   density bucket, footprint/span bucket, alignment class,
   target features. (The same measured statistics as plans
   B/D/E — DEFER consumes them to *generate code*, not to
   schedule existing code.)

### 3.2 Runtime flow

```
first invocation of region:
  stub samples facts (cheap scan/sample already in inspector)
  loader verifies blob signature (HMAC over canonical IR)
  JIT (LLVM ORC) lowers IR with: native target features,
     measured fact buckets -> unroll/tile/vector-width/
     compact-vs-dense/prefetch-distance choices
  compiled body cached keyed by fact-signature hash
subsequent invocations: dispatch by current fact signature
  (signature match -> cached body; mismatch -> AOT body now,
   re-specialise in background for next time)
any failure (bad signature, JIT unavailable, fact drift):
  AOT body - performance loss only, never correctness loss
```

### 3.3 Worked example

A stencil triad shipped in a portable binary: AOT body is
SSE2/NEON-baseline code. On an AVX-512 machine with n=16M and
streaming accesses, first call samples trip+alignment, JIT
emits 512-bit NT-store body, caches it; later calls run it
directly. Same binary on a phone: NEON body. Same binary on
a machine where the array turns out 99% zero (density fact):
JIT emits compacted-list body (Plan E's executor, but as
*generated code* rather than interpreter loop). One binary,
three specialised bodies, zero source changes, AOT fallback
throughout.

## 4. Benefit estimation (method)

Benefit = oracle-best-body vs single-AOT-body, minus
amortised first-call JIT cost. From measurements already taken
in this project (methods in INTEGRATION_PLANS §0):

- Parallel/vector-width dispatch oracle (GUARD Exp1): ≤1.31×.
- Target-width term (x86 baseline SSE2 → AVX2 measured
  instruction counts 1.38→0.47/elem dense): up to ~2–3×
  instruction-count reduction on portable x86 binaries —
  the term AOT-with-`-march=native`-per-machine would also
  capture, but a single shipped binary cannot.
- Density term (Plan E): 4.8× @1% density when applicable.
- Wavefront/tile term (Plan B): 2.27× on DP shapes.

These compose per-region (a region benefits from whichever
term applies), so expected geomean on mixed scientific
workloads is honestly **1.3–2.5× over portable AOT**, with
first-call JIT cost (~10–100 ms/region at LLVM ORC speeds —
must be measured) amortised when invocations ≫ 10³. **Kill
gate:** regions invoked <100× in a run must never JIT
(fact-signature counter decides; AOT body serves them).

## 5. Implementation phases

**Phase 0 — Benefit gate (1 wk).** Measure LLVM ORC JIT
compile time for a representative loop IR (target: <50 ms)
and cache-hit dispatch overhead. Kill if JIT cost cannot
amortise at plausible invocation counts for target workloads.

**Phase 1 — Stub + cache skeleton (2–3 wks).** In
`experiments.cpp` host code (not yet a pass): hand-embedded IR
blob for one kernel (triad), signature verification (reuse
Stage-16 HMAC), fact sampling (trip/alignment), ORC JIT of two
variants, signature-keyed cache, AOT fallback. No linking
changes to the main runtime yet.

**Phase 2 — Pass emission (4–6 wks).** LLVM pass (sibling to
`indirect_update_pass.cpp`): select hot loops (profile/heuristic
caps), extract region IR (clone function, outline), emit signed
blob section + stub call replacing the loop when linked with
the DEFER runtime. Size budget: ≤3× binary growth on corpus.

**Phase 3 — Fact-driven specialisation (3–4 wks).** Specialiser
options keyed by measured facts: vector width by target,
density-compact body (Plan E executor as codegen template),
prefetch distance, tile size (Plan B tile as codegen choice).
Reuse B/D/E inspectors for fact measurement — DEFER is their
fourth consumer, not a fifth scan.

**Phase 4 — Evaluation.** Workloads: triad sweep (target term),
sparse-field loop (density term), DP (tile term) on ARM64
native; x86-64 via cross-compile + Rosetta *instruction*
counts only (no timing claim). Metrics: first-call latency,
steady-state vs AOT, vs `-march=native` AOT ceiling (the
honest comparator DEFER must approach), fallback correctness.

## 6. Test suite

- **Correctness:** JIT body bitwise vs AOT body on corpus
  (integer/exact) and bound-equal for FP (deferring to
  SEG-CERT semantics where applicable); signature mismatch,
  corrupted blob, JIT-disabled env ⇒ AOT fallback, results
  identical.
- **Fact-signature safety:** facts drift mid-run (density
  crosses bucket) ⇒ dispatch falls back then re-specialises;
  adversarial fact claims cannot select a body whose
  preconditions the *current* invocation doesn't meet
  (signature is measured, not asserted).
- **Cache correctness:** signature-keyed cache never returns a
  body compiled for different facts; generation stamps on
  underlying data (reuse lease generations).
- **Security tests:** tampered blob rejected by HMAC verify;
  W^X respected (JIT pages RX after emission); unsigned blobs
  refused when signing required.
- **Performance gates:** steady-state ≥90% of `-march=native`
  AOT ceiling on target-term workload; first-call JIT <50 ms;
  invocation-count gate (no JIT below threshold) verified by
  counter test; binary size ≤3× on corpus.
- **Platform:** ARM64 native end-to-end; Linux VM (stub/JIT
  via LLVM availability); x86-64 compile-only audit.

## 7. Prior-art audit

| Prior art | Overlap | DEFER delta |
|---|---|---|
| Hallou '17 runtime binary vectorisation | Runtime re-optimisation for actual SIMD target | Starts from *faithful compiler IR*, not lifted machine code; fact-signature caching; AOT fallback in same binary |
| Hildenbrand '19 / Majlesi-Kupaei '21 runtime binary rewriting | Runtime IR + rewrite + specialise | Compiler-emitted (not lifted) IR; signed blobs; measured-fact specialisation options beyond rewrite |
| Wang '15 dynamic-language JIT | Deferred compilation/specialisation | AOT-first hybrid for static C/C++: JIT is an optimisation layer over a complete AOT binary, not the execution model |
| Xu et al. runtime specialization (SpMV) | Runtime-structure-based code specialisation | General loops + target features, signature-keyed cache, signed IR |
| Fat LTO objects / `-fembed-bitcode` | IR preserved in binary | Those preserve IR for *link-time* optimisation; DEFER lowers at *run time* with runtime facts — different consumer and timing |
| PGO/BOLT | Profile-directed reoptimisation | BOLT rewrites offline from stripped binary+profile; DEFER needs no profile file and keeps AOT body |

**Verdict: medium-high differentiation as a combination**, with the
honest caveat that every ingredient exists. The unoccupied
point is precisely: *signed, faithful, hot-region IR inside an
AOT binary, lowered at first use under measured facts, with
AOT fallback* — themes 1, 3, 4, 5 composed. Main risks are
JIT compile latency (Phase-0 gate), binary size, and security
review burden (mitigated by existing producer signing).

## 8. Interactions with plans A–E

- **× GUARD (subsumes partially):** DEFER's fact-signature
  dispatch generalises GUARD's guard dispatch (guards choose
  among precompiled bodies; DEFER compiles the body for the
  measured facts). If DEFER lands, GUARD shrinks to the
  no-JIT fallback policy. Negative interaction: both must not
  transform the same loop (pass-level exclusion list).
- **× DISTANCE (synergy):** tile size becomes a JIT choice
  conditioned on measured frontier widths; B's inspector
  provides the facts. GPU remains out of scope for DEFER v1.
- **× SEG-CERT (composition rule needed):** JIT bodies are
  subject to the same association rules — certified regions
  restrict JIT options to bound-preserving transforms, and
  the certificate records body provenance (AOT vs JIT-hash).
  Bitwise claims must name the body.
- **× STREAMPAIR/DENSITY (consumers):** both become JIT
  specialisation options rather than executor modes (density
  bucket → compact body; pairing → pipelined body). Their
  inspectors are reused unchanged.
- **× existing leases:** none at runtime in v1 (DEFER stub is
  self-contained); signature verification reuses Stage-16
  HMAC infrastructure. Long-term, DEFER bodies could be
  submitted through backends like any other kernel.
