# GUARD — Preserving Compiler Knowledge In-Band as Self-Checking Loop Versions

Status: proposal + implementation plan (no code yet). Date: 2026-12-12.
Baseline: Semantic Leases Stage 17 / `semantic-leases-v5_16` (`HANDOFF.md`).
Companions: `SEMANTIC_HINTS_SURVEY.md` (mechanism taxonomy, §9 loss
analysis), `SEG_CERT_PROPOSAL.md`, `DISTANCE_PROPOSAL.md` — all three
are *out-of-band* mechanisms. This proposal is the in-band counterpart.

---

## 1. The distinction this proposal exploits

"Preserving compiler knowledge in the binary" can be done through
several carriers. Existing systems (including this codebase) use
**out-of-band** carriers: knowledge as *data* stored beside the code
(sidecar sections, DIGs, PTE bits), later read by a checker, a
runtime, or new hardware. GUARD uses an **in-band** carrier:
knowledge as *executable control flow* — guard branches and cloned,
specialised loop bodies. The facts the compiler proved or estimated
become checks the binary performs on itself, gating bodies whose
legality/profitability depends on those facts. No sidecar to parse,
no checker to trust, no new hardware: the branch predictor, fetcher
and cache hierarchy consume the structure implicitly, on today's
ARM64 and x86-64 parts.

| Carrier | Knowledge stored as | Consumer | New HW? | Trust problem |
|---|---|---|---|---|
| Sidecar records + runtime checker (Semantic Leases today) | Contract JSON/binary records | Runtime executor | No | Records can lie -> checker re-derives |
| Hint instructions (VERITAS sketch) | NOP-space instruction immediates | Proposed core logic | Yes | Malicious hints -> bounded-damage design |
| Page-table spare bits (Themis, Trail) | PTE fields | Prefetcher/TLB | No (uses spare bits) | OS-mediated writes |
| DIG in binary (Prodigy) | Data-indirection graph | Prefetcher HW | Adjacent HW | Asserted, unchecked |
| **GUARD (this proposal)** | **Guard branches + cloned bodies in the instruction stream** | **Existing predictor/fetch/cache + the checks themselves** | **No** | **None: checks are code; a false guard just selects the safe body** |

## 2. What compiler knowledge is preserved, and where it is lost today

LLVM's middle end routinely *computes* facts and then discards them
after acting on them (survey §9.1):

- **Legality facts:** LoopAccessAnalysis no-alias sets, runtime-check
  predicates it generated for the vectoriser (the checks survive;
  *which* discharges were proved statically vs assumed does not).
- **Profitability facts:** trip-count estimates (SCEV), footprint/
  stride/access-pattern classification (LoopAccessAnalysis), reuse
  and dead-store liveness (MemorySSA), alignment guarantees,
  BlockFrequencyInfo regime (hot/cold, streaming vs reused).
- **Transform decisions:** why this unroll factor, this vector width,
  this tile size was chosen for *these* parameters — baked into one
  body, optimal only for the parameters the cost model imagined.

Today a loop is compiled either (a) scalar because a fact could not
be proved, or (b) with the single body the cost model picked for
expected parameters. GUARD preserves the facts as guards: at each
invocation the binary evaluates the cheap scalar predicates
(trip count, buffer sizes, pointer alignment/disjointness ranges)
and dispatches to the specialised body those facts license. Facts
are *recomputed from arguments in ~10 instructions*, not scanned
from data, so guard overhead is per-invocation, not per-element.

## 3. Example (the transform in one picture)

```llvm
; source loop: streaming stencil-ish / triad with indirect-or-dense stores
for (i...) out[i] = a[i] * s + b[i];        ; a,b,out: pointers, n: trip

guard alignment:  (a|b|out) % 64 == 0      ─┐
guard trip:       n >= 4096                 ├─► BODY 1: AVX/NEON wide +
guard noalias:    ranges disjoint           │    non-temporal stores,
guard out is write-only in nest (static)    ┘    software-pipelined

guard trip:       n >= 64                   ──► BODY 2: vectorised,
                                              normal stores, unroll×4
else                                       ──► BODY 3: original scalar
```

The guard predicates are exactly the facts LLVM's analyses produced
(`LoopAccessInfo::getRuntimePointerChecking`, SCEV trip bounds,
alignment from `Attrs`/assumptions, MemorySSA liveness) — today used
once and thrown away; here preserved as the dispatch structure.
Static facts (write-only output, stride-1) are not rechecked: they
gate *entry into the versioned region at compile time* and are
recorded only implicitly by which bodies exist.

## 4. Prior-art positioning

| Prior work | Relationship |
|---|---|
| LLVM LoopVersioning / LoopVectorize runtime checks | Versions for *legality of vectorisation* (alias + trip), one fast body. GUARD versions for *schedule selection* (streaming vs reuse, tile size, unroll, prefetch distance) using profitability facts, multi-way dispatch. Differentiation must be demonstrated, not asserted - see kill criteria. |
| Runtime multi-versioning + memoised speculative loop optimiser ('20) | Learns/fingerprints parameters over repeated invocations, specialises for parallelisation. GUARD is static: no learning, no memoisation table, predicates are compiler-derived scalar facts evaluated per invocation. |
| GCC/Clang function multi-versioning (target clones/IFUNC) | Dispatches by CPU features at load/first-call. GUARD dispatches per-invocation by *data* facts (sizes, trip, alignment, ranges) - a different axis, in-loop rather than in-linker. |
| Speculative parallelisation runtimes | Speculate on independence, roll back on violation. GUARD guards are cheap scalar predicates, no rollback/undo machinery, no speculation. |
| BOLT / layout optimisers | Knowledge as *placement* (hot/cold pages). Complementary carrier; GUARD bodies additionally benefit from layout (each version's hot path fall-through). |

Honest risk (from `SEMANTIC_HINTS_SURVEY.md` §9): in-band guards are
*also* what a good cost model already spends internal effort on. The
research claim must be empirical: preserved-fact dispatch beats
single-body compilation across the parameter spread real loops see
(trip counts and sizes vary by orders of magnitude between calls in
scientific codes - one compiled body cannot be right for all).

## 5. Implementation plan (LLVM pass, demonstrator-first)

### Phase 0 — Corpus + measurement harness (1 week)
- Kernels where optimal body varies with invocation parameters:
  (a) triad/stencil with `n ∈ {64 … 16M}` and write-only output
  (NT-store body wins large, loses small); (b) indirect-update loop
  (this codebase's pattern) with output-size varying (normal vs
  cache-blocked-by-span bodies); (c) short-trip loops (scalar vs
  vectorised crossover). Oracle: best-body-per-parameter measured
  offline. Checkpoint `_guard_checkpoints/pre_phase1/`.

### Phase 1 — Hand-guarded demonstrator (2 weeks, no pass)
- Hand-write multi-version bodies for kernel (a) in C++ with
  `__builtin_assume_aligned`, NT-store intrinsics (ARM `stnt1`/x86
  `vmovntps` behind arch ifdefs), guard chain from scalar args.
- Measure: guard overhead (instr/invocation via disassembly),
  selection accuracy vs offline oracle, speedup vs best single body
  compiled `-O3` across the parameter sweep, on M4 (ARM) and
  x86-64 via cross-compile counts (no x86 timing claim without HW).
**Exit:** guard version ≥ best single body at every swept parameter
(within noise), and ≥1.3× geomean over single-body across sweep.
If not, stop here — the pass would preserve knowledge nobody needs.

### Phase 2 — LLVM pass (4–6 weeks)
File: new pass in `compiler/` alongside `indirect_update_pass.cpp`
(same plugin, second transform), registered after LoopVectorize
decisions are known (`createLoopAccessAnalysis` reuse inside pass).
- [ ] Recognise loops with: stride-1 or indirect stores, write-only
  or streaming-classified accesses (MemorySSA liveness + LAA
  access groups), scalar trip/size/alignment predicates available
  from SCEV/`ValueTracking`.
- [ ] Build guard structure from LAA runtime-check predicates where
  present (reuse, don't reinvent): pointer-range checks, alignment
  checks (`% 16/% 64`), trip thresholds from BFI/SCEV regions.
- [ ] Clone loop bodies per version with baked parameters: unroll
  factor, NT-store formation (via `llvm.memset`/NT intrinsics or
  store flags `!nontemporal`), prefetch intrinsics with distance,
  tile size for indirect-store blocking. Fallback = original loop.
- [ ] Emit `opt` remarks listing facts preserved (auditability:
  each guard cites the analysis that produced it).
**Exit:** corpus kernels compile unmodified through the pass;
disassembly shows guard dispatch; results bitwise-equal to scalar
oracle (NT/eligible bodies are value-preserving by construction;
any reassociating body only under existing relaxed contracts).

### Phase 3 — Integration + evaluation (3 weeks)
- `--guard` experiment mode in `experiments.cpp` (or a standalone
  driver script): parameter sweeps (n, alignment offset, aliasing
  vs disjoint buffers, output size) reporting chosen body, guard
  cost, time vs single-body `-O2/-O3`, vs hand-written Phase-1.
- Compare against LLVM's own LoopVersioning output on the same
  loops (diff of guard sets: legality-only vs schedule facts).
**Pre-registered criteria:** (a) never slower than 0.9× of best
single body at any swept point (guard overhead bounded);
(b) ≥1.3× geomean over single-body `-O3` across parameter-varying
sweep; (c) version-selection matches offline oracle in ≥90% of
cases; (d) code-size growth ≤3× for transformed loops, reported.

### Phase 4 — Optional extensions
- Indirect-loop span guards via *allocation-size* bounds (no index
  scan): block-by-span body gated on `out_size ≤ L2`.
- MLIR affine-dialect version (guards as `scf.if` structure survive
  lowering naturally — MLIR may be the cheaper implementation path;
  decide at Phase-2 start by prototyping one kernel in each).
- Interaction with BOLT layout: fall-through hot version ordering.

## 6. Risks

| Risk | Mitigation |
|---|---|
| LLVM LoopVersioning already captures most of the value | Phase-1 kill criterion; Phase-3 diff-vs-vectoriser audit |
| Code bloat / icache pressure from cloned bodies | Cap versions ≤4, hot body fall-through, report size (criterion d) |
| Guard predicates mispredict branch per invocation pattern | Guards are invocation-level, highly predictable; measure |
| NT-store bodies notoriously non-portable wins (weak on ARM) | Corpus measures streaming win on both ISAs before committing; bodies are selectable per-target |

## 7. Timeline

| Phase | Weeks | Deliverable |
|---|---|---|
| 0 Corpus | 1 | oracle best-body tables |
| 1 Hand demonstrator | 2 (3) | go/no-go measurement |
| 2 LLVM pass | 4–6 (9) | unmodified C++ → guarded versions |
| 3 Evaluation | 3 (12) | sweep CSVs vs criteria |
| 4 Optional MLIR/span guards | 4+ | only on evidence |

Target: CGO/CC workshop-to-main path (compiler transform with
empirical criteria); artifact = pass + corpus + sweep harness.

## Appendix — mechanism comparison for the proposal narrative

Preserving compiler knowledge in the binary, by carrier:
out-of-band data (sidecar/PTE/DIG — needs a reader that trusts or
checks it), hint instructions (needs new decode), placement
(BOLT — implicit, layout only), and GUARD's in-band control flow
(needs nothing — runs on shipping silicon, checks are code).
GUARD's claim is not that it is the strongest carrier in theory,
but that it is the only one deployable today on unmodified
binaries' toolchain with zero trust assumptions — and that the
facts it preserves (profitability, not just legality) are exactly
the ones current compilers compute and discard per-invocation.
