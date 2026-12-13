# Plan G — Living Binaries: Whole-Program Semantic Manifests with Deferred, Persistent Specialisation

Standalone plan. Deliberately **broad** (whole-program
infrastructure, not a pattern): the binary carries a signed
semantic manifest and embedded IR, is lowered/specialised
deferredly at first use under measured facts, and accumulates
verified specialisations across runs in a signed cache.
Companions: `docs/SEMANTIC_HINTS_SURVEY.md` (§9 loss taxonomy),
`PLAN_F_DEFER.md` (hot-region precursor — this plan generalises
it from regions to the whole program and adds persistence),
`docs/INTEGRATION_PLANS.md` (benefit measurements reused below).

---

## 1. Concept in detail

### 1.1 The observation

Every prior plan in this series preserves *some* compiler
knowledge for *some* pattern through *some* carrier. The
generalised question is architectural: **why does a binary
contain only code?** A native binary today is the fixed point
of compilation — one target, one set of parameter guesses,
all analysis facts discarded. Managed runtimes (JVM, .NET,
Android ART) never accepted that fixed point: they ship
portable code, compile at install/first-run, cache compiled
artifacts across runs, and re-specialise as profiles evolve.
Native binaries could have the same lifecycle without giving
up AOT startup, determinism, or compatibility — if the binary
carries, next to its AOT code, the two things a deferred
compiler needs: **faithful IR** and **semantic facts**.

### 1.2 The three artefacts

1. **AOT code (unchanged).** The complete, correct, portable
   binary. Runs anywhere, immediately, with no JIT, no cache,
   no trust cold-start. This is the fallback for everything.
2. **Semantic manifest** (new ELF section, e.g.
   `.semantic.manifest`, signed): per-function/per-region
   facts the compiler's analyses already computed —
   read/write effect summaries over abstract regions, purity,
   footprint/span classes, dependence/distance claims,
   numeric contracts, density/pairing hints, hotness class.
   Existing Semantic Leases contracts are a *subset* of this
   manifest (one pattern family's entries); the manifest
   generalises the carrier to whole-program, standard-schema
   form consumable by loader, runtime, OS interface, debugger,
   and future hardware — one schema, many consumers (§1.4).
3. **Embedded IR for the hot closure** (signed): LLVM IR (or
   MLIR subset) for functions the compiler/profile marks hot,
   size-capped. Not whole-program bitcode (fat-LTO precedent
   proves embedding works mechanically; selection is the
   contribution — only what deferred lowering can profit from).

Plus a fourth, runtime-produced artefact:

4. **Specialisation cache** (separate signed file, e.g.
   `<binary>.semcache`, *not* written into the binary image):
   compiled bodies keyed by `(binary-hash, fact-signature)`,
   with the signatures' measured facts recorded. Persisted
   across runs, invalidated by binary hash or fact drift,
   shareable across machines with identical signatures
   (portable specialisations travel; target-specific ones are
   keyed by target triple+features). Updated opportunistically
   in background; verified on load (signature + fact recheck
   for correctness-bearing entries).

### 1.5 Lifecycle

```
compile:  AOT code + manifest + hot IR (signed) ─► binary
install/first-run:
  loader: verify signatures; place pages per manifest
          (streaming regions → huge-page aligned arenas,
           hot code sections → contiguous layout)
  runtime: execute AOT; stubs sample invocation facts
           (trip/density/span/target features)
  background: JIT hot closure under measured facts →
           specialisation cache (signed, keyed)
steady state:
  dispatch by fact signature → cached native bodies
  fact drift → AOT body now, re-specialise in background
  cache persists → next run starts specialised (the "living"
  part: the binary's *effective* performance improves over
  its deployed lifetime and follows workload phase changes)
update: new binary hash invalidates cache atomically;
  cache file is advisory - deletion/corruption = AOT speed,
  never incorrectness (signatures mandatory when cache loads)
```

### 1.6 Consumers of the manifest (why whole-program pays)

| Consumer | Manifest use | Existing-plan analogue |
|---|---|---|
| Executor (leases) | Verify distance/segment/fensity contracts from one schema | B/D/E contracts become manifest entries |
| Loader/OS interface | Page placement, huge pages, `madvise` class per region | (new) |
| Deferred JIT | Lower hot IR specialised by measured facts | Plan F, generalised |
| Scheduler | Parallelism/effect summaries for task partitioning | (new) |
| Debugger/profiler | Semantic facts survive strip (opt-in section) | DWARF niche |
| Future hardware | Hint buffer descriptors (VERITAS-style) read same schema | (future) |

The manifest is the *standardisation* contribution: today each
consumer needs a bespoke sidecar (contracts JSON, PGO files,
BOLT relocations, DWARF). One signed, versioned, whole-program
schema emitted once by the compiler serves all of them.

## 2. Benefit estimation (method, from measurements already taken)

Benefit decomposes by consumer; each term was measured in this
project's experiments (methods in `docs/INTEGRATION_PLANS.md` §0 and
plan appendices), so the estimate is a composition, not a guess:

- **Target specialisation** (portable AOT → native): x86 dense
  instruction counts SSE2→AVX2 measured 1.38→0.47/elem
  (up to ~2–3× instruction reduction ceiling); ARM same-target
  term is smaller (NEON baseline already native).
- **Fact specialisation**: density-compact 4.8× @1% density;
  tiled wavefront 2.27× @4096² DP; SEG-CERT adaptive 1.5× vs
  uniform-high-precision at equal bound — each applies only
  to regions exhibiting the fact, hence per-workload.
- **Placement**: huge-page/TLB and layout terms unmeasured on
  M4 (no perf-counter access in this environment); Phase-1
  measures with >TLB working sets before claiming.
- **Persistence**: converts first-run JIT cost into a one-time
  per-(binary,signature) cost across the binary's deployed
  lifetime — the amortisation the hot-region-only version
  lacked. Honest range: **1.2–3× over portable AOT on mixed
  scientific workloads**, workload-dependent, with the
  `-march=native` AOT build as the ceiling comparator.

Kill gates: JIT compile >100 ms/region without >10³ amortising
invocations; manifest+IR size >3× binary on corpus; cache-hit
dispatch overhead >1% steady-state.

## 3. Implementation phases

**Phase 0 — Schema + emitter prototype (3–4 wks).** Manifest
schema v1 (JSON-canonical, extending contract v2 fields):
per-function effects summary (from LLVM MemorySSA/AA simplified
to region classes), purity flag, footprint class, plus existing
leases contracts verbatim as region entries. Emitter: sibling
pass in `compiler/` reusing analyses; HMAC signing (existing);
ELF section emission via `llvm::object` support already used
for embedded records. Consumers in Phase 0: *reader + validator
only* (round-trip tests, tamper rejection).

**Phase 1 — Two manifest consumers (4 wks).** (a) Executor reads
leases contracts *from the manifest* instead of sidecar JSON
(backward-compatible dual-read; existing gate must stay green).
(b) Loader placement demo: runtime maps streaming-classified
arenas huge-page-aligned (`MAP_HUGETLB`/alignment) and measures
TLB-sensitive workload before/after. This proves the manifest
is useful even with zero JIT.

**Phase 2 — Deferred lowering (Plan F generalised) (6–8 wks).**
Hot-closure IR embedding with size caps; stub dispatch;
fact-signature JIT cache (in-memory first); background
specialisation. Reuse Plan F design; whole-program selection
heuristic = profile-guided hot closure ≤ size budget.

**Phase 3 — Persistence (3–4 wks).** Signed on-disk cache:
write-through on specialisation, verify-on-load, atomic
invalidation by binary hash, opportunistic background update,
cache-size caps and eviction. Multi-run benchmark protocol:
run 1 (AOT+JIT), run 2+ (cache hit) — report all three numbers
always (never quote warm-cache as the headline without cold).

**Phase 4 — Evaluation + standardisation draft.** Corpus:
triad (target term), sparse-field loop (density), DP
(wavefront), FP scatter (SEG-CERT) in *one* binary exercising
all consumers simultaneously — the composition test. Write-up
as infrastructure paper: schema, lifecycle, security model,
measured composition effects (including negative interactions
from INTEGRATION_PLANS §8, now within one binary).

## 4. Test suite

- **Manifest correctness:** round-trip emit→parse→validate for
  corpus; tampered section/signature rejected; version skew
  (old cache vs new binary hash) invalidates atomically;
  malformed manifest ⇒ AOT-only operation, results correct.
- **Equivalence:** every specialised body bitwise (integer) or
  bound-equal (FP, per SEG-CERT rules) vs AOT body on corpus;
  randomized differential fuzz over fact signatures (drift,
  adversarial facts) — output always equals AOT sequential
  oracle.
- **Fallback matrix:** delete cache, corrupt cache, disable JIT,
  strip manifest, old loader — binary must still run correctly
  at AOT speed in all cases (compatibility tests).
- **Security:** unsigned/tampered IR blobs and cache entries
  refused; W^X on JIT pages; cache load verifies signatures
  before mapping executable; fact claims re-measured, never
  trusted from cache metadata alone for correctness bodies.
- **Performance gates:** cold/warm/steady-state reported
  separately; steady-state ≥90% of `-march=native` AOT ceiling
  on target-term workload; dispatch overhead <1%; binary+cache
  size budgets asserted on corpus; `make gate` + Linux VM run
  (JIT via LLVM available there) green.

## 5. Prior-art audit (scoop-hunt performed)

| Prior art | Overlap | Living-binary delta |
|---|---|---|
| BinRec (EuroSys '20) | Dynamic binary lifting + recompilation | Recovers IR *from machine code* lossily; Living Binaries embed *faithful compiler IR* + AOT fallback, no lifting needed |
| ShareJIT (PACMPL '18) | JIT code-cache sharing across processes | Managed-language cache sharing; Living adds cross-run persistence tied to native binary hash + fact signatures, signed |
| Android ART / .NET R2R+ tiered JIT | Install/first-run AOT compilation of portable code | Managed ecosystems; Living is for native C/C++ with manifest-driven selection + AOT binary always present |
| Fat LTO objects / `-fembed-bitcode` | IR embedded in object files | For link-time optimisation by the same toolchain; Living's consumer is the *runtime/loader* with measured facts |
| BOLT | Post-link binary reoptimisation from profile | Offline rewriting of stripped binary; Living preserves semantics at compile time, no stripping loss |
| DWARF / ELF notes | Metadata sections in binaries | Debug/feature-oriented; no whole-program semantic effect/footprint/numeric schema for runtime consumers |
| Smalltalk-family images | Whole-program persistent image | Development-environment persistence (objects+code), not optimisation specialisation of native binaries |
| Hallou/Hildenbrand runtime binary optimisation | Runtime re-optimisation on target | Recover from binary; Living starts from compiler IR + manifest, signed, persistent |

**Verdict: medium-high differentiation for the composition.** No
searched prior art combines (whole-program semantic manifest as
a standard signed section) × (embedded faithful hot IR) ×
(deferred fact-driven lowering with AOT fallback) × (persistent
signed specialisation cache across runs) for native binaries.
Each ingredient exists; the lifecycle as a whole does not.
Main risks are adoption-shaped, not technical: schema versioning,
signing key management, cache trust on shared machines, and
binary-size politics — all addressable, all must be in the paper.

## 6. Interactions with plans A–F

- **Subsumes carriers of A–E:** leases contracts, distance
  contracts, density facts, pairing hints become manifest
  entries; GUARD dispatch becomes one consumer mode among
  several (manifest-fed guards when JIT unavailable).
- **F (DEFER) is Phase 2 of this plan** — F remains the
  hot-region-only stepping stone if whole-program proves
  too ambitious for one thesis chapter.
- **Negative-interaction guard:** manifest emission must not
  duplicate per-plan scans at runtime (one fused inspector,
  INTEGRATION_PLANS §8) and JIT bodies under SEG-CERT contracts
  obey bound-preserving restrictions (Plan F §8 rule).
- **Existing leases executor** is consumer (a) and regression
  baseline: dual-read period, then manifest-primary once gate
  suites pass on both paths.
