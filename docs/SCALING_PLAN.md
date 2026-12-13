# Scaling Plan — from research prototype to full compiler

Baseline: Stage 17 + Focus-6 (see `FEATURE_SUMMARY.md`).
Principle: every phase ends with a measurable gate; phases are
ordered so each one de-risks the next. Effort in weeks for one
developer; hardware-dependent items flagged.

---

## S0. Pipeline integration (make recognition survive -O2)

**Status (2026-12-12): DONE for indirect family.** EP callback
registered (scalar-optimizer-last); standalone path unchanged.
Parity measured by `scripts/o2_parity.sh`: indirect family
17/17 emitted at -O2 (with unroll duplication, regions x2-x9);
wavefront recognizer 0/4 at -O2 (loop unrolling destroys the
stencil shapes - documented limitation; wavefront detection
remains standalone-mode). Overall O2 emission 81% (18/22).
Next: dedup regions by (function,hash) under unrolling.

**Goal:** passes run inside the standard optimisation pipeline
and recognise patterns after upstream transforms.

- Register both passes with `PassBuilder` callbacks
  (`OptimizerLastEP` / after-vectorization) in
  `compiler/indirect_update_pass.cpp` and MLIR pass registration;
  keep the standalone `-passes=indirect-update` path for tests.
- Canonical documented pipeline: mem2reg → sccp → simplifycfg →
  instcombine → loop-simplify → licm → bounded loop-unroll →
  gvn → **semantic-leases** → loop-vectorize. MLIR: canonicalize +
  affine/scf simplification before the pass.
- **-O2 parity corpus** (`compiler/tests/o2/`): every existing
  positive case compiled at -O2/-O3 must emit equivalent
  contracts. This corpus *is* the phase gate.
- Exit gate: ≥90% of -O0 positive corpus recognised at -O2;
  contract differences documented per case (not hidden).

## S1. Multi-TU driver v2

**Goal:** `semantic-leases-clang` handles real programs.

- Compile each TU to IR, `llvm-link` into one module, run pass
  once, link runtime + embedded metadata.
- Forward `-I`/`-D` to IR generation (fix documented v1 limit);
  response-file support; `-o` output handling for exe + shared lib.
- Exit gate: a 3-TU demo program (with a header-defined kernel)
  builds and runs certified through the wrapper; single-TU path
  regression-tested unchanged.

## S2. ABI and format freeze

**Goal:** stability guarantees users can build on.

- Freeze `semantic_leases_c.h` v1 (additive-only changes after).
- Certificate format versioning policy: certv3 is current;
  define bump rules (append-only fields, validator accepts
  current + previous major).
- Runtime negotiation: contract schemaVersion checked at load;
  mismatch => legacy sequential execution (never failure).
- Exit gate: freeze document + compatibility tests
  (old contract → new runtime and vice versa).

## S3. Overhead reduction (validation tax → ≤2% end-to-end)

**Goal:** close the measured +10% validation / ~3–4% e2e tax
(`PERFORMANCE_ANALYSIS.md` §1).

- Fuse validator re-derivation into one pass where structures
  allow (bounds+span+distinct+coverage already share scans;
  distance/FP checks are the remainders).
- Adaptive budgets: inspector effort scaled by window size and
  measured benefit (skip full scans below profitability
  thresholds already partly present via sampled evidence).
- Add `--coverage-report` mode: % of dynamic iterations in each
  permission class — the headline scaling metric.
- Exit gate: ≤2% e2e overhead vs plain -O2 execution of the same
  kernels at window 4096; coverage report published per corpus.

## S4. Coverage expansion (per family, corpus-gated)

Order by expected real-code prevalence:
1. **FP recognition** (F2.4): `fadd` RMW patterns emit
   relaxed-FP contracts → SEG-CERT executor reachable from
   real code. Status 2026-12-13: float/double array+constant
   deltas exact (`fp_indirect_add`, `fp_gather_double`,
   `fp_const`); work-shaped/cast/sub/mul/overwrite FP shapes
   measured and refused (see FULL_COMPILER_PLAN P3.1).
   MLIR-side FP recognizer done 2026-12-13 (LLVM 18 + 20 green).
2. **Stencil generality**: distance vectors beyond ±1 cells
   (general affine offsets), dynamic-width flattened form.
3. **MLIR linalg/tensor patterns** (F3.6).
4. **Container-indirect forms**: documented refusals shrink
   only where evidence can be made exact (never by assertion).
Each family: corpus first (positive + negative + -O2 parity),
then recognizer, then runtime smoke. Exit gate per family:
corpus green + no new false-positive emissions (runtime
disproof rate measured and reported).

**Status (2026-12-13):** S4 stencil generality increments done —
1-D uniform strides (any coefficient ≥1) and 2-D strided columns
(uniform inner coefficient B>1 with exact `A = B·trip` tiling and
trip-count width claims; corpus `wavefront_strided1d`,
`wavefront_strided2d`); flattened-dynamic emission confirmed
working via the dynamic detector (`wavefront_dynflat`); residual
bounds widened in stages — ±8 cells (`wavefront_wide2d`), then
rows to ±32 unconditionally (rows never wrap) and columns
beyond ±8 only with a margin proof that the inner start/trip
keep every access column inside `[0,width)` (no row-edge wrap;
corpora `wavefront_huge2d`, `wavefront_dyn_huge`, negative
`wavefront_huge_nomargin`). Note: runtime verification covers
bounds/distinctness/level arithmetic for the executor's
delta-application model; it cannot see stencil read offsets,
so decomposition exactness is recognizer-side. MLIR
`linalg.generic` recognizer done (single
parallel iterator; body pattern matched directly; corpus
`linalg_indirect.mlir`; LLVM 18 + 20 suites green).
Container-indirect forms assessed (2026-12-13): field-pointer,
fixed member-array, and `std::vector` operator[] forms stay
refused — bases resolve to the container root and the schema has
no base-offset/field binding, so evidence cannot be made exact;
negative corpus `container_field_ptr`, `container_member_array`,
`container_vector_op`. One pre-existing false naming emission
fixed: bases loaded out of struct field slots (distinct-container
case, corpus `container_two_fields`) were emitted under the
container names; `baseChainIsExact` now refuses field-slot
address chains while preserving argument-slot naming (OpenMP
outlined arguments, `**` parameters). Remaining: dynamic-path
column widening (needs a wrap proof against the symbolic
runtime width).
**Status (2026-12-12): S1 DONE** (multi-TU driver v2: llvm-link
bitcode flow, -I/-D forwarding incl. separate form, runtime
archive linking; demo/multi_tu verified end-to-end).
**S2 DONE** (schemaVersion negotiation at load; stage5 tests).
**S3 PARTIAL** (sector fusion neutral; `--coverage-report`
exists; ≤2% tax gate NOT met - measured ~10% validation tax
stands, recorded in PERFORMANCE_ANALYSIS.md).
**S6 DONE** (kid-scoped key rotation, unknown-kid fail-closed,
pass↔runtime verified end-to-end).
**S7 PARTIAL** (`scripts/package_release.sh` produces checksummed
tarball + fresh-extract verify; Homebrew/docs/editor pending).
Remaining: S5 PC merge + native x86 run + hosted CI execution;
S8 evidence hardening (mechanised semantics, gem5 studies,
10^6 mutation tier).

## S5. Platform completion

- **PC merge**: apply `pc_transfer/` on Windows preserving
  NVPTX-only files (`MANIFEST.md` checklist); build + gate +
  `nvptx_tests` on the Nvidia machine; x86_64 native run
  (first non-VM x86 evidence).
- **CI execution**: push to a remote; macOS + Linux (x86_64 +
  ARM64) matrix incl. `make campaign` nightly tier.
- Exit gate: hosted CI green on both OSes; NVPTX suite green
  on hardware (claimed only then).

## S6. Trust infrastructure

- Signing hardening (F5.4): `kid` fields, key rotation,
  driver-wrapper signing, unknown-kid fail-closed.
- Cache/invalidation policy document for RegionCache +
  specialisation caches (Plan G precursor).
- Threat model: forged contracts/descriptors degrade to
  performance loss only (already invariant-tested; write it up).
- Exit gate: rotation test (old kid still verifies, unknown
  kid rejected) in stage5 suite.

## S7. Ecosystem and packaging

- Release artefacts: versioned tarballs + checksums, Homebrew
  formula, signed macOS build (notarisation if distributed).
- Documentation set: contract language reference, migration
  guide (plain clang → semantic-leases-clang), editor
  diagnostics from pass remarks.
- Real-kernel example suite grown from `--real-kernels`
  patterns into standalone programs with measured baselines.
- Exit gate: fresh-machine install from artefacts only,
  demo program builds+runs certified.

## S8. Evidence hardening (research-grade)

- Mechanised executor semantics (F5.1: Coq/Lean/CBMC harness on
  lease lifecycle) before safety claims in anger.
- gem5 studies for hardware claims (Plans H/K/O Phase 0s).
- Mutation fuzz at 10^6 tier in nightly (currently 5k in gate).
- Exit gate: proof artifacts in repo + CI runs the checker.

## Sequencing and risks

S0 → S1 → S2 → S3 in that order (each unblocks the next's
measurements). S4 families proceed independently after S0.
S5 can run in parallel on PC hardware. S6 before any public
release; S7 after S5; S8 continuous.

Top risks: (1) -O2 recognition collapse (S0 gate catches it
early - if <50% parity, pipeline placement must be redesigned
around earlier insertion with re-recognition after vectorize);
(2) coverage stays synthetic (S4 corpus must use real-world
kernels, not only patterns we invented); (3) validation tax
does not shrink below user tolerance (S3 gate; if missed,
ship with sampled-evidence default at small windows).
