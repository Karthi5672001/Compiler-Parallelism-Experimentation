# Semantic Leases — Compiler Overview and Complete File Guide

*This file (`docs/COMPILER_FILE_GUIDE.md`) describes every tracked file in this repository: what it is, what it does, which
functions matter, and how it interacts with the rest of the system.
Companion documents: `docs/HANDOFF.md` (status/verification record),
`docs/FULL_COMPILER_PLAN.md` (milestone plan), `docs/DEMO_GALLERY.md`
(runnable example per feature), `docs/THREAT_MODEL.md` (security model),
`docs/COMPILER_ABI.md` (stability policy).*

---

> **How to read this guide:** the short path is §1–§3 (overview, graph, map) plus `docs/DEMO_GALLERY.md` for runnable examples. The complete path is every section in order. Deep reference appendices are collapsed — click to expand.

## Contents

- [1. Overview: what this compiler is](#1-overview-what-this-compiler-is)
- [2. Interaction graph](#2-interaction-graph)
- [3. Repository map](#3-repository-map)
- [4. Root files](#4-root-files)
- [5. CI workflows (`.github/workflows/`)](#5-ci-workflows-githubworkflows)
- [6. The LLVM frontend — `compiler/indirect_update_pass.cpp` (2932 lines)](#6-the-llvm-frontend-compilerindirect_update_passcpp-2932-lines)
- [7. LLVM pass test corpora (`compiler/tests/`)](#7-llvm-pass-test-corpora-compilertests)
- [8. MLIR frontend (`mlir/`)](#8-mlir-frontend-mlir)
- [9. Runtime headers and build (`semantic-leases-v5_16/include/`, build files)](#9-runtime-headers-and-build-semantic-leases-v5_16include-build-files)
- [10. Runtime core sources (`semantic-leases-v5_16/src/`)](#10-runtime-core-sources-semantic-leases-v5_16src)
- [11. Scripts (`scripts/`)](#11-scripts-scripts)
- [12. Demos (`demo/`) and integration suites (`tests/`)](#12-demos-demo-and-integration-suites-tests)
- [13. Documentation tree (`docs/`, 64 files)](#13-documentation-tree-docs-64-files)
- [14. Export mirror and checkpoints](#14-export-mirror-and-checkpoints)
- [Appendix A — End-to-end pipeline walkthrough](#appendix-a-end-to-end-pipeline-walkthrough)
- [Appendix B — Contract schema reference](#appendix-b-contract-schema-reference)
- [Appendix C — Function inventories for the core sources](#appendix-c-function-inventories-for-the-core-sources)
- [Appendix D — Documentation and plan files, expanded](#appendix-d-documentation-and-plan-files-expanded)
- [Appendix E — Complete tracked-file index](#appendix-e-complete-tracked-file-index)
- [Appendix F — Runtime internals reference](#appendix-f-runtime-internals-reference)
- [Appendix G — Experiments catalogue, demos, and build/CI wiring](#appendix-g-experiments-catalogue-demos-and-buildci-wiring)
- [Appendix H — Worked examples and deep references](#appendix-h-worked-examples-and-deep-references)
- [Appendix I — Documentation files, expanded](#appendix-i-documentation-files-expanded)
- [Appendix J — Pass and runtime deep dives](#appendix-j-pass-and-runtime-deep-dives)
- [Appendix K — Runtime internals, deep dive](#appendix-k-runtime-internals-deep-dive)
- [Appendix L — Demos, suites, and export tree detail](#appendix-l-demos-suites-and-export-tree-detail)
- [Appendix M — Three end-to-end traces](#appendix-m-three-end-to-end-traces)
- [Appendix N — Platform/build reference and glossary](#appendix-n-platformbuild-reference-and-glossary)
- [Appendix O — Test-harness and remaining-internals detail](#appendix-o-test-harness-and-remaining-internals-detail)
- [Appendix P — Build/CI wiring, kernel inventories, data formats](#appendix-p-buildci-wiring-kernel-inventories-data-formats)
- [Appendix Q — Harnesses, tools, and remaining files in detail](#appendix-q-harnesses-tools-and-remaining-files-in-detail)
- [Appendix R — Experiments and test-suite inventories](#appendix-r-experiments-and-test-suite-inventories)
- [Appendix S — Contract schema field reference](#appendix-s-contract-schema-field-reference)
- [Appendix T — Lifecycle deep dives](#appendix-t-lifecycle-deep-dives)
- [15. Closing: how to read this tree](#15-closing-how-to-read-this-tree)

## 1. Overview: what this compiler is

Semantic Leases is a **runtime-validated execution-permission compiler**
for indirect-update loops — the scatter/gather shape
`A[index[i]] += delta[i]` that dominates sparse linear algebra,
particle methods, graph kernels, and embedding lookups, and that
conventional auto-parallelisation cannot touch because whether the
parallelisation is *legal* depends on the index data at runtime.

The system splits the problem in three:

1. **The compiler recognises shapes, not facts.** Two frontends — an
   LLVM pass plugin (`compiler/indirect_update_pass.cpp`) and an MLIR
   pass (`mlir/lib/SemanticLeasesPass.cpp`) — pattern-match loop nests
   (indirect RMW, affine-indexed forms, FP addition, wavefront
   stencils, masked updates) and emit a **contract**: a JSON document
   of *obligations* (bounds required, distinctness preferred,
   aliasing policy, reduction semantics, evidence budgets), never of
   proved facts it cannot prove. Where evidence cannot be made exact
   (container-indirect forms, ranked destinations, FP cast gathers,
   anti-diagonal-unsafe stencils), the recognisers stay silent —
   refusal is the sound default throughout.

2. **The runtime proves facts per window, then leases permission.**
   For each window of iterations the inspector measures evidence
   (bounds, distinctness, span, coverage, level geometry), the
   validator independently re-derives it and issues a certificate,
   and the permission lattice grants a lease (`ConflictFreeParallel`,
   `AtomicParallel`, `NearMemoryStaged`, `WavefrontParallel`, …)
   only when the evidence supports it. Execution modes are chosen
   per window; anything unproven degrades to sequential. A forged or
   mutated contract can therefore only ever cause degraded
   execution, never incorrect execution (see `docs/THREAT_MODEL.md`).

3. **Backends are mechanisms, not policy.** CPU thread pools, a
   near-memory model, Metal (Apple), and NVPTX (NVIDIA, via dlopen'd
   driver API + embedded PTX JIT) execute only what leases authorise.
   Capability queries are checked against the plan before work
   starts; a lying backend is rejected fail-closed.

Around that core sit the productisation layers: a drop-in compiler
driver (`scripts/semantic-leases-clang.sh`) with ccache-style shims
from the one-command installers (`scripts/install.sh`,
`scripts/install.ps1`, Homebrew formula), an A0/A1 automation path
that dispatches eligible loops through the pipeline with no source
changes (preheader dispatch, hash-keyed embedded-contract lookup,
original loop retained as fallback), and a mechanisation ladder
(exhaustive C++ models → single-source Python spec → CBMC → Coq
delta-equivalence) that pins the safety claims.

**Qualification model in one paragraph.** A *region* is a recognised
loop. The compiler emits its *requirements* (hash-chained, optionally
HMAC-signed). At runtime, `run_v5_pipeline` slices the iteration
space into windows, inspects each window's index/delta streams,
validates an independent certificate, schedules modes by a cost
model, and issues one-shot leases. `execute_region_v5` then runs the
leased plan on a backend and retires leases only after completion.
Every stage fails closed to the plain sequential loop — the
conventional path is always available and always correct.

## 2. Interaction graph

```mermaid
flowchart TB
  subgraph SRC["User source"]
    U["C++ / MLIR kernels<br/>(loops: scatter, stencil, FP)"]
  end
  subgraph FRONT["Compile time (this repo)"]
    DRV["semantic-leases-clang driver<br/>scripts/semantic-leases-clang.sh"]
    SHIM["install.sh / install.ps1 shims<br/>+ env.sh (AUTOMATE=1)"]
    IR["clang -O0 IR gen<br/>(value names, no optnone)"]
    LINK["llvm-link"]
    LLVMP["LLVM pass plugin<br/>compiler/indirect_update_pass.cpp"]
    MLIRP["MLIR pass<br/>mlir/lib/SemanticLeasesPass.cpp"]
    OPT["opt / semantic-leases-opt"]
  end
  subgraph ART["Artefacts"]
    JSON["contract JSON sidecar<br/>(schemaVersion 2, hashed)"]
    SEML["Embedded SEML records<br/>in .sem_leases / sem_leases / sem_leas section"]
    BC["Annotated bitcode / object"]
  end
  subgraph RUN["Runtime (semantic-leases-v5_16)"]
    CTX["C API context<br/>c_api.cpp"]
    DSP["Dispatcher (A0/A1)<br/>dispatcher.cpp"]
    PIPE["Pipeline: evidence → validate<br/>→ schedule → lease<br/>pipeline.cpp · evidence.cpp · leases.cpp"]
    EXE["Executor<br/>execution.cpp"]
    MEM["Embedded metadata reader<br/>metadata.cpp"]
    FP["FP segment planner<br/>fp_segment.cpp"]
  end
  subgraph BE["Backends (mechanisms only)"]
    CPU["CPU thread pools<br/>backends.cpp"]
    NM["Near-memory model"]
    MTL["Metal adapter<br/>metal_backend.mm"]
    NVX["NVPTX adapter<br/>nvptx_backend.cpp (dlopen libcuda, embedded PTX)"]
  end
  subgraph VER["Verification"]
    FM["Formal models<br/>formal_model.cpp"]
    SPEC["lifecycle_spec.py → CBMC<br/>scripts/mechanisation/"]
    COQ["Coq DeltaEquivalence.v"]
    MUT["Mutation fuzz (nightly 10^6)"]
  end

  SHIM --> DRV
  U --> DRV
  DRV --> IR --> LINK --> OPT
  OPT --> LLVMP
  MLIRP --> OPT
  LLVMP --> JSON
  LLVMP --> SEML
  MLIRP --> JSON
  MLIRP --> SEML
  OPT --> BC
  BC --> EXE
  JSON --> CTX --> PIPE
  SEML --> MEM --> DSP --> PIPE
  PIPE --> EXE
  FP --> PIPE
  EXE --> CPU
  EXE --> NM
  EXE --> MTL
  EXE --> NVX
  FM -.pins.-> PIPE
  SPEC -.pins.-> PIPE
  COQ -.pins.-> EXE
  MUT -.pins.-> PIPE
```

Reading the graph left to right is the lifecycle of one loop:
source → driver (IR + link) → pass (recognise; emit JSON sidecar
and/or embedded SEML records; optionally insert A1 preheader
dispatch) → annotated code linked with the runtime → at run time,
evidence → certificate → lease → backend execution, with the
original loop always retained as the fail-closed fallback. The
verification subgraph does not run in production; it *pins* the
pipeline/executor semantics (lifecycle FSM equivalence, CBMC
invariants, Coq delta algebra, mutation rejection) in CI.

Key interaction contracts, file to file:

| Producer → Consumer | Artefact | Consumer code |
|---|---|---|
| LLVM pass → driver/runtime | `contract_from_llvm.json` sidecar | `load_requirements` (`leases.cpp`) |
| LLVM/MLIR pass → binary | SEML section records | `read_embedded_requirements_records` (`metadata.cpp`) |
| LLVM pass (A1) → binary | preheader call to `sl_dispatch_region_*_by_hash` + embedded record | `dispatcher.cpp` |
| Pass → runtime (FP) | `floating_point_relaxed` + width/delta kind | `fp_segment.cpp` planner, FP executor slot |
| Pass → runtime (wavefront) | `wavefront_direct` + width/min_distance | pipeline scheduler (`WavefrontParallel`), executor level engine |
| Driver → runtime archive cache | source hash of runtime TUs | `libsl-<hash>-<cxx>.a` under `$TMPDIR/semantic-leases-runtime` |
| MLIR pass → LLVM world | same JSON schema + SEML records | identical runtime path (equivalence suites pin this) |
| Spec (`lifecycle_spec.py`) → C++ model | BFS counts 144/552/0, generated FSM | `formal_model.cpp` drift gate, CBMC harness |

## 3. Repository map

588 tracked files (~163k lines including the `export_latest/` mirror
and frozen checkpoints). Canonical (non-mirror) layout:

```
compiler/                 LLVM pass plugin + its test corpora (64 files)
mlir/                     MLIR frontend: pass, opt driver, tests (51)
semantic-leases-v5_16/    Runtime: headers, sources, build, tests (37)
scripts/                  Driver, installers, plugin build, mechanisation (20)
demo/                     Runnable demos: benefit, automated, PIC, multi-TU, macOS, showcase (17)
tests/                    Cross-frontend suites: equivalence, contract-shape, end-to-end (22)
docs/                     Plans, proposals, reports, feature notes (64)
.github/workflows/        CI, full-tests, nightly mutation (3)
checkpoints/v5-v10/       Frozen single-file snapshots, stages v5–v5.10 (18)
export_latest/            Self-contained mirror tree for tarball/VM use (284)
Formula/  LICENSE  README.md  contract_from_llvm.json  export_latest.zip(+sha256)
```

`export_latest/` is a byte-for-byte mirror produced by the export
sync (canonical `compiler/` appears there as `llvm/`, the layout the
VM/release scripts historically used; `scripts/llvm_env.sh` discovers
either). `checkpoints/` holds the pre-modular single-file prototype
snapshots for provenance only — nothing builds from them.

## 4. Root files

### `README.md` (106 lines)
The project front page: what Semantic Leases is, the qualification
model in brief, build/run instructions per platform, and pointers
into `docs/`. It is the only markdown file kept at the repository
root; everything else lives under `docs/`.

### `LICENSE`
Apache-2.0 (full text). Source-build-only distribution per the
recorded 2026-12-12 decision; no binary notarisation until/if
binary distribution is explicitly decided.

### `.gitignore` (46 lines)
Excludes platform/LLVM-version-specific build artefacts (`.o`,
`.so/.dylib/.dll`, generated `.ll`), frozen checkpoint copies, and
local transfer bundles. The rationale is load-bearing: a stale
macOS `.o` silently poisons a Linux build because `make` reuses
anything that looks up-to-date. Regeneration paths are named in
the header comment.

### `.gitattributes` (3 lines)
Forces LF line endings for text files on every platform (CRLF
breaks bash under Linux/WSL2) and leaves binaries auto-detected.

### `contract_from_llvm.json` (127 lines)
The checked-in sample contract document emitted by the pass for the
demo/bootstrapping loop (mirrored to the repo root by `make gate`).
It is the canonical example of schemaVersion-2 output: region list
with requirements hashes, dependence/memory/numerical blocks, and
the plan-requirements token list the runtime validates. The
runtime's own copy lives at
`semantic-leases-v5_16/metadata/contract_from_llvm.json`.

### `export_latest.zip` + `export_latest.zip.sha256`
The zipped mirror tree (see §13) and its SHA-256. Regenerated by
the export sync on every commit that touches canonical sources;
consumers are the macOS VM script and manual bundle transfers.
The GitHub *release* tarball is a separate artefact built by
`scripts/package_release.sh` from the same tree.

### `Formula/semantic-leases.rb` (81 lines)
Homebrew source-build formula (`SemanticLeases`). Fetches the
GitHub release tarball (URL + SHA-256 pinned), builds the plugin
(`scripts/build_llvm_plugin.sh` with `LLVM_BIN` from the `llvm`
formula), builds the runtime via CMake, installs the driver tree
into `libexec`, symlinks `semantic-leases-clang` into `bin`, and
chmods the driver executable (it is `0644` in git/tarball — the
test block caught this). Current-Homebrew quirks handled in-file:
relative formula paths parse as tap references (use absolute path
or a local tap), the DSL `install` methods *move* source trees
(headers are `cp -R`'d instead of `include.install` so the libexec
tree stays complete for the driver's runtime-archive cache), and
Homebrew stages the tarball's single top-level `export_latest/`
directory directly (no `cd`). The `test do` block asserts
`semantic-leases-clang --help` output. Verified end-to-end on
Apple Silicon (2026-12-13) after three real bugs were found and
fixed through exactly this path.

## 5. CI workflows (`.github/workflows/`)

### `ci.yml` (109 lines)
Per-push CI. Jobs cover Linux x86_64 (LLVM 18: plugin, `make gate`,
CMake/CTest, sanitizers, compiler + MLIR suites, o2 parity) and
macOS (Homebrew LLVM 23: make gate, MLIR, full suites, Metal),
plus a dedicated **mechanisation** job (Python lifecycle spec +
CBMC verify/refute + Coq axiom check) that runs on every push.
Registered at PipelineStartEP in-pipeline emission is exercised
via the suites' `default<O2>` spot checks.

### `full-tests.yml` (44 lines)
The release-tier workflow: full suites on hosted runners including
the MLIR-after-lowering GPU spike and extended matrix. Kept
separate from per-push CI so iteration stays fast.

### `nightly-mutation.yml` (45 lines)
P6's 10⁶-tier certificate-mutation fuzz: builds the plugin and
`contract_test`, then runs `--executor-tests` with
`CERT_MUTATION_TRIALS=1000000` (deterministic seed). The per-commit
gate runs 5,000 trials; nightly extends the same stream to a
million. Any accepted mutation fails the run. Cache/lockfile
management workflows referenced in the Actions UI belong to
repository automation, not this codebase's sources.

## 6. The LLVM frontend — `compiler/indirect_update_pass.cpp` (2932 lines)

The heart of the compiler. One module pass
(`IndirectUpdateModulePass`), registered three ways: explicit
`-passes=indirect-update`, pipeline-parsing callback, and
PipelineStartEP for in-pipeline `default<O2>` emission. It never
transforms code except for the opt-in A1 automation dispatch; its
job is recognition → contract emission → embedded records.

**Recognition pipeline, in order:**

- **Address-base plumbing** (`stripCasts`, `resolveUnderlying`,
  `baseChainIsExact`): resolves GEP/cast chains to the true buffer.
  `baseChainIsExact` deliberately refuses field-slot address chains
  (struct member GEPs) while preserving argument-slot naming — the
  fix that stopped false container-naming emission.
- **Index tracing** (`findIndexLoad`): follows arithmetic/cast trees
  from a store's index back to the index-array load, including the
  named-index alloca chase (single-store guard) added for PIC CIC-4.
  `classifyIndexExpression` records affine/scaled/offset forms
  instead of discarding them.
- **Alias policy**: same-base index/output buffers are refused
  unless static or affine SSA ranges prove disjoint
  (`proved_disjoint` justification is emitted).
- **Reduction/delta classification**: add/sub/xor/min/max RMW,
  gather overwrite, work-shaped deltas (replayed exactly by the
  executor), array deltas, constant deltas — plus FP `addf` only
  (float/double, array or IEEE-bits-constant deltas), with FP
  sub/mul/overwrite, work-shaped and cast gathers explicitly
  refused (no certified semantics / no schema cast field).
- **Wavefront recognizers** (Plan B/DISTANCE): `waveFindIV` /
  `waveIVCandidates` (SE induction variable first, affine-PHI
  candidates as fallback — promoted IR often carries a trip-counter
  PHI beside the real IV, and collectors accept only an
  unambiguous single successful interpretation), `waveDecompose`
  (affine decomposition over `Add/Sub/Mul-const/Shl/or-disjoint` —
  the forms `-O2` strength reduction actually produces),
  `waveMatchRowTerm` (symbolic multipliers via the IV-mention
  check), `waveFlatDecomp` (flattened-dynamic folding),
  `waveDetect2D` (constant width; GEP-chain accumulation normalised
  by element-size ratio so LLVM 23 byte-GEPs decompose exactly),
  `waveDetect2DDynamic` (symbolic width; rows to ±32 unconditional,
  columns beyond ±8 only with the margin proof — multiplier SSA ==
  bound SSA via `waveBoundPeel` including the promoted
  `icmp eq (phi+step), bound` latch form, bound slack for positive
  offsets, constant start via `waveIVStartConst`), and
  `waveCollect1D`/`waveDetect1D` (blocked recurrences). The
  dependence check (`dO + dI ≥ 1` under level weights (1,1)) is
  what refuses anti-diagonally-late reads regardless of margin.
  Refusals are printable per-check-point with `SL_WAVE_DEBUG=1`.
- **Emission**: `requirementsJson` builds the schemaVersion-2
  document (region hash via `regionHash`/FNV-1a over canonical
  fields), `embedRecord` writes `SEML` records
  (`"SEML"|u32 version|u32 length|JSON`) into the platform section
  (`__DATA,__sem_leases` / `sem_leases` / `sem_leas` for COFF's
  8-byte names), signed with the self-contained `SlSha256`/
  `slHmacSha256Hex` when `SEMANTIC_LEASES_CONTRACT_KEY` is set.
- **A1 automation** (`automate_one_region`): for eligible regions,
  inserts a preheader conditional dispatch to the hash-keyed
  `sl_dispatch_region_int/fp_by_hash` extern "C" symbols, retaining
  the original loop as fallback. Eligibility is refuse-safe
  (indirect-update integer/FP shapes only; wavefront excluded;
  masked stores require the principled same-loop predication
  check). Dedup is by semantic identity (function + contract hash),
  which is what makes `-O2` region counts match `-O0` despite
  unrolling duplication.

### `compiler/indirect_update_pass_v5_3_checkpoint.cpp` (233 lines)
Frozen v5.3 prototype of the pass (single-file executable era):
`baseName`, a minimal `requirementsJson`, and `registerPlugin`.
Kept in `compiler/` alongside the live pass for provenance; the
build scripts target `indirect_update_pass.cpp` only.

### `compiler/indirect_update_demo.cpp` (20 lines)
The smallest recognisable workload (`A[index[i]] += i+1`) used to
generate demo IR by hand: `clang++ -O0 -emit-llvm` then
`opt -passes=indirect-update`. Documents the expected contract
shape in its header.

### `compiler/BUGS.md` (352 lines)
The numbered defect log (BUGS #1–#16+) that the test corpora
reference by number: aliasing false-positives, multi-function
document loss, nested-region misattribution, trip-count derivation,
unknown-call scoping, and later wavefront/parity issues. Each
entry pairs the failure mode with the regression corpus that pins
it. This file is the historical reason the negative corpus exists.

## 7. LLVM pass test corpora (`compiler/tests/`)

The corpus-first discipline: every recognizer change lands with a
positive and/or negative `.cpp` here, gated by `run_tests.sh`
(518 lines) — positive checks assert emitted fields, negatives
assert no (or no stronger) emission. `run_opt_levels.sh` (63 lines)
runs the pass on `-O0/-O2/-O3` IR and fails only on *unjustified*
contracts (emission at every level is not required; overclaiming
is the bug).

### Positive corpora (`compiler/tests/positive/`)

- **`indirect_add.cpp`** — the canonical recognised shape
  (`A[index[i]] += work(i)`); the suite's baseline emission check.
- **`indirect_add_affine_index.cpp`** — subscript `2*i+1`: contract
  must record affine scale/offset (BUGS #15).
- **`indirect_add_cast.cpp`** — 64-bit index loads and explicit
  casts between widths.
- **`indirect_add_constant_trip.cpp`** — constant trip count must
  derive evidence budgets from the bound, not the generic 4096
  default (BUGS #13).
- **`indirect_add_gather.cpp`** — added value from another array
  (gather delta), still addition-reduction.
- **`indirect_add_noalias.cpp`** — `restrict` parameters give AA a
  NoAlias proof; must emit `proved_disjoint` (Tier-2 alias fact).
- **`indirect_add_scaled_index.cpp`** — `(index[i] * 2) & 1023`:
  tracing through arithmetic back to the index load.
- **`indirect_add_variable_names.cpp`** — recognition must not
  depend on source identifiers; names come from the IR.
- **`indirect_masked.cpp`** — predicated update: emitted with
  `masked=true` (automation eligibility depends on this flag).
- **`indirect_min.cpp`, `indirect_sub_constant.cpp`,
  `indirect_xor_work.cpp`, `indirect_overwrite.cpp`** — the
  Stage-15 broadened reductions (min/constant-sub/xor-work/
  overwrite-gather) and their delta kinds.
- **`sparse_axpy.cpp`** — second workload family
  (`y[col[j]] += x[j]`, sparse AXPY shape).
- **`multi_function.cpp`** — two functions, one document, owning
  functions recorded (BUGS #12/#10).
- **`multi_region.cpp`** — two independent loops in one function,
  deterministic ids.
- **`omp_parallel_for.cpp`** — OpenMP-annotated loop still
  recognised (pass runs pre-OpenMP-lowering on the driver path).
- **`pic_cic4.cpp`** — PIC cloud-in-cell probe: four stores per
  particle; pins the named-index alloca chase and per-store
  regions used by `demo/pic_sim --scheme cic4`.
- **`while_loop.cpp`** — non-`for` loop shape with work delta.
- **`fp_indirect_add.cpp`** — FP32 `addf` RMW → relaxed contract.
- **`fp_gather_double.cpp`** — FP64 gather delta at 64-bit width.
- **`fp_const.cpp`** — FP constant delta encoded as IEEE bits in
  the integer constant field (4609434218613702656 for 1.5).
- **Wavefront family** — `wavefront_gs.cpp`/`wavefront_gs2.cpp`
  (constant width 64, GS-like stencils; gs2 offsets −2),
  `wavefront_wide2d.cpp` (residuals beyond ±4 at width 64),
  `wavefront_huge2d.cpp` (rows −20/−24/+12, columns −12/+14/−3
  with margin proof), `wavefront_strided1d.cpp` (stride-2 blocked
  recurrence, iteration distance 2), `wavefront_strided2d.cpp`
  (column coefficient 2: claimed width = inner trip 32),
  `wavefront_1d.cpp` (distance-4 recurrence),
  `wavefront_dynflat.cpp` / `wavefront_dyn.cpp` (dynamic width,
  flattened and nested-GEP/VLA forms), `wavefront_dyn_huge.cpp`
  (row offsets to ±32, columns in legacy band),
  `wavefront_dyn_wide.cpp` (negative column −12 with margin
  proof) and `wavefront_dyn_widepos.cpp` (positive +12 from 13
  rows above: earlier anti-diagonal + bound slack 13).

### Negative corpora (`compiler/tests/negative/`)

Must emit nothing (or, where noted, nothing stronger):

- **`direct_index.cpp`** — no indirection, nothing to certify.
- **`straight_line_update.cpp`** — update outside any loop
  (BUGS #13): no trip count, no region.
- **`potentially_aliased.cpp` / `gep_aliased.cpp`** — index and
  output share a base (distinct GEP SSA values still alias,
  BUGS #14a): refuse.
- **`overflow_nsw.cpp`** — `add nsw` is poison on overflow; an
  `integer_modular` claim would be unjustified.
- **`unsupported_reduction.cpp`** — multiplication RMW: no such
  reduction in the schema.
- **`unknown_call.cpp` / `unknown_call_elsewhere.cpp`** — calls
  poison `unknown_calls` (region-scoped, BUGS #10 lineage).
- **`conditional_update.cpp`** — predicated shape: acceptable
  outcomes are no contract or identical obligations, never
  stronger claims.
- **Container-indirect family** (`container_field_ptr.cpp`,
  `container_member_array.cpp`, `container_two_fields.cpp`,
  `container_vector_op.cpp`): buffer fields/member arrays/
  `std::vector` accesses stay refused — the schema cannot name
  buffers exactly without a base-offset binding, and evidence
  must be exact (Scaling S4 item 4).
- **FP refusal family** (`fp_work.cpp` work-shaped FP delta is
  integer bits at runtime; `fp_mixed_in/out.cpp` cast gathers
  have no delta-cast schema field; `fp_sub.cpp`/`fp_mul.cpp`/
  `fp_overwrite.cpp` have no certified segment semantics).
- **Wavefront negatives**: `wavefront_bad.cpp` (level sum 0),
  `wavefront_dyn_nomargin.cpp` (j−12 from j=0 wraps),
  `wavefront_huge_nomargin.cpp` (constant-width margin absent),
  `wavefront_dyn_widepos_nomargin.cpp` (slack C=1 < k1=12),
  `wavefront_dyn_widepos_dep.cpp` (dependence-unsafe despite
  margin — (i−1, j+12) is anti-diagonally late).

### `compiler/tests/run_tests.sh` (518 lines)

The LLVM suite driver. Sections: positive contract checks
(`check_positive`, `check_fp_positive`, `check_wavefront`,
`check_o2` PipelineStartEP spot checks,
`check_wavefront_o2[_scalar]` for promoted-IR recognition),
negative/refusal checks, broadened-pattern checks, the `-O2`
noalias AA case, and automation gates (present/absent/off/masked
for `--semantic-leases-automate`). Exit 0 iff all pass; per-case
JSON is dumped on failure for diagnosis.

### 7.1 Corpus-by-corpus notes (what each file pins)

**Baseline positives.** `indirect_add.cpp` is the suite's
reference shape; `check_positive` asserts kind, inputs/outputs
naming, bounds=required, reduction=addition,
semantics=integer_modular. `indirect_add_cast.cpp` varies index
width (i64 loads + casts) — the tracer must see through widening
casts without losing the load. `indirect_add_scaled_index.cpp`
uses `(index[i] * 2) & 1023` as the destination: the *index
expression* is arithmetic over the load, and the pass must still
attribute the region to the index array while classifying the
expression honestly. `indirect_add_affine_index.cpp` instead
puts the affine form in the *subscript* (`index[2*i+1]`): the
contract records `{"kind":"affine","scale":2,"offset":1}` —
dropping the expression (the old behaviour, BUGS #15) would
silently change evidence budgets. `indirect_add_constant_trip.cpp`
has a literal trip count; the harness asserts
`"trip_count": 1024` flows into `window_size` and
`max_inspected_elements` rather than the 4096 defaults.
`indirect_add_variable_names.cpp` guards against name-based
shortcuts: renamed parameters must appear under their real IR
names. `indirect_add_noalias.cpp` is the Tier-2 alias case: the
same loop as baseline but with `restrict` parameters, run at
`-O2` where AA can prove NoAlias; the harness separately asserts
`"index_output_alias": "proved_disjoint"` (§7 runner tail).

**Broadened reductions.** `indirect_sub_constant.cpp` (sub of
constant 1), `indirect_xor_work.cpp` (xor with work delta),
`indirect_add_gather.cpp` (delta loaded from a second array),
`indirect_overwrite.cpp` (gather-overwrite, `access_mode:
write_only`), `indirect_min.cpp` (min reduction) — each asserts
reduction kind + delta kind via `check_broadened`.
`indirect_masked.cpp` is the predicated store: emitted with
`"masked": true`, which downstream automation reads as
"eligibility needs the predication check" (§6). `sparse_axpy.cpp`
is the second workload family (`y[col[j]] += x[j]`): the added
value is a load from `x`, not a reload of `y` — the reload matcher
must not require same-address for the delta operand.
`multi_region.cpp`/`multi_function.cpp` pin document assembly:
deterministic ids in module order, no last-function-wins
overwrite. `omp_parallel_for.cpp` pins that OpenMP annotations
in source don't confuse the `-O0`-IR recognizer (the pragma
lowers to runtime calls only after the pass point on the driver
path). `while_loop.cpp` pins non-canonical loop shapes.
`pic_cic4.cpp` is the four-store PIC probe: four regions, one
per store, exercising the named-index alloca chase in
`findIndexLoad` (the index is a named local stored once —
without the chase the subscript resolves to an alloca load and
recognition silently fails, which is exactly the bug F1 fixed).

**FP positives.** `fp_indirect_add.cpp` (f32 `addf` RMW) asserts
`floating_point_relaxed`, width 32, mode relaxed via
`check_fp_positive`; `fp_gather_double.cpp` is the f64 gather
variant (width 64); `fp_const.cpp` asserts the exact integer
constant `4609434218616302656`-class value (IEEE bits of 1.5) —
a bit-exactness check on the encoding (4609434218613702656), since a wrong bit
pattern would silently corrupt every certified sum.

**Wavefront positives.** `wavefront_gs.cpp` (width 64, nearest
neighbours), `wavefront_gs2.cpp` (offsets −2: the canonical
`-O2`/pipeline case), `wavefront_wide2d.cpp` (residuals (−3,−5),
(−5,0) beyond the old ±4 emission bound), `wavefront_huge2d.cpp`
(rows −20/−24/+12, columns −12/+14/−3 at width 64 — margin proof
via j∈[16,48): 16−12≥0 and 47+14<64), `wavefront_strided2d.cpp`
(column coefficient 2: row stride 64 elements over inner trip
32, so the *claimed* width is the trip count by the tiling
identity `A == B·T`), `wavefront_strided1d.cpp` (stride 2,
iteration distance 2 from element offsets 0/−4),
`wavefront_1d.cpp` (distance 4), `wavefront_dynflat.cpp`
(`a[i*n+j]`, symbolic width), `wavefront_dyn.cpp` (nested-GEP
VLA form), `wavefront_dyn_huge.cpp` (row offsets −20/−24 widen
unconditionally — rows never wrap), `wavefront_dyn_wide.cpp`
(column −12 with multiplier==bound and start 16),
`wavefront_dyn_widepos.cpp` (column +12 from 13 rows up with
bound slack 13 ≥ 12). The harness checks `"width": 64`,
`"width": "dynamic"`, or `"min_distance": 4` substrings per case
plus kind=wavefront_direct.

**Negatives and what refusal protects.** `direct_index.cpp` —
a direct `A[i] += …` is not an indirect update; emitting would
invent an index stream. `straight_line_update.cpp` — no loop,
no trip count, no region (BUGS #13). `potentially_aliased.cpp`
and `gep_aliased.cpp` — same-buffer index/output (the latter
via two distinct GEP SSA values, BUGS #14a): the flow/print
evidence would be circular. `overflow_nsw.cpp` — `add nsw` is
poison on overflow, so `integer_modular` would overclaim.
`unsupported_reduction.cpp` — no multiplication in the enum.
`unknown_call*.cpp` — calls set `unknown_calls` (scoped per
region; a call elsewhere in the function must not poison an
unaffected sibling region). `conditional_update.cpp` — the
tolerant negative: refusal *or* identical-obligation emission
are both accepted by the harness, stronger claims fail.
Container family — four files covering field pointers,
member arrays, two distinct containers, and `std::vector`
operator[]: in each, the buffer identity cannot be named
exactly (no schema base-offset), so emission would misidentify
buffers even where aliasing is provably absent; the
`baseChainIsExact` fix (§6) is what makes the distinct-container
case refuse instead of emitting container-named buffers.
FP family — `fp_work` (integer-bits work delta reinterpreted
as double is garbage), `fp_mixed_in/out` (delta element type ≠
contract width, no cast field), `fp_sub/fp_mul/fp_overwrite`
(no certified semantics). Wavefront negatives pin the three
independent refusal reasons: dependence level ≤ 0
(`wavefront_bad`), column wrap without margin
(`dyn_nomargin`, `huge_nomargin`, `dyn_widepos_nomargin`), and
dependence-unsafety *despite* margin (`dyn_widepos_dep`) — the
last being the subtle one: wrap-freedom is necessary but not
sufficient; the read must also sit on an earlier anti-diagonal.

## 8. MLIR frontend (`mlir/`)

A second, independent recogniser for the same contract schema.
Where the LLVM pass matches on IR idioms, this pass matches on
structured dialects — which makes some shapes cleaner (explicit
iteration, affinity maps) and others impossible (linalg tensor
bodies, see below). Cross-frontend equivalence suites (§12) pin
the two to identical documents on paired kernels.

### `mlir/lib/SemanticLeasesPass.cpp` (2265 lines)

`SemanticLeasesPass` (module pass, argument `semantic-leases`).
Structure mirrors the LLVM frontend with dialect-specific matching:

- **Loop matcher** (`matchLoop`): walks `scf.for`/`affine.for`
  bodies (nested loops skipped — innermost owns the region),
  finds `memref.store` **and** `tensor.insert` behind one access
  abstraction (container + indices + stored value). Index loads
  traced via `findIndexLoad` through casts and arithmetic
  (`affine.apply` included); reload matching accepts
  `memref.load`, `affine.load`, and `tensor.extract` at the same
  address. Reductions: add/sub/xor/min/max RMW (integer),
  `addf`-only for FP (mirrors LLVM refusals), gather overwrite.
  Trip budgets derive from structured bounds (`scfTripCount`,
  `affineTripCount`), including trip-count 0 ≠ unknown (−1).
- **Multi-insert collection**: distinct output containers in one
  loop emit one region each (`containerRoot` follows
  `tensor.insert` dest chains to the accumulator root);
  same-container secondaries stay first-only because interleaved
  updates to one buffer cannot be certified per-region.
- **Ranked refusal**: multi-index destinations are refused in
  both loop and linalg matchers — a flat index stream would model
  the wrong cells (`i*W + idx`), and the schema has no row-offset
  binding. (This guard fixed a wrong-model emission found by
  probing: a 2-D tensor dest previously emitted a flat region.)
- **Alias analysis**: static and affine SSA range hulls
  (`staticMemrefRange`, `affineMemrefRange`,
  `rangesDisjoint`) prove `proved_disjoint` for adjacent/
  constant-gap views; unprovable sharing refuses.
- **Linalg matcher** (`matchLinalgGeneric`): single-iterator
  parallel `linalg.generic` over memrefs only — body pattern
  matched directly (indexing maps untrusted), iterator from
  `linalg.index` or the classic block argument. Tensor-output
  bodies are refused by design (parallel-op semantics exclude
  shared-tensor RMW; the certifiable scatter form is `scf.for`).
- **Wavefront detector** (`detectWavefrontMLIR`): constant-width
  2-D nest over memref/tensor at width from the inner bound
  (indices.size()==2 required — the one place 2-index is right).
- **Emission**: one document per module (all functions walked
  before emitting — BUGS #7/#10), regions tagged with
  `semantic.region_id`, SEML records embedded identically to the
  LLVM frontend, hash via the same FNV-1a canonicalisation.

### `mlir/include/SemanticLeases/SemanticLeasesPass.h` (18 lines)
Pass declaration interface (`createSemanticLeasesPass`-style entry
point used by the opt driver).

### `mlir/tools/semantic-leases-opt/semantic-leases-opt.cpp` (28 lines)
Minimal `mlir-opt` driver: registers the affine/arith/func/llvm/
linalg/tensor/memref/scf dialects and the semantic-leases pass.
The test harness invokes it as `semantic-leases-opt %s
-pass-pipeline='builtin.module(semantic-leases)'`.

### `mlir/CMakeLists.txt` (33), `mlir/lib/CMakeLists.txt` (16), `mlir/tools/CMakeLists.txt` (1), `mlir/tools/semantic-leases-opt/CMakeLists.txt` (46)
Build wiring: library (not folded into the MLIR dylib — the pass
is a separate static library linked into the tool), tool binary,
`MLIR_DIR`/`LLVM_DIR` discovery compatible with apt LLVM 18
(`/usr/lib/llvm-18`) and Homebrew LLVM. `mlir/README.md` (140
lines) documents recognised shapes, limits, and build commands.

### `mlir/tests/` (40 corpora + runner)

`run_tests.sh` (185 lines) executes each file's first `// RUN:`
line with built-tool/FileCheck substitution, then runs the
embedded-metadata parity check (sidecar hash == SEML record in
object, consumed by the runtime C++ reader) and
`gpu_lowering_check.sh` (179 lines: pass output survives stock
MLIR→LLVM lowering to PTX host form, and a `gpu.launch` form
outlines to a `.visible .entry` NVVM kernel carrying the record —
the spike proving MLIR→NVPTX reachability; host-launch plumbing
itself remains future work).

Corpus families: loop shapes (`indirect_update`, `affine_for`,
`nested_loop`, `nested_if`, `masked_if`, `trip_count_empty`),
index expressions (`scaled_index`, `scaled_subscript`,
`affine_index_expr`, `affine_load_index`, `rmw_cast`), alias
policy (`aliased_bases`, `disjoint_views`,
`dynamic_disjoint_views`, `dynamic_gap_views`,
`dynamic_unknown_views`, `strided_disjoint_views`,
`strided_overlapping_views`), scoping (`multi_function`,
`unknown_call_scoping`), broadenings (`min_work`, `sub_constant`,
`xor_array`, `overwrite_gather`), FP (`fp_gather`, `fp_gather_f32`,
`fp_const` positives; `fp_sub`, `fp_work` negatives), linalg
(`linalg_indirect`), wavefront (`wavefront_gs`, width 62 from the
bound), tensors (`tensor_indirect`, `tensor_fp`, `tensor_fp64`,
`tensor_mixed` memref-index/tensor-out, `tensor_multi` two
regions, `tensor_direct` and `tensor_2d_negative` refusals), and
GPU (`gpu_kernel_launch` host-launch form for the outlining spike).

### 8.1 MLIR corpus notes (what each file pins)

Every `.mlir` corpus is a FileCheck test: the first `// RUN:` line
drives `semantic-leases-opt -pass-pipeline='builtin.module(semantic-leases)'`
with `SEMANTIC_LEASES_MLIR_OUT=-`, and `// CHECK:` lines pin the
emitted document fields in order. Families:

- **Loop ownership**: `indirect_update.mlir` (baseline; asserts
  region_id/kind/inputs/outputs/trip/bounds/reduction/semantics
  and trip-derived budgets window=1024), `nested_loop.mlir`
  (innermost owns; trip_count 8 not 64 — BUGS #3),
  `nested_if.mlir` (update nested in `scf.if` still found),
  `masked_if.mlir` (predicated store → `"masked": true`),
  `trip_count_empty.mlir` (trip 0 is distinct from unknown −1,
  BUGS #16), `affine_for.mlir` (affine.for parsed + recognised,
  AffineDialect registered — BUGS #1).
- **Index expressions**: `scaled_index.mlir` (`index[i]*2+1`
  traced to the load), `scaled_subscript.mlir` (pure IV scaling
  reported as `scaled/2`, no fabricated offset),
  `affine_index_expr.mlir` (subscript `2i+1` → affine scale 2
  offset 1), `affine_load_index.mlir` (index via `affine.load`
  recognised and not confused with the store — BUGS #6),
  `rmw_cast.mlir` (reload through cast + width round-trip still
  matches the store address — BUGS #4).
- **Alias policy**: `aliased_bases.mlir` (same buffer → 0
  regions), `disjoint_views.mlir` (static ranges [0,1024) vs
  [2048,3072) → `proved_disjoint`), `dynamic_disjoint_views.mlir`
  (shared size symbol, gap identically 0),
  `dynamic_gap_views.mlir` (gap = subview size ⇒ non-negative),
  `dynamic_unknown_views.mlir` (unrelated offset → refuse),
  `strided_disjoint_views.mlir` (stride-2 hull [0,1023] vs
  output at 1024), `strided_overlapping_views.mlir` (hull
  overlap at 512 → refuse; conservative parity exactness is
  deliberately not claimed).
- **Broadenings** (Stage-15 parity with LLVM): `min_work.mlir`,
  `sub_constant.mlir`, `xor_array.mlir`, `overwrite_gather.mlir`
  (asserts `access_mode: write_only`).
- **FP**: `fp_gather.mlir` (f64 gather, inputs order incl.
  delta), `fp_gather_f32.mlir` (width 32), `fp_const.mlir`
  (same IEEE-bits constant as LLVM side), negatives `fp_sub.mlir`
  and `fp_work.mlir` (regions=0).
- **Scoping**: `multi_function.mlir` (regions=2, fn_a/fn_b ids —
  BUGS #7/#10), `unknown_call_scoping.mlir` (call poisons only
  its own loop: first region `unknown_calls: false`, second
  `true`).
- **Linalg/tensor**: `linalg_indirect.mlir` (single parallel
  iterator generic, memref body), `tensor_indirect.mlir`
  (iter_args accumulator RMW, int), `tensor_fp.mlir` (f32
  relaxed), `tensor_fp64.mlir` (f64 relaxed width 64),
  `tensor_mixed.mlir` (memref index stream + tensor accumulator
  output — the mixed-form case the unified matcher exists for),
  `tensor_multi.mlir` (two accumulators → regions=2 with
  distinct outputs `%arg4`/`%arg5` asserted — the multi-insert
  extension), `tensor_direct.mlir` (direct index → 0),
  `tensor_2d_negative.mlir` (ranked dest → 0; regression for the
  wrong-model emission the guard fixed).
- **Wavefront/GPU**: `wavefront_gs.mlir` (constant-width nest;
  note width derives as 62 from the bound form, not the corpus
  comment's nominal 64), `gpu_kernel_launch.mlir` (host-launch
  loop shape consumed by `gpu_lowering_check.sh` outlining).

## 9. Runtime headers and build (`semantic-leases-v5_16/include/`, build files)

### `include/semantic_leases.hpp` (1787 lines)

The single shared declaration header every runtime TU includes
(split from the original single-file prototype with no behaviour
change). Contents by area:

- **Contract model**: `SemanticRequirements` (dependence, memory,
  numerical blocks; wavefront geometry; FP segment tolerances;
  density/coverage claims), `parse_requirements`/`parse_regions`
  (fail-closed JSON parsing; unknown fields tolerated, malformed
  rejected), `load_requirements` (signed-document verification).
- **Permission lattice**: `Permission` ranks with join/meet,
  `guarantees_match`, component descriptors (CPU id 0, near-memory
  id 1, reproducible-FP capability flags
  `supports_fp_tree/partial4/fp64_accum`, `fp_bitwise_deterministic`).
- **Lease lifecycle types**: `LeaseManager` state machine
  (issue/submit/complete/fail/cancel/expire/revoke with causes),
  one-shot semantics, generation binding — the exact FSM the
  mechanisation ladder pins (§11).
- **Evidence/certificate types**: window evidence records,
  certificate digests (`witness_digest`), sampled-evidence mode.
- **Cost model**: `CostModel` (launch/throughput terms,
  sweep-calibrated defaults), `load_cost_model`.
- **Executor/backend interfaces**: `ExecutionBackendSet`,
  capability queries, `CostAwareBackend`, accelerator stats,
  `execute_region_v5` declaration.
- **FP segment planning**: `FpSegmentPlan`, mode enum
  (Sequential/Tree/Partial4/Neumaier/Fp64Accum), bound helpers.
- **Pipeline API**: `run_v5_pipeline`, `V5RunResult`
  (evidence/validation/scheduling timings + certs/schedules/leases).
- **Embedded metadata**: `read_embedded_requirements_records()`.
- **Experiment entry points**: `run_wavefront`,
  `run_fp_certified`, sweeps/holdouts, `run_formal_model`, etc.
  (declared here, defined in `experiments.cpp`/`formal_model.cpp`).

### `include/semantic_leases_c.h` (51 lines)

The stable C ABI (Stage-15, additive-only per `COMPILER_ABI.md`):
`SlContext` create/destroy, `sl_run_workload` (original) and
`sl_run_workload_ex` (NVPTX forced/cost-aware modes 3/4),
`sl_last_error` (thread-local). One context per thread. Consumed
by `demo/python/demo.py`, the benefit/showcase demos, and any
non-C++ embedder.

### `CMakeLists.txt` (228 lines) / `Makefile` (260 lines) / `CMakePresets.json` (50 lines)

Two equivalent build definitions (CMake preferred; Makefile is
the `make gate` path and CI nightly path). They resolve
`opt`/`clang++` via `llvm-config` (overridable `LLVM_BIN`/
`LLVM_CONFIG`), embed contract metadata object when the plugin
was built (`METADATA_OBJ`), link libomp/nlohmann-json, define
CTest entries (`executor`, `stage5`, `formal`, `metal`, `nvptx`,
`fuzz_short`), and carry install rules (`libsemantic_leases`
static/shared + headers) used by `scripts/install.sh` and the
Homebrew formula. The Makefile adds `gate` (full CPU gate),
`sanitize` (ASan/UBSan), `tsan`, and `fuzz-parser` targets.
Platform notes: Metal is Apple-only (stub elsewhere); NVPTX
needs no CUDA toolkit (dlopen at runtime).

### `fuzz_parser.cpp` (40 lines) + `fuzz_corpus/`

libFuzzer harness treating the contract JSON as the trust
boundary: arbitrary bytes go through `json::parse` +
`parse_requirements` + signature verification; exceptions are
expected rejections, crashes are bugs. Corpus seeds:
`seed_valid.json` (well-formed), `seed_truncated.json`,
`seed_wrong_types.json`, `seed_binary`, `seed_empty.json`.
`make fuzz-parser` builds it with `-fsanitize=fuzzer,address`;
campaigns run in the verification suites (§3 table: 745k runs
clean in 61 s).

### `metadata/contract_from_llvm.json` (119 lines)

The runtime's checked-in copy of the sample contract (mirrored
from the repo root by `make gate`), used as the default contract
for `contract_test` workload modes and `cuMem`-free CPU runs.

### `README.md` (328 lines)

Runtime documentation: build (make/CMake), `make gate` contents,
pipeline stages, backend selection, profiles (`SL_PROFILE`),
and the experiment-mode catalogue implemented in `main.cpp`.

## 10. Runtime core sources (`semantic-leases-v5_16/src/`)

### `pipeline.cpp` (383 lines)
`run_v5_pipeline`: the per-call orchestration — slice the region
into windows, inspect evidence (`evidence.cpp`), validate
certificates independently, schedule modes by cost model, issue
leases (`leases.cpp`), and package certs/schedules/leases into
`V5RunResult` for `execute_region_v5`. Generation binding
(`same_generations`) ties index/output object generations to
lease validity across calls. This is the file the mechanisation
drift gate ultimately pins (via `formal_model.cpp`'s projection).

### `evidence.cpp` (1087 lines)
The inspector: per-window measurement of bounds, distinctness
(sector bitmaps — thread-local buffers after the P4 optimisation
that cut gate-workload inspection from 15.86 ms to ~3.5 ms),
destination span/min/max, footprint, write coverage, memory-class
hints, and wavefront level geometry. Emits evidence records and
certificate digests (`witness_digest`,
`serialize_certificate`, `measure_certificate_bytes`) that the
validator re-derives independently — inspector and validator
share no code path by design.

### `leases.cpp` (1270 lines)
Permission lattice, contract parsing, and signing. Includes the
self-contained SHA-256/HMAC (`Sha256`, `sign_contract_document`,
`verify_contract_signature` with per-`kid` env-keyed keys —
keys never touch the repo), `parse_requirements`/`parse_regions`
(fail-closed token/obligation checks, schema-version negotiation),
`load_cost_model`, and the `LeaseManager` operations the formal
model mirrors (issue/submit/complete/fail/cancel/expire/revoke
with cause-specific transitions). Fail-closed is literal:
malformed, unsigned-when-required, or hash-mismatched documents
throw before any execution.

### `execution.cpp` (2029 lines)
`execute_region_v5`: the lease-to-backend bridge. Preflight
(capability agreement between plan and backend query — mismatch
rejects before work), mode dispatch (conflict-free, atomic,
staged, wavefront level engine, sequential), FP certified-plan
slot, cost-aware accelerator choice, lease retirement strictly
after completion (failed async use is never retried), and the
`SL_PROFILE` dump (executor/lease/backend/residual split via
`profile_timers.hpp`). Apple signpost intervals (Tier-4
observability) wrap region execution and backend submit/wait.

### `backends.cpp` (1187 lines)
Backend-independent execution adapters — mechanisms with no
policy: CPU thread-pool conflict-free executor (work-stealing
`CfThreadPool`, exact `work()` replay), atomic executor
(`fetch_add` per element), near-memory staged model (dense +
hash staging), FP CPU backend. `valid_request` gatekeeps shapes;
`make_cpu_execution_backend` / `make_near_memory_execution_backend`
/ `make_cpu_fp_backend` are the factories the pipeline selects
from. MSVC atomic fallback (`_InterlockedAdd64`) lives here.

### `fp_segment.cpp` (441 lines)
Plan D (SEG-CERT) core: one-sort segment construction with
per-segment statistics (n, scale S, compensated fp64 exact
estimate), then per-segment mode selection against the contract
bound `allowed_abs = rel_tol·|exact| + abs_ulps·u32·S` using the
published gamma bounds (Sequential γₙ, Tree γlog₂ₙ₊₁, Partial4,
Neumaier with the Ogita–Rump–Oishi form ×2 safety factor,
Fp64Accum). Includes the digest-keyed plan cache (FIFO 64,
`SL_FP_PLAN_CACHE=0` disables) that PIC FP-freeze measurements
exercised. Bound soundness is the randomised-harness claim:
100k configs, 0 violations.

### `dispatcher.cpp` (291 lines)
Automation A0/A1 (`sl_dispatch_region_int/fp` +
`sl_dispatch_region_int/fp_by_hash`): copy-in/copy-out execution
with commit-only-on-success. On any failure — missing/malformed
contract, OOB/negative indices, rejected region, backend or lease
preflight failure, `SEMANTIC_LEASES_DISABLE=1` — runs the
caller-supplied fallback (the original loop) and returns false,
leaving caller buffers untouched on failure. By-hash variants
load embedded SEML records (no file path needed), which is what
the pass-inserted preheader dispatch calls. `SL_DISPATCH_DEBUG=1`
traces decisions. This file is the runtime half of zero-change
automation; the pass half is `automate_one_region` in §6.

### `metadata.cpp` (115 lines)
`read_embedded_requirements_records`: scans the versioned SEML
section (`"SEML"|version|length|JSON`, version 1) from the host
executable — Mach-O `getsectiondata(__DATA,__sem_leases)`, ELF
`__start_sem_leases/__stop_sem_leases`, PE/COFF by walking the
main image's section table for `sem_leas` (8-byte COFF name).
Unknown magic/version = no metadata (conventional path). This is
what makes by-hash embedded dispatch work on all three OSes.

### `c_api.cpp` (164 lines)
C ABI implementation (`semantic_leases_c.h`): context lifecycle,
`sl_run_workload` (preserved exact wrapper) and
`sl_run_workload_ex` (modes: CPU, NVPTX-forced, NVPTX-cost-aware),
thread-local `sl_last_error`. Shared-library builds exclude
`metadata.cpp` (`SL_SHARED_LIB_NO_METADATA`) since the Mach-O
reader references the executable header — embedded records
simply don't exist inside a `.dylib`, matching PE behaviour
pre-reader.

### `profile_timers.hpp` (62 lines)
`SL_PROFILE=1` scoped timers (P4 attribution): process-global
accumulators, one predictable branch when disabled, dumped by
`execute_region_v5`'s exit guard. Splits executor time into
lease management vs backend apply vs residual — the instrument
behind every overhead number in `PERFORMANCE_ANALYSIS.md` §4.

### `metal_backend.mm` (2082 lines) / `metal_backend_stub.cpp` (56 lines)

Apple-GPU adapter (Objective-C++): conflict-free + integer-atomic
kernels only, persistent grow-only shared buffers (index slice +
authorised destination span copied per submission — never all of
A), async submit/`wait()` completion semantics, capability
reporting (CF + integer atomic; deterministic FP rejected
fail-closed because the compiler reassociates). The stub (56
lines) is the non-Apple build: factories report unavailable,
scheduler never references Metal.

### `nvptx_backend.cpp` (4459 lines)

NVIDIA adapter via the CUDA **driver API resolved at runtime**
(local declarations + `dlopen("libcuda.so.1")` — no CUDA toolkit
at build time, factories report unavailable without a GPU).
Embedded PTX modules (`.target sm_90`, JIT'd by the host driver —
RTX 5090 is sm_120) implement: conflict-free kernels (plain
stores), integer-atomic kernels (`red.global.add` family),
staged kernels (dense and sparse wide-span via scratch —
the near-memory component), FP segment-plan kernels
(`sl_fp_seg_plan`: Sequential/Tree/Partial4/Neumaier/Fp64Accum,
thread-per-segment, caller deltas honoured, bitwise-deterministic
association claimed only on memcmp evidence), vectorised
vec2/vec4 paths, CUDA-graph launch capture, and pipelining.
Managed allocations are primary on WSL/DXG (driver 621.40
rejects `cuMemAlloc`/`cuMemCreate` there); the backend quiesces
streams before host-touching managed pages (touching them
mid-flight segfaults the shim — reproduced standalone).
Cost-model terms are sweep-calibrated (`--nvptx-sweep`/
`--nvptx-holdout`), energy via NVML (`--nvptx-energy`).

### `experiments.cpp` (4070 lines) + `main.cpp` (823 lines)

`main.cpp` is the `contract_test` CLI front-end (mode dispatch
below); `experiments.cpp` implements the modes: workload replay
(`N pattern contract.json [--nvptx*]`), `--wavefront` (edit-distance
DP: sequential vs per-diagonal vs tiled-64 wavefront, bitwise
checked), `--fp-certified` (adaptive vs legacy tree across
tolerances/patterns), `--write-coverage`, `--density`,
`--memory-classes`, `--ard-reduce`, `--coverage-report`,
`--activity-report`, `--numerical-modes`, `--lease-reuse`,
`--sign-contract`, `--real-kernels`, `--conflict-sweep`,
`--pe-cores` (Apple P/E-core experiment, runtime-guarded),
Metal/NVPTX sweeps + holdouts + energy, `--autotune`,
`--energy-aware`, `--hybrid-split`, `--fused-regions`,
`--schedule-cache`, `--speculative`, `--metal-fp-repro`,
`--nvptx-fp-repro`. This file is the measurement surface for
§2/§9 of `PERFORMANCE_ANALYSIS.md` and most of `DEMO_GALLERY.md`.

### `formal_model.cpp` (1057 lines)

Exhaustive C++ models (WP1): 692-state lease FSM (INV1–INV6),
864-case plan cross-check, 9-state deadline/cancel model,
144-state lifecycle model (INV7–INV10), and
`audit_lease_lifecycle` driving the *production* `LeaseManager`
over projected op-sequences (30,940 sequences / 121,186 steps,
0 mismatches) plus deadline audit (182 seqs). Weakened variants
(no generation check, no alias check, expiry-of-in-flight) are
proved rejectable — the models are the specification the Python
single-source spec and CBMC harness pin against (§11).

### `numerical.cpp` (309 lines)

Numerical-semantics experiment (V5.13): same index machinery,
double data — strict mode (bitwise vs sequential order; CF still
exact, atomic/staged reordering forbidden on collisions) vs
relaxed (reassociation legal). Measures max relative error;
foundation for SEG-CERT's mode ladder.

### Runtime test suites

- **`stage5_tests.cpp`** (501 lines): contract-side pins — region
  parsing/selection, fail-closed obligation tokens, digest-first
  validation, alias evidence, explicit plan verification, lease
  binding/one-shot, RegionCache hash binding, signed contracts
  (incl. kid rotation), sampled evidence, memory-class parsing,
  schema-version negotiation. Run via `--stage5-tests` / CTest.
- **`stage6_tests.cpp`** (1804 lines): execution-side pins — CPU/
  near-memory adapter equivalence, lease lifecycle transitions,
  async completion gating retirement, failure-not-retried,
  capability-mismatch fail-closed, broadened ops, backend action
  hints, deadline/cancel, online recalibration, speculative
  segments, write coverage, FP segment bounds, dispatcher tests
  (commit OOB-untouched, kill-switch via portable
  `test_setenv`/`test_unsetenv` — `_putenv_s` on Windows), and
  the certificate-mutation tier (`CERT_MUTATION_TRIALS`, default
  5,000; nightly 10⁶). Run via `--executor-tests`.
- **`adversarial.cpp`** (519 lines): hostile-input suite —
  malformed contracts, generation churn, aliasing traps;
  `run_adversarial_tests`.
- **`fuzz.cpp`** (246 lines): differential fuzzing (V5.16) —
  certificate vs brute-force oracle, mutation rejection, staging
  backends vs sequential reference; ASan/UBSan-clean under
  `make sanitize`.
- **`metal_tests.cpp`** (1297 lines) / **`nvptx_tests.cpp`**
  (1083 lines): hardware-gated accelerator suites (SKIP + exit 0
  without hardware): capability declarations, CF/atomic/staged
  executor regions vs sequential oracle (exact for integer-
  modular), async/Pending semantics, pipelined submissions,
  cost-aware choice, FP-reproducible bitwise checks, invalid
  submissions leaving output untouched.
- **`test_contract.hpp`** (72 lines): shared fixture builder
  (`make_entry` JSON documents with tunable hashes/reductions)
  used by stage5/stage6 suites.

## 11. Scripts (`scripts/`)

### `semantic-leases-clang.sh` (285 lines)
The drop-in compiler driver. Pipeline: split args (forward
`-I/-D/-std`/depfiles to IR gen; response files `@file` expanded;
everything else to final link) → per-TU `-O0` IR with value names
and `optnone` disabled → `llvm-link` → pass once over the linked
module (sidecar JSON + embedded SEML; optional A1 automate via
`INDIRECT_UPDATE_AUTOMATE`) → hash-cached runtime archive build
(`sha256_fp`, portable across `shasum`/`sha256sum`/`openssl`) →
final compile+link. Runtime linking is **on by default**
(`--semantic-leases-no-runtime` opts out; `-shared` never links
the archive; `-c` is compile-only). Platform quirks handled
in-file: symlink canonicalisation of `$0` (brew `bin/` symlinks
resolve to the real layout), Homebrew nlohmann include detection,
MSYS2 archive build with g++ + `-lgomp` (MSYS2 clang ships no
libomp) with GCC's `omp.h` staged alone for clang parsing, and
cache keys that include the archive compiler.

### `llvm_env.sh` (84 lines)
Shared discovery sourced by driver/build scripts: resolves
`LLVM_BIN`/`LLVM_CONFIG`/`CLANGXX`/`OPT`/`PLUGIN` in both layouts
(`compiler/` working tree, `llvm/` export archive), honouring
caller overrides. Every script that touches the toolchain starts
here — it is why the same commands work on macOS/Linux/WSL2/MSYS2.

### `build_llvm_plugin.sh` (112 lines)
Builds `compiler/IndirectUpdatePass.{so,dylib,dll}`: suffix by
platform, `llvm-config --cxxflags` (with `-I` preserved verbatim
on MSYS2 — `-isystem` breaks GCC's `include_next` chain there),
g++ on MSYS2 (clang++ mis-resolves libstdc++ headers) with LLVM
import libs linked directly (Windows plugins can't resolve host
symbols), `-Wl,-undefined,dynamic_lookup` on macOS.

### `install.sh` (240 lines) / `install.ps1` (47 lines)
One-command installer (`docs/plans/INSTALLER.md`): discover
toolchain (incl. MSYS2 `/ucrt64/bin`), build plugin, CMake-install
runtime to the prefix, lay out driver+plugin+sources where the
driver's ROOT resolution expects them, bake `env.sh`
(`INDIRECT_UPDATE_AUTOMATE=1`, absolute toolchain paths), and
create `clang/clang++/cc/c++` shims. `--path` appends a marked
block to shell rcs; `--uninstall` removes prefix + block.
`install.ps1` is the Windows wrapper: finds MSYS2
(`%MSYS2_ROOT%`, `C:\msys64`, `%USERPROFILE%\msys64`), converts
paths, delegates to `install.sh` under MSYS2 bash. Shim builds
are MSYS2-shell builds; native cmd.exe is unsupported by design.

### `o2_parity.sh` (81 lines)
Recognition-parity measurement: every positive corpus at `-O0`
(standalone) vs `-O2` (`default<O2>` pipeline), per-case verdicts
and percentages. Measurement tool (always exits 0); CI gates the
indirect-family percentage (100% measured). Wavefront cases read
`O0_ONLY` here by construction (standalone pass on already-
vectorized IR has no scalar nest) — the PipelineStartEP path is
gated separately in `run_tests.sh`.

### `package_release.sh` (31 lines)
Release packaging: tar `export_latest/` with SHA-256, then
fresh-extract verify (plugin build + `make` + executor tests).
Produces the GitHub release asset; the formula SHA-256 must be
refreshed to match after each regeneration.

### `energy_check.sh` (133 lines) / `verify_linux_vm.sh` (176 lines)
Energy validation (activity-proxy bytes vs `powermetrics`
package power, median mJ/MB; SKIP without passwordless sudo) and
the Tier-3 Linux verification (ARM64 Ubuntu 24.04 QEMU/HVF VM,
distribution LLVM 18 toolchain, CPU gates with Metal SKIP) used
for the release tier on Apple Silicon hosts.

### `windows/setup_wsl2.ps1` (92 lines)
Elevated-PowerShell helper: enables WSL2 features and installs
Ubuntu via `--web-download` (avoids Store-provisioning
`E_ACCESSDENIED`), prints in-WSL next steps, never modifies the
tree. See `docs/WINDOWS.md` Path A.

### `docker/Dockerfile.dev` (30 lines)
Documented Docker path (Ubuntu 24.04, LLVM 18, GPU passthrough
variant for NVPTX). Retained as documentation of the verified
container route; day-to-day verification uses WSL2/MSYS2/host.

### `gem5/README.md` (76 lines)
Design scaffold for the P8 hardware studies (RISC-V OoO +
restricted near-memory component). **Not started** — deferred by
explicit project instruction; software-only work proceeds without it.

### Mechanisation (`scripts/mechanisation/`)
The P6 ladder (WP0–WP4), single-source where it matters:

- **`lifecycle_spec.py`** (229 lines): the lifecycle FSM as data.
  BFS-asserts state/transition/violation counts against
  `formal_model.cpp` (real 144/552/0; weakened 391/1454/247 —
  the drift gate) and *generates* `lifecycle_fsm.{c,h}`.
- **`lifecycle_fsm.c/.h`** (71/30 lines): generated C FSM (checked
  in for CBMC input stability; regenerate via the spec).
- **`lifecycle_harness.c`** (50 lines): CBMC harness driving the
  generated FSM against lifecycle invariants.
- **`run_cbmc.sh`** (39 lines): regenerate + count-check, then
  CBMC 5.95 verifies the real model and refutes the weakened one
  (~10 s). Must run from `scripts/mechanisation/` (relative
  harness path).
- **`coq/DeltaEquivalence.v`** (258 lines): WP4 statement-level
  Coq development (stdlib only, `Z` model): `fold_apply` pointwise
  sums, `fold_perm_eq` order-independence, `grouped_fold_eq`
  level-grouped ≡ sequential, `batch_fold_simultaneous`
  distinct-batch ≡ simultaneous update, `fold_perm_mod64`.
- **`coq/CheckAssumptions.v`** (4 lines) + **`coq/run_coqc.sh`**
  (16 lines): `Print Assumptions` must report all headline
  theorems *Closed under the global context* (axiom-free gate).

## 12. Demos (`demo/`) and integration suites (`tests/`)

### `demo/benefit/benefit_demo.cpp` (171 lines) + `README.md`
The canonical benefit measurement: shuffled-block scatter-add
(2,048,000 iterations) naive-sequential vs leased C-API pipeline
in one binary, oracle-checked. Documents the honest overhead
regime (prep/evidence dominate at this work size) and points at
the shapes that win big. `--nvptx` argv variant forces the GPU
backends through the C++ pipeline API.

### `demo/automated/auto_demo.cpp` (65 lines) + `README.md`
A1 acceptance: ordinary kernel + call site, no runtime API in
source. Built with `--semantic-leases-automate`, the pass inserts
preheader dispatch; `SL_PROFILE=1` shows leased modes (CF=500 at
n=2M), `SEMANTIC_LEASES_DISABLE=1` falls back to the original
loop. Identical results either way.

### `demo/showcase_optimisation.cpp` (157 lines)
Three-way scatter showcase: naive vs OpenMP-atomic vs leased,
bit-identical checks, best-of-2 leased timing. Honest regime
notes in-file (atomics win on conflict-free data when you can
rewrite the source; leased extracts the same parallelism
automatically with verification). Measured: Mac M4 leased 1.08×,
atomic 4.87× (2026-12-13).

### `demo/pic_sim/pic_sim.cpp` (713 lines) + `README.md` + `run_sweep.sh` (31 lines)
Particle-in-cell charge deposition (`rho[idx[p]] += w[p]`, the
canonical indirect-update kernel): five methods (seq / atomic /
privatisation-and-merge / leased / leased-NVPTX), tunable
conflict structure (`--lambda` particles/cell, `--cluster`
hot-spot fraction), int64 and float weights, CIC-1/CIC-4 schemes
(`--scheme cic4` = bilinear 4-point deposition, four regions),
certificate freeze (`--freeze`) and cross-step reuse (`--reuse`).
All methods exact + charge-conserved, including FP under
certified segment plans with `--freeze` (~30% measured gain).
Documented honest negatives: leased loses at small scales;
the win regime is heavy-deposition + reuse.

### `demo/multi_tu/` (`kernel.hpp/cpp`, `worker.cpp`, `main.cpp`, `run_smoke.sh` 41 lines)
Multi-TU driver smoke: two kernel TUs + main built through the
driver; the linked-module pass emits regions from both TUs;
binary output compared against a plain `clang++` build. Wired
into CI (P1 gate).

### `demo/macos/` (`Package.swift`, `Sources/SemanticLeasesDemo/main.swift` 119 lines, `README.md`)
SwiftPM demo surface: spawns `contract_test`, runs the executor
gate and a mixed workload under an `os_signpost` interval that
encloses the runtime's own signposts — a complete Instruments
timeline. Binary/contract discovery via env/CLI/cwd fallbacks.

### `demo/python/demo.py` (110 lines)
Python-driver demo over the C ABI (`ctypes`): builds a context
from a contract and runs workloads without C++ linkage — the
embedder-facing proof of the stable ABI.

### Integration suites (`tests/`)

- **`tests/run_tests.sh`** (35 lines): top-level regression —
  LLVM suite + MLIR suite + equivalence, exit 0 iff all pass.
- **`tests/equivalence/`**: paired `.cpp`/`.mlir` kernels
  (`affine`, `aliased`, `direct`, `multi_function`, `nested`,
  `scaled`, `unknown_call`) whose contracts must match after
  normalization (`normalize.py`, 114 lines; `fuzz_equivalence.py`,
  233 lines randomized pairing; `run_tests.sh`, 95 lines).
  `__pycache__/normalize.cpython-313.pyc` is a stray bytecode
  artefact of running the suite (tracked accidentally; harmless).
- **`tests/contract/run_tests.sh`** (106 lines): contract-shape
  gate — both frontends' documents must pass
  **`tests/validate_contracts.py`** (229 lines, the schema
  validator), including the empty-region case.
- **`tests/end_to_end/run_tests.sh`** (172 lines): emitted
  contracts consumed by the runtime per region with verified
  plans bound to the selected hash, plus fail-closed paths.

## 13. Documentation tree (`docs/`, 64 files)

### Canonical/status documents

- **`HANDOFF.md`** (1068 lines) — the living status and
  verification record: every stage/increment with its evidence,
  per-platform results, and honesty notes. Start here for "what
  is true today".
- **`FULL_COMPILER_PLAN.md`** (305 lines) — phases P0–P8,
  milestones M1–M5, risks/kill criteria, and the definition of
  "done" (§5). P0–P7 closed at their gates; P8 (gem5) deferred.
- **`DEMO_GALLERY.md`** (225 lines) — runnable example + measured
  benefit per implemented feature (§0–15).
- **`COMPILER_ABI.md`** (99 lines) — stability policy: schema
  negotiation, additive-only C ABI v1, cert-version bump rules,
  current+previous major acceptance.
- **`FEATURE_LIST.md`** (502 lines) / **`FEATURE_SUMMARY.md`**
  (250 lines) — prioritised feature roadmap (F1–F6 backlog,
  roofline cost model, executor fusion, inspector persistence)
  and the implemented-features summary.
- **`PERFORMANCE_ANALYSIS.md`** (159 lines) — measured tables:
  new-feature results (§2), verification-cost evidence (§3),
  P4 overhead decomposition (§4).
- **`THREAT_MODEL.md`** (194 lines) — T1–T12 threats with
  enforcement points and key custody (env-only per-kid keys).
- **`WINDOWS.md`** (238 lines) — Windows paths: WSL2 (recommended,
  verified), Docker (documented), native MSYS2 (verified
  2026-12-13 incl. `install.ps1`, g++ archive, PE embedded
  metadata), MSVC unsupported rationale, troubleshooting.
- **`CUDA_BACKEND_NOTES.md`** (123 lines) — NVPTX developer notes:
  dlopen/driver-API surface, PTX JIT, managed-memory hazards.
- **`RESULTS_2026-12-12.md`** (45 lines) — dated test-results
  snapshot (post Focus-6 passes 1–5).

### Proposals and theory (historical design records)

- **`SEG_CERT_PROPOSAL.md`** (609) / **`THEORY_B_D.md`** (329) —
  error-certified FP reduction (Plan D): bound formulas,
  phased plan, pre-registered kill criteria; theory companion
  with differentiation audit vs prior art.
- **`DISTANCE_PROPOSAL.md`** (294) / **`FOCUS_B_D.md`** (110) /
  **`FOCUS_SIX.md`** (192) — dependence-distance contracts
  (Plan B) and the Focus-6 sequencing (D, B, E, N, J, C).
- **`GUARD_PROPOSAL.md`** (199) — in-band self-checking loop
  versioning alternative carrier (Plan A lineage).
- **`PROPOSAL_SPECULATION_FREE.md`** (194) — verified
  independence descriptors for speculation-free regions.
- **`SEMANTIC_HINTS_SURVEY.md`** (324) — literature survey for
  the augmented-binary proposal (Prodigy, ATP, LoopFVE-style
  mechanisms mapped to transfer channels).
- **`THEORY_ML_VERIFICATION.md`** (190) — ML-in-verification
  theory behind the (branch-only) Plan I experiment.
- **`INTEGRATION_PLANS.md`** (373) — benefit-headroom
  measurements per mechanism across devices (the evidence base
  for Plans A–O prioritisation).
- **`IMPLEMENTATION_OUTLOOK.md`** (173) — Plans A–O assessed
  against the current compiler; **`TEST_SUITE_PLAN.md`** (277) —
  the A–O test-suite design.

### Process/historical documents

- **`FIX_PLAN.md`** (889 lines) — the consolidated fix plan
  (stages 0–7) that this whole tree descends from.
- **`SCALING_PLAN.md`** (200) — prototype→compiler scaling plan
  (S0–S8); **`TECHNICAL_REPORT.md`** (743) — prototype report #1.
- **`DECISION_LIST.md`** (153) — incoming-agent decisions
  (merge rule D1, renumbering, gates R4, kill criteria D10).
- **`MERGE_PLAN.md`** (143) / **`MANIFEST.md`** (64) /
  **`FILES_NEEDED.md`** (81) — Mac↔PC bundle merges and resume
  checklists (2026-12-12 transfers).
- **`FILE_GUIDE.md`** (114 lines) — the earlier, shorter
  file-function guide; this document supersedes it in depth.

### `docs/features/` (13 files, 20–55 lines each)

One page per implemented feature, referenced from
`FEATURE_SUMMARY.md`: `01_contract_emission` (both frontends),
`02_inspector_evidence`, `03_certificates_validator`,
`04_permissions_leases` (lattice/plans/leases),
`05_executor_backends` (CPU/near-memory/Metal at time of writing),
`06_speculation_cache` (RegionCache/scheduling aids),
`07_seg_cert`, `08_distance_wavefront`, `09_write_coverage`
(Plan N), `10_memory_classes` (Plan J phase 1),
`11_numerical_modes`, `12_tooling_portability` (C ABI/PC),
`13_ml_branch` (ML-gated experiment, explicitly not mainline).

### `docs/plans/` (19 files)

Executable plans, each standalone: `AUTOMATION.md` (A0/A1 design +
implementation record), `INSTALLER.md` (one-command installer
design + implemented status), `MECHANISATION_SCOPING.md`
(WP0–WP4 scoping → done record), `PIC_FOLLOWUPS.md` (F1 CIC-4 /
F2 plan cache / F3 reuse — all done), and `PLAN_A_GUARD.md`
(in-band guard versioning), `PLAN_B_DISTANCE.md` (DISTANCE —
implemented as wavefront), `PLAN_C_PREFETCH.md` (STREAMPAIR
verified-pairing prefetch pipelining), `PLAN_D_SEG_CERT.md`
(implemented), `PLAN_E_DENSITY.md` (sparsity-adaptive compaction —
implemented), `PLAN_F_DEFER.md` (deferred lowering from embedded
IR), `PLAN_G_LIVING_BINARY.md` (whole-program manifests),
`PLAN_H_CONSTRAINT_BINARY.md` (constraint-carrying binaries —
gem5-gated), `PLAN_I_ML.md` + `PLAN_I_BRANCH.md` (ML-gated
verification, branch-only), `PLAN_J_MEMORY_SEMANTICS.md`
(memory classes — phase 1 implemented), `PLAN_K_SEEDED_BINARY.md`
(forecast-seeded binaries), `PLAN_L_ALGORITHMIC_DESCRIPTORS.md`
(ARD), `PLAN_M_NEGOTIATED_BINDINGS.md` (NSB),
`PLAN_N_CERTIFIED_WRITE_STREAMS.md` (CWS — implemented as write
coverage), `PLAN_O_REUSE_LIFETIME.md` (RLD).

## 14. Export mirror and checkpoints

### `export_latest/` (284 files)

A self-contained mirror of the canonical tree for VM/release/
transfer use, produced by the export sync script (canonical
`compiler/` appears as `llvm/`, the layout the VM and release
scripts historically used; `scripts/llvm_env.sh` discovers
either). Subtree counts: `docs/` 64, `llvm/` 64, `mlir/` 51,
`semantic-leases-v5_16/` 37, `tests/` 21 (the stray `.pyc`
excluded), `scripts/` 20, `demo/` 17, `.github/` 3, plus root
files and a `schema/` copy. Every mirror file's function is its
canonical counterpart's (§4–§13) — this section exists so the
284 files are accounted for without duplicating 284 entries.
including this guide's own mirror at
`export_latest/docs/COMPILER_FILE_GUIDE.md`.
`export_latest.zip` + `.sha256` (root) is this tree zipped;
`scripts/package_release.sh` instead tarballs the directory for
GitHub releases (fresh-extract verified).

### `checkpoints/v5-v10/` (18 files)

Frozen snapshots from the single-file prototype era:
`contract_test_v5_checkpoint.cpp` … `contract_test_v5_10_checkpoint.cpp`
(9 C++ snapshots, stages v5–v5.10) with matching
`contract_v5*.json` fixtures (9). Provenance only — the modular
runtime (`semantic-leases-v5_16/`) supersedes them; nothing in
the build references this directory. They preserve the
pre-split baseline for the formal-model audits were they ever
needed.

## Appendix A — End-to-end pipeline walkthrough

This appendix traces one loop through every stage, naming the
file and function responsible at each step. It is the fastest way
to build a correct mental model of a system whose pieces are
otherwise spread across §4–§12.

**Compile time.**

1. *Invocation.* The user builds with plain `clang++` (shim on
   PATH from `scripts/install.sh`) or the driver directly.
   `scripts/semantic-leases-clang.sh` canonicalises `$0`
   (symlink-safe), sources `scripts/llvm_env.sh` (toolchain +
   plugin discovery), expands response files, and partitions
   flags: `-I/-D/-std=` and depfile flags to IR generation,
   everything else to the final link.
2. *IR generation.* Each TU is compiled at `-O0` with
   `-fno-discard-value-names -Xclang -disable-O0-optnone` —
   unoptimised, alloca-form IR with stable value names, the form
   the recognizers were built against (they also accept promoted
   forms since the `-O2` work, §6).
3. *Link + pass.* `llvm-link` merges TUs; `opt
   -load-pass-plugin=… -passes=indirect-update` runs
   `IndirectUpdateModulePass::run`. Per function,
   `collectFunctionRegions` finds candidate loops (innermost
   ownership, call scoping), matches shapes, and
   `collectWavefrontRegions` separately probes stencil nests.
   Dedup is by (function, semantic hash) so unrolling duplicates
   collapse. Output: sidecar JSON (`requirementsJson` →
   `writeJsonFile`, path from `INDIRECT_UPDATE_REQUIREMENTS_OUT`
   or default `contract_from_llvm.json`), one embedded SEML
   record per region (`embedRecord`), optional HMAC signing,
   and — only under automation — A1 preheader dispatch insertion.
   The MLIR path is structurally identical:
   `SemanticLeasesPass::runOnOperation` walks functions, runs
   the same matcher families, writes the same schema to
   `SEMANTIC_LEASES_MLIR_OUT`, embeds the same records.
4. *Codegen.* The annotated bitcode is compiled at the user's
   optimisation level and linked with the hash-cached runtime
   archive (built from `semantic-leases-v5_16/src` TUs + the
   platform backend: Metal `.mm` on macOS, stub elsewhere;
   NVPTX sources need no toolkit). Shims add
   `INDIRECT_UPDATE_AUTOMATE=1` via `env.sh`, so step 3's
   dispatch is already in the binary.

**Run time.**

5. *Entry.* Three doors: C API (`sl_create_context` +
   `sl_run_workload[_ex]`, `c_api.cpp`), automation dispatcher
   (`dispatcher.cpp`, copy-in → pipeline → copy-out-on-success),
   or direct C++ pipeline API (`run_v5_pipeline` +
   `execute_region_v5`). All converge on the same pipeline.
6. *Contract load.* `load_requirements`/`parse_regions`
   (`leases.cpp`) parse + verify (hash, optional HMAC signature,
   schema version negotiation). Embedded-only callers reach the
   same structures via `read_embedded_requirements_records`
   (`metadata.cpp`) + by-hash selection.
7. *Evidence.* `pipeline.cpp` slices the stream into windows
   (size from the contract's trip-derived budgets);
   `evidence.cpp` measures each window: bounds satisfied,
   distinctness (sector bitmaps), destination span/footprint,
   coverage, wavefront level geometry, FP segment statistics.
8. *Validation + scheduling.* The certificate is re-derived
   independently; the permission lattice (`leases.cpp`) joins
   contract obligations with measured evidence into a plan;
   the cost model (`CostModel`) picks per-window modes
   (conflict-free / atomic / staged / wavefront / sequential;
   CPU vs accelerator by calibrated estimates).
9. *Lease + execute.* `LeaseManager` issues one-shot leases
   bound to (region hash, generations, window); `execution.cpp`
   preflights backend capability agreement, submits to the
   chosen backend (`backends.cpp` pools, `metal_backend.mm`,
   `nvptx_backend.cpp`), and retires leases only after
   completion is confirmed — failed async work is never retried.
10. *Fallback.* Any thrown rejection, failed preflight, unset
    backend, or `SEMANTIC_LEASES_DISABLE=1` routes to the
    original sequential loop (automation) or a sequential
    leased window — correctness never depends on the fast path.

**Verification loop (CI, not production).** `make gate` and the
suites in §12 re-run steps 2–3 over ~100 corpora; `formal_model`
+ `lifecycle_spec.py` + CBMC + Coq pin steps 7–9 semantics;
mutation fuzz pins step 6's fail-closed parsing; the nightly
10⁶ tier extends it.

## Appendix B — Contract schema reference

One document per compilation (`schemaVersion: 2`), consumed by
`parse_regions`. Top level: `schemaVersion`, `producer`
(`llvm`/`mlir`), `window` (default), optional `hmac_sha256` +
`kid` when signed. Per region:

- `region_id` (deterministic, module order), `requirements_hash`
  (FNV-1a over canonical fields — the identity dedup, cache
  binding, and embedded lookup all key on this),
  `region{kind, function, inputs[], outputs[], trip_count,
  index_expression{kind: index|affine|scaled|offset, iv, form,
  scale, offset}}`. Kinds: `indirect_update`, `affine`,
  `wavefront_direct`.
- `requirements.memory{bounds, access_mode,
  index_output_alias: required|proved_disjoint, memory_classes[]}`
  — memory classes carry the Plan J classification (index_stream,
  streaming, persistent, read_only_shared).
- `requirements.dependence{conflict_free, reduction
  (addition|subtraction|xor|min|max|overwrite), semantics
  (integer_modular|floating_point_relaxed), delta{kind:
  constant|array|work, constant}, value_width_bits, saturating,
  masked, wavefront{requested,width,min_distance} | distance…,
  density{}, coverage{}}` — FP constants are IEEE bits in the
  integer constant; width 32/64 selects the certified ladder.
- `requirements.numerical{mode: strict|relaxed, tolerance…}`
  — strict forbids reassociation-sensitive modes on collisions.
- `requirements.effects{unknown_calls}` — poisons eligible modes.
- `requirements.semantic_requirements[]` (human-auditable
  strings) and `plan_requirements[]` (machine tokens:
  `indices_in_bounds`, `distinct_write_indices`,
  `index_output_disjoint`, …) — the validator's checklist.
- `evidence{window_size, max_inspected_elements,
  max_certificate_bytes}` — budgets the compiler derives from
  trip counts when known (else defaults), bounding inspector
  work per window.
- Signed documents add `hmac_sha256` over the canonical
  (sorted-key, compact) dump — the exact byte form both signer
  (pass) and verifier (runtime) construct.

Embedded SEML records carry the identical per-region JSON
(previous paragraph's region object, wrapped as
`"SEML"|u32le version|u32le length|bytes`), which is why
by-hash dispatch needs no sidecar file.


<details>
<summary>Appendix C — Function inventories for core sources (click to expand)</summary>

## Appendix C — Function inventories for the core sources

Signatures harvested from the sources; one-line roles added.
Only load-bearing functions are listed — helpers like
`stripCasts` (cast-chain stripping used everywhere) are named
once here: `stripCasts` peels bitcasts/addrspacecasts and
zero-index GEPs so recognizers see canonical SSA values.

### `compiler/indirect_update_pass.cpp`
`isPeelableIntegerOp` (arithmetic the index tracer may look
through), `findIndexLoad` (index-load tracing incl. alloca
chase), `addressChainHasFieldGep`/`baseChainIsExact` (exact-base
policy), `fnv1a64`/`hex64`/`regionHash` (contract identity),
`indexExpressionForm` (canonical index-expression string),
`requirementsJson` (document construction), `writeJsonFile`,
`SlSha256::{reset,update,transform}` + `slHmacSha256Hex`
(self-contained signing), `isLoadFromAlloca`,
`firstStoredValue` (alloca initialiser), `structuralTripCount`
(alloca-form trip counting), `waveIsIV`, `waveDecompose`
(affine decomposition incl. Mul/Shl/or-disjoint),
`waveFindIV`/`waveIVCandidates` (IV discovery + candidates),
`waveHasCall`, `waveCollect1D`/`waveDetect1D`,
`waveMatchRowTerm`/`waveMultKey`/`waveMentionsIV`,
`waveFlatDecomp`, `waveIVStartConst`, `waveBoundPeel`,
`waveDetect2D`, `waveDetect2DDynamic`, `collectWavefrontRegions`,
`loopIVAlloca`, `baseName`, `slCanonicalDump` (sorted-key JSON
for signing), `embedRecord`, `collectFunctionRegions` (main
matcher), `automate_one_region` + helpers
(`automate_trip_value`, `automate_store_unpredicated`),
`runOnOperation`, `registerPass`/`registerPlugin`,
`llvmGetPassPluginInfo`.

### `mlir/lib/SemanticLeasesPass.cpp`
`isPeelableIntegerOp`, `findIndexLoad`, `matchConstantInt`,
`classifyIndexExpression`, `indexExpressionForm`, `fnv1a64`/
`hex64`/`regionHash` (shared canonicalisation with LLVM side),
`valueName` (AsmState SSA naming), `resolveMemrefBase`
(view-chain root), `staticMemrefRange`/`affineMemrefRange`
(hull proofs: `rangesDisjoint`, `affineRangesDisjoint`),
`matchLoop` (scf/affine matcher + multi-insert collection),
`matchLinalgGeneric`, `detectWavefrontMLIR`, `scfTripCount`/
`affineTripCount`, `runOnOperation` (document assembly +
embedding).

### Runtime (`semantic-leases-v5_16/src/`)
- `leases.cpp`: `permission_rank/join/meet/allows`,
  `guarantees_match`, `parse_requirements`, `parse_regions`,
  `Sha256` + `sign_contract_document`/`verify_contract_signature`,
  `load_cost_model`, LeaseManager operations.
- `evidence.cpp`: window measurement entry points,
  `serialize_certificate`, `measure_certificate_bytes`,
  `witness_digest`.
- `execution.cpp`: `execute_region_v5`, mode helpers
  (`component_id_for_mode`, `actions_for_mode`,
  `supports_leased_execution`), signpost RAII, profile dump.
- `backends.cpp`: `CfThreadPool::{worker_loop,pool_for}`,
  `make_cpu_execution_backend`, `make_near_memory_execution_backend`,
  `make_cpu_fp_backend`, `valid_request`, `delta_at`/`apply`.
- `fp_segment.cpp`: `gamma_bound` (per-mode error bounds),
  segment builder, plan cache (`plan_cache_enabled`, FNV digest
  keys), `fp_mode_summary_of`.
- `dispatcher.cpp`: `sl_dispatch_region_int/fp`,
  `..._by_hash` variants, `dispatch_disabled`,
  `dispatch_debug`, `run_fallback`.
- `pipeline.cpp`: `run_v5_pipeline`, `same_generations`.
- `metal_backend.mm`: `make_metal_backend`, queueing
  (`next_queue`), buffer management
  (`ensure_index/output/staging_buffer`), `copy_back_span`,
  `load_metal_pipelines`.
- `nvptx_backend.cpp`: driver-API loader (`load`, `load_all`),
  stream/buffer lifecycle (`next_stream`, `quiesce_streams`,
  `release_buffers`), `select_ptx_source` (embedded PTX per
  kernel family), `make_nvptx_backend`, stats query.
- `experiments.cpp`: one `run_*` per CLI mode (sweeps, holdouts,
  energy, repro checks, wavefront, fp-certified, density,
  coverage, memory-classes, ard, autocoverage...).
- `formal_model.cpp`: `explore*` state-space enumerators,
  `encode*` state packing, `audit_lease_lifecycle` +
  `project_lease` (WP1 projection), `run_formal_model`.
- `main.cpp`: argument parsing → mode dispatch table.
- `stage6_tests.cpp`: `test_setenv`/`test_unsetenv` (portable env
  mutation), dispatcher tests, mutation tier driver, plus the
  lifecycle/async/capability test battery.

</details>

## Appendix D — Documentation and plan files, expanded

- **`docs/plans/PLAN_A_GUARD.md`** — in-band carrier alternative:
  compiler knowledge as self-checking guard branches + cloned
  specialised bodies, deployable without sidecar records.
  Superseded in practice by the embedded-SEML + dispatcher design
  (A0/A1), kept as the contrasting design record.
- **`PLAN_B_DISTANCE.md`** — the wavefront contract design:
  level semantics, bitwise-identity argument for (1,1) weights,
  blocked variant, and the staged implementation that §7's
  recognizers completed.
- **`PLAN_C_PREFETCH.md`** — verified-pairing software prefetch
  pipelining for CPU: pairing prefetch distance to the certified
  window stream instead of guessing.
- **`PLAN_D_SEG_CERT.md`** — SEG-CERT phased plan (bound
  formulas, promotion policy, harness design) realised by
  `fp_segment.cpp` + NVPTX kernels.
- **`PLAN_E_DENSITY.md`** — sparsity-adaptive compaction:
  element-count evidence licensing compact execution at low
  density (measured 5.25× @1%, fallback ≥20%).
- **`PLAN_F_DEFER.md`** — deferred lowering of hot regions from
  embedded IR (living-binary adjacent; scoped, not implemented).
- **`PLAN_G_LIVING_BINARY.md`** — whole-program manifests with
  persistent specialisation across runs (design only).
- **`PLAN_H_CONSTRAINT_BINARY.md`** — constraint-carrying
  binaries; the gem5-gated hardware-facing plan (P8).
- **`PLAN_I_ML.md` / `PLAN_I_BRANCH.md`** — ML-gated verification
  (learned prediction, runtime proof): an experiment branch,
  deliberately not mainline; `docs/features/13_ml_branch.md`
  records why.
- **`PLAN_J_MEMORY_SEMANTICS.md`** — semantic memory spaces:
  phase 1 (memory classes in contracts/evidence) implemented;
  deeper spaces remain design.
- **`PLAN_K_SEEDED_BINARY.md`** — forecast-seeded binaries
  (predictor seeding from certified profiles; gem5-adjacent).
- **`PLAN_L_ALGORITHMIC_DESCRIPTORS.md`** — ARD: algorithmic
  region descriptors beyond loop shapes (`--ard-reduce` probe
  exists in `experiments.cpp`).
- **`PLAN_M_NEGOTIATED_BINDINGS.md`** — NSB: runtime-negotiated
  bindings between contracts and providers (design).
- **`PLAN_N_CERTIFIED_WRITE_STREAMS.md`** — CWS: write-coverage
  certification (implemented; `--write-coverage` measures RFO
  elision, honest 100%/0% dense/sparse denominators).
- **`PLAN_O_REUSE_LIFETIME.md`** — reuse-lifetime descriptors
  for certificate/plan reuse across steps (PIC `--freeze/--reuse`
  is the concrete instance).
- **`docs/plans/AUTOMATION.md`** — A0 dispatcher + A1 transform
  design *and* implementation record (eligibility rules, hash
  lookup, masked-check principle).
- **`docs/plans/INSTALLER.md`** — installer design + implemented
  status incl. the Windows/MSYS2 variant and its quirks
  (g++ archive, staged `omp.h`, PE embedded reader).
- **`docs/plans/MECHANISATION_SCOPING.md`** — WP0–WP4 scoping
  with done-records: gate wiring → lifecycle audit → spec/CBMC →
  drift gate → Coq delta-equivalence, with estimates vs actuals.
- **`docs/plans/PIC_FOLLOWUPS.md`** — F1 CIC-4 recognizer work,
  F2 FP plan cache, F3 certificate reuse + the cache-hit bug
  they jointly exposed and fixed.
- **`docs/COMPILER_ABI.md`** — the freeze policy (additive-only
  fields, version negotiation) that schema changes must obey;
  ranked-destination support, if ever added, starts here.
- **`docs/THREAT_MODEL.md`** — T1–T12 (forged contracts, lying
  backends, TOCTOU on buffers, key custody…) with the mitigation
  each maps to in code.
- **`docs/WINDOWS.md`** — the three Windows paths with verified
  commands per path (WSL2 recommended; MSYS2 native verified
  2026-12-13; Docker documented).
- **`docs/PERFORMANCE_ANALYSIS.md`** — the numbers warehouse:
  feature table (§2), verification evidence (§3), P4 overhead
  decomposition (§4), and the shipped-with-tax gate disposition.
- **`docs/TECHNICAL_REPORT.md`** — prototype report #1: the
  original idea, early measurements, and limitations as first
  understood (historical baseline for claims made later).
- **`docs/HANDOFF.md`** — attach here for current truth: dated
  bullets per increment with exact verification commands and
  honest negatives (PIC losses, wavefront `-O2` history, NVPTX
  managed-memory hazards).










<details>
<summary>Appendix E — Complete tracked-file index (all 588 paths; click to expand)</summary>

## Appendix E — Complete tracked-file index

Every tracked file (588), grouped by top-level directory. `export_latest/` entries mirror canonical files (§14); `checkpoints/` §14. Line counts omitted here for brevity — see §3 for subtotals.

### `(root)/` (7 files)

- `.gitattributes`
- `.gitignore`
- `LICENSE`
- `README.md`
- `contract_from_llvm.json`
- `export_latest.zip`
- `export_latest.zip.sha256`

### `.github/` (3 files)

- `.github/workflows/ci.yml`
- `.github/workflows/full-tests.yml`
- `.github/workflows/nightly-mutation.yml`

### `Formula/` (1 files)

- `Formula/semantic-leases.rb`

### `checkpoints/` (18 files)

- `checkpoints/v5-v10/contract_test_v5_10_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_1_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_2_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_3_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_4_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_5_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_6_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_7_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_8_checkpoint.cpp`
- `checkpoints/v5-v10/contract_test_v5_checkpoint.cpp`
- `checkpoints/v5-v10/contract_v5_10_checkpoint.json`
- `checkpoints/v5-v10/contract_v5_1_checkpoint.json`
- `checkpoints/v5-v10/contract_v5_2_checkpoint.json`
- `checkpoints/v5-v10/contract_v5_5_checkpoint.json`
- `checkpoints/v5-v10/contract_v5_6_checkpoint.json`
- `checkpoints/v5-v10/contract_v5_7_checkpoint.json`
- `checkpoints/v5-v10/contract_v5_8_checkpoint.json`
- `checkpoints/v5-v10/contract_v5_checkpoint.json`

### `compiler/` (64 files)

- `compiler/BUGS.md`
- `compiler/indirect_update_demo.cpp`
- `compiler/indirect_update_pass.cpp`
- `compiler/indirect_update_pass_v5_3_checkpoint.cpp`
- `compiler/tests/negative/conditional_update.cpp`
- `compiler/tests/negative/container_field_ptr.cpp`
- `compiler/tests/negative/container_member_array.cpp`
- `compiler/tests/negative/container_two_fields.cpp`
- `compiler/tests/negative/container_vector_op.cpp`
- `compiler/tests/negative/direct_index.cpp`
- `compiler/tests/negative/fp_mixed_in.cpp`
- `compiler/tests/negative/fp_mixed_out.cpp`
- `compiler/tests/negative/fp_mul.cpp`
- `compiler/tests/negative/fp_overwrite.cpp`
- `compiler/tests/negative/fp_sub.cpp`
- `compiler/tests/negative/fp_work.cpp`
- `compiler/tests/negative/gep_aliased.cpp`
- `compiler/tests/negative/overflow_nsw.cpp`
- `compiler/tests/negative/potentially_aliased.cpp`
- `compiler/tests/negative/straight_line_update.cpp`
- `compiler/tests/negative/unknown_call.cpp`
- `compiler/tests/negative/unknown_call_elsewhere.cpp`
- `compiler/tests/negative/unsupported_reduction.cpp`
- `compiler/tests/negative/wavefront_bad.cpp`
- `compiler/tests/negative/wavefront_dyn_nomargin.cpp`
- `compiler/tests/negative/wavefront_dyn_widepos_dep.cpp`
- `compiler/tests/negative/wavefront_dyn_widepos_nomargin.cpp`
- `compiler/tests/negative/wavefront_huge_nomargin.cpp`
- `compiler/tests/positive/fp_const.cpp`
- `compiler/tests/positive/fp_gather_double.cpp`
- `compiler/tests/positive/fp_indirect_add.cpp`
- `compiler/tests/positive/indirect_add.cpp`
- `compiler/tests/positive/indirect_add_affine_index.cpp`
- `compiler/tests/positive/indirect_add_cast.cpp`
- `compiler/tests/positive/indirect_add_constant_trip.cpp`
- `compiler/tests/positive/indirect_add_gather.cpp`
- `compiler/tests/positive/indirect_add_noalias.cpp`
- `compiler/tests/positive/indirect_add_scaled_index.cpp`
- `compiler/tests/positive/indirect_add_variable_names.cpp`
- `compiler/tests/positive/indirect_masked.cpp`
- `compiler/tests/positive/indirect_min.cpp`
- `compiler/tests/positive/indirect_overwrite.cpp`
- `compiler/tests/positive/indirect_sub_constant.cpp`
- `compiler/tests/positive/indirect_xor_work.cpp`
- `compiler/tests/positive/multi_function.cpp`
- `compiler/tests/positive/multi_region.cpp`
- `compiler/tests/positive/omp_parallel_for.cpp`
- `compiler/tests/positive/pic_cic4.cpp`
- `compiler/tests/positive/sparse_axpy.cpp`
- `compiler/tests/positive/wavefront_1d.cpp`
- `compiler/tests/positive/wavefront_dyn.cpp`
- `compiler/tests/positive/wavefront_dyn_huge.cpp`
- `compiler/tests/positive/wavefront_dyn_wide.cpp`
- `compiler/tests/positive/wavefront_dyn_widepos.cpp`
- `compiler/tests/positive/wavefront_dynflat.cpp`
- `compiler/tests/positive/wavefront_gs.cpp`
- `compiler/tests/positive/wavefront_gs2.cpp`
- `compiler/tests/positive/wavefront_huge2d.cpp`
- `compiler/tests/positive/wavefront_strided1d.cpp`
- `compiler/tests/positive/wavefront_strided2d.cpp`
- `compiler/tests/positive/wavefront_wide2d.cpp`
- `compiler/tests/positive/while_loop.cpp`
- `compiler/tests/run_opt_levels.sh`
- `compiler/tests/run_tests.sh`

### `demo/` (17 files)

- `demo/automated/README.md`
- `demo/automated/auto_demo.cpp`
- `demo/benefit/README.md`
- `demo/benefit/benefit_demo.cpp`
- `demo/macos/Package.swift`
- `demo/macos/README.md`
- `demo/macos/Sources/SemanticLeasesDemo/main.swift`
- `demo/multi_tu/kernel.cpp`
- `demo/multi_tu/kernel.hpp`
- `demo/multi_tu/main.cpp`
- `demo/multi_tu/run_smoke.sh`
- `demo/multi_tu/worker.cpp`
- `demo/pic_sim/README.md`
- `demo/pic_sim/pic_sim.cpp`
- `demo/pic_sim/run_sweep.sh`
- `demo/python/demo.py`
- `demo/showcase_optimisation.cpp`

### `docs/` (64 files)

- `docs/COMPILER_ABI.md`
- `docs/CUDA_BACKEND_NOTES.md`
- `docs/DECISION_LIST.md`
- `docs/DEMO_GALLERY.md`
- `docs/DISTANCE_PROPOSAL.md`
- `docs/FEATURE_LIST.md`
- `docs/FEATURE_SUMMARY.md`
- `docs/FILES_NEEDED.md`
- `docs/FILE_GUIDE.md`
- `docs/FIX_PLAN.md`
- `docs/FOCUS_B_D.md`
- `docs/FOCUS_SIX.md`
- `docs/FULL_COMPILER_PLAN.md`
- `docs/GUARD_PROPOSAL.md`
- `docs/HANDOFF.md`
- `docs/IMPLEMENTATION_OUTLOOK.md`
- `docs/INTEGRATION_PLANS.md`
- `docs/MANIFEST.md`
- `docs/MERGE_PLAN.md`
- `docs/PERFORMANCE_ANALYSIS.md`
- `docs/PROPOSAL_SPECULATION_FREE.md`
- `docs/RESULTS_2026-12-12.md`
- `docs/SCALING_PLAN.md`
- `docs/SEG_CERT_PROPOSAL.md`
- `docs/SEMANTIC_HINTS_SURVEY.md`
- `docs/TECHNICAL_REPORT.md`
- `docs/TEST_SUITE_PLAN.md`
- `docs/THEORY_B_D.md`
- `docs/THEORY_ML_VERIFICATION.md`
- `docs/THREAT_MODEL.md`
- `docs/WINDOWS.md`
- `docs/features/01_contract_emission.md`
- `docs/features/02_inspector_evidence.md`
- `docs/features/03_certificates_validator.md`
- `docs/features/04_permissions_leases.md`
- `docs/features/05_executor_backends.md`
- `docs/features/06_speculation_cache.md`
- `docs/features/07_seg_cert.md`
- `docs/features/08_distance_wavefront.md`
- `docs/features/09_write_coverage.md`
- `docs/features/10_memory_classes.md`
- `docs/features/11_numerical_modes.md`
- `docs/features/12_tooling_portability.md`
- `docs/features/13_ml_branch.md`
- `docs/plans/AUTOMATION.md`
- `docs/plans/INSTALLER.md`
- `docs/plans/MECHANISATION_SCOPING.md`
- `docs/plans/PIC_FOLLOWUPS.md`
- `docs/plans/PLAN_A_GUARD.md`
- `docs/plans/PLAN_B_DISTANCE.md`
- `docs/plans/PLAN_C_PREFETCH.md`
- `docs/plans/PLAN_D_SEG_CERT.md`
- `docs/plans/PLAN_E_DENSITY.md`
- `docs/plans/PLAN_F_DEFER.md`
- `docs/plans/PLAN_G_LIVING_BINARY.md`
- `docs/plans/PLAN_H_CONSTRAINT_BINARY.md`
- `docs/plans/PLAN_I_BRANCH.md`
- `docs/plans/PLAN_I_ML.md`
- `docs/plans/PLAN_J_MEMORY_SEMANTICS.md`
- `docs/plans/PLAN_K_SEEDED_BINARY.md`
- `docs/plans/PLAN_L_ALGORITHMIC_DESCRIPTORS.md`
- `docs/plans/PLAN_M_NEGOTIATED_BINDINGS.md`
- `docs/plans/PLAN_N_CERTIFIED_WRITE_STREAMS.md`
- `docs/plans/PLAN_O_REUSE_LIFETIME.md`

### `export_latest/` (284 files)

- `export_latest/.gitattributes`
- `export_latest/.github/workflows/ci.yml`
- `export_latest/.github/workflows/full-tests.yml`
- `export_latest/.github/workflows/nightly-mutation.yml`
- `export_latest/.gitignore`
- `export_latest/BUGS.md`
- `export_latest/LICENSE`
- `export_latest/README.md`
- `export_latest/contract_from_llvm.json`
- `export_latest/demo/automated/README.md`
- `export_latest/demo/automated/auto_demo.cpp`
- `export_latest/demo/benefit/README.md`
- `export_latest/demo/benefit/benefit_demo.cpp`
- `export_latest/demo/macos/Package.swift`
- `export_latest/demo/macos/README.md`
- `export_latest/demo/macos/Sources/SemanticLeasesDemo/main.swift`
- `export_latest/demo/multi_tu/kernel.cpp`
- `export_latest/demo/multi_tu/kernel.hpp`
- `export_latest/demo/multi_tu/main.cpp`
- `export_latest/demo/multi_tu/run_smoke.sh`
- `export_latest/demo/multi_tu/worker.cpp`
- `export_latest/demo/pic_sim/README.md`
- `export_latest/demo/pic_sim/pic_sim.cpp`
- `export_latest/demo/pic_sim/run_sweep.sh`
- `export_latest/demo/python/demo.py`
- `export_latest/demo/showcase_optimisation.cpp`
- `export_latest/docs/BUGS.md`
- `export_latest/docs/COMPILER_ABI.md`
- `export_latest/docs/CUDA_BACKEND_NOTES.md`
- `export_latest/docs/DECISION_LIST.md`
- `export_latest/docs/DEMO_GALLERY.md`
- `export_latest/docs/DISTANCE_PROPOSAL.md`
- `export_latest/docs/FEATURE_LIST.md`
- `export_latest/docs/FEATURE_SUMMARY.md`
- `export_latest/docs/FILES_NEEDED.md`
- `export_latest/docs/FILE_GUIDE.md`
- `export_latest/docs/FIX_PLAN.md`
- `export_latest/docs/FOCUS_B_D.md`
- `export_latest/docs/FOCUS_SIX.md`
- `export_latest/docs/FULL_COMPILER_PLAN.md`
- `export_latest/docs/GUARD_PROPOSAL.md`
- `export_latest/docs/HANDOFF.md`
- `export_latest/docs/IMPLEMENTATION_OUTLOOK.md`
- `export_latest/docs/INTEGRATION_PLANS.md`
- `export_latest/docs/MANIFEST.md`
- `export_latest/docs/PERFORMANCE_ANALYSIS.md`
- `export_latest/docs/PROPOSAL_SPECULATION_FREE.md`
- `export_latest/docs/RESULTS_2026-12-12.md`
- `export_latest/docs/SCALING_PLAN.md`
- `export_latest/docs/SEG_CERT_PROPOSAL.md`
- `export_latest/docs/SEMANTIC_HINTS_SURVEY.md`
- `export_latest/docs/TECHNICAL_REPORT.md`
- `export_latest/docs/TEST_SUITE_PLAN.md`
- `export_latest/docs/THEORY_B_D.md`
- `export_latest/docs/THEORY_ML_VERIFICATION.md`
- `export_latest/docs/THREAT_MODEL.md`
- `export_latest/docs/WINDOWS.md`
- `export_latest/docs/features/01_contract_emission.md`
- `export_latest/docs/features/02_inspector_evidence.md`
- `export_latest/docs/features/03_certificates_validator.md`
- `export_latest/docs/features/04_permissions_leases.md`
- `export_latest/docs/features/05_executor_backends.md`
- `export_latest/docs/features/06_speculation_cache.md`
- `export_latest/docs/features/07_seg_cert.md`
- `export_latest/docs/features/08_distance_wavefront.md`
- `export_latest/docs/features/09_write_coverage.md`
- `export_latest/docs/features/10_memory_classes.md`
- `export_latest/docs/features/11_numerical_modes.md`
- `export_latest/docs/features/12_tooling_portability.md`
- `export_latest/docs/features/13_ml_branch.md`
- `export_latest/docs/plans/AUTOMATION.md`
- `export_latest/docs/plans/INSTALLER.md`
- `export_latest/docs/plans/MECHANISATION_SCOPING.md`
- `export_latest/docs/plans/PIC_FOLLOWUPS.md`
- `export_latest/docs/plans/PLAN_A_GUARD.md`
- `export_latest/docs/plans/PLAN_B_DISTANCE.md`
- `export_latest/docs/plans/PLAN_C_PREFETCH.md`
- `export_latest/docs/plans/PLAN_D_SEG_CERT.md`
- `export_latest/docs/plans/PLAN_E_DENSITY.md`
- `export_latest/docs/plans/PLAN_F_DEFER.md`
- `export_latest/docs/plans/PLAN_G_LIVING_BINARY.md`
- `export_latest/docs/plans/PLAN_H_CONSTRAINT_BINARY.md`
- `export_latest/docs/plans/PLAN_I_BRANCH.md`
- `export_latest/docs/plans/PLAN_I_ML.md`
- `export_latest/docs/plans/PLAN_J_MEMORY_SEMANTICS.md`
- `export_latest/docs/plans/PLAN_K_SEEDED_BINARY.md`
- `export_latest/docs/plans/PLAN_L_ALGORITHMIC_DESCRIPTORS.md`
- `export_latest/docs/plans/PLAN_M_NEGOTIATED_BINDINGS.md`
- `export_latest/docs/plans/PLAN_N_CERTIFIED_WRITE_STREAMS.md`
- `export_latest/docs/plans/PLAN_O_REUSE_LIFETIME.md`
- `export_latest/llvm/BUGS.md`
- `export_latest/llvm/indirect_update_demo.cpp`
- `export_latest/llvm/indirect_update_pass.cpp`
- `export_latest/llvm/indirect_update_pass_v5_3_checkpoint.cpp`
- `export_latest/llvm/tests/negative/conditional_update.cpp`
- `export_latest/llvm/tests/negative/container_field_ptr.cpp`
- `export_latest/llvm/tests/negative/container_member_array.cpp`
- `export_latest/llvm/tests/negative/container_two_fields.cpp`
- `export_latest/llvm/tests/negative/container_vector_op.cpp`
- `export_latest/llvm/tests/negative/direct_index.cpp`
- `export_latest/llvm/tests/negative/fp_mixed_in.cpp`
- `export_latest/llvm/tests/negative/fp_mixed_out.cpp`
- `export_latest/llvm/tests/negative/fp_mul.cpp`
- `export_latest/llvm/tests/negative/fp_overwrite.cpp`
- `export_latest/llvm/tests/negative/fp_sub.cpp`
- `export_latest/llvm/tests/negative/fp_work.cpp`
- `export_latest/llvm/tests/negative/gep_aliased.cpp`
- `export_latest/llvm/tests/negative/overflow_nsw.cpp`
- `export_latest/llvm/tests/negative/potentially_aliased.cpp`
- `export_latest/llvm/tests/negative/straight_line_update.cpp`
- `export_latest/llvm/tests/negative/unknown_call.cpp`
- `export_latest/llvm/tests/negative/unknown_call_elsewhere.cpp`
- `export_latest/llvm/tests/negative/unsupported_reduction.cpp`
- `export_latest/llvm/tests/negative/wavefront_bad.cpp`
- `export_latest/llvm/tests/negative/wavefront_dyn_nomargin.cpp`
- `export_latest/llvm/tests/negative/wavefront_dyn_widepos_dep.cpp`
- `export_latest/llvm/tests/negative/wavefront_dyn_widepos_nomargin.cpp`
- `export_latest/llvm/tests/negative/wavefront_huge_nomargin.cpp`
- `export_latest/llvm/tests/positive/fp_const.cpp`
- `export_latest/llvm/tests/positive/fp_gather_double.cpp`
- `export_latest/llvm/tests/positive/fp_indirect_add.cpp`
- `export_latest/llvm/tests/positive/indirect_add.cpp`
- `export_latest/llvm/tests/positive/indirect_add_affine_index.cpp`
- `export_latest/llvm/tests/positive/indirect_add_cast.cpp`
- `export_latest/llvm/tests/positive/indirect_add_constant_trip.cpp`
- `export_latest/llvm/tests/positive/indirect_add_gather.cpp`
- `export_latest/llvm/tests/positive/indirect_add_noalias.cpp`
- `export_latest/llvm/tests/positive/indirect_add_scaled_index.cpp`
- `export_latest/llvm/tests/positive/indirect_add_variable_names.cpp`
- `export_latest/llvm/tests/positive/indirect_masked.cpp`
- `export_latest/llvm/tests/positive/indirect_min.cpp`
- `export_latest/llvm/tests/positive/indirect_overwrite.cpp`
- `export_latest/llvm/tests/positive/indirect_sub_constant.cpp`
- `export_latest/llvm/tests/positive/indirect_xor_work.cpp`
- `export_latest/llvm/tests/positive/multi_function.cpp`
- `export_latest/llvm/tests/positive/multi_region.cpp`
- `export_latest/llvm/tests/positive/omp_parallel_for.cpp`
- `export_latest/llvm/tests/positive/pic_cic4.cpp`
- `export_latest/llvm/tests/positive/sparse_axpy.cpp`
- `export_latest/llvm/tests/positive/wavefront_1d.cpp`
- `export_latest/llvm/tests/positive/wavefront_dyn.cpp`
- `export_latest/llvm/tests/positive/wavefront_dyn_huge.cpp`
- `export_latest/llvm/tests/positive/wavefront_dyn_wide.cpp`
- `export_latest/llvm/tests/positive/wavefront_dyn_widepos.cpp`
- `export_latest/llvm/tests/positive/wavefront_dynflat.cpp`
- `export_latest/llvm/tests/positive/wavefront_gs.cpp`
- `export_latest/llvm/tests/positive/wavefront_gs2.cpp`
- `export_latest/llvm/tests/positive/wavefront_huge2d.cpp`
- `export_latest/llvm/tests/positive/wavefront_strided1d.cpp`
- `export_latest/llvm/tests/positive/wavefront_strided2d.cpp`
- `export_latest/llvm/tests/positive/wavefront_wide2d.cpp`
- `export_latest/llvm/tests/positive/while_loop.cpp`
- `export_latest/llvm/tests/run_opt_levels.sh`
- `export_latest/llvm/tests/run_tests.sh`
- `export_latest/mlir/CMakeLists.txt`
- `export_latest/mlir/README.md`
- `export_latest/mlir/include/SemanticLeases/SemanticLeasesPass.h`
- `export_latest/mlir/lib/CMakeLists.txt`
- `export_latest/mlir/lib/SemanticLeasesPass.cpp`
- `export_latest/mlir/tests/affine_for.mlir`
- `export_latest/mlir/tests/affine_index_expr.mlir`
- `export_latest/mlir/tests/affine_load_index.mlir`
- `export_latest/mlir/tests/aliased_bases.mlir`
- `export_latest/mlir/tests/direct_index.mlir`
- `export_latest/mlir/tests/disjoint_views.mlir`
- `export_latest/mlir/tests/dynamic_disjoint_views.mlir`
- `export_latest/mlir/tests/dynamic_gap_views.mlir`
- `export_latest/mlir/tests/dynamic_unknown_views.mlir`
- `export_latest/mlir/tests/fp_const.mlir`
- `export_latest/mlir/tests/fp_gather.mlir`
- `export_latest/mlir/tests/fp_gather_f32.mlir`
- `export_latest/mlir/tests/fp_sub.mlir`
- `export_latest/mlir/tests/fp_work.mlir`
- `export_latest/mlir/tests/gpu_kernel_launch.mlir`
- `export_latest/mlir/tests/gpu_lowering_check.sh`
- `export_latest/mlir/tests/indirect_update.mlir`
- `export_latest/mlir/tests/linalg_indirect.mlir`
- `export_latest/mlir/tests/masked_if.mlir`
- `export_latest/mlir/tests/min_work.mlir`
- `export_latest/mlir/tests/multi_function.mlir`
- `export_latest/mlir/tests/nested_if.mlir`
- `export_latest/mlir/tests/nested_loop.mlir`
- `export_latest/mlir/tests/overlapping_views.mlir`
- `export_latest/mlir/tests/overwrite_gather.mlir`
- `export_latest/mlir/tests/rmw_cast.mlir`
- `export_latest/mlir/tests/run_tests.sh`
- `export_latest/mlir/tests/scaled_index.mlir`
- `export_latest/mlir/tests/scaled_subscript.mlir`
- `export_latest/mlir/tests/strided_disjoint_views.mlir`
- `export_latest/mlir/tests/strided_overlapping_views.mlir`
- `export_latest/mlir/tests/sub_constant.mlir`
- `export_latest/mlir/tests/tensor_2d_negative.mlir`
- `export_latest/mlir/tests/tensor_direct.mlir`
- `export_latest/mlir/tests/tensor_fp.mlir`
- `export_latest/mlir/tests/tensor_fp64.mlir`
- `export_latest/mlir/tests/tensor_indirect.mlir`
- `export_latest/mlir/tests/tensor_mixed.mlir`
- `export_latest/mlir/tests/tensor_multi.mlir`
- `export_latest/mlir/tests/trip_count_empty.mlir`
- `export_latest/mlir/tests/unknown_call_scoping.mlir`
- `export_latest/mlir/tests/wavefront_gs.mlir`
- `export_latest/mlir/tests/xor_array.mlir`
- `export_latest/mlir/tools/CMakeLists.txt`
- `export_latest/mlir/tools/semantic-leases-opt/CMakeLists.txt`
- `export_latest/mlir/tools/semantic-leases-opt/semantic-leases-opt.cpp`
- `export_latest/schema/semantic_requirements.schema.json`
- `export_latest/scripts/build_llvm_plugin.sh`
- `export_latest/scripts/docker/Dockerfile.dev`
- `export_latest/scripts/energy_check.sh`
- `export_latest/scripts/gem5/README.md`
- `export_latest/scripts/install.ps1`
- `export_latest/scripts/install.sh`
- `export_latest/scripts/llvm_env.sh`
- `export_latest/scripts/mechanisation/coq/CheckAssumptions.v`
- `export_latest/scripts/mechanisation/coq/DeltaEquivalence.v`
- `export_latest/scripts/mechanisation/coq/run_coqc.sh`
- `export_latest/scripts/mechanisation/lifecycle_fsm.c`
- `export_latest/scripts/mechanisation/lifecycle_fsm.h`
- `export_latest/scripts/mechanisation/lifecycle_harness.c`
- `export_latest/scripts/mechanisation/lifecycle_spec.py`
- `export_latest/scripts/mechanisation/run_cbmc.sh`
- `export_latest/scripts/o2_parity.sh`
- `export_latest/scripts/package_release.sh`
- `export_latest/scripts/semantic-leases-clang.sh`
- `export_latest/scripts/verify_linux_vm.sh`
- `export_latest/scripts/windows/setup_wsl2.ps1`
- `export_latest/semantic-leases-v5_16/CMakeLists.txt`
- `export_latest/semantic-leases-v5_16/CMakePresets.json`
- `export_latest/semantic-leases-v5_16/Makefile`
- `export_latest/semantic-leases-v5_16/README.md`
- `export_latest/semantic-leases-v5_16/fuzz_corpus/seed_binary`
- `export_latest/semantic-leases-v5_16/fuzz_corpus/seed_empty.json`
- `export_latest/semantic-leases-v5_16/fuzz_corpus/seed_truncated.json`
- `export_latest/semantic-leases-v5_16/fuzz_corpus/seed_valid.json`
- `export_latest/semantic-leases-v5_16/fuzz_corpus/seed_wrong_types.json`
- `export_latest/semantic-leases-v5_16/fuzz_parser.cpp`
- `export_latest/semantic-leases-v5_16/include/semantic_leases.hpp`
- `export_latest/semantic-leases-v5_16/include/semantic_leases_c.h`
- `export_latest/semantic-leases-v5_16/metadata/contract_from_llvm.json`
- `export_latest/semantic-leases-v5_16/src/adversarial.cpp`
- `export_latest/semantic-leases-v5_16/src/backends.cpp`
- `export_latest/semantic-leases-v5_16/src/c_api.cpp`
- `export_latest/semantic-leases-v5_16/src/dispatcher.cpp`
- `export_latest/semantic-leases-v5_16/src/evidence.cpp`
- `export_latest/semantic-leases-v5_16/src/execution.cpp`
- `export_latest/semantic-leases-v5_16/src/experiments.cpp`
- `export_latest/semantic-leases-v5_16/src/formal_model.cpp`
- `export_latest/semantic-leases-v5_16/src/fp_segment.cpp`
- `export_latest/semantic-leases-v5_16/src/fuzz.cpp`
- `export_latest/semantic-leases-v5_16/src/leases.cpp`
- `export_latest/semantic-leases-v5_16/src/main.cpp`
- `export_latest/semantic-leases-v5_16/src/metadata.cpp`
- `export_latest/semantic-leases-v5_16/src/metal_backend.mm`
- `export_latest/semantic-leases-v5_16/src/metal_backend_stub.cpp`
- `export_latest/semantic-leases-v5_16/src/metal_tests.cpp`
- `export_latest/semantic-leases-v5_16/src/numerical.cpp`
- `export_latest/semantic-leases-v5_16/src/nvptx_backend.cpp`
- `export_latest/semantic-leases-v5_16/src/nvptx_tests.cpp`
- `export_latest/semantic-leases-v5_16/src/pipeline.cpp`
- `export_latest/semantic-leases-v5_16/src/profile_timers.hpp`
- `export_latest/semantic-leases-v5_16/src/stage5_tests.cpp`
- `export_latest/semantic-leases-v5_16/src/stage6_tests.cpp`
- `export_latest/semantic-leases-v5_16/src/test_contract.hpp`
- `export_latest/tests/contract/run_tests.sh`
- `export_latest/tests/end_to_end/run_tests.sh`
- `export_latest/tests/equivalence/affine.cpp`
- `export_latest/tests/equivalence/affine.mlir`
- `export_latest/tests/equivalence/aliased.cpp`
- `export_latest/tests/equivalence/aliased.mlir`
- `export_latest/tests/equivalence/direct.cpp`
- `export_latest/tests/equivalence/direct.mlir`
- `export_latest/tests/equivalence/fuzz_equivalence.py`
- `export_latest/tests/equivalence/multi_function.cpp`
- `export_latest/tests/equivalence/multi_function.mlir`
- `export_latest/tests/equivalence/nested.cpp`
- `export_latest/tests/equivalence/nested.mlir`
- `export_latest/tests/equivalence/normalize.py`
- `export_latest/tests/equivalence/run_tests.sh`
- `export_latest/tests/equivalence/scaled.cpp`
- `export_latest/tests/equivalence/scaled.mlir`
- `export_latest/tests/equivalence/unknown_call.cpp`
- `export_latest/tests/equivalence/unknown_call.mlir`
- `export_latest/tests/run_tests.sh`
- `export_latest/tests/validate_contracts.py`

### `mlir/` (51 files)

- `mlir/CMakeLists.txt`
- `mlir/README.md`
- `mlir/include/SemanticLeases/SemanticLeasesPass.h`
- `mlir/lib/CMakeLists.txt`
- `mlir/lib/SemanticLeasesPass.cpp`
- `mlir/tests/affine_for.mlir`
- `mlir/tests/affine_index_expr.mlir`
- `mlir/tests/affine_load_index.mlir`
- `mlir/tests/aliased_bases.mlir`
- `mlir/tests/direct_index.mlir`
- `mlir/tests/disjoint_views.mlir`
- `mlir/tests/dynamic_disjoint_views.mlir`
- `mlir/tests/dynamic_gap_views.mlir`
- `mlir/tests/dynamic_unknown_views.mlir`
- `mlir/tests/fp_const.mlir`
- `mlir/tests/fp_gather.mlir`
- `mlir/tests/fp_gather_f32.mlir`
- `mlir/tests/fp_sub.mlir`
- `mlir/tests/fp_work.mlir`
- `mlir/tests/gpu_kernel_launch.mlir`
- `mlir/tests/gpu_lowering_check.sh`
- `mlir/tests/indirect_update.mlir`
- `mlir/tests/linalg_indirect.mlir`
- `mlir/tests/masked_if.mlir`
- `mlir/tests/min_work.mlir`
- `mlir/tests/multi_function.mlir`
- `mlir/tests/nested_if.mlir`
- `mlir/tests/nested_loop.mlir`
- `mlir/tests/overlapping_views.mlir`
- `mlir/tests/overwrite_gather.mlir`
- `mlir/tests/rmw_cast.mlir`
- `mlir/tests/run_tests.sh`
- `mlir/tests/scaled_index.mlir`
- `mlir/tests/scaled_subscript.mlir`
- `mlir/tests/strided_disjoint_views.mlir`
- `mlir/tests/strided_overlapping_views.mlir`
- `mlir/tests/sub_constant.mlir`
- `mlir/tests/tensor_2d_negative.mlir`
- `mlir/tests/tensor_direct.mlir`
- `mlir/tests/tensor_fp.mlir`
- `mlir/tests/tensor_fp64.mlir`
- `mlir/tests/tensor_indirect.mlir`
- `mlir/tests/tensor_mixed.mlir`
- `mlir/tests/tensor_multi.mlir`
- `mlir/tests/trip_count_empty.mlir`
- `mlir/tests/unknown_call_scoping.mlir`
- `mlir/tests/wavefront_gs.mlir`
- `mlir/tests/xor_array.mlir`
- `mlir/tools/CMakeLists.txt`
- `mlir/tools/semantic-leases-opt/CMakeLists.txt`
- `mlir/tools/semantic-leases-opt/semantic-leases-opt.cpp`

### `scripts/` (20 files)

- `scripts/build_llvm_plugin.sh`
- `scripts/docker/Dockerfile.dev`
- `scripts/energy_check.sh`
- `scripts/gem5/README.md`
- `scripts/install.ps1`
- `scripts/install.sh`
- `scripts/llvm_env.sh`
- `scripts/mechanisation/coq/CheckAssumptions.v`
- `scripts/mechanisation/coq/DeltaEquivalence.v`
- `scripts/mechanisation/coq/run_coqc.sh`
- `scripts/mechanisation/lifecycle_fsm.c`
- `scripts/mechanisation/lifecycle_fsm.h`
- `scripts/mechanisation/lifecycle_harness.c`
- `scripts/mechanisation/lifecycle_spec.py`
- `scripts/mechanisation/run_cbmc.sh`
- `scripts/o2_parity.sh`
- `scripts/package_release.sh`
- `scripts/semantic-leases-clang.sh`
- `scripts/verify_linux_vm.sh`
- `scripts/windows/setup_wsl2.ps1`

### `semantic-leases-v5_16/` (37 files)

- `semantic-leases-v5_16/CMakeLists.txt`
- `semantic-leases-v5_16/CMakePresets.json`
- `semantic-leases-v5_16/Makefile`
- `semantic-leases-v5_16/README.md`
- `semantic-leases-v5_16/fuzz_corpus/seed_binary`
- `semantic-leases-v5_16/fuzz_corpus/seed_empty.json`
- `semantic-leases-v5_16/fuzz_corpus/seed_truncated.json`
- `semantic-leases-v5_16/fuzz_corpus/seed_valid.json`
- `semantic-leases-v5_16/fuzz_corpus/seed_wrong_types.json`
- `semantic-leases-v5_16/fuzz_parser.cpp`
- `semantic-leases-v5_16/include/semantic_leases.hpp`
- `semantic-leases-v5_16/include/semantic_leases_c.h`
- `semantic-leases-v5_16/metadata/contract_from_llvm.json`
- `semantic-leases-v5_16/src/adversarial.cpp`
- `semantic-leases-v5_16/src/backends.cpp`
- `semantic-leases-v5_16/src/c_api.cpp`
- `semantic-leases-v5_16/src/dispatcher.cpp`
- `semantic-leases-v5_16/src/evidence.cpp`
- `semantic-leases-v5_16/src/execution.cpp`
- `semantic-leases-v5_16/src/experiments.cpp`
- `semantic-leases-v5_16/src/formal_model.cpp`
- `semantic-leases-v5_16/src/fp_segment.cpp`
- `semantic-leases-v5_16/src/fuzz.cpp`
- `semantic-leases-v5_16/src/leases.cpp`
- `semantic-leases-v5_16/src/main.cpp`
- `semantic-leases-v5_16/src/metadata.cpp`
- `semantic-leases-v5_16/src/metal_backend.mm`
- `semantic-leases-v5_16/src/metal_backend_stub.cpp`
- `semantic-leases-v5_16/src/metal_tests.cpp`
- `semantic-leases-v5_16/src/numerical.cpp`
- `semantic-leases-v5_16/src/nvptx_backend.cpp`
- `semantic-leases-v5_16/src/nvptx_tests.cpp`
- `semantic-leases-v5_16/src/pipeline.cpp`
- `semantic-leases-v5_16/src/profile_timers.hpp`
- `semantic-leases-v5_16/src/stage5_tests.cpp`
- `semantic-leases-v5_16/src/stage6_tests.cpp`
- `semantic-leases-v5_16/src/test_contract.hpp`

### `tests/` (22 files)

- `tests/contract/run_tests.sh`
- `tests/end_to_end/run_tests.sh`
- `tests/equivalence/__pycache__/normalize.cpython-313.pyc`
- `tests/equivalence/affine.cpp`
- `tests/equivalence/affine.mlir`
- `tests/equivalence/aliased.cpp`
- `tests/equivalence/aliased.mlir`
- `tests/equivalence/direct.cpp`
- `tests/equivalence/direct.mlir`
- `tests/equivalence/fuzz_equivalence.py`
- `tests/equivalence/multi_function.cpp`
- `tests/equivalence/multi_function.mlir`
- `tests/equivalence/nested.cpp`
- `tests/equivalence/nested.mlir`
- `tests/equivalence/normalize.py`
- `tests/equivalence/run_tests.sh`
- `tests/equivalence/scaled.cpp`
- `tests/equivalence/scaled.mlir`
- `tests/equivalence/unknown_call.cpp`
- `tests/equivalence/unknown_call.mlir`
- `tests/run_tests.sh`
- `tests/validate_contracts.py`

</details>

<details>
<summary>Appendix F — Runtime internals reference (click to expand)</summary>

## Appendix F — Runtime internals reference

### F.1 `semantic_leases.hpp` type inventory

The header is the runtime's vocabulary; every TU includes it and
the C++ API surface is exactly its declarations.

**Contract side.** `SemanticRequirements` is the parsed region:
identity (`region_id`, `requirements_hash`, producing function),
geometry (`trip_count` with −1 = dynamic/unknown and 0 = empty —
the distinction BUGS #16 exists to protect), index expression
(`index_expr_kind` ∈ {index, affine, scaled, offset},
`index_expr_form` canonical string e.g. `"3*iv-2"`), budgets
(`window_size`, `max_inspected_elements`,
`minimum_parallel_iterations` — trip-derived when the compiler
could prove a bound, defaults otherwise), dependence
(`reduction` enum, `conflict_free` obligation level, delta
description: `delta_kind` ∈ {constant, array, work} plus
`delta_constant` (int64; FP constants are IEEE bits),
`delta_base` name, `work_scale`), numerics (`semantics`
integer_modular vs floating_point_relaxed, `numerical_mode`
strict/relaxed, `value_width_bits` 32/64, FP tolerance fields),
effects (`unknown_calls`), aliasing (`index_output_alias`
required/proved_disjoint), memory classes (Plan J labels),
density and write-coverage claims, and the wavefront block
(requested flag, width with −1 = dynamic/0 = 1-D, min_distance).
`parse_requirements(json)` is fail-closed: type/shape violations
throw; unknown *fields* are tolerated for forward compatibility
(schema negotiation), unknown *obligations* are not.
`parse_regions(document)` selects by `--region` index and
preserves hashes byte-for-byte.

**Permission side.** The lattice `Permission` orders
Sequential < AtomicParallel < ConflictFreeParallel plus the
orthogonal NearMemoryStaged and WavefrontParallel permissions;
`permission_join/meet` combine contract claims with measured
evidence, `permission_allows` gates execution, and
`guarantees_match` checks a backend's declared guarantees
against a plan before any work starts (capability-mismatch
fail-closed). Components are described by
`ComponentDescriptor{id, kind, supports_*}` — CPU component 0,
near-memory component 1 (staged), reproducible-FP component
flags (`supports_fp_tree`, `supports_fp_partial4`,
`supports_fp64_accum`, `fp_bitwise_deterministic`) that FP
segment execution checks before choosing a mode.

**Lease side.** `LeaseManager` owns the lifecycle FSM the
formal models mirror: states include Issued/Active,
Submitted (in-flight), Completed, Failed, Cancelled, Revoked
(cause-tagged: generation change, ownership loss, component
failure, migration), Expired; transitions are cause-specific
window/component/invocation-scoped (`expire_window`,
`revoke_window`, `revoke_stale`, `revoke_ownership_loss`,
`revoke_component_failure`, `revoke_migration`). Leases bind
(region hash, object generations, window) and are one-shot:
retirement is legal only after completion, failed async use
is terminal (never retried), cancel of in-flight work is
refused. `ObjectGenerations{index, output}` stamp the buffers
the evidence was measured on.

**Cost side.** `CostModel` carries calibrated terms (launch
overhead, per-iteration and per-byte rates, accelerator
transfer terms); `load_cost_model` reads overrides from the
environment/file. Defaults are sweep-calibrated on this
project's hardware (Docker calibration: launch ≈59.5 µs,
0.64 ns/iter, 0.036 ns/B) — the numbers are data, re-measurable
via `--nvptx-sweep`/`--nvptx-holdout`, not constants of nature.

**Execution side.** `ExecutionBackendSet` bundles mechanism
pointers by mode (conflict_free, atomic, staged, fp) plus
`pipeline_depth` and `accelerator_kind`;
`AcceleratorStats` counts windows/iterations actually executed
per backend (the `CF=… Atomic=…` profile line). `V5RunResult`
returns the three pipeline stage timings with certs, schedules,
and leases for `execute_region_v5` to consume — the split that
lets experiments attribute time to evidence vs validation vs
scheduling vs apply.

### F.2 Executor mode × backend eligibility matrix

Eligibility is decided by the pipeline (evidence + lattice),
never by backends; backends merely declare capabilities the
preflight checks. `✓` = executes that mode; `✗` = capability
query refuses (plan rejected fail-closed if matched).

| Mode | CPU pools | Near-memory model | Metal | NVPTX |
|---|---|---|---|---|
| ConflictFreeParallel | ✓ plain stores | ✓ | ✓ kernels | ✓ kernels |
| AtomicParallel (integer) | ✓ fetch_add | ✓ | ✓ device atomics | ✓ red.global.add |
| NearMemoryStaged | — | ✓ dense+hash staging | ✓ staged kernels | ✓ staged kernels |
| WavefrontParallel | ✓ level engine | — | — (serial fallback) | — (serial fallback) |
| FP certified plans | ✓ CPU FP backend | — | FP slot, non-bitwise (deterministic contracts fail closed) | ✓ segment kernels, bitwise-verified |
| Sequential fallback | ✓ always | ✓ | ✓ | ✓ |

Notes: Metal/NVPTX staged adapters report the near-memory
component (id 1) and execute *only* staged windows — they are
mechanisms for a tier the scheduler already chose. Wavefront
execution on accelerators is intentionally absent: level
barriers per anti-diagonal make GPU launch overhead dominate;
the CPU level engine owns that mode. FP on Metal is
bound-compliant but reassociation makes bitwise determinism
unattainable, so deterministic FP contracts fail closed there
rather than silently changing results.

### F.3 Pipeline stages in detail

`run_v5_pipeline` per window:

1. **Slice.** Iteration range from budgets; index/delta/output
   spans derived. Sampled-evidence mode may subsample when the
   contract allows (never silently).
2. **Inspect** (`evidence.cpp`): bounds check against output
   extent; distinctness via sector bitmap (span-proportional,
   thread-local buffers); destination min/max/span; write
   coverage (distinct cells touched ÷ span); memory-class
   hints from plan claims; wavefront geometry (level of each
   access under the contract's weights); FP segment statistics
   (per-destination n/scale when destinations repeat).
3. **Validate.** Independent re-derivation of every claim the
   certificate asserts (digest-first: hash mismatch rejects
   before semantics are even read); obligation tokens checked
   against measured facts; plan verification
   (`verify_plan` — the 864-case cross-checked logic).
4. **Schedule.** Mode per window by lattice join of
   (contract obligations ∧ evidence ∧ backend capabilities ∧
   cost model). Wavefront windows schedule by level with hard
   barriers between levels; blocked variant commits ≤B
   iterations per barrier when min_distance ≥ B.
5. **Lease.** One-shot leases issued bound to
   (hash, generations, window); submission marks in-flight;
   completion (or terminal failure) is the only retirement path.

Costs measured on the gate workload (P4): leases themselves are
~0.04 ms of a 46 ms CPU total — the tax is evidence and prep,
not permission bookkeeping (see `PERFORMANCE_ANALYSIS.md` §4
for the full decomposition and the thread-local-buffer fix).

### F.4 FP segment planning (`fp_segment.cpp`) in detail

One sort per window groups updates by destination. Per segment:
`n` (count), scale `S = Σ|delta|` magnitude bound, and a
compensated fp64 "exact" estimate used only for bound
computation (never as the result). Mode selection picks the
cheapest ladder rung whose proven bound meets
`allowed_abs = rel_tol·|exact| + abs_ulps·u32·S`:
Sequential γₙ(u)·S, Tree γ_(⌈log₂n⌉+1)(u)·S, Partial4
γ_(⌈n/4⌉+2)(u)·S, Neumaier compensated summation with the
factor-2 safety on the published bound (the Ogita–Rump–Oishi
bound has been wrong in print before — the factor 2 plus the
100k-config randomised harness are the empirical backstop),
Fp64Accum (exact-to-fp64 accumulation where width allows).
Promotion rate (segments needing a stronger rung than Tree)
is reported per tolerance: 2.5% uniform / 13.7% zipf @1e-4 (M4).
Plans are digest-cached (FIFO 64) keyed on
(index bytes, delta bytes, tolerance, width) — the PIC
`--freeze` path measures ~8% from this alone; cross-step
certificate reuse (`--reuse`) adds the lease-level reuse.

### F.5 NVPTX backend internals

- **Loading.** A local declaration subset of the CUDA driver API
  is resolved via `dlopen("libcuda.so.1")` (`load_all`); absence
  → factories return unavailable and suites SKIP. No toolkit,
  no compile-time CUDA dependency — the runtime builds anywhere.
- **Kernels (embedded PTX strings, `.target sm_90`, JIT by host
  driver):** conflict-free scatter (plain stores, bounds-guarded
  against the authorised span), integer-atomic scatter
  (`red.global.add`/`atomicAdd` family incl. xor/min variants
  tests exercise), staged dense/sparse reductions through
  scratch buffers, FP segment-plan kernel (one thread per
  segment executing the certified association on-device),
  vec2/vec4 contiguous fast paths, constant-delta variants.
- **Memory.** Managed allocations (`cuMemAllocManaged`) are
  primary under WSL/DXG passthrough because the driver there
  rejects device allocations; the backend *quiesces* streams
  before any host touch of managed pages (the shim segfaults
  otherwise — reproduced standalone and encoded as policy).
  Span-limited copies: only the authorised destination span
  and index slice move, never the whole output.
- **Submission.** Asynchronous per-stream submit/wait with
  poll(); CUDA-graph capture when the driver supports it
  (`SL_NVPTX_GRAPHS=0` disables); pipelined submissions overlap
  copy-back of window k with compute of k+1.
  `select_ptx_source` chooses kernel variants by (mode, delta
  kind, width, contiguity) — capability mismatch is a
  preflight rejection, not a runtime surprise.

### F.6 Metal backend internals

Persistent MTLBuffers cached across submissions (grow-only):
index slice + authorised output span are copied in, kernels run
(one thread per iteration; `sl_work` in-shader reproduces the
64-bit LCG exactly), completions are reported only by `wait()`
after copy-back (`copy_back_span`). Bounds are guarded
in-shader against the span. The staged variant mirrors NVPTX
staging semantics. CPU-class vs near-memory-class adapter
split mirrors the NVPTX design (component ids 0/1).

</details>

<details>
<summary>Appendix G — Experiments catalogue, demos, and build/CI wiring (click to expand)</summary>

## Appendix G — Experiments catalogue, demos, and build/CI wiring

### G.1 `contract_test` mode catalogue (`main.cpp` → `experiments.cpp`)

| Mode | What it measures / proves | Headline result |
|---|---|---|
| (default) `N pattern contract.json` | Whole-pipeline replay vs sequential oracle | identical results (gate workload) |
| `--wavefront N` | Edit-distance DP: sequential vs per-diagonal vs tiled wavefront | 2.10× @4096² (M4), 2.40–2.71× (user M4 runs) |
| `--fp-certified N contract` | Adaptive segment plans vs legacy tree, bound violations vs double-double oracle | ~2 ms vs ~67 ms (~30×), 0 violations |
| `--density` | Sparsity compaction sweep | 5.25× @1%, 2.47× @5%, loses ≥20% |
| `--write-coverage` | Certified write-stream RFO elision model | 100% dense-span / 0% sparse |
| `--memory-classes` | Plan-J class proof rate | 245/245 windows proved (M4) |
| `--coverage-report` | Per-workload coverage publication | report only |
| `--ard-reduce` | Algorithmic-descriptor reduction probe | experiment |
| `--numerical-modes` | strict vs relaxed FP semantics | bitwise/error report |
| `--executor-tests` | Stage-6 suite incl. mutation tier | ALL PASS; 0 accepted mutations |
| `--stage5-tests` | Contract-side pins | ALL PASS |
| `--formal-model` | Exhaustive models + WP1 audit | 0 violations/mismatches |
| `--fuzz N pattern contract seed` | Differential fuzz vs oracle | clean under ASan/UBSan |
| `--metal-tests` / `--nvptx-tests` | Hardware backend suites (SKIP w/o HW) | all-pass / SKIP |
| `--metal-fp-repro` / `--nvptx-fp-repro` | FP association reproducibility (memcmp) | NVPTX bitwise ✓; Metal fail-closed |
| `--metal-sweep` / `--nvptx-sweep` + `--*-holdout` | Cost-term calibration + held-out refit | calibrated defaults in `load_cost_model` |
| `--nvptx-energy` | NVML board-power energy per MB | ~4.3–4.7 mJ/MB measured |
| `--autotune`, `--energy-aware`, `--hybrid-split` | Policy experiments (cost/energy-aware dispatch) | experiment |
| `--fused-regions`, `--schedule-cache`, `--speculative`, `--lease-reuse` | Scheduling-aid experiments | experiment |
| `--sign-contract` | HMAC sign/verify round-trip | pass |
| `--real-kernels`, `--pe-cores`, `--conflict-sweep`, `--activity-report`, `--validation-compare` | Real-kernel shapes, Apple P/E scheduling, conflict sweeps, activity accounting, validator comparison | experiment reports |

### G.2 Demo internals

- **`demo/benefit`** — the canonical cost-decomposition workload
  (2,048,000 iterations, 4096-blocks): naive loop is the oracle
  *and* baseline in one binary; C-API path measures prep
  separately via `SL_PROFILE`. Its README carries the honest
  regime notes every other demo inherits.
- **`demo/automated`** — the zero-change proof: same source
  compiled plain (sequential loop), with `--semantic-leases-automate`
  (dispatch inserted), and under `SEMANTIC_LEASES_DISABLE=1`
  (fallback). Three behaviours, one binary, oracle-checked.
- **`demo/showcase_optimisation`** — three-way scatter
  (naive/atomic/leased) described in §12; best-of-2 leased
  timing to exclude first-touch faults; runtime-replay warning
  in-source (work round count must mirror the executor's).
- **`demo/pic_sim`** — the application workload: RNG walk +
  deposition, five execution methods, λ×cluster conflict
  control, CIC-1/CIC-4, freeze/reuse modes. Its README §5–6
  carry the negative results (leased loses at tested scales)
  with the same prominence as the wins list — deliberate.
- **`demo/multi_tu`** — linked-module pass behaviour across
  TUs; the CI smoke that P1's gate requires.
- **`demo/macos`** — Swift shell + signpost timeline; the only
  non-C++ consumer, proving the runtime is embeddable behind
  the C ABI and observability hooks.
- **`demo/python`** — ctypes over the C ABI; context-per-thread
  semantics demonstrated.

### G.3 Build and CI wiring

- **Plugin**: `scripts/build_llvm_plugin.sh` → `compiler/`
  (or `llvm/` in the export layout) `IndirectUpdatePass.{so,
  dylib,dll}`; `scripts/llvm_env.sh` discovers it everywhere.
- **Runtime**: `semantic-leases-v5_16/Makefile` (`make gate` =
  rebuild + contract mirror + stage5/executor/Metal-stub +
  200k mixed run) or CMake (`contract_test`, shared lib,
  CTest entries, install rules for installer/formula).
- **Driver archive cache**: `$TMPDIR/semantic-leases-runtime/
  libsl-<srchash>-<cxx>.a`, rebuilt only when hashed sources
  change; compiler-tagged filename prevents cross-compiler
  archive reuse (MSYS2 g++ vs clang++ case).
- **CI (`ci.yml`)**: Linux/LLVM 18 + macOS/Homebrew LLVM jobs
  (plugin, gate, CTest, sanitizers, suites, parity), plus the
  mechanisation job (spec counts → CBMC → Coq) on every push.
  **full-tests** is the release tier; **nightly-mutation** runs
  the 10⁶ tier daily 03:17 UTC (deterministic seed, ~3.4 s
  local). Run history is the per-platform record P7 requires —
  every completed run #41–#66 green before the wavefront-O2
  commits; the LLVM 23 scalar-gate failures in #71–#78 were
  diagnosed to byte-GEP shapes and fixed in `03913cb`.
- **Release**: `package_release.sh` (tar + fresh-extract
  verify) → GitHub release asset (digest verified against the
  formula SHA) → Homebrew formula → Mac install/test (proven
  2026-12-13, including three formula bugs found only by
  actually running it: staging-dir `cd`, DSL move semantics
  for headers/`llvm_env.sh`, and the driver's 0644 mode).

</details>

## Appendix H — Worked examples and deep references

### H.1 A contract document, field by field

Schematic excerpt (one region; real documents are emitted by
`requirementsJson` in both frontends):

```json
{
  "schemaVersion": 2,
  "producer": "llvm",
  "window": 4096,
  "regions": [
    {
      "region_id": 1,
      "requirements_hash": "0123456789abcdef",
      "region": {
        "kind": "indirect_update",
        "function": "scatter_kernel",
        "inputs": ["%index", "%A"],
        "outputs": ["%A"],
        "trip_count": -1,
        "index_expression": {"kind": "index", "iv": "iv", "form": "iv"}
      },
      "requirements": {
        "memory": {
          "bounds": "required",
          "access_mode": "read_write",
          "index_output_alias": "required",
          "memory_classes": [
            {"object": "%index", "class": "index_stream"},
            {"object": "%A", "class": "streaming"}
          ]
        },
        "dependence": {
          "conflict_free": "preferred",
          "reduction": "addition",
          "semantics": "integer_modular",
          "delta": {"kind": "work"},
          "value_width_bits": 64,
          "masked": false
        },
        "numerical": {"mode": "strict"},
        "effects": {"unknown_calls": false}
      },
      "semantic_requirements": [
        "preserve_integer_modular_addition",
        "preserve_observable_memory_behaviour"
      ],
      "plan_requirements": [
        "indices_in_bounds",
        "distinct_write_indices",
        "index_output_disjoint"
      ],
      "evidence": {
        "window_size": 4096,
        "max_inspected_elements": 4096,
        "max_certificate_bytes": 4096
      },
      "scheduling_policy": {
        "minimum_parallel_iterations": 1024,
        "fallback": "sequential"
      }
    }
  ]
}
```

Reading it as the runtime does (`parse_regions` → pipeline):
`requirements_hash` is the region's identity — dedup, cache-key,
embedded lookup, and lease binding all key on it; tampering
with any covered field changes the hash and fails verification
before semantics are considered. `trip_count: -1` (dynamic)
selects default evidence budgets; a proven bound replaces them
(budget derivation is itself evidence-bounded work the compiler
saves the runtime). `conflict_free: "preferred"` is an
*obligation to prove*, not a claim: the inspector must measure
distinctness per window or the plan downgrades. `delta: work`
means "replay the runtime's `work(i, scale)`" — the reason demo
sources mirror its arithmetic exactly. `unknown_calls: false`
is scoped per region (a call in a sibling loop does not poison
this one — BUGS #10 lineage, pinned by
`unknown_call_scoping.mlir`). Signed documents append
`kid` + `hmac_sha256` computed over the canonical sorted-key
compact dump — byte-identical construction in pass
(`slCanonicalDump`) and runtime verifier, which is why the
signing code exists in both trees.

### H.2 Fail-closed paths (complete enumeration)

Every rejection below degrades to the sequential original loop
or a sequential leased window; none can produce wrong results:

1. Contract file missing/unreadable → dispatcher fallback /
   C-API error return.
2. Malformed JSON, wrong types, unknown obligation tokens →
   parse throws (`leases.cpp`), fuzz-pinned (`fuzz_parser`).
3. Hash mismatch (region selection vs document) → reject.
4. HMAC mismatch / missing key when signature required
   (per-`kid` env keys) → reject (Stage-5 signed-contract tests;
   rotation tested incl. unknown-kid fail-closed).
5. Schema version outside current±previous major → reject.
6. Index out of bounds (measured) → window sequentialises;
   dispatcher leaves caller buffer untouched.
7. Negative indices → same.
8. Distinctness unproven where CF claimed → downgrade to
   atomic (integer) or sequential (FP strict).
9. Index/output aliasing unproven → reject region
   (dispatcher fallback; pipeline sequential window).
10. Backend capability mismatch vs plan → preflight reject
    before any work starts (stage6 pin).
11. Backend unavailable (no libcuda/Metal) → factory reports
    unavailable; scheduler picks another tier or sequential;
    hardware suites SKIP with exit 0.
12. Lease expired/revoked/generation-mismatched → execution
    refused (formal-model INV2 enforced in production code).
13. Async submission failure → terminal failure state, never
    retried (INV: failed use is not retried automatically).
14. `SEMANTIC_LEASES_DISABLE=1` → dispatcher runs the original
    loop verbatim (kill switch, A/B-testable).
15. FP: tolerance unmeetable by any ladder rung → fail closed
    before work; deterministic FP on Metal → reject
    (reassociation makes bitwise claims unattainable).
16. Wavefront: level property unproven (margin/dependence) →
    recognizer never emits; runtime level check failure →
    sequential.

### H.3 Driver internals, step by step (`scripts/semantic-leases-clang.sh`)

1. **Canonicalise `$0`** (symlink loop) → `HERE`/`ROOT`; source
   `llvm_env.sh` (toolchain + plugin discovery, §11).
2. **Arg partition.** Response files (`@file`, whitespace-split)
   expand first. Recognised driver flags are consumed
   (`--semantic-leases-out`, `-no-link`, `-no-runtime`,
   `-link-runtime` (compat no-op), `-automate`, `-c`, `-shared`,
   `-MD/-MMD/-MF`, `-g` forwarding). `-I/-D/-std=` go to
   `IRFLAGS`; everything else to `PASSTHROUGH` (final link).
   Sources are `.c/.cpp` inputs in order.
3. **Per-TU IR.** `clang++ -O0 -fno-discard-value-names
   -Xclang -disable-O0-optnone ${IRFLAGS} -emit-llvm -S` →
   `.ll`, then `opt` to `.bc` (bitcode end-to-end because
   `llvm-link` can't parse target directives in text IR on all
   versions). Depfiles concatenate into `${OUT}.d` or the `-MF`
   path. Windows: GCC's `omp.h` staged include dir is appended
   (MSYS2 clang has none; the full GCC internal include dir
   would shadow clang's `stddef.h` — measured failure).
4. **Link + pass.** `llvm-link` → `linked.bc`; one pass run
   (env `INDIRECT_UPDATE_REQUIREMENTS_OUT`, plus
   `INDIRECT_UPDATE_AUTOMATE=1` when automating) → `opt.bc`.
   Pass failure dumps `opt.log` and exits 1 with
   "indirect-update pass failed".
5. **Runtime archive (hash-cached)** when linking an executable
   (default): hash = first 16 hex of SHA-256 over
   `semantic_leases.hpp` + 11 core `src/*.cpp` (the exact list
   in §F.3's cache key) via portable `sha256_fp`
   (`shasum`→`sha256sum`→`openssl`). Cache path
   `${TMPDIR:-/tmp}/semantic-leases-runtime/libsl-<hash>-<cxx>.a`.
   Build: per-TU `-std=c++17 -O2 -fopenmp`, macOS additionally
   `metal_backend.mm` with `-fobjc-arc`; MSYS2 builds with g++
   and links `-lgomp` (no libomp for MSYS2 clang — probed);
   `ar rcs` (compiler-dir `ar` fallback on Windows).
6. **Final compile+link.** `clang++ opt.bc ${PASSTHROUGH}
   ${LINK_FLAGS} -o OUT` where LINK_FLAGS = runtime archive +
   `-fopenmp` (or `-lgomp`), `-ldl` on Linux, Metal/Foundation
   frameworks + libomp path on macOS. `-c` compiles `opt.bc`
   to the object only; `--semantic-leases-no-link` stops after
   step 4 and copies annotated bitcode to `-o`.

### H.4 PIC simulation internals (`demo/pic_sim/pic_sim.cpp`)

`Sim::init` builds the particle set (RNG-seeded walks;
`--cluster` concentrates a Gaussian beam fraction for hot
spots), bins particles to cells (`move_and_bin` produces the
index stream + weights — the exact shape the pass recognises,
verified by `pic_cic4` four-region emission). Deposit kernels:
`run_seq_int/fp` (oracle + baseline), `run_atomic_int/fp`
(OpenMP `atomic` update), `run_priv_int/fp` (thread-private
grids + merge reduction), leased paths via
`run_v5_pipeline_cached` (RegionCache + persistent leases
under `--reuse`) and NVPTX-forced pipeline. FP freeze
(`--freeze`) reuses certified segment plans across steps
(digest-keyed cache in `fp_segment.cpp`); reuse additionally
keeps leases/caches persistent — the measurement showed FP
freeze ~30% gain (570 vs ~850 ms at sweep scale), int neutral.
Correctness: charge conservation asserted every run
(`charge=conserved`), exact bit-match vs sequential oracle for
int; FP checked against the sequential FP oracle under the
contract tolerance. The README's tables are the honest record:
leased loses at tested scales (overhead-bound), wins emerge
with freeze/reuse at larger λ — the exact regime map a thesis
needs (criterion 7).

### H.5 Equivalence and contract-shape suites (`tests/`)

- **`tests/equivalence/`** runs each `.cpp`/`.mlir` pair through
  its frontend, normalizes both documents (`normalize.py`:
  strip producer-specific fields, canonicalise hashes by sorted
  region content), and diffs. Pairs pin: affine subscript,
  scaled subscript, dynamic trip (−1 both sides), nested-loop
  ownership (inner trip 8), aliased refusal (both zero),
  unknown-call recording. `fuzz_equivalence.py` randomises
  pairings/parameters beyond the fixed set.
- **`tests/validate_contracts.py`** is the independent schema
  checker (field types, token vocabularies, hash recomputation)
  run over both frontends' outputs including the empty-region
  document — the gate that keeps the two producers honest
  against one schema.
- **`tests/end_to_end/`** closes the loop: contracts from both
  frontends are fed to the runtime per region, plans verified
  and bound to the selected hash, workloads executed and
  compared — including fail-closed paths (tampered hash,
  wrong region selection).
- **`tests/run_tests.sh`** chains all three suites; exit 0 iff
  every suite passes. This is the P7 "both frontends consumable"
  evidence in executable form.

## Appendix I — Documentation files, expanded

One to three sentences per file beyond the §13 catalogue entries,
stating what the document contains and when to consult it.

- **`docs/HANDOFF.md`** — the canonical status record. Dated
  bullets per increment (stages 0–17 Mac, PC 18–20, Focus-6,
  Scaling, mechanisation WP0–WP4, PIC, automation, installer,
  wavefront-O2) each with verification evidence and honest
  negatives. Consult first for "what is true and how was it
  checked"; every number elsewhere traces here.
- **`docs/FULL_COMPILER_PLAN.md`** — phases P0–P8 with per-phase
  gates, milestone table M1–M5, risk/kill criteria, and the §5
  definition of done. Consult for sequencing decisions and to
  see what remains open (P8 gem5 deferred; P2/P3/P4/P5 closed
  or dispositioned with recorded rationale).
- **`docs/DEMO_GALLERY.md`** — runnable example per feature:
  command, expected output, measured benefit, source of the
  number. The order to try things in.
- **`docs/COMPILER_ABI.md`** — stability policy: schemaVersion
  negotiation, additive-only evolution, cert-version bump rules,
  current+previous-major acceptance. Consult before any schema
  change (e.g. a future row-offset binding).
- **`docs/THREAT_MODEL.md`** — T1–T12: forged contracts (degrade-
  only by construction), lying backends (capability preflight),
  TOCTOU on caller buffers (dispatcher copy-commit), key custody
  (env-only per-kid keys, rotation tested), fuzzing surface
  (parser hardening), and the verification matrix mapping each
  threat to its gate.
- **`docs/PERFORMANCE_ANALYSIS.md`** — the numbers warehouse:
  §1 validation tax (~3–4% end-to-end), §2 feature table
  (wavefront, SEG-CERT, density, coverage, memory classes with
  exact measurement definitions), §3 verification-cost evidence
  (gate, sanitizers, TSan deltas explained), §4 P4 decomposition
  and the gate verdict.
- **`docs/WINDOWS.md`** — Path A WSL2 (recommended, VM-verified
  commands verbatim), Path B Docker (documented, GPU variant
  notes incl. managed-memory hazard), Path C native MSYS2
  (verified 2026-12-13: install.ps1, g++ archive build, staged
  omp.h, PE embedded reader; MSVC/cmd.exe unsupported), plus a
  troubleshooting table keyed by symptom.
- **`docs/CUDA_BACKEND_NOTES.md`** — NVPTX developer notes:
  driver-API subset surface, PTX JIT constraints (sm_90 source
  on sm_120 hardware), managed vs device allocation behaviour
  per platform, stream quiescence rule, graph capture.
- **`docs/FEATURE_LIST.md`** — the F1–F6 backlog toward a
  scientific-computing compiler (roofline cost model, executor
  fusion/cache blocking, FP association modes + scan,
  speculative prefix-commit v2, inspector persistence,
  mechanised semantics) with acceptance criteria per item.
- **`docs/FEATURE_SUMMARY.md`** — implemented-features summary
  organised for readers who need the "what exists" list without
  the handoff archaeology; pairs with `docs/features/01–13`.
- **`docs/TECHNICAL_REPORT.md`** — prototype report #1: the
  original qualification-model exposition and first
  measurements. Historical baseline; later numbers supersede.
- **`docs/FIX_PLAN.md`** — the consolidated stage 0–7 fix plan
  the tree descends from; `compiler/BUGS.md` is its defect-level
  companion. Consult for why specific refusals/guards exist.
- **`docs/SCALING_PLAN.md`** — S0–S8 scaling plan (dedup/parity,
  packaging, recognition breadth, overhead, trust) whose items
  map onto FULL_COMPILER_PLAN phases.
- **`docs/SEG_CERT_PROPOSAL.md`** — Plan D proposal: error bounds
  per association mode, promotion policy, phased implementation
  with pre-registered success/kill criteria and venue targets
  (CGO/CC 2027). `docs/THEORY_B_D.md` carries the proofs and the
  differentiation audit vs prior FP-work.
- **`docs/DISTANCE_PROPOSAL.md`** — Plan B proposal: dependence
  claims as contracts, level-weight semantics, blocked variant;
  realised by the wavefront recognizers (§6) — read the proposal
  for the *why*, the code for the *how*.
- **`docs/GUARD_PROPOSAL.md`** — Plan A lineage: preserving
  compiler knowledge in-band as self-checking guard branches +
  cloned specialised bodies. The shipped design chose embedded
  SEML + dispatcher instead; the proposal remains the contrast.
- **`docs/PROPOSAL_SPECULATION_FREE.md`** — verified independence
  descriptors as an alternative to speculative execution for
  scatter regions (design record).
- **`docs/SEMANTIC_HINTS_SURVEY.md`** — literature map for the
  augmented-binary direction (Prodigy DIG, ATP metadata
  instructions, LoopFrog, Themis, Magpel/PG-MDP) and transfer
  channels (NOP-space, sidecar sections, PTE bits, MPAM/CAT).
- **`docs/FOCUS_SIX.md` / `docs/FOCUS_B_D.md`** — Focus-6
  sequencing (D, B, E, N, J, C) and the combined B+D roadmap;
  the Mac-branch workstreams merged 2026-12-12.
- **`docs/INTEGRATION_PLANS.md`** — per-mechanism headroom
  measurements (ARM CPU/DGPU/near-memory device matrix §7) taken
  *before* planning implementation — the evidence-first pattern
  the project tries to follow.
- **`docs/IMPLEMENTATION_OUTLOOK.md`** — Plans A–O assessed
  against the then-current compiler; useful as the snapshot
  from which several plans were promoted/dropped.
- **`docs/TEST_SUITE_PLAN.md`** — rigorous test design for
  Plans A–O (oracles, mutation strategy, hardware-tier rules);
  many corpora in §7/§8 trace to it.
- **`docs/THEORY_ML_VERIFICATION.md`** — ML-in-verification
  theory behind Plan I (learned prediction + runtime proof);
  branch-only experiment, documented for completeness.
- **`docs/DECISION_LIST.md`** — the incoming-agent decision
  record: merge rule D1 (Mac wins shared files, PC additions
  kept), stage renumbering (PC 18–20), gate discipline R4,
  definition-of-done D10, kill criteria.
- **`docs/MERGE_PLAN.md`** — the 2026-12-12 Mac-bundle→PC-tree
  three-way merge procedure and its conflict resolutions
  (header/execution/leases/main/experiments/MLIR pass/schema).
- **`docs/MANIFEST.md`** — PC transfer bundle manifest rebuilt
  2026-12-12 (what the bundle contained and where it landed).
- **`docs/FILES_NEEDED.md`** — resume checklist: files/env an
  incoming agent needs before touching the tree.
- **`docs/RESULTS_2026-12-12.md`** — dated results snapshot
  (post Focus-6 passes 1–5) — a point-in-time record, superseded
  by HANDOFF bullets for current numbers.

## Appendix J — Pass and runtime deep dives

### J.1 LLVM recognizer walkthrough (`collectFunctionRegions`)

Per function: (1) compute AA/LoopInfo/SE/DT from the FAM —
analyses are demand-driven, which is why PipelineStartEP works
once the recognizers accept promoted forms; (2) scan for
non-intrinsic calls → `unknownCalls` (scoped: inside this
function's loops only); (3) iterate stores/RMWs in loop nests,
innermost loop owns each store (`getLoopFor` walk); (4) trace
the index: `findIndexLoad` walks the index operand's def-chain
through casts and peelable binops, with the single-store
alloca chase for named locals (PIC CIC-4), returning both the
index buffer and the subscript expression for classification;
(5) classify the value: binop RMW (reload check via
`sameAddress` on resolved bases), gather overwrite (value is
itself a load), FP `addf` gate (exactness of delta: constant
bits or same-type gather only); (6) alias policy: same resolved
base → refuse unless range proofs discharge it, and the
emission records which occurred (`required` obligation vs
`proved_disjoint` justification); (7) container exactness:
`baseChainIsExact` refuses field-slot chains even when aliasing
is absent — emission names buffers, and a container is not a
buffer; (8) budgets: trip count via SE when canonical
(`structuralTripCount` for alloca form), else −1 defaults;
window/min-parallel derive from trip when known; (9) dedup by
(function, hash) keeping first — the S0 fix that makes `-O2`
counts match `-O0` under unrolling; (10) emit JSON + SEML +
optional signing; (11) automation: eligible regions (integer
indirect, FP add — wavefront excluded) get preheader dispatch
via `automate_one_region` when `INDIRECT_UPDATE_AUTOMATE=1`,
with the masked-store eligibility requiring the store to be
unpredicated within its loop (dominator/loop checks in
`automate_store_unpredicated`).

### J.2 Wavefront recognizer walkthrough

`collectWavefrontRegions` enumerates candidate IVs per loop
(`waveIVCandidates`: SE-unique → all affine PHIs → alloca load)
and *trials* detectors: for 2-D nests all (outer, inner) pairs
through `waveDetect2D` then `waveDetect2DDynamic`; for 1-D loops
each candidate through `waveDetect1D`. A detection is accepted
iff exactly one *distinct* emission (kind/width/min-distance/
bases) succeeds across trials — ambiguity refuses, which is
what makes multi-PHI promoted loops safe to handle. The
detectors share `waveDecompose` (affine form over
Add/Sub/Mul-const/Shl/or-disjoint, IV identity by PHI equality
or alloca-load) and differ in geometry: constant-width folds
the constant term into (row quotient, column residual) cells
choosing the minimising candidate; dynamic-width folds chain
operands via `waveFlatDecomp` (row terms carry the symbolic
multiplier key; column constants must satisfy margin proofs
against the latch bound peeled by `waveBoundPeel`); 1-D collects
uniform-coefficient accesses and converts constant deltas to
iteration lags. All three end at the same dependence gate:
every lex-positive (write→read or read→write) pair needs
level-sum ≥ 1 under weights (1,1) — the single inequality that
separates wavefront-parallelisable stencils from serial ones,
and the reason `(i−1, j+12)` refuses regardless of margin.

### J.3 Executor mode selection in detail

`execute_region_v5` receives plans restricted to modes the
lattice granted. Per window it preflights: backend capability
query must *cover* the planned mode (a backend whose query
disagrees with the plan is rejected before work — stage6 pin),
generations must match the lease, and the plan's evidence
window must be the window being executed. Dispatch:
CF → plain parallel stores over the authorised span (CPU pool
slices the span; GPU kernels bounds-guard in-shader);
Atomic → locked adds (exact for integer-modular; forbidden
under strict FP on collisions); Staged → dense staging when
span is small, hash staging when wide (near-memory model and
GPU staged kernels share semantics, different mechanics);
Wavefront → level engine (anti-diagonal batches with hard
barriers; blocked variant commits ≤B iterations per barrier);
FP-certified → segment plans from `fp_segment.cpp` executed by
the FP slot (CPU backend or NVPTX segment kernel), with mode
per segment already bound-checked at plan time. Retirement:
leases retire only on confirmed completion; async failure is
terminal. Profiling attributes every window to
lease/backend/residual so P4-style regressions are visible in
one run.

### J.4 Installer mechanics (`scripts/install.sh` steps)

1. Toolchain discovery (`discover_llvm_bin`): explicit
   `--llvm-bin`/`$LLVM_BIN` → Homebrew prefix (Darwin) → known
   prefixes (`/usr/lib/llvm-18/bin`, Homebrew paths, MSYS2
   `/ucrt64|clang64|mingw64/bin`) → PATH. Major version checked
   against {18, 20, 23} (warn, proceed otherwise). The bin dir
   is prepended to PATH so subdirectory tools resolve.
2. Plugin build via `build_llvm_plugin.sh` (MSYS2: g++ +
   import libs, §11) with the discovered `LLVM_BIN`.
3. Runtime via CMake (Ninja, Release, prefix install) —
   `libsemantic_leases` + headers under the prefix.
4. Layout: plugin → `$PREFIX/lib/`, driver →
   `$PREFIX/bin/semantic-leases-clang`, `llvm_env.sh` copied to
   both `bin/` and `scripts/` (the driver sources it relative
   to itself; the bin copy serves direct invocation), runtime
   headers+sources → `$PREFIX/semantic-leases-v5_16/{include,src}`
   (the archive-cache layout the driver expects at `$ROOT`).
5. `env.sh` bakes absolute `LLVM_BIN/CLANGXX/OPT/PLUGIN` and
   defaults `INDIRECT_UPDATE_AUTOMATE=1`; shims
   (`clang/clang++/cc/c++`) source it and exec the driver —
   baked paths prevent shim recursion.
6. Optional `--path` appends a marked, backed-up block to
   `~/.bashrc`/`~/.zshrc`; `--uninstall` removes block + prefix
   (with a sanity refusal on `/`/empty prefixes).

### J.5 MLIR matcher walkthrough (`matchLoop`)

Per loop: call scan (region-scoped `unknownCalls`, nested loops
skipped so innermost owns stores) → walk ops for
store/insert candidates → per candidate: value-type gate
(i64/f32/f64), reload matching (memref/affine/tensor loads at
the same resolved address), reduction classification mirroring
the LLVM table (addf-only FP), index tracing
(`findIndexLoad` through casts/peelable arithmetic), alias
policy (same-base refuse unless static/affine hulls prove
disjoint — the hull machinery is the MLIR side's Tier-2),
FP delta exactness (constant or same-type gather only),
multi-index refusal, container-root dedup for multi-insert.
Emission mirrors the LLVM document field-for-field (equivalence
suites diff them). `matchLinalgGeneric` restricts to
single-parallel-iterator generics with exactly one memref
output, finds the iterator via `linalg.index` (modern) or
block-arg 0 (classic), and matches the same body pattern with
index-memref/subscript/output identity pinned to the generic's
own operands — tensor outputs never match (by design, §8).
`detectWavefrontMLIR` handles the constant-width nest with the
2-index requirement that the indirect matcher refuses
elsewhere.

<details>
<summary>Appendix K — Runtime internals, deep dive (click to expand)</summary>

## Appendix K — Runtime internals, deep dive

### K.1 Header type inventory (`semantic_leases.hpp`)

The header is organised in layers matching Appendix A's flow:

- **Contract types.** `SemanticRequirements` aggregates:
  identity (`region_id`, `requirements_hash`, `function_name`);
  geometry (`trip_count`, `window_size`,
  `max_inspected_elements`, `minimum_parallel_iterations`);
  index expression (`index_expr_kind/form`, scale/offset);
  dependence (`reduction`, `conflict_free` obligation,
  `delta_kind` + `delta_constant`/`delta_base`/`work_scale`,
  `value_width_bits`, `saturating`, `masked`);
  numerics (`semantics`, `numerical_mode`, FP tolerance fields);
  effects (`unknown_calls`); aliasing (`index_output_alias`);
  memory classes (per-object labels); density/coverage claims;
  wavefront block (`wavefront_requested`, `wave_width`
  (−1 dynamic, 0 = 1-D), `wave_min_distance`); distance claims
  (level weights, block_max). Parsing is in `leases.cpp`
  (`parse_requirements` per region, `parse_regions` per
  document, `load_requirements(path, index)` with signature
  verification). Hashing is FNV-1a over a canonical field list —
  the same list both frontends hash, which is what makes
  cross-frontend equivalence byte-stable.
- **Permission types.** `Permission` enum with
  `permission_rank/join/meet/allows`; `ComponentDescriptor`
  (id, kind, capability flags); `Guarantees` matching matrix.
  The lattice is deliberately small: every mode a backend can
  execute is a lattice element, every plan is a join of contract
  claim ∧ evidence ∧ capability.
- **Lease types.** `Lease` (state, generation stamps, window,
  cause), `LeaseManager` (issue/submit/complete/fail/cancel/
  expire/revoke families), `ObjectGenerations`. The manager is
  deliberately policy-free regarding *why* transitions happen —
  pipeline and executor drive it; the formal model mirrors it.
- **Evidence types.** Window evidence records (bounds verdict,
  distinct count, span, min/max destination, coverage ratio,
  level geometry, FP segment stats), certificate record +
  digest, sampled-evidence parameters.
- **Cost types.** `CostModel{launch_ns, per_iter_ns,
  per_byte_ns, accelerator terms…}` with
  `load_cost_model()` env/file overrides; scheduling compares
  `estimate(mode, backend, window)` across eligible modes —
  the mechanism behind `--nvptx` cost-aware dispatch and the
  Metal cost-choice tests (deterministic synthetic models in
  suites, calibrated sweeps on hardware).
- **Execution types.** `ExecutionBackendSet` (mode→backend
  pointers, pipeline depth, accelerator kind),
  `AcceleratorStats` (windows/iterations per mode),
  `V5RunResult` (stage timings + certs/schedules/leases),
  `run_v5_pipeline` / `execute_region_v5` declarations,
  signpost interval RAII guards (Apple).
- **FP types.** `FpSegmentMode` (Sequential, Tree, Partial4,
  Neumaier, Fp64Accum), `FpSegmentPlan` (per-segment mode +
  bound), plan cache key/result types, bound helpers
  (`gamma_bound` family in `fp_segment.cpp`).
- **Experiment declarations.** One `run_*` declaration per
  `contract_test` mode so `main.cpp` stays a pure dispatch
  table.

### K.2 `evidence.cpp` internals

Per window the inspector walks the index/delta slice once
where possible: bounds against output extent (early-exit on
first violation — sequential fallback costs one window, not
the region), distinctness via sector bitmap sized to the
*span* (thread-local buffers reused across windows after the
P4 fix; the earlier per-window allocation churn — mmap/munmap
serialising threads — was the single biggest CPU overhead
found and fixed, 15.86 ms → ~3.5 ms on the gate workload;
a sparse-sector variant measured ~6× slower and was reverted),
destination min/max for span computation, coverage
(distinct÷span), and — for wavefront claims — level assignment
verification (every carried dependence must move strictly
up-level with ≥ min_distance; checked from the *measured*
access pattern, not the contract's assertion). FP windows
additionally accumulate per-destination segment statistics in
the same pass (count, Σ|delta|, compensated sum) so planning
needs no second sort. Output: evidence record + certificate
digest (`witness_digest` over measured facts), serialized by
`serialize_certificate` with measured byte size for the
`max_certificate_bytes` budget check.

### K.3 `execution.cpp` internals

`execute_region_v5` flow: (1) re-verify lease binding
(hash/generations/window) — stale leases refuse here even if
the pipeline issued them correctly, defence in depth;
(2) backend preflight (`supports_leased_execution` +
capability-vs-plan agreement); (3) per-mode dispatch:
CF → `backends.cpp` pool over authorised slices (copy-in/
compute/copy-out only where the backend's span contract
requires; CPU CF operates in place by default), Atomic →
fetch_add loop (CPU) or device kernels, Staged → dense/hash
staging per span, Wavefront → level engine (levels in order,
hard barriers, blocked commits), FP → segment-plan executor
slot (CPU FP backend bracketing, NVPTX segment kernel, Metal
slot with determinism refusal), Sequential → the reference
loop itself; (4) lease completion/failure recording strictly
after backend wait; (5) profile dump under `SL_PROFILE`
(lease vs backend vs residual split from `profile_timers.hpp`
accumulators — the numbers in `PERFORMANCE_ANALYSIS.md` §4
come from exactly this split). Async semantics: submit
returns Pending; `wait`/poll drive completion; retire is
illegal before completion (stage6 pins every transition).

### K.4 `leases.cpp` internals

Parsing: nlohmann-json DOM walk with strict type checks per
field (wrong types throw → fuzz harness expects rejection);
obligation tokens validated against the known vocabulary
(unknown tokens reject — fail-closed by whitelist, not
blacklist); hash recomputed over canonical fields and compared
before any semantic use; HMAC verification with per-kid secret
from env (`SEMANTIC_LEASES_CONTRACT_KEY[_<kid>]`), kid stamps
at signing time, unknown kid rejects. Cost model loading:
environment/file overrides over calibrated defaults, re-read
per context creation (sweeps write these values). The lattice
joins: planPermission = contractClaim ⊓ evidencePermission ⊓
backendCapability, costed by `CostModel`; `guarantees_match`
is the preflight used by both pipeline and executor.

### K.5 Backend mechanics detail

**CPU (`backends.cpp`).** `CfThreadPool` — persistent pool,
work-stealing claim over CF slices; `pool_for(nthreads)`
caches pools by size. `simple_work_add` is the exact replay of
the contract work-delta (the same arithmetic demos mirror).
Atomic path: relaxed fetch_add loop (contended cells
serialise on the cache line — the honest cost the demos
measure). Near-memory model: dense staging (scratch array
sized to span, direct-indexed accumulation, flush) vs hash
staging (open-addressing table for wide spans), chosen by
span — the same semantic choice NVPTX makes with device
scratch. FP CPU backend: segment-plan interpreter (Sequential
order per segment for strict mode; Tree/Partial4/Neumaier
associations only under relaxed contracts).

**Metal (`metal_backend.mm`).** Command-buffer-per-submission
with persistent buffers; kernels: CF scatter, integer atomic,
staged (dense scratch in device memory), FP segment kernel
(bound-compliant, reassociation-prone — hence deterministic
contracts refuse). Capability query is static:
CF + integer-atomic + staged; FP-reproducible = false.

**NVPTX (`nvptx_backend.cpp`).** ~4.4k lines because the driver
API subset, PTX strings for six kernel families, memory
management (managed/device, stream quiescence), graph capture,
and cost-dispatch all live there. `select_ptx_source` picks by
(mode, delta kind, width, contiguity, vec width); `has_graph_api`
probes at load; buffers are cached per stream with grow-only
reallocation; `copy_back_span` moves only authorised spans.
Failure policy: any driver error → backend unavailable →
scheduler falls to CPU tiers (never partial GPU writes).

</details>

<details>
<summary>Appendix L — Demos, suites, and export tree detail (click to expand)</summary>

## Appendix L — Demos, suites, and export tree detail

### L.1 Demo internals

- **`demo/benefit`** — index construction is the point:
  per-4096-block shuffled permutations keep every window's
  span at exactly one block (32 KiB slice copies), the shape
  the pipeline documentation calls "the profitable shape".
  The NVPTX argv variant exercises the full C++ pipeline API
  (load → pipeline → execute with forced backends) rather
  than the C ABI.
- **`demo/automated`** — the oracle loop and kernel call share
  one binary so the A/B is *same code, dispatch on/off*;
  acceptance criteria (CF=500 at n=2M, disable-env fallback,
  identical results) are asserted by the suite gates in
  `compiler/tests/run_tests.sh`, not by eyeballing.
- **`demo/pic_sim`** — deposition kernels are generated per
  scheme: CIC-1 writes one cell/particle; CIC-4 writes four
  bilinear neighbours (the four-region contract the pass
  emits — `pic_cic4` corpus). Methods share the index stream
  so comparisons are apples-to-apples; charge conservation
  is asserted as `Σρ = Σp w` every run. `--mode` selects a
  single method for sweep precision; `run_sweep.sh` drives
  λ×cluster×weights grids.
- **`demo/multi_tu`** — `kernel.cpp` (scatter_add) +
  `worker.cpp` (gather_add2) + `main.cpp` (oracle compare);
  `run_smoke.sh` builds via driver and plain clang++ and
  diffs outputs + contract region count (both TUs present).
- **`demo/macos`** — Swift `main.swift` discovers
  `contract_test` + contract via env/args/cwd, brackets the
  run in an `os_signpost` interval (subsystem
  `com.semantic-leases.demo`) enclosing the runtime's
  `execute` category intervals — the Instruments timeline is
  the demo's real output.
- **`demo/python`** — ctypes bindings for the C ABI; context
  per thread demonstrated by construction (one context, one
  workload call, error string on failure).
- **`demo/showcase_optimisation`** — see §12; its in-source
  warning about work-function mirroring is load-bearing
  (the executor replays *its* work function; divergence is
  caught by the oracle check, as verified during authoring
  when a 120-round variant correctly failed identical=yes).

### L.2 Suite mechanics (`tests/` + runners)

- **`compiler/tests/run_tests.sh`** — sections: positives
  (`check_positive/fp/wavefront`), negatives, `-O2` pipeline
  spot checks (`check_o2`, `check_wavefront_o2[_scalar]`),
  noalias AA case (needs `-O2` IR — at `-O0` AA cannot see
  through alloca copies, a comment in the runner records
  this), broadenings, automation gates (present/absent/off/
  masked ×2 modes), PIC CIC-4 four-region check, sim
  acceptance. Failure dumps the emitted JSON.
- **`mlir/tests/run_tests.sh`** — per-file RUN-line execution
  with tool/FileCheck substitution, then the embedded-record
  parity check (extract SEML global → object → C++ reader →
  hash equality with sidecar) and `gpu_lowering_check.sh`
  (two lowering proofs to PTX). Auto-discovers new corpora.
- **`tests/equivalence/`** — normalization (`normalize.py`
  strips producer/hash fields that legitimately differ, then
  diffs semantics), fixed pairs + `fuzz_equivalence.py`
  randomized pairing. This suite is the contract that the two
  frontends are one compiler with two syntaxes.
- **`tests/contract/` + `validate_contracts.py`** — schema
  gate independent of both producers (the runtime's parser is
  the third implementation; three-way agreement is the point).
- **`tests/end_to_end/`** — producer→runtime consumption per
  region with plan binding, plus tamper cases.
- **`tests/run_tests.sh`** — chains all suites; the P7 gate in
  executable form.
- **`scripts/o2_parity.sh`** — measurement, not gate: prints
  per-case O0/O2 verdicts + percentages (indirect 100%,
  overall reflects vectorized-IR wavefront absence by
  construction).

### L.3 `export_latest/` contents, subtree by subtree

Mirror of canonical tree (284 files) with `compiler/` renamed
`llvm/` (the historical archive layout; `llvm_env.sh` handles
both). `docs/` 64 = canonical docs tree. `mlir/` 51 =
canonical mlir. `semantic-leases-v5_16/` 37 = canonical
runtime. `tests/` 21 (canonical 22 minus the stray `.pyc`).
`scripts/` 20, `demo/` 17, `.github/` 3, `schema/` 1 (schema
artefact copy), root singles (`README.md`, `LICENSE`,
`BUGS.md`, `.gitignore`, `.gitattributes`,
`contract_from_llvm.json`). The tree is what
`package_release.sh` tarballs and `verify_linux_vm.sh`
extracts — if a file matters, it exists identically in both
trees (the sync asserts walk-equality in CI by construction:
export is regenerated from canonical sources per commit).

</details>

## Appendix M — Three end-to-end traces

### M.1 Scatter-add through the driver (benefit path)

1. `semantic-leases-clang -O2 -o demo demo/benefit/benefit_demo.cpp`
   canonicalises `$0`, sources `llvm_env.sh` (finds plugin),
   partitions `-O2` to the final link.
2. IR gen at `-O0` (names kept): `scatter_kernel` loop with
   alloca IV, load `index[i]`, GEP `A[idx]`, inlined
   `demo_work`, add, store.
3. `llvm-link` (single TU here) → pass: `findIndexLoad` traces
   `idx` to the load; reload match finds `A[idx]` load feeding
   the add; delta classification sees the inlined work mix →
   `delta: {kind: work}`; alias resolves distinct bases;
   budgets default (trip unknown); hash computed; JSON +
   SEML globals emitted (no automation flag → annotated IR
   is otherwise untouched).
4. Runtime archive: hash of 12 sources → cache hit/miss →
   `libsl-<hash>-clang++.a` built once (11 TUs + Metal stub on
   Linux).
5. Final link at `-O2` with archive + `-fopenmp`.
6. Run: `sl_create_context(contract)` parses + verifies
   (hash; no signature configured → unsigned accepted per
   policy); `sl_run_workload` → pipeline slices 500 windows of
   4096; evidence per window: bounds ✓, distinct ✓ (permutation
   blocks), span 4096; validator re-derives; lattice grants
   CF; executor runs CF slices on the CPU pool; results
   bit-identical to the in-binary naive loop (asserted).
   `SL_PROFILE=1` attributes the wall time (prep ≈ evidence ≈
   apply at this size — the documented regime).

### M.2 Wavefront GS stencil through the pipeline

1. Driver build of a GS source (`a[i][j] += a[i-1][j] +
   a[i][j-1] + a[i-1][j-1]`, const width 64) at `-O2`:
   PipelineStartEP instance runs on `-O0` IR (driver path) —
   Diamond: `collectWavefrontRegions` trials IV candidates,
   `waveDetect2D` decomposes chained GEPs (width 64), cell
   folding gives offsets (−1,0),(0,−1),(−1,−1); dependence
   gate: all lex-positive pairs have level-sum ≥ 1 → carried;
   emits `wavefront_direct{width:64, min_distance:1}`.
2. Runtime: pipeline slices by anti-diagonals
   (`L = i+j`); evidence verifies level geometry from the
   actual access pattern (values, not just contract claims);
   scheduler grants `WavefrontParallel`; executor runs each
   level as a CF batch behind a hard barrier. Bitwise
   identity vs sequential holds because west/north reads sit
   on strictly earlier diagonals (same operand freshness),
   each cell written once.
3. Standalone-on-`-O2`-IR variant: clang `-O2 -fno-vectorize`
   emits PHI/GEP-chain/shl/or-disjoint IR; the same detectors
   (post-hardening, §6) recognise it — gated by
   `check_wavefront_o2_scalar`. Fully vectorized IR has no
   scalar nest: recognizers correctly emit nothing.

### M.3 FP certified scatter (SEG-CERT path)

1. Source `A[idx[i]] += delta[i]` (f32/f64) → pass emits
   `floating_point_relaxed`, width, `delta: array` (or IEEE-bits
   constant), tolerance fields from the contract.
2. Runtime: evidence groups window updates by destination
   (one sort), computing per-segment n/S/exact-estimate;
   planner picks the cheapest rung meeting
   `allowed_abs` per segment (Tree usually; Partial4/Neumaier/
   Fp64Accum under promotion pressure — 2.5% uniform / 13.7%
   zipf @1e-4).
3. Execution: CPU FP backend interprets plans; NVPTX runs
   `sl_fp_seg_plan` (thread-per-segment, same association —
   memcmp-verified bitwise vs CPU in `test_fp_plan_nvptx`).
4. Verification: randomised double-double oracle harness
   (100k configs, 0 violations) in the suites; `--fp-certified`
   prints the adaptive-vs-legacy table (§G.1) with promotion
   percentages — the measurable benefit is *avoiding* the
   legacy per-submit re-sort (~73 ms → ~2.5 ms at N=1M) at
   equal certified error.

## Appendix N — Platform/build reference and glossary

### N.1 Environment variables (complete inventory)

| Variable | Where read | Effect |
|---|---|---|
| `LLVM_BIN`, `LLVM_CONFIG`, `CLANGXX`, `OPT`, `PLUGIN` | `llvm_env.sh`, driver, build scripts | toolchain/plugin discovery overrides |
| `INDIRECT_UPDATE_REQUIREMENTS_OUT` | pass | sidecar JSON path (or `-` for stdout in MLIR tool via `SEMANTIC_LEASES_MLIR_OUT`) |
| `INDIRECT_UPDATE_AUTOMATE` | pass (driver forwards; shim bakes =1) | A1 preheader dispatch insertion |
| `SEMANTIC_LEASES_DISABLE` | dispatcher | kill switch: automation falls back to original loop |
| `SEMANTIC_LEASES_CONTRACT_KEY[ _<kid>]`, `SEMANTIC_LEASES_CONTRACT_KID`, `SEMANTIC_LEASES_REQUIRE_SIGNATURE` | pass (sign), runtime (verify) | contract signing/verification |
| `SL_PROFILE` | runtime (`profile_timers.hpp`) | stage timing dump |
| `SL_DISPATCH_DEBUG` | dispatcher | dispatch decision traces |
| `SL_FP_PLAN_CACHE` | `fp_segment.cpp` | `=0` disables plan cache |
| `SL_NVPTX_GRAPHS` | NVPTX backend | `=0` disables CUDA-graph capture |
| `CERT_MUTATION_TRIALS` | stage6 tests | mutation tier size (default 5,000; nightly 1,000,000) |
| `SL_VM_*` | `verify_linux_vm.sh` | VM cache/reuse knobs |
| `ENERGY_ROUNDS` | `energy_check.sh` | powermetrics rounds |
| `TMPDIR` | driver, package script | runtime-archive cache root |

### N.2 Platform build matrix

| Platform | Compiler for plugin | Runtime | Embedded reader | Notes |
|---|---|---|---|---|
| Linux x86_64 (apt LLVM 18) | clang++ | make/CMake, libomp | ELF `__start/stop_sem_leases` | reference path; NVPTX via WSL/DXG or bare metal |
| WSL2 Ubuntu | clang++ 18 | same | ELF | RTX 5090 via DXG; managed-memory quiescence required |
| macOS (Homebrew LLVM 23) | clang++ (`.dylib`, dynamic_lookup) | CMake, Metal `.mm` | Mach-O `__sem_leases` | Metal hardware tests opt-in; brew formula verified |
| Windows MSYS2 UCRT64 (clang 23) | **g++** (clang++ breaks on libstdc++ headers) + LLVM import libs | g++ archive, `-lgomp`; staged `omp.h` for clang | PE section walk (`sem_leas`) | via `install.ps1`; cmd.exe/MSVC unsupported |
| ARM64 Linux VM (QEMU/HVF) | clang++ 18 | make gate | ELF | release tier; Metal SKIP by stub |

### N.3 Glossary

- **Region** — a recognised loop carrying one contract record.
- **Contract** — the JSON obligations document (sidecar or SEML).
- **Window** — a slice of iterations evidence is measured over.
- **Evidence** — measured facts about a window (bounds/distinct/
  span/coverage/levels/segments).
- **Certificate** — digest-bound record of evidence, validated
  independently of the inspector.
- **Lease** — one-shot, generation-bound permission to execute a
  window in a specific mode on a specific component.
- **Mode** — ConflictFreeParallel / AtomicParallel /
  NearMemoryStaged / WavefrontParallel / Sequential.
- **Component** — execution provider id (0 CPU-class, 1
  near-memory-class, reproducible-FP flags).
- **Span** — destination extent a window touches (drives slice
  copy sizes and bitmap costs).
- **Level** — wavefront anti-diagonal index `L = Σ w_d·i_d`.
- **Segment** — per-destination group in FP planning; **promotion**
  is escalation to a stronger association rung.
- **SEML** — embedded record format in the metadata section.
- **Kid** — signing-key id (`SEMANTIC_LEASES_CONTRACT_KID`)
  enabling key rotation.
- **Quiesce** — draining GPU streams before host access to
  managed memory (NVPTX/WSL hazard rule).
- **Kill switch** — `SEMANTIC_LEASES_DISABLE=1` automation fallback.
- **Drift gate** — CI check that spec/model/code counts agree
  (mechanisation WP3).

<details>
<summary>Appendix O — Test-harness and remaining-internals detail (click to expand)</summary>

## Appendix O — Test-harness and remaining-internals detail

### O.1 Contract-shape validation (`tests/validate_contracts.py`)

229 lines, stdlib-only (deliberately no `jsonschema` dependency).
It mirrors `schema/semantic_requirements.schema.json` (the schema
artefact carried in the export tree) with closed key sets:
`TOP_KEYS`/`ENTRY_KEYS` at document level, `REGION_KEYS`,
`INDEX_KEYS`, `REQUIREMENT_KEYS` (`memory|dependence|numerical|
effects`), `MEMORY_KEYS`, `DEPENDENCE_KEYS` +
`OVERFLOW_KEYS`, `EVIDENCE_KEYS`, `POLICY_KEYS`. Unknown keys are
*rejected* — a frontend cannot silently add an unversioned field,
which is the schema-freeze policy (`COMPILER_ABI.md`) enforced in
code. Hash format is pinned (`^[0-9a-f]{16}$`), semantic/plan
token vocabularies are closed sets
(`preserve_integer_modular_addition`,
`preserve_observable_memory_behaviour`; `indices_in_bounds`,
`distinct_write_indices`, `index_output_disjoint`). The Stage-5.1
gate (`tests/contract/run_tests.sh`) runs it over *both*
frontends' outputs including the empty-region document, so the
schema is enforced three ways: LLVM producer, MLIR producer,
Python validator — plus the C++ parser as fourth implementation.

### O.2 Equivalence normalization (`tests/equivalence/normalize.py`)

Compares semantic content, not spelling: input/output names
reduce to counts; the induction variable canonicalises to
`"iv"`; memory classes canonicalise by *slot* (argument order),
dropping entries for non-buffer scalar parameters (frontends
differ legitimately there); region kind, trip count, index
expression, obligations, evidence budgets, and scheduling policy
must match *exactly*. `load_regions` accepts both the v2
multi-region document and legacy single-region documents.
`fuzz_equivalence.py` (233 lines) randomises pairings beyond the
fixed corpora (parameter shapes, trip forms) to catch drift the
fixed pairs miss. The fixed pairs pin: affine subscript
(scale 2 offset 1 both sides), scaled subscript, dynamic trip
(−1 + default budgets both sides), nested ownership (inner trip
8), aliased refusal (both zero), unknown-call recording,
multi-function two-region documents in module order.

### O.3 Remaining runtime sources, in detail

- **`adversarial.cpp`** — hostile runtime inputs: contracts with
  contradictory obligations, generation churn mid-flight,
  aliasing traps (index buffer == output buffer with forged
  distinctness claims), oversized spans vs budgets. Every case
  must degrade to sequential or rejection with output
  untouched-or-sequential — the suite's oracle is the sequential
  loop, and any divergence is a hard failure.
- **`fuzz.cpp`** (differential, V5.16) — seeded random small
  regions compared three ways: certificate vs brute-force
  oracle (bounds/distinct/span/footprint recomputed naively),
  genuine-certificate acceptance + specific-mutation rejection
  via `validate_certificate`, staging backends (dense/hash) vs
  sequential reference, whole-region rejection vs brute-force
  bounds. Deterministic seed → reproducible failures; run
  under ASan/UBSan in CI sanitizer jobs.
- **`numerical.cpp`** — the strict/relaxed FP experiment:
  double data through the same index machinery; strict mode
  reports bitwise divergence of atomic/staged paths on
  collisions (they reorder), relaxed reports max relative
  error vs sequential. This experiment is the empirical root
  of SEG-CERT's mode restrictions.
- **`stage5_tests.cpp`** detail — signed-contract battery:
  valid signature accepted; tampered window rejected; unsigned
  rejected when required; kid rotation (sign with rotated key,
  unknown kid fails closed); sampled-evidence mode bounds;
  schema negotiation (current and previous major accepted,
  future rejected); cache binding (RegionCache keyed by hash —
  a different contract under the same path must not hit).
- **`stage6_tests.cpp`** detail — beyond §10's summary: the
  async test double *actually performs* the update on
  completion while reporting Pending, so oracle comparisons
  stay meaningful under the lifecycle being tested; deadline
  tests pin submit-before-deadline acceptance and
  in-flight-cancel refusal; speculative-segment tests pin
  prefix-commit rollback; online recalibration tests pin cost
  model updates not invalidating in-flight leases; write-
  coverage and FP-bound tests pin the §2 table's denominators.
  The mutation tier lives here: `CERT_MUTATION_TRIALS` env
  (default 5,000) mutates certificate bytes deterministically
  (seeded LCG) and asserts 0 accepted — nightly raises to 10⁶.
- **`main.cpp`** — pure dispatch: argument parsing (region
  index, workload pattern, backend force flags via env-like
  argv tokens `--nvptx*`/`--metal*`), mode table (§G.1), exit
  codes propagating suite verdicts. No logic beyond routing —
  a deliberate invariant so mode behaviour is testable through
  the library API directly.

### O.4 MLIR proof machinery detail

`staticMemrefRange` follows view chains (cast/subview/reshape)
with static strides, composing affine hulls element-range-wise:
a rank-1 view with offset o, size s, stride t yields hull
`[o, o + (s−1)·t]` — a superset of touched elements, sound for
disjointness (hulls disjoint ⇒ views disjoint; converse not
claimed). `affineMemrefRange` generalises to symbolic sizes:
each view becomes (start, end) affine forms over SSA values;
`affineRangesDisjoint` proves `end₁ ≤ start₂` (or symmetric)
by affine equality reasoning — the dynamic-gap case
(`[0,sz)` vs `[2sz,3sz)`) discharges because the gap `sz` is a
subview size, hence non-negative in any valid execution; the
unknown-offset companion correctly fails to discharge.
`resolveMemrefBase` (view-source chasing) is shared by alias
checks in both matchers; `resolveMemrefIdentity` additionally
normalises casts for the *same-address* reload test. The
wavefront detector's trip derivation mirrors the LLVM side's
structured-bound reading (constant inner width from the bound
expression, hence width 62 in `wavefront_gs.mlir` where the
loop runs 2..63).

### O.5 Script mechanics detail

- **`verify_linux_vm.sh`** — downloads/caches an Ubuntu 24.04
  ARM64 cloud image (~200 MB into `$TMPDIR`), boots QEMU/HVF,
  installs the distribution toolchain (clang/LLVM 18, libomp,
  nlohmann-json) via apt in-guest, copies the export tree in,
  builds plugin + `make gate`, asserts Metal tests SKIP with
  exit 0. `SL_VM_REUSE=1` keeps a persistent work dir + disk
  image (apt step becomes a no-op check); `SL_VM_KEEP=1`
  preserves the work dir for debugging. This is the P7
  ARM64-Linux evidence path.
- **`energy_check.sh`** — runs the mixed workload while
  sampling `powermetrics` CPU+GPU package power (idle vs
  loaded rounds, `ENERGY_ROUNDS` default 3, median implied
  mJ/MB over positive-delta rounds). Correlates the runtime's
  activity accounting (staged/merged/atomic bytes from
  `--activity-report`) with wall power; explicitly a *scale
  validation of the proxy*, not per-window attribution.
  Without passwordless sudo it prints SKIP and exits 0.
- **`o2_parity.sh`** — for each positive corpus: `-O0` IR +
  standalone pass vs `-O2` IR + `default<O2>` pipeline
  (PipelineStartEP), comparing region *emission* (not
  contents). Prints per-case `BOTH/O0_ONLY/O2_ONLY/NEITHER`
  and percentages; indirect-family percentage is the gated
  number (100% current), overall percentage documents the
  vectorized-IR wavefront remainder honestly.
- **`package_release.sh`** — tar + SHA-256, then the
  fresh-extract verify: plugin build, `make`, executor tests
  inside the extracted tree; `RELEASE VERIFIED` only if all
  three pass. The formula SHA must be refreshed to the new
  tarball digest (done per release cycle; mismatch is caught
  by brew's checksum verification at install time).
- **`build_llvm_plugin.sh`** — resolves `LLVM_DIR` (compiler/
  or llvm/ layout), suffix by platform (`.dll` on
  MSYS2/MinGW), compiler by `$CXX` (name-resolved via PATH;
  g++ forced by installers on MSYS2), flags from
  `llvm-config --cxxflags` with the `-isystem`→`-I` MSYS2
  guard, LLVM import-lib linkage on Windows, macOS
  `dynamic_lookup`. Refuses missing frontend/plugin source
  with explicit errors rather than stale artefacts.

### O.6 Demo harness internals

- **`demo/macos` main.swift** — discovery chain for the
  `contract_test` binary (env `SEMANTIC_LEASES_BIN` → CLI arg →
  repo-relative paths), signpost interval
  (`com.semantic-leases.demo`, category emission/execute)
  enclosing subprocess runs so Instruments shows Swift→C++
  causality in one timeline.
- **`demo/python/demo.py`** — builds the index/workload in
  Python, loads `libsemantic_leases` via ctypes, runs
  `sl_run_workload`, compares against the Python sequential
  oracle; demonstrates context-per-thread and error-string
  handling from a non-C++ embedder.
- **`demo/multi_tu/run_smoke.sh`** — asserts (a) driver build
  succeeds, (b) linked-module contract contains regions from
  *both* kernel TUs, (c) binary output equals plain-clang++
  build output. This is the P1 multi-TU gate in miniature.
- **`demo/pic_sim/run_sweep.sh`** — λ×cluster×weights grid
  driver emitting the README tables; each cell checks exact
  match + charge conservation before timing is recorded.

</details>

<details>
<summary>Appendix P — Build/CI wiring, kernel inventories, data formats (click to expand)</summary>

## Appendix P — Build/CI wiring, kernel inventories, data formats

### P.1 CI job map (`.github/workflows/ci.yml`)

Per push, four job families run in parallel:

- **Linux x86_64 (LLVM 18 apt)**: plugin build → `make gate`
  (stage5 + executor + Metal-stub + 200k mixed workload) →
  CMake/CTest (`executor`, `stage5`, `formal`, `metal` SKIP,
  `nvptx` SKIP-or-run, `fuzz_short`) → sanitizer builds
  (ASan/UBSan executor tests) → compiler suite
  (`compiler/tests/run_tests.sh` incl. automation + wavefront
  gates) → MLIR suite (18) → o2 parity measurement.
- **macOS (Homebrew LLVM 23)**: same gate/suites on Apple
  Silicon (Metal tests execute rather than skip), MLIR suite,
  plugin build against 23 headers (the job that caught the
  PipelineStartEP signature and `isDisjoint` API issues
  during the wavefront-O2 work — both fixed and re-verified).
- **Mechanisation job**: `lifecycle_spec.py` count assertion →
  CBMC verify-real/refute-weakened →
  `coq/run_coqc.sh` axiom check. Runs on every push, ~10 s
  of solver time; failure blocks merge by branch rules.
- **full-tests workflow** (separate): release-tier matrix
  incl. the GPU lowering spike (`gpu_lowering_check.sh`)
  and extended suites.

Nightly mutation (separate workflow, §5) runs the identical
`--executor-tests` binary with `CERT_MUTATION_TRIALS=1000000`.
Run history as evidence: green through #70 (formula era),
#71–#78 red on the macOS scalar-O2 gates (byte-GEP shapes,
fixed in `03913cb`), with full-tests green throughout —
the split that localised the failure to one job family.

### P.2 Build graph (`CMakeLists.txt` / `Makefile`)

Targets: `semantic_leases` (static runtime objects),
`semantic_leases_shared` (shared lib; install target for
installer/formula), `contract_test` (all suites + experiments +
main), optional `fuzz_parser` (libFuzzer, `make` only),
`metal_backend` (`.mm`, Apple only; stub TU elsewhere),
`nvptx_backend` (always built — dlopen at runtime). Embedding:
when the plugin `.so/.dylib` exists at configure time,
`METADATA_OBJ` compiles the pass-emitted contract IR
(`metadata/*.ll` generated by running the pass over the demo
kernel) into the binary, so `contract_test` exercises the
embedded-reader path by default; `SL_SHARED_LIB_NO_METADATA`
excludes it for shared-lib builds. CTest registers the six
tests in §9 with hardware labels (`nvptx`, `metal` labelled
`hardware`; SKIP==pass without devices). The Makefile mirrors
this with `gate`/`sanitize`/`tsan`/`fuzz-campaign` targets and
the same discovery overrides (`LLVM_BIN`, `PASS_PLUGIN`,
`EXTRA_INCLUDES` — the last is how Homebrew nlohmann paths
enter on macOS).

### P.3 NVPTX kernel inventory

Embedded PTX modules selected by `select_ptx_source`:
conflict-free scatter (plain stores, span bounds-guarded),
integer-atomic scatter (`red.global.add` + xor/sub variants),
staged dense (scratch-array accumulation, vectorised flush),
staged sparse (hash-table staging for wide spans), FP segment
plans (`sl_fp_seg_plan`: Sequential/Tree/Partial4/Neumaier/
Fp64Accum association per segment, thread-per-segment),
constant-delta and array-delta variants of CF/atomic,
vec2/vec4 contiguous fast paths (contiguity proven by
evidence), masked CF variant. Tests pinning each family are
enumerated in `nvptx_tests.cpp` (`test_direct_*`,
`test_staged_*`, `test_atomic_*`, `test_masked_cf`,
`test_pipelined_*`, `test_cost_aware_choice`, FP-plan memcmp
in `test_fp_plan_nvptx`).

### P.4 Metal kernel inventory

`metal_backend.mm` shaders: CF scatter (one thread/iteration,
in-shader `sl_work` LCG replica, span bounds guard), integer
atomic (device-scope atomics on the authorised span), staged
dense/sparse (device scratch mirroring the CPU/NVPTX staging
semantics), FP segment slot (bound-compliant; deterministic
contracts refused at plan level). Persistent buffers are
grow-only per queue; submission copies only index slice +
authorised span in, span back out (`copy_back_span`);
`wait()` is the only completion signal (poll never copies
early — pinned by `test_poll_copies_back`).

### P.5 Data formats

**SEML record** (embedded): bytes
`"SEML"` | u32le version (=1) | u32le length | JSON region
object (same object as the sidecar's per-region entry,
pretty-printed with 2-space indent). Sections:
Mach-O `__DATA,__sem_leases`, ELF `sem_leases`, PE `sem_leas`
(8-byte COFF name; the pass names it exactly that on Windows
triples). Reader: linear scan with magic resync (`metadata.cpp`
advances byte-wise past unknown data — robust to alignment
padding between records).

**Sidecar JSON**: §H.1. Hash input is the canonical field list
(not raw bytes): both frontends construct identical hashes for
identical semantics, which is what `tests/equivalence`
asserts after normalization. Signing input is the
sorted-key compact dump (`slCanonicalDump` in the pass;
nlohmann `dump()` in the runtime — byte-identical by
construction and pinned by stage5 signed-contract tests).

**Cost model file**: flat key=value overrides
(`load_cost_model`): launch/per-iter/per-byte terms and
accelerator transfer rates; sweeps (`--nvptx-sweep`) refit and
emit values in this format; holdout mode refits on a disjoint
seed set to check generalisation before defaults change.

**Certificate mutations** (fuzz tier): seeded byte flips,
truncations, and field swaps over genuine certificates;
acceptance requires hash-valid *and* semantics-valid — the
tier's 0-accepted claim is over both.

### P.6 Symptom → first file to open

| Symptom | Start at |
|---|---|
| Region not emitted | `SL_WAVE_DEBUG=1` (wavefront) / corpus header in §7–§8; pass log lines |
| Wrong region emitted | negative corpora for that family; `baseChainIsExact`, alias policy (§6/J.1) |
| Runtime rejects contract | `parse_regions` token/hash checks (`leases.cpp`); `validate_contracts.py` |
| Leased slower than sequential | `SL_PROFILE=1` split (§9); `PERFORMANCE_ANALYSIS.md` §4 |
| GPU not used | cost model terms (`--nvptx-sweep`); `SL_NVPTX_GRAPHS`, backend availability probe |
| Metal FP rejected | determinism refusal by design (§F.2) |
| Driver can't find plugin | `llvm_env.sh` discovery trace; symlink canonicalisation (§11) |
| Brew install fails | formula comments (consume semantics, staging dir, chmod) — each was a real bug |

</details>

## Appendix Q — Harnesses, tools, and remaining files in detail

### Q.1 End-to-end and contract-shape suites

**`tests/end_to_end/run_tests.sh`** — the Stage-5 gate, 172 lines
of careful shell. It sources `scripts/llvm_env.sh`, resolves the
three binaries it needs (plugin via `$PLUGIN`, MLIR opt via
`SEMANTIC_LEASES_MLIR_OPT` defaulting to `mlir/build/bin/
semantic-leases-opt`, runtime via `SEMANTIC_LEASES_RUNTIME`
defaulting to `semantic-leases-v5_16/contract_test`), and fails
fast with build instructions if any is missing. Helpers emit
contracts from *both* frontends for the same source shapes
(`make_llvm_contract` via clang `-O0` IR + opt; the MLIR twin
via `semantic-leases-opt`), then drive the runtime per region:
plan verification must bind to the *selected* contract hash
(region selection tampering is a tested failure), workloads run
mixed patterns, and fail-closed cases (tampered document,
wrong-region selection, unsigned-when-required) must reject.
This suite is the executable form of the §2 graph's middle
section — producer→artefact→consumer with no stage skipped.

**`tests/contract/run_tests.sh`** — the Stage-5.1 shape gate:
both frontends' documents (including the zero-region document,
which must still be schema-valid) go through
`tests/validate_contracts.py` (§O.1). Its value is
independence: the validator shares no code with either
producer or the C++ parser, so schema drift in any one of the
three implementations is caught by the other two.

### Q.2 MLIR tool and interface files

- **`mlir/include/SemanticLeases/SemanticLeasesPass.h`** (18
  lines) — the pass factory declaration (`createSemanticLeasesPass`)
  isolating the tool driver from pass internals.
- **`mlir/tools/semantic-leases-opt/semantic-leases-opt.cpp`**
  (28 lines) — registers dialects (Affine, Arith, Func, LLVMIR,
  Linalg, Tensor, MemRef, SCF) into a `DialectRegistry`, adds the
  semantic-leases pass, and calls `MlirOptMain`. Registration
  breadth is functional, not cosmetic: missing AffineDialect was
  BUGS #1 (affine.for unparseable).
- **`mlir/tools/semantic-leases-opt/CMakeLists.txt`** (46 lines) —
  links the pass library + MLIR tooling *outside* the MLIR dylib
  (`Our own library is not part of the MLIR dylib` — the comment
  records a real linking constraint discovered the hard way).
- **`mlir/CMakeLists.txt`** (33) / **`mlir/lib/CMakeLists.txt`**
  (16) / **`mlir/tools/CMakeLists.txt`** (1) — find_package
  MLIR/LLVM discovery compatible with apt (`/usr/lib/llvm-18`),
  Homebrew, and source builds; library and tool targets.

### Q.3 Demo harness internals

- **`demo/macos/main.swift`** — discovery order for
  `contract_test` and the contract file: env vars
  (`SEMANTIC_LEASES_BIN`/`SEMANTIC_LEASES_CONTRACT`) → CLI args →
  repo-relative defaults (run from `demo/macos/`). It brackets
  subprocess execution in one `os_signpost` interval
  (subsystem `com.semantic-leases.demo`) so the runtime's own
  `execute_region`/submit/wait intervals nest inside it in
  Instruments — the demo's output is a timeline, not stdout.
  `Package.swift` (swift-tools 5.9) declares the single-target
  package with no dependencies.
- **`demo/python/demo.py`** — ctypes loading of
  `libsemantic_leases`: builds index/delta arrays in Python,
  creates a context from a generated contract, runs
  `sl_run_workload`, compares against a NumPy-free pure-Python
  sequential oracle, and exercises `sl_last_error` on a
  deliberately bad region index. Proves the C ABI is sufficient
  for non-C++ embedders (also the reason `sl_run_workload` is
  preserved as an exact wrapper of `_ex`).
- **`demo/multi_tu/run_smoke.sh`** — builds the three TUs via
  the driver, asserts both kernel regions appear in the
  linked-module contract (grep on region functions), runs the
  binary, and diffs against a plain-clang++ build. This is the
  smallest end-to-end proof that compilation is whole-program
  (link-then-pass), not per-TU.

### Q.4 Remaining scripts in detail

- **`scripts/windows/setup_wsl2.ps1`** — elevated-only by
  necessity (feature enables need admin); uses
  `wsl --install -d Ubuntu --web-download` to dodge the Store-
  identity provisioning failure (`E_ACCESSDENIED`) seen on
  policy-managed machines, then prints the in-WSL commands
  (apt toolchain line mirroring `docs/WINDOWS.md` Path A). It
  never touches the repo tree and stops (rather than rebooting)
  when a feature enable requires restart.
- **`scripts/docker/Dockerfile.dev`** — Ubuntu 24.04 + LLVM 18
  dev container; header documents both CPU (`sl-pc-dev`) and
  GPU (`--gpus all`, DXG passthrough, RTX 5090 verified)
  workflows plus the `docker cp` + exec build sequence. Kept
  as the documented container route; current verification
  prefers WSL2/MSYS2/host per project instruction.
- **`scripts/energy_check.sh`** — three-phase protocol
  (idle sample → loaded workload sample → repeat), median
  implied mJ/MB over positive-delta rounds; validates the
  *scale* of the runtime's activity accounting, explicitly
  not per-window attribution. SKIP-no-sudo behaviour keeps CI
  green while requiring interactive runs for numbers.
- **`scripts/verify_linux_vm.sh`** — QEMU/HVF ARM64 Ubuntu
  24.04 boot, in-guest apt toolchain, export-tree copy-in,
  plugin + gate build, Metal-SKIP assertion. `SL_VM_REUSE`
  persists image+workdir (apt becomes a dpkg check);
  `SL_VM_KEEP` retains the dir for post-mortem. This is the
  P7 ARM64 evidence path from an Apple-Silicon host.
- **`scripts/o2_parity.sh`** — algorithm: for each
  `compiler/tests/positive/*.cpp`, emit `-O0` IR (standalone
  pass) and `-O2` IR (`default<O2>` with plugin), compare
  region presence per case, print table + percentages
  (overall and indirect-only). Exit 0 always — it is a
  measurement instrument; the *gate* lives in
  `run_tests.sh`'s named `check_o2` cases and CI's indirect
  percentage threshold.

### Q.5 Artefact odds and ends

- **`contract_from_llvm.json`** exists in three places: repo
  root (checked-in sample, mirrored by `make gate`),
  `semantic-leases-v5_16/metadata/` (runtime default), and
  `export_latest/` (mirror). They are the same document by
  construction (sync/make mirror steps), serving bootstrap
  runs before the pass exists.
- **`export_latest/schema/`** (1 file in the mirror) carries
  the JSON schema the Python validator mirrors; the canonical
  tree keeps schema truth in `validate_contracts.py`'s closed
  key sets, with the schema artefact shipped in the export
  bundle for external consumers.
- **`tests/equivalence/__pycache__/normalize.cpython-313.pyc`**
  — a tracked bytecode artefact from running the suite under
  CPython 3.13. Harmless (Python regenerates/ignores stale
  bytecode by mtime), noted here only because this guide aims
  to account for every tracked file.
- **`semantic-leases-v5_16/fuzz_corpus/`** — beyond the stub
  list: `seed_valid.json` is a complete well-formed contract
  (the fuzzer's positive control), `seed_truncated.json` a
  prefix cut mid-token, `seed_wrong_types.json` wrong-typed
  fields, `seed_binary` non-JSON bytes, `seed_empty.json`
  empty input — one seed per rejection class the parser must
  survive.
- **`docs/FILE_GUIDE.md`** (114 lines) — the predecessor of
  this document: implemented-file catalogue at an earlier
  completeness. Retained for its rationale notes; this guide
  supersedes its coverage.

## Appendix R — Experiments and test-suite inventories

### R.1 `contract_test` modes, one by one

Dispatch lives in `main.cpp`; implementations in
`experiments.cpp` (4070 lines) unless noted. Each mode is a
self-contained measurement with its own oracle; all print
machine-readable CSV-ish lines for the record.

- **Default workload** (`N pattern contract.json [flags]`):
  generates index streams by pattern (unique/mixed/zipf…),
  runs the full pipeline + executor, compares against the
  sequential oracle bit-for-bit. The `--nvptx`, `--nvptx-force`,
  `--nvptx-pipeline`, `--metal`, `--metal-force`,
  `--metal-pipeline` flags force/route backends;
  `--region K` selects contract regions. This is the mode
  `make gate`'s 200k mixed run exercises.
- **`--wavefront N`**: §4/§8.3 — sequential vs per-diagonal vs
  tiled-64 on an (N+1)² edit-distance grid; median of 3;
  `correct=` gates exit code.
- **`--fp-certified N contract`**: §F.4 — adaptive vs legacy
  tree across tolerances {1e-3, 1e-4, 1e-5} × patterns
  {uniform, zipf}; prints ms/violations/promotion per cell.
- **`--write-coverage N contract`**: modelled RFO elision on
  dense-span (100%) vs sparse-span (0%) generators — the
  honest-denominator measurement (Plan N/CWS).
- **`--density`**: sweep density 1/5/20/50% (today: 5.25× /
  2.47× / 0.77× / 0.33×, all correct) — compaction wins only
  below the θ threshold where gather overhead is repaid.
- **`--memory-classes`**: Plan-J proof rate over 1M iterations
  (245/245 windows proved, M4) + modelled saved bytes from
  class-based traffic avoidance.
- **`--ard-reduce`**: algorithmic-descriptor reduction probe
  (Plan L experiment surface).
- **`--coverage-report`**: publishes the per-workload coverage
  table P4's gate references (exists as a mode; numbers feed
  `PERFORMANCE_ANALYSIS.md`).
- **`--activity-report`**: staged/merged/atomic byte accounting
  consumed by `energy_check.sh` as the activity proxy.
- **`--numerical-modes`**: strict-vs-relaxed FP divergence
  measurement (§O.3, `numerical.cpp`).
- **`--lease-reuse`**: cross-invocation lease/certificate reuse
  accounting (the PIC `--reuse` mechanism at unit scale).
- **`--sign-contract`**: sign a document with the env key and
  verify round-trip; wrong-key and tamper cases inline.
- **`--real-kernels`**: real-shape kernels (CSR/graph-style
  patterns) beyond synthetic corpora — the P3 risk-mitigation
  surface ("coverage stays synthetic" kill criterion).
- **`--conflict-sweep`**: conflict-structure sweep (λ×cluster
  analogues at unit scale) feeding cost-model shape checks.
- **`--pe-cores`**: Apple performance/efficiency-core
  scheduling experiment (guarded; SKIP path elsewhere).
- **`--validation-compare`**: inspector-vs-validator cost
  comparison (the P4 fusion question's measurement).
- **`--autotune` / `--energy-aware` / `--hybrid-split`**:
  policy experiments — recalibrate from live timings,
  energy-term-inclusive mode choice, CPU/GPU window splitting.
- **`--fused-regions` / `--schedule-cache` / `--speculative`**:
  scheduling-aid experiments (region fusion, plan caching,
  speculative prefix execution with verified rollback).
- **`--metal-sweep`/`--nvptx-sweep` + `--*-holdout`**:
  cost-term calibration and held-out refits (defaults in
  `load_cost_model` trace to these).
- **`--metal-fp-repro` / `--nvptx-fp-repro`**: association
  reproducibility memcmp vs CPU (Metal: fail-closed by
  design; NVPTX: bitwise ✓).
- **`--nvptx-energy`**: NVML board-power energy accounting.
- **`--executor-tests` / `--stage5-tests` / `--metal-tests` /
  `--nvptx-tests` / `--formal-model`**: the suites of §10,
  dispatched in `main.cpp` lines 106–128 to
  `run_stage5_tests`, `run_stage6_tests` (executor),
  `run_metal_tests`, `run_nvptx_tests`, `run_formal_model`.

### R.2 Stage-5 test inventory (`stage5_tests.cpp`)

`test_region_parsing` (selection, hash preservation, affine
form parsing), `test_digest_and_alias` (digest-first validation
order, alias evidence tokens), `test_plan_verification`
(explicit plan checks vs safety model), `test_lease_binding`
(generation binding, one-shot semantics), `test_cache_binding`
(RegionCache hash keying — a swapped contract under the same
path must miss), `test_signed_contracts` (sign/verify, tamper,
kid rotation, unknown-kid refusal — the block whose
`setenv` calls are Apple/Linux-guarded, hence the stage6
portable-env helpers), `test_sampled_evidence` (budget
respect), `test_memory_classes_parsing`, 
`test_schema_version_negotiation` (current + previous major
accepted, future rejected).

### R.3 Stage-6 test inventory (`stage6_tests.cpp`)

`test_cpu_backend_preserves_behaviour` (adapter equivalence),
`test_lease_lifecycle_transitions` (full FSM walk),
`test_async_completion_gates_retirement`,
`test_async_failure_is_not_retried`,
`test_reuse_across_invocations`, `test_atomic_and_near_memory_adapters`,
`test_capability_mismatch_fails_closed`,
`test_broadened_ops` (sub/xor/min/overwrite through executor),
`test_backend_action_hints`, `test_lease_deadline`,
`test_lease_cancel`, `test_online_recalibration`,
`test_speculative_segments`, `test_write_coverage`,
`test_fp_segment_bounds` (ladder bound checks incl. promotion
edges), dispatcher battery (commit/OOB-untouched/kill-switch/
by-hash/unknown-hash), and the mutation tier driver
(`CERT_MUTATION_TRIALS`, deterministic LCG stream, 0-accepted
assertion printed as "certificate mutations all rejected").
The pending-backend test double performs updates on completion
while reporting Pending — keeping oracle comparisons honest
under the lifecycle being tested.

## Appendix S — Contract schema field reference

Closed key sets enforced by `tests/validate_contracts.py`
(mirroring `schema/semantic_requirements.schema.json` in the
export tree); unknown keys reject, so schema evolution is
additive-by-version only.

- **Document**: `schemaVersion` (2), `producer`
  (`llvm`|`mlir`), `regions[]`, optional `window`, `kid`,
  `hmac_sha256`.
- **Region entry**: `region_id`, `requirements_hash`
  (`^[0-9a-f]{16}$`), `region`, `requirements`,
  `semantic_requirements[]`, `plan_requirements[]`,
  `evidence`, `scheduling_policy`.
- **`region`**: `kind` (`indirect_update`|`affine`|
  `wavefront_direct`), `function`, `inputs[]`, `outputs[]`,
  `trip_count` (−1 dynamic, 0 empty, >0 proven bound),
  `index_expression{kind, iv, form, scale, offset}`.
- **`requirements.memory`**: `bounds` (`required`),
  `access_mode` (`read_write`|`write_only`),
  `index_output_alias` (`required`|`proved_disjoint`),
  `memory_classes[{object,class}]` (Plan J labels:
  index_stream/streaming/persistent/read_only_shared).
- **`requirements.dependence`**: `conflict_free`
  (preferred/required), `reduction`
  (addition/subtraction/xor/min/max/overwrite), `semantics`
  (integer_modular/floating_point_relaxed), `overflow`
  (`no_signed_wrap`, `no_unsigned_wrap` — the `nsw` guard),
  `delta{kind: constant|array|work, constant}` (FP constants
  are IEEE bits), `value_width_bits` (32/64), `saturating`,
  `masked`, density/coverage sub-claims, and for wavefront
  regions the geometry block (`width`, `min_distance`;
  width −1 dynamic, 0 = 1-D lag form).
- **`requirements.numerical`**: `mode` (strict|relaxed) plus
  FP tolerance fields consumed by `fp_segment.cpp`.
- **`requirements.effects`**: `unknown_calls` (scoped poison).
- **`evidence`**: `window_size`, `max_inspected_elements`,
  `max_certificate_bytes` — budgets, not measurements; the
  inspector may not exceed them (sampled mode subsamples
  only where the contract permits).
- **`scheduling_policy`**: `minimum_parallel_iterations`
  (below-trip windows run sequentially regardless of mode),
  `fallback` (`sequential`).
- **Tokens**: semantic (`preserve_integer_modular_addition`,
  `preserve_observable_memory_behaviour` — strings for human
  auditors) vs plan (machine-checked: `indices_in_bounds`,
  `distinct_write_indices`, `index_output_disjoint`).
  FP/wavefront documents extend these vocabularies in the
  same closed manner; anything outside rejects.

<details>
<summary>Appendix T — Lifecycle deep dives (click to expand)</summary>

## Appendix T — Lifecycle deep dives

### T.1 A1 automation transform, step by step

Active only under `INDIRECT_UPDATE_AUTOMATE=1` (driver flag or
shim-baked env). For each recognised region the pass runs
`automate_one_region`:

1. **Eligibility (refuse-safe).** Kind must be indirect-update
   (integer or FP-add); wavefront regions are excluded (their
   execution needs the pipeline's level engine, not a
   per-call dispatch). The loop must have a preheader (created
   if necessary by loop-simplify form), an exiting block with a
   recognisable trip compare (`automate_trip_value` extracts
   start/bound/step from the latch compare — alloca-load or PHI
   forms), and no unknown calls in the body.
2. **Masked-store rule.** If the store sits under a conditional
   inside the loop, eligibility requires the principled
   predication check (`automate_store_unpredicated`): the
   condition must be loop-invariant w.r.t. the iteration or
   provably equivalent to the replay semantics — otherwise
   refuse. This is the check that overrides nested-loop false
   positives in the corpus gates (present/absent/off/masked).
3. **Dispatch insertion.** In the preheader, before the loop:
   compute trip count; if below the contract's
   `minimum_parallel_iterations` (or zero), branch straight to
   the original loop. Otherwise call the hash-keyed dispatcher
   (`sl_dispatch_region_int_by_hash` / `_fp_by_hash` with the
   region's hash as an immediate constant — no string
   compares, no path lookups) passing (index base, trip,
   output base, capacity, delta stream). The dispatcher
   returns "committed" bool.
4. **Fallback retention.** On false, execution falls through
   to the *original unmodified loop* — the transform never
   clones or outlines the body (replay-model regions need no
   body copy: the executor re-derives semantics from the
   contract). This is the structural reason automation is
   safe: worst case is the program you already had.
5. **Embedded lookup.** By-hash dispatch resolves the contract
   from embedded SEML records (§2) — the binary is
   self-describing; sidecar files are only needed for the
   explicit pipeline API path.

Corpus gates (`automate present/absent/off/masked` in
`run_tests.sh`) pin each branch: dispatch present in IR,
absent without the env/flag, disabled-env falls back at
runtime, masked shapes refuse automation but keep contracts.

### T.2 Dispatcher copy-commit protocol (`dispatcher.cpp`)

`sl_dispatch_region_int(path|hash, …, fallback)`:

1. Resolve requirements (sidecar by path+index, or embedded by
   hash). Failure → fallback.
2. Kill-switch check (`SEMANTIC_LEASES_DISABLE` non-empty and
   ≠ "0") → fallback. Checked *per call*, so A/B measurement
   in one binary is reliable.
3. Validate cheap preconditions on the live buffers: indices
   non-negative and < capacity (the dispatcher's own quick
   scan — the pipeline re-verifies fully: defence in depth).
4. Copy the output live range to an internal buffer; run the
   pipeline+executor on the copy only.
5. On success *and* lease completion: copy back, return true.
   On any failure at any point: discard copy, run fallback on
   the caller's buffers, return false. Caller-visible state
   changes only at commit — the automation contract in the
   file header, pinned by stage6 dispatcher tests (OOB leaves
   output untouched; disabled-env runs the fallback loop to
   the oracle result).

### T.3 NVPTX submission lifecycle

States per stream: buffer cache (index slice, destination
span, staging scratch — grow-only, keyed by stream).
Submit(window): select PTX by (mode, delta, width) →
H2D copies of index slice + delta array (managed memory on
WSL path: host writes are safe only while quiesced) → kernel
launch (graph-captured when capture succeeds; graphs keyed by
shape signature) → Pending. Poll: `cuStreamQuery`; complete
only after event sync. Wait/copy-back: quiesce streams first
— the DXG managed-memory hazard (host touch of in-flight
managed pages segfaults the shim, reproduced standalone) is
encoded as backend policy, not documented folklore.
`copy_back_span` moves exactly the authorised span.
Teardown (`release_buffers`, `quiesce_streams`) runs at
context destruction; leaks here are suite failures
(`test_direct_*` lifecycles).

### T.4 Metal submission lifecycle

Mirror discipline, different mechanics: persistent
`MTLBuffer`s grow-only; per submission, index slice and span
copied (`copy_back_span` after completion only — poll never
copies early, pinned by `test_poll_copies_back`); command
buffer completes asynchronously; `wait()` blocks and reports;
failed/invalid submissions leave output untouched (pinned).
Capability declaration precedes everything: CF + integer
atomic + staged only, FP-deterministic refused at plan level.

### T.5 Cost-model calibration workflow

1. **Sweep** (`--nvptx-sweep` / `--metal-sweep`): time windows
   across shapes (span, trip, hit-rate) per backend/mode;
   fit launch/per-iter/per-byte terms by least squares
   (`solve3x3` in experiments); print fitted terms + residuals.
2. **Holdout** (`--*-holdout`): refit on a disjoint seed set;
   a term set is adopted only if holdout error stays within
   tolerance — prevents overfitting defaults to one shape.
3. **Adopt**: fitted values become `CostModel` defaults
   (environment/file overrides still win at load time).
4. **Online recalibration** (runtime): measured window times
   nudge terms within bounded rates; in-flight leases are
   never invalidated by recalibration (stage6 pin).

Energy accounting rides the same machinery: activity bytes
(staged/merged/atomic classes from `--activity-report`)
× calibrated mJ/MB terms, validated against wall power by
`energy_check.sh` (§Q.4) — a proxy with a measured scale,
labelled as such everywhere it is used.

### T.6 Signing key custody flow

- **Sign (compile time, optional):** pass reads
  `SEMANTIC_LEASES_CONTRACT_KEY` (+ `_KID` →
  `SEMANTIC_LEASES_CONTRACT_KID`) from the *opt process
  environment*; emits `kid` + `hmac_sha256` over the canonical
  dump. No key configured → unsigned document (accepted per
  policy unless the runtime requires signatures).
- **Verify (run time):** `verify_contract_signature` resolves
  the key by document `kid` from the same env scheme;
  `SEMANTIC_LEASES_REQUIRE_SIGNATURE=1` turns missing/invalid
  signatures into hard rejections.
- **Rotation:** new kid signs new documents; verifier accepts
  current+previous kids during transition (stage5 rotation
  tests); unknown kid always rejects.
- **Custody:** keys live only in environment/secret stores,
  never in the repo (CI greps for key-shaped material as a
  tripwire); the threat model (T1–T12) records why a forged
  contract degrades to sequential even *without* signing —
  signing is defence in depth, evidence is the wall.

</details>

## 15. Closing: how to read this tree
New contributors: `README.md` → §1–2 here → `docs/HANDOFF.md`
(latest status) → `docs/DEMO_GALLERY.md` (run things) →
`docs/FULL_COMPILER_PLAN.md` (what's next). The three load-bearing
source files are `compiler/indirect_update_pass.cpp` (recognition),
`semantic-leases-v5_16/include/semantic_leases.hpp` (the runtime's
vocabulary), and `scripts/semantic-leases-clang.sh` (how user code
meets both). Everything else either feeds those three, executes
their output, tests them, or documents them — and every claim in
the documentation tree is expected to trace to a runnable gate in
`compiler/tests/`, `mlir/tests/`, `tests/`, or a `contract_test`
mode named in `docs/DEMO_GALLERY.md`.
