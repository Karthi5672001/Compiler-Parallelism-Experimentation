# Handoff: Semantic Leases compiler fixes — status

Project root: `/Users/karthi/Documents/Compiler test`
(Do NOT use `/Users/karthi/Documents/Compiler test copy` — stale duplicate.)

PC copy (2026-12-11): the same tree also lives at
`C:\Users\Karthi\Compiler work` on a Windows PC and is verified
there via Docker Ubuntu 24.04 x86_64, native WSL2, and a native
Windows (MSYS2/MinGW) build — see the PC/Stage 18-20 bullets in the
verification snapshot and `WINDOWS.md`. The macOS results below
remain the reference for Metal.

Merge note (2026-12-12): the Mac branch (Stages 15-17: CI/CTest,
broadening incl. deltas, cache/speculation) and the PC branch were
developed in parallel with colliding stage numbers. PC-branch
stages are renumbered 18-20 below (formerly 15-17 in FIX_PLAN.md);
Mac stages keep their numbers. The roadmap docs `FEATURE_LIST.md`,
`SEG_CERT_PROPOSAL.md`, `DISTANCE_PROPOSAL.md` and
`SEMANTIC_HINTS_SURVEY.md` live at the PC tree root.

Transfer update (2026-12-12): a fresh Mac equivalence bundle
(`Transfer from macOS 121226/pc_transfer/`, see this tree's
`MERGE_PLAN.md`) was merged host-side: the `PLAN_*`/
`THEORY_*` proposal docs now live at the root, `scripts/energy_check.sh`
and `scripts/verify_linux_vm.sh` took the newer Mac versions, and all
other shared files were verified as PC supersets (NVPTX additions).
Full re-verification is pending container recreation.
Second transfer (2026-12-12 evening, `COmpiler export latest/`):
Mac Focus-6 (SEG-CERT `fp_segment.cpp`, DISTANCE wavefront,
write coverage, memory classes, density) + Scaling S0-S7 merged
three-way per `DECISION_LIST.md` D1 -- Mac sources win shared
files, PC NVPTX additions preserved (see `MERGE_PLAN.md`).
Re-verification pending container recreation.

## Overall goal (completed)

Fix the flaws identified in `FIX_PLAN.md` across the LLVM pass
(`compiler/indirect_update_pass.cpp`), the MLIR pass
(`mlir/lib/SemanticLeasesPass.cpp`) and the docs, gating each fix with
tests. All stages 0–7 have landed. `export_latest/` is the snapshot.

## Build & test environment

- macOS reference host: Homebrew LLVM/MLIR 23.1.6 at
  `/opt/homebrew/opt/llvm`; libomp at `/opt/homebrew/include`,`lib`.
- PC path: Linux or WSL2 with a C++17 compiler, LLVM `opt`/`clang++`/
  `llvm-config`, OpenMP (`libomp` or `libgomp`) and
  `nlohmann/json.hpp`. Debian/Ubuntu:
  `sudo apt install clang llvm libomp-dev nlohmann-json3-dev cmake`.
  The build contains no Apple framework or Objective-C++ dependency
  outside the `APPLE` guards.
- LLVM plugin (builds into `compiler/` or `llvm/`, with the platform
  suffix `.dylib`/`.so`):
  ```bash
  scripts/build_llvm_plugin.sh
  ```
  Override `SEMANTIC_LEASES_LLVM_DIR`, `SEMANTIC_LEASES_PLUGIN`,
  `LLVM_BIN`, `LLVM_CONFIG`, `CLANGXX`, `OPT` or `CXX` when the
  toolchain lives elsewhere. All test scripts and the runtime
  Makefile/CMake discover either layout, so the same commands work in
  the working tree (`compiler/`) and in the exported archive (`llvm/`).
- MLIR build (the default target does NOT build the driver):
  ```bash
  cmake --build mlir/build --target semantic-leases-opt
  ```
- Full suite (LLVM + MLIR + cross-frontend equivalence + fuzz) from
  the project root:
  ```bash
  tests/run_tests.sh
  ```
- Runtime contract gate (regenerates metadata, mirrors the contract to
  the project root, runs the experiment):
  ```bash
  make -C semantic-leases-v5_16 gate
  ```
  Equivalent manual form:
  ```bash
  ./semantic-leases-v5_16/contract_test 1000000 mixed contract_from_llvm.json
  ```
- Runtime fuzz / adversarial / formal model / executor (from
  `semantic-leases-v5_16/`):
  ```bash
  ./contract_test --fuzz 500 metadata/contract_from_llvm.json 12345
  ./contract_test --adversarial-tests metadata/contract_from_llvm.json
  ./contract_test --formal-model
  ./contract_test --executor-tests
  ```

## Completed work

### Tier 1
- MLIR #1 AffineDialect linkage/registration: fixed, `affine_for.mlir`.
- MLIR #6 `affine.load` index recognition: fixed,
  `affine_load_index.mlir`.
- LLVM overflow flags (#14b): `nsw`/`nuw` reductions refused; JSON
  records the flags, schema updated, `overflow_nsw.cpp`.
- MLIR real base names (#5): `AsmState`/`printAsOperand`, JSON `null`
  if unresolved.

### Stage 1 — LLVM correctness
- Alias soundness (#14a): `AAResults`/`MemoryLocation` `MustAlias`,
  underlying-object equality, GEP-stripping fallback (`gep_aliased.cpp`).
- Loop membership / trip count (#13): `LoopInfo` required,
  `ScalarEvolution` constant trip count with structural `-O0` fallback,
  budgets derived (`indirect_add_constant_trip.cpp`,
  `straight_line_update.cpp`).
- Index expressions (#15): `index_expression` (`offset`/`scaled`/
  `affine`/`unknown`) from SCEV plus a structural `-O0` matcher
  (`indirect_add_affine_index.cpp`, `indirect_add_scaled_index.cpp`).
- Multi-region emission (#12): deterministic pass-managed IDs, every
  matching region recorded, one unified `schemaVersion: 2` document
  (`regions` array plus legacy first-region fields), one embedded
  `__DATA,__sem_leases` record per region (`multi_region.cpp`).
- Multi-function emission (#17): the pass runs at module scope and
  collects every function's regions before writing once, recording the
  owning `region.function` (`multi_function.cpp`).

### Stage 2 — MLIR correctness
- All blocks/regions walked; nested loops attributed to the innermost
  (`nested_if.mlir`, `nested_loop.mlir`).
- View-aware alias refusal through `ViewLikeOpInterface`
  (`aliased_bases.mlir`).
- Cast-normalized read-modify-write (`memref.cast` + index-width
  casts, #4): `rmw_cast.mlir`.
- Loop-scoped unknown calls (`unknown_call_scoping.mlir`).
- `-1` unknown / `0` empty trip-count convention (`trip_count_empty.mlir`).
- Unified JSON: one document always, `schemaVersion: 2`, `regions`
  array, first-region fields at top level; `index_expression` and
  `overflow` parity with LLVM.
- Module-scope emission (`OperationPass<ModuleOp>`): all functions are
  walked before writing, so multi-function modules keep every region
  and record `region.function` (`multi_function.mlir`).
- Index-expression classification for `scf`/`affine` subscripts
  (`affine_index_expr.mlir`, `scaled_subscript.mlir`).

### Stage 3 — Equivalence
- `tests/equivalence/`: paired `.cpp`/`.mlir` cases (direct, scaled,
  affine, nested, aliased-negative, unknown-call, multi-function)
  normalized and diffed.
- Randomized differential fuzz (`fuzz_equivalence.py`) for affine
  subscripts and constant/dynamic trip counts.
- Wired into `tests/run_tests.sh`.

### Stage 4 — Runtime integration
- `make gate` mirrors `metadata/contract_from_llvm.json` to the project
  root where the documented CLI expects it.
- Full chain re-verified: build → plugin → JSON → contract gate →
  fuzz (0/500) → adversarial (all pass) → formal model (0 violations).

### Stage 5 — Verified execution permissions (V5.17)
- Canonical snake_case v2 contract with `requirements_hash`, `iv`/`form`,
  `semantic_requirements` and `plan_requirements`; schema + no-dependency
  validator gate every emitted document (including `"regions": []`).
- LLVM tri-state alias policy (same storage refused, `NoAlias` →
  `proved_disjoint`, `MayAlias` → runtime obligation); MLIR emits the
  conservative runtime obligation.
- Runtime: region selection (`--region N`, embedded records), digest-first
  certificate validation, region-level alias evidence, explicit
  `ExecutionPlan` + `verify_plan` eligibility, contract-bound one-shot
  leases, hash-aware `RegionCache`.
- New gates: `contract_test --stage5-tests` (38 checks + formal model),
  `tests/end_to_end/run_tests.sh` (per-region execution, plan reports,
  fail-closed paths), wired into `tests/run_tests.sh`.
### Stage 6 — Backend-independent execution (V6.0)
- `ExecutionBackend` separates mechanism from policy: capability query
  (`component()`, `supports(mode)`), `submit()`, `poll()` and `wait()`.
  `ExecutionRequest` carries only an authorised window or batch; it
  cannot widen legality or choose a component.
- Built-in CPU and near-memory adapters preserve the existing OpenMP and
  staged-reduction paths. `ExecutionBackendSet` lets tests or future
  accelerators replace an adapter without touching the scheduler.
- Lease lifecycle is explicit: `Issued -> Submitted -> Completed` (or
  `Failed`). A submitted lease is in flight, cannot be reused, cannot be
  retired by expiry, and cannot be overwritten by a new issue. Only
  `complete()` may retire a window lease; `complete(..., retire=false)`
  preserves it for the existing deliberate reuse experiment. `fail()`
  revokes the lease and is never retried automatically.
- `execute_region_v5()` resolves backends once, checks the plan's
  component id and mode against each backend before any work, submits
  each window (or conflict-free batch), waits for completion, and only
  then retires the leases. A backend failure fails the submitted leases,
  expires the rest and stops; it never falls back to CPU after a partial
  asynchronous submission.
- New gate: `contract_test --executor-tests` covers adapter equivalence,
  capability mismatch, the full lifecycle transition set, asynchronous
  completion/failure, lease reuse, and the atomic/near-memory adapters.
- The Stage 6 asynchronous backend used by these tests is a test double;
  Stage 7 adds the real Metal adapter described below.

### Stage 7 — Narrow Metal conflict-free backend (V6.1)
- `make_metal_conflict_free_backend()` compiles a Metal compute shader at
  runtime and exposes it through the same `ExecutionBackend` interface.
  It accepts only `ConflictFreeParallel`: one `A[index[i]] += work(i)`
  update per thread, with the shader reproducing `work()` exactly.
- The adapter is opt-in. `ExecutionBackendSet` gained a `conflict_free`
  slot (null falls back to the CPU), and `--metal` runs the normal
  experiment with certified conflict-free windows on the GPU while
  atomic windows stay on the CPU. `--metal-tests` is the hardware gate.
- Submission is truly asynchronous: `submit()` returns `Pending`,
  `poll()` reports command-buffer status, and `wait()` only copies the
  result back after `MTLCommandBufferStatusCompleted`. A failed command
  buffer leaves the output untouched and fails the lease without retry.
- Verified on the available Apple M4 (10-core GPU, macOS 27.2.1):
  `--metal-tests` passes 16/16 checks, including an 8,192-element
  conflict-free region against the sequential oracle; the 200k mixed
  contract run with `--metal` executed 36 conflict-free windows on Metal,
  13 atomic windows on the CPU, and reported `Result correct: YES`.
- Scope remains deliberately narrow: no Metal atomics, no staged
  near-memory execution, no cost-model participation, and the adapter
  reports the CPU component class because the scheduler/lease still
  authorise the CPU-component conflict-free plan. It is a mechanism
  adapter, not a new eligibility tier.

### Packaging and build portability (post-Stage 5)
- The LLVM frontend directory is discovered as `compiler/` (working tree)
  or `llvm/` (export archive); the runtime Makefile, CMake project and
  all test scripts accept either layout.
- Plugin names are discovered per platform (`.dylib` on macOS, `.so`
  elsewhere); `SEMANTIC_LEASES_PLUGIN`, `SEMANTIC_LEASES_LLVM_DIR`,
  `LLVM_BIN` and `CXX` are honoured as overrides.
- `scripts/build_llvm_plugin.sh` replaces the one-off handoff command and
  treats LLVM headers as system headers, so the pass itself builds with
  zero warnings.
- LLVM test sources are referenced through the discovered directory, so
  the exported `llvm/tests` suite runs unchanged.
- PC export portability:
  - `semantic-leases-v5_16/Makefile` chooses the Homebrew toolchain on
    macOS and `llvm-config`/PATH on Linux, defaults `CXX` per platform,
    and no longer requires `/opt/homebrew` on non-Apple hosts. Metal
    objects, `-fobjc-arc` and `-framework Metal/Foundation` are emitted
    only under Darwin.
  - `CMakeLists.txt` resolves `LLVM_BIN`, `clang++` and `opt` through
    `llvm-config`, requires OpenMP (the runtime includes `<omp.h>` and
    calls `omp_*` APIs) and fails with an actionable message when it is
    missing, and finds `nlohmann/json.hpp` via package config, include
    path or an actionable error.
  - `src/metadata.cpp` uses Mach-O `getsectiondata` on Apple, ELF
    `__start_/__stop_sem_leases` under GNU/Clang ELF, and an empty
    result on PE/COFF. Native MSVC is not a target; use WSL2.
  - Windows PC export: `WINDOWS.md` (WSL2 recommended = the VM-verified
    Linux path; native Windows experimental/unverified with named
    blockers) plus `scripts/windows/setup_wsl2.ps1`. The atomic pool
    has an MSVC `_InterlockedAdd64` fallback (untested on MSVC).
  - All test runners are `#!/usr/bin/env bash` (no zsh requirement),
    resolve `clang++`/`opt`/`FileCheck` via `scripts/llvm_env.sh`, and
    the differential fuzz driver accepts separate `--clangxx`/`--opt`
    paths so toolchains split across prefixes still work.
  - `--metal-tests` prints `SKIP` and exits 0 when the Metal factory is
    the stub, so portable CPU gates do not require Apple hardware.

### Docs
- `compiler/BUGS.md`: #13–#17 written; resolution-status table updated.
- `mlir/README.md`: current matching/emission/limits.
- `TECHNICAL_REPORT.md` §5n and limitations updated.
- `README.md`: MLIR/LLVM summaries updated.
- `FIX_PLAN.md`: Stages 5–7 documented; `HANDOFF.md`: this snapshot.

## Verification snapshot (2026-12-10)

- LLVM suite: all positive/negative tests pass; zero warnings in own
  code with `-Wall -Wextra`.
- MLIR suite: all 14 tests pass.
- Equivalence: 7 fixed pairs (including multi-function) + 12 randomized fuzz cases pass;
  obligation arrays and canonical `iv` are compared.
- Opt levels: O0/O2/O3 all emit a correct contract.
- Contract gate: all six documents (LLVM/MLIR × direct/empty/multi) VALID.
- End-to-end: both frontends' multi-region contracts execute per region;
  plan reports are hash-bound and cover every window; unknown tokens,
  empty contracts and out-of-range selection fail closed.
- Stage 5 runtime tests: all 38 checks pass; formal lease model real=0
  violations (weakened model correctly rejected); exhaustive
  `verify_plan` model 864 states / 0 violations (alias-blind weakened
  model correctly rejected).
- Stage 6 executor tests: all 75 checks pass (CPU/near-memory adapter
  equivalence, capability mismatch, lifecycle, async completion/failure,
  reuse, atomic/near-memory adapters, in-flight invocation expiry).
- Stage 7 Metal tests on the Apple M4 (10-core GPU): all 16 checks pass,
  including an 8,192-element conflict-free region against the sequential
  oracle and asynchronous `Pending -> Completed` submission. The 200k
  mixed run with `--metal` executed 36 conflict-free windows on Metal and
  13 atomic windows on the CPU; `Result correct: YES`.
- Stage 9 (V7.0) Metal: `--metal-tests` 37/37 checks on the Apple M4
  (capabilities incl. integer atomics, executor conflict-free and
  atomic regions vs the sequential oracle, disjoint windows merged
  into one submission, deterministic cost-aware CPU/Metal choice,
  invalid-span fail-closed). `--metal-sweep` calibrates the Metal
  cost terms (launch floor ~0.19 ms, compact slope ~1.26 ns/iter).
  200k mixed: `--metal` (cost-aware) keeps all windows on the CPU
  with `Result correct: YES`; `--metal-force` runs all 49 windows
  (36 conflict-free + 13 atomic) on Metal, correct. 1M unique under
  `--metal`: 244 windows / 999,424 iterations on Metal, correct.
- Stage 9 MLIR embedded metadata: the pass now emits per-region
  `llvm.mlir.global` SEML records in `__DATA,__sem_leases` on
  Darwin; `mlir/tests/run_tests.sh` translates one to an object via
  mlir-translate and verifies the payload hash against the sidecar
  and through the real runtime reader; `compiler/tests/run_tests.sh`
  has the matching LLVM-side embedded-object check. Both pass.
- Stage 10 (Tier-2): staged Metal executor/direct tests pass
  (`--metal-tests` now 49 checks); MLIR disjoint-view and LLVM
  restrict-noalias tests pass (both full suites green);
  `--real-kernels` (zipf/csr/bfs distributions) correct on CPU,
  forced Metal and naive OpenMP at N=200k; `--pe-cores` reports
  4P+6E topology and a modelled QoS slowdown of ~1.43x;
  `scripts/energy_check.sh` SKIPs cleanly without passwordless sudo
  (numeric energy correlation not yet measured). NEON conflict-free
  kernel verified by executor/stage5/gate/fuzz paths.
- Stage 12 (remaining loose ends): MLIR dynamic-offset alias proofs
  (affine ranges over SSA indices; adjacent-hull equalities prove
  disjointness -- dynamic_disjoint/dynamic_unknown tests pass, full
  MLIR + equivalence suites green); CfThreadPool gained an opt-in
  P/E QoS hint (SEMANTIC_LEASES_PE_QOS=1: BACKGROUND QoS for workers
  past the perf-core count, scheduler placement still not
  enforceable); energy measured by the user interactively
  (powermetrics, sudo): N=200k runs noise-dominated (negative
  deltas, inconclusive), N=1M runs (three, corrected for
  mixed-only activity bytes) give 67.7/62.7/89.3 mJ per MB --
  median 67.7 mJ/MB, range reflecting machine-state variance
  (deltas +3.46/+3.21/+4.73 W over idle). The script selects the
  mixed activity row (an earlier 4-pattern average printed
  ~28-30 mJ/MB).
- Stage 13 (Tier-4/5, checkpoint `_stage12_checkpoints/pre_tier45/`):
  reproducible FP Metal (`--metal-fp-repro`: segmented kernel
  bitwise reproducible and oracle-equal; OpenMP atomic FP 0/3),
  multi-queue pipelining (`--metal-pipeline`, executor
  pipeline_depth with disjoint-span guard; direct + cap-split
  executor tests; buffer-cache aliasing bug found and fixed).
  `--metal-tests` now 65/65 checks.
- Stage 14 (polish): shader atomic-pair dedup, shared Metal
  request resolution, poll() exactly-once copy-back (tested:
  output final at poll-Completed, wait idempotent), backend stats
  counters (sweep prints cumulative submissions/iterations/bytes),
  os_signpost intervals in the executor (Apple; no-op elsewhere),
  atomic-mode thread pool at scale, FP tree-round parallel
  reduction (fixed association, oracle-mirrored). `--metal-tests`
  now 69/69; full gates + ASan pass.
- Stage 15 (polish): GitHub Actions CI (macOS+Linux) added;
  CTest suite registered (4/4 pass locally incl. hardware metal);
  CMakePresets for the runtime; fuzz campaigns isolated to
  fuzz_corpus_out/ (seeds pristine, 157k runs clean); VM reuse
  mode verified (DEPS_REUSED=1, all guest exits 0, stale-result
  and seed-ISO reuse bugs found+fixed); energy median-of-3 built
  in (ENERGY_ROUNDS, awk-verified; sudo run still operator-side);
  Swift demo builds+runs (executor PASSED, workload correct).
- Stage 16 (broadening + remainder, checkpoint
  `_stage14_checkpoints/pre_broaden/`): ops/deltas/mask/width/
  saturating/row-width end-to-end (contracts, CPU/NM/Metal
  backends, pipeline guards); LLVM+MLIR recognition for sub/xor/
  min/max/constant/gather/overwrite/masked (+while/OpenMP-outlined
  tested; STL-parallel and linalg/tensor deferred with reasons);
  FP executor slot (CPU==Metal bitwise, leased); producer signing
  in both passes (verified vs runtime and Python canonical HMAC);
  driver wrapper, --autotune, --energy-aware, --hybrid-split,
  --fused-regions modes; C ABI shared lib + Python demo (CPU OK;
  Metal-from-Python GPUCompiler quirk documented); online
  recalibration EMA (tested); deadline/cancel formal model
  (9 states/0 violations, weakened 5 rejected) + LeaseManager::
  cancel; hybrid backend + Metal residency (stats-verified);
  sampled evidence (clean sample = Unknown); prefetch (CPU) +
  OwnObject (NM serial-dense) actions threaded end-to-end.
  Full gates + ASan pass; Linux VM re-verification of the final
  export passed (LLVM 18 compat incl. starts_with).
- Stage 17 (cache/speculation/reorder/static): RegionCache hit
  path now re-issues leases (was landing no leases); --schedule-cache
  ~33% faster on repeats. Selective speculation implemented
  (pre-validated prefix commit) and measured SLOWER than sequential
  on M4/work() in both regimes -- reported honestly in
  --speculative output and FIX_PLAN Stage 17. Reorder/guided hints
  in CPU backend. Static affine shortcut kept runtime-side only
  (frontend emission for indirect patterns would be unsound --
  caught and reverted). Full gates pass.
- PC cleanup (2026-12-11, Windows PC via Docker Ubuntu 24.04 x86_64,
  LLVM 18.1.3): restored `mlir/` at the root from `export_latest/mlir`
  (missing in the PC transfer; `tests/run_tests.sh` needs it);
  removed all Mach-O artifacts (.dylib, executables, *.o, *.dSYM.pkgf)
  and stale LLVM-23-generated IR (metadata/*.ll, demo .ll) that
  otherwise poison PC builds; MLIR CMake gained a
  `target_link_libraries` fallback for distro MLIR without
  `mlir_target_link_libraries` (Ubuntu libmlir-18-dev) and the pass a
  pre-23 `GlobalOp` builder fallback. Verified on PC: plugin build
  (zero warnings), `make gate` (`Result correct: YES`, 49/49/0
  leases), MLIR suite incl. embedded ELF metadata, full
  `tests/run_tests.sh`, fuzz 0/500, adversarial/formal-model pass,
  `--metal-tests` SKIP exit 0. `.gitignore`/`.gitattributes` added;
  `export_latest.zip` regenerated.
- Stage 18 (PC) NVPTX Phase 1 (2026-12-11, RTX 5090 sm_120 via Docker
  `--gpus all`, driver 621.40 / CUDA 13.5 UMD, LLVM 18.1.3):
  conflict-free NVPTX backend (`src/nvptx_backend.cpp`) -- driver API
  via dlopen (no CUDA toolkit build dependency), embedded PTX
  (`.target sm_90`, driver-JITted to sm_120; CC >= 9.0 required),
  managed-allocation fallback where `cuMemAlloc` is rejected
  (Docker/WSL DXG shim), single-stream submit/poll/wait with
  exactly-once copy-back. `--nvptx-tests` 20/20 on the 5090
  (capability, executor oracle at 8192, sub-span poll copy-back,
  stats, fail-closed modes/spans); 200k mixed with `--nvptx`: 36
  conflict-free windows (147456 iterations) on GPU, 13 atomic on CPU,
  `Result correct: YES`. CPU-only builds SKIP cleanly (dlopen
  failure, exit 0) with gate/executor/Stage-5 re-verified green.
- Stage 19 (PC) NVPTX atomics/staged/cost/pipelining (2026-12-11,
  RTX 5090): integer atomics via native `atom.global.add.u64` (no
  lo/hi pair needed), staged execution (dense + sparse host-sorted
  staging, near-memory component class), cost-model participation
  (`nvptx_launch_overhead_ns=59472.4`, `nvptx_ns_per_iter=0.64366`,
  `nvptx_transfer_ns_per_byte=0.0362065` from `--nvptx-sweep`;
  `--nvptx` cost-aware, `--nvptx-force` unconditional), and 2-stream
  pipelining (`--nvptx-pipeline`). Managed-memory caveat found and
  handled: host-touching managed pages while a kernel is in flight
  segfaults the Docker/WSL DXG shim (reproduced standalone), and
  async copies into managed are rejected there -- the adapter
  quiesces streams before managed host accesses and defers poll()
  copy-back while other streams run. `--nvptx-tests` then 38 checks,
  all passing on the 5090. Measured: cost-aware 200k mixed stays on
  the 16-thread CPU (0 GPU windows); cost-aware 1M unique runs 244
  windows / 999424 iterations on GPU; forced and pipelined 200k mixed
  run all 49 windows on GPU. All `Result correct: YES`; CPU-only
  gate/full suite re-verified green with NVPTX tests SKIPPING.
- Stage 20 (PC) Tier 1-4 extensions (2026-12-11): NVPTX
  FP-reproducible kernels (`--nvptx-fp-repro`, bitwise +
  tree-oracle equal, `--nvptx-tests` then 41 checks); CC 8.x PTX
  retargeting (sm_80 variant, JIT-verified on the 5090 via standalone
  probe) and device-adaptive block size/SM count via
  `cuDeviceGetAttribute`; MLIR dynamic-gap alias proofs for
  non-negative size atoms (`dynamic_gap_views.mlir`), MLIR suite
  green; MLIR->PTX lowering spike scripted (`gpu_lowering_check.sh`
  -- PTX reached with SEML embedded, host-loop `.func`; GPU-dialect
  outlining remains future work); `--nvptx-holdout` implemented but
  its refit rejected on held-out shapes (reproducible outliers;
  sweep defaults retained); `--nvptx-energy` NVML probe (RTX 5090
  in Docker: idle 56.6 W, active 101.7 W, 4.34 mJ/MB, 86.9 mJ/Miter;
  native WSL: idle 69.2 W, active 109.7 W, 4.70 mJ/MB). Repo
  initialized (`.gitignore` covers artifacts/checkpoints), dev
  Dockerfile (image built and validated end-to-end) + CI workflow
  added (execution on a remote still pending a git remote).
  Delta-buffer frontends (Mac Stage 16) have since been transplanted
  and adapted to the NVPTX backend (delta-aware PTX kernels and the
  `make_nvptx_fp_backend` executor slot; `--nvptx-tests` 54 checks
  incl. delta/FP-slot cases, verified in `sl-gpu` before the PC disk
  incident -- see the 2026-12-12 transfer bullet below); gem5,
  and cross-process leases are designed/documented
  (`scripts/gem5/README.md`, FIX_PLAN Stage 20) but not implemented
  here.
- NVPTX CUDA graphs + PDL (Tier-2 completion, 2026-12-11): launch
  sequences are captured per (kernel, buffers, parameters) shape
  after a factory probe (capture/instantiate/launch of a count=0
  kernel); `SL_NVPTX_GRAPHS=0` disables, capture failures fall back
  permanently to direct launches. Backend description reports
  `, graphs`. PDL is implemented (see WSL bullet correction below):
  primary kernels trigger dependents with
  `griddepcontrol.launch_dependents`, disjoint same-stream
  successors launch early via `cuLaunchKernelEx` (config-first,
  attribute 6), staged merges `griddepcontrol.wait` before reading
  staging; TMA deferred (symbol present, marginal for 1D span copies
  on the managed path). `--nvptx-tests` then 43 checks; forced 200k
  mixed still all-GPU correct.
- Vec2/vec4 kernels + image validation (2026-12-11): NVPTX
  conflict-free submissions with host-verified contiguous slices use
  a vec2 kernel (`ld.global.v2.u64`, scalar tail; v4.u64 needs PTX
  ISA 8.8 / sm_100 and is rejected by ptxas on sm_90) and, on CC >=
  10 devices, a vec4 kernel from a second embedded module (ISA 8.8 /
  sm_100, JIT-verified on the 5090; description reports `, vec4`).
  The sm_80 PTX variant was additionally JIT-verified on the 5090
  via a standalone probe (correct results). The built
  `semantic-leases-dev` image was validated end-to-end (plugin, gate,
  MLIR build, full suite, NVPTX SKIP) -- the same recipe as CI.
  Note: the PC disk filled during a toolkit install (Temp had grown
  to 10 GB; Docker VM crashed with SIGBUS and needed a desktop
  restart); 12 GB was reclaimed from old temp files and the corrupted
  GPU container was recreated from the dev image. compute-sanitizer
  was attempted (toolkit unpacks in-container despite the
  libnvidia-compute dpkg postinst failure; frontend needs its libs
  beside the executable), but injection fails under DXG passthrough
  ("terminated before first instrumented API call", even for a
  trivial direct-linked probe) -- a known WSL/DXG platform
  limitation; run memcheck/racecheck on native Linux. The
  managed-allocation declaration was widened to the trailing-stream
  5-arg form for cross-CUDA ABI safety.
- WSL2 native validation (2026-12-11): Ubuntu installed via rootfs
  tarball import (`wsl --install` download returns E_ACCESSDENIED
  on this PC elevated and non-elevated; cloud-images tarball +
  `wsl --import` works). Full suite passes natively;
  `--nvptx-tests` 42/42 on the 5090 through `/usr/lib/wsl/lib`.
  `cuMemAlloc` returns CUDA_ERROR_INVALID_CONTEXT (201) on the
  WSL/DXG driver natively as in Docker; the native Windows driver
  (nvcuda.dll direct) rejects it identically, and `cuMemCreate`
  returns invalid-argument with header-correct parameters despite
  the VMM-supported device attribute -- explicit allocations are
  unavailable on driver 621.40 in all three environments and the
  managed path is primary on this PC. Native sweep: launch 66.4 us,
  ~0.96 ns/iter, 0.0304 ns/B -- same ballpark as the Docker fits
  (defaults unchanged). Holdout outliers reproduce natively
  (managed-memory shape effect), refit remains rejected. CUDA graphs
  verified natively. Correction (2026-12-11 later): earlier PDL
  probes were wrong -- the driver prototype is
  `cuLaunchKernelEx(&config, f, ...)` (config first) with attribute
  ID 6; with the correct protocol PDL passes in Docker, native WSL
  and native Windows alike and is now implemented in the backend
  (description reports `, pdl`).
- Mac transfer + NVPTX delta/FP adaptation (2026-12-12): the Mac
  Stage 16 delta semantics (kinds work/constant/array, ops
  add/sub/xor/min/max/overwrite, width/saturating/mask/row-width)
  were adapted to the NVPTX backend -- delta-aware CF/atomic/
  staged/sparse-merge PTX kernels mirroring Metal's restrictions
  and `sl_apply_op` oracle, plus a synchronous
  `make_nvptx_fp_backend` slot mirroring `MetalFpBackend`.
  `--nvptx-tests` reached 54 checks, ALL PASSED on the RTX 5090
  in Docker (incl. delta-array CF, constant-sub atomic, xor-array
  atomic, masked CF, staged-delta, atomic-min rejection, FP
  executor slot vs CPU tree oracle). The fresh Mac bundle
  (`Transfer from macOS 121226/pc_transfer/`) was then merged
  host-side per `MERGE_PLAN.md`: PC files verified as supersets
  for all shared sources; `energy_check.sh`/`verify_linux_vm.sh`
  took the newer Mac versions; PLAN/THEORY docs copied to root;
  stale Mach-O artifacts cleaned. Honest pending items: full
  re-verification after the merge (the PC disk filled to 0 bytes
  and corrupted the `sl-pc` container; Docker recreation pending),
  MLIR 20 build of the pass (GlobalOp `externally_initialized`
  branch added, not yet compile-verified), and a fresh-extraction
  check of the regenerated `export_latest.zip`.
- Docker re-verification of the merged tree (2026-12-12 evening,
  `sl-pc` CPU + `sl-gpu` + clean `sl-fresh` extract): runtime
  build + `make gate` green (198 PASS lines), executor/stage5/
  adversarial green, LLVM plugin builds and its suite passes
  (incl. new wavefront/FP corpora); MLIR pass suite green on
  **both LLVM 18 and LLVM 20.1.8** (27 RUN-line tests + embedded
  metadata + both GPU-lowering proofs; MLIR 20 needed an
  `MLIR_VERSION_MAJOR` fallback to `LLVM_VERSION_MAJOR` -- its
  mlir-config.h omits the macro -- plus `convert-cf-to-llvm` in
  the lowering test pipelines and ld.lld/libc++ for the tarball's
  bitcode static libs); `--nvptx-tests` 54 checks ALL PASSED on
  the RTX 5090 in Docker with the merged header/executor;
  `--wavefront 4096` correct (5.75x vs sequential in Docker,
  1.30x native Windows). Fresh extraction of the regenerated
  `export_latest.zip` (214 entries) builds plugin + runtime +
  MLIR driver and passes gate + LLVM + MLIR suites in a clean
  container. The LLVM 20 tree in `sl-pc` had 42 truncated `bin/`
  binaries from the earlier disk-full incident; the needed tools
  were selectively re-extracted from the intact tarball.
- Hosted CI green (2026-12-13): both GitHub workflows pass on
  `main` -- `full-tests` (Linux x86_64, LLVM 18) and `CI`
  (macOS + Linux incl. Metal gate, ASan/UBSan executor+Metal,
  CMake/CTest, MLIR build, full suites, driver smoke). Three
  strict-SDK fixes were needed for the macOS runner: explicit
  `device` qualifiers + `<metal_atomic>` in the atomic-pair
  shader, `metal::atomic_fetch_*_explicit` memory-order forms,
  and ASan container annotation (`__sanitizer_annotate_contiguous_container`)
  with the Makefile compiling `metal_backend.mm` under ASan for
  the sanitize target (it previously reused the plain object).
- NVPTX SEG-CERT plan kernels (M3, 2026-12-13): certified
  segment-plan execution implemented on NVPTX (`sl_fp_seg_plan`
  PTX kernel, thread-per-segment, mirroring CPU mode semantics
  exactly: Sequential/Tree/Partial4/Neumaier/Fp64Accum, caller
  deltas honoured). `NvptxFpBackend` now reports all modes
  supported and `fp_bitwise_deterministic=true` — claimed only
  on memcmp evidence: new `test_fp_plan_nvptx` checks bitwise
  equality vs the CPU backend for both certified (tolerances,
  all modes) and deterministic-cross-device variants, plus
  lease lifecycle. Suite now 61 checks, ALL PASSED in Docker,
  native WSL2 and native Windows. The previous fail-closed
  behaviour for planned FP requests is lifted.
- M4 coverage increment + C-API broadening (2026-12-13): 1-D
  wavefront recognizer generalised to uniform strides (any
  coefficient ≥ 1; lag computed in iteration units; new corpus
  `wavefront_strided1d`, parity 76% with the new case included).
  Additive C ABI `sl_run_workload_ex` (CPU/Metal forced+cost-aware
  as before, plus NVPTX forced/cost-aware modes 3/4) with
  `sl_run_workload` preserved as an exact wrapper; covered by
  `test_c_api_nvptx` (64 NVPTX checks). Driver forwards `-g*` to
  IR generation (debug sections verified in output). Executor
  fusion/inspector persistence and GPU wavefront/TMA remain
  deferred (batching+pipelining already in place; measured
  overhead is evidence/validation + managed-copy bound).
- P4 overhead profiling (2026-12-13): benefit-demo stage
  breakdown shows pipeline stages (evidence+validation+
  scheduling ≈ 6 ms) are not the bottleneck at 2M iterations;
  executor per-batch copies/leases (CPU) and managed-memory
  page migration (NVPTX, ~250 ms) dominate. Validator already
  uses epoch-stamped tables with fused bounds/span/sector
  passes (V5.9b) — further fusion assessed and rejected
  (would add table scans). Details in `FULL_COMPILER_PLAN.md` P4.
- M4 stencil-generality increment (2026-12-13): wavefront
  recognizers generalised — 1-D uniform strides (any coefficient
  ≥1, lag in iteration units) and 2-D strided columns (uniform
  inner coefficient B>1, stride-grid cell decomposition,
  trip-count width claim requiring exact `A = B·trip` tiling;
  B=1 legacy emission unchanged). New corpora
  `wavefront_strided1d` / `wavefront_strided2d` pass; compiler
  suite green; `-O2` parity 73% (19/26, wavefront cases remain
  standalone-only per the PipelineStartEP measurement).
- M4/P3 increments (2026-12-13): flattened-dynamic wavefront
  emission confirmed already working via the dynamic detector
  (corpus `wavefront_dynflat`); wavefront residual emission
  bound widened ±4→±8 cells initially (corpus
  `wavefront_wide2d`), then (2026-12-13) rows to ±32
  unconditionally and columns beyond ±8 only with a margin
  proof (inner start/trip keep every access column inside
  `[0,width)`, so the cell decomposition cannot wrap at a row
  edge; corpora `wavefront_huge2d`, `wavefront_dyn_huge`,
  negative `wavefront_huge_nomargin`). Correction to the
  earlier rationale: runtime wavefront verification checks
  bounds, intra-level distinctness, and level arithmetic for
  the executor's delta-application model — it does not see
  stencil read offsets, so decomposition exactness is a
  recognizer-side obligation (hence the margin proof);
  `o2_parity.sh` now reports indirect-family
  emission separately (100%) and CI gates on indirect ≥90%.
  MLIR `linalg.generic` recognizer added (single parallel
  iterator, indirect-update RMW body matched directly rather
  than trusting indexing maps; modern `linalg.index` and legacy
  block-arg induction forms both handled; generics nested in
  scf/affine loops left to the loop walkers). Corpus
  `mlir/tests/linalg_indirect.mlir`; MLIR suites green on LLVM
  18 and 20.1.8.
- FP generality increment (2026-12-13): probes of 9 shapes.
  Recognised exactly now: double gather (`fp_gather_double`)
  and FP constant delta (`fp_const`, IEEE bits encoded as the
  integer delta constant; runtime parser `get<int64_t>` ->
  uint64 recovers the bits). Fixed two false emissions: FP
  constants were emitted as work deltas and cast gathers
  (fpext/fptoui) as wrong-typed array deltas — both now
  refused (`fp_work`, `fp_mixed_in`, `fp_mixed_out` negatives),
  as are FP sub/mul/overwrite (`fp_sub`, `fp_mul`,
  `fp_overwrite`; no certified segment semantics, no
  multiplication in the schema enum). Compiler suite green
  (55 PASS), indirect parity 100%. MLIR-side FP recognizer
  added the same day (both loop and `linalg.generic` matchers;
  relaxed semantics/width/mode emission; FP constant bits;
  work/cast/sub refusals mirrored; corpora `fp_gather`,
  `fp_const`, `fp_gather_f32`, `fp_work`, `fp_sub`; MLIR suites
  green on LLVM 18 and 20).
- P4 overhead measurement + allocation-churn fix (2026-12-13):
  added env-gated `SL_PROFILE` timers (`src/profile_timers.hpp`;
  lease helpers, CPU backend submit, pipeline stages, C-API
  prep/total — zero-cost when unset). Measured: leases are
  negligible (0.04 ms), CPU apply is scatter-latency bound,
  C-API prep ≈9.5 ms (first-touch faults on copies), and the
  gate-workload inspection cost was dominated by per-window
  sector-bitmap allocations (mmap churn serialising threads).
  Thread-local buffer reuse in evaluator/validator (+ skip
  validator sector work when no coverage claim) cut
  evidence+validation 15.86 → ~3.5 ms median on the gate
  workload with identical results (`make gate` green); a
  sparse-sector variant measured ~6× slower and was reverted.
  Gate verdict: met at gate workload on x86_64 (total below
  plain sequential), missed at benefit-demo scale — documented
  in PERFORMANCE_ANALYSIS §4 / FULL_COMPILER_PLAN P4.
- One-command installer implemented (2026-12-13):
  `scripts/install.sh` (prefix layout, toolchain discovery,
  CMake install rules, ccache-style shims with baked env incl.
  `INDIRECT_UPDATE_AUTOMATE=1` default, `--path`/`--uninstall`);
  driver: runtime auto-link default-on
  (`--semantic-leases-no-runtime` opt-out) + `-c` compile-only
  handling (previously missing). Acceptance in WSL2 from a fresh
  prefix: plain shim `clang++` builds `demo/automated` with leased
  execution taken (CF=500), `-c` works, benefit demo auto-links.
- Plans written 2026-12-13 (not yet implemented):
  `docs/plans/AUTOMATION.md` A1 detailed design (preheader
  dispatch, no body cloning needed for replay regions; no public
  `outlineLoop` in LLVM 18 headers — checked; hash-keyed
  dispatcher lookup WP A1.1 → transform A1.2 → gates A1.3;
  ~1 week), `docs/plans/INSTALLER.md` (install.sh + ccache-style
  shims + driver auto-link/-c fixes; ~3 days),
  `docs/plans/PIC_FOLLOWUPS.md` (CIC-4 heavy deposition, FP plan
  reuse cache, cross-step certificate reuse; ~3–4 days total).
- MLIR tensor recognizer (2026-12-13): `matchLoop` generalised
  memref.store/tensor.insert behind one access abstraction
  (container + indices + stored value); `findIndexLoad` and
  reload matching extended to `tensor.extract`; FP delta gate
  and array-delta classification accept tensor extracts;
  TensorDialect registered/linked in tool+lib. Corpora
  `tensor_indirect` (int, iter_args accumulator), `tensor_fp`
  (f32 certified path), `tensor_direct` (refused). MLIR suite
  green in WSL2 (LLVM 18). Linalg bodies stay memref-only.
- Automation A0 dispatcher (2026-12-13): `src/dispatcher.cpp`
  (`sl_dispatch_region_int/fp`): internal-copy execution with
  commit-only-on-success, fallback-on-any-failure (incl.
  `SEMANTIC_LEASES_DISABLE=1`), embedded-SEML loading when the
  contract path is null. Stage-6 `test_dispatcher` covers int/FP
  commit, OOB fallback untouched, disable-env fallback loop —
  gate green (205 PASS) in WSL2. A1 implemented same day:
  preheader-dispatch transform in the LLVM pass behind
  `--semantic-leases-automate` (hash-keyed dispatcher variants,
  refuse-safe eligibility incl. principled masked check that
  overrides nested-loop false positives; original loop retained
  as fallback). Corpus gates (present/absent/off/masked) green;
  `demo/automated` acceptance: no runtime call in source,
  identical results with CF=500 leased modes under `SL_PROFILE`,
  disable-env falls back correctly. Full gate green (207 PASS).
- PIC deposition simulation (`demo/pic_sim/`, 2026-12-13):
  particle-in-cell charge deposition (`rho[idx[p]] += w[p]`,
  int64 fixed-point + float variants) with tunable conflict
  structure (λ particles/cell × cluster hot-spot fraction),
  five methods (seq / OpenMP atomic / privatisation-and-merge /
  leased CPU / leased NVPTX). Driver fix included: `-fopenmp`
  now forwarded to the IR compile stage (was silently dropped).
  Sweep (WSL2, grid 256², 5 steps): correctness exact everywhere;
  leased CPU never beats sequential at tested scales (~2× slower;
  windows almost always Atomic), NVPTX transfer-bound (7–9×),
  certified FP leased correct but ~11× slower at λ=10 (per-window
  plan builds). Full tables/findings in `demo/pic_sim/README.md`
  and PERFORMANCE_ANALYSIS §5. Built/tested in WSL2 (no Docker);
  NVPTX via WSL libcuda works with exact results.
- Deferred-items batch (2026-12-13): P4 zero-copy span refactor
  (pipeline/execution/request spans, vector wrappers kept;
  C-API in-place + new `sl_run_workload_inplace`; prep ~halved
  warm); schema v2 additive fields (`row_stride_elems`,
  `index/output_base_offset_elems`, `trip_count` parsed):
  MLIR ranked 2-D emission + runtime materialisation
  (alias verdict on caller's buffer), LLVM container bases
  (member arrays proved-disjoint, distinct pointer fields
  required-alias; field_ptr/vector_op stay refused);
  MLIR gpu.launch emission (env-gated outlining of memref
  loops, lowering proof 3 green); NVPTX TMA probe
  (`cuTensorMapEncodeTiled` resolves + encodes on driver
  621.40, capability token in backend description; data path
  unchanged pending shared-memory staged kernels); linalg
  tensor-body refusal corpus. Suites green (LLVM/MLIR/stage6/
  NVPTX/PIC, WSL2). Fully-vectorized-IR wavefront remains
  refused by construction (PipelineStartEP covers in-pipeline).
- Wavefront at `-O2` (P2 remainder closed, 2026-12-13): LLVM
  wavefront recognizers hardened for promoted IR — PHI IVs
  (multi-IV candidate trials, unambiguous-success acceptance),
  GEP-chain accumulation, `shl`/`or disjoint` decomposition,
  symbolic row multipliers, PHI-latch bound peeling
  (`icmp eq (phi+step), bound`). In-pipeline emission moved
  OptimizerLastEP → PipelineStartEP (VectorizerStartEP is
  function-level on LLVM 18): `default<O2>` on `-O0` IR emits
  wavefront (const + dynamic) and indirect regions; standalone
  pass works on scalar `-O2` IR. Gates `check_wavefront_o2*` in
  the compiler suite; `SL_WAVE_DEBUG=1` prints recognizer
  refusal reasons. Fully vectorized IR legitimately matches
  nothing (no scalar nest). Driver: symlink canonicalisation
  so brew `bin/` symlinks resolve to the real layout (plugin
  discovery on Mac). Suites green (LLVM WSL2).
- P3 tensor breadth + dynamic positive widening (2026-12-13):
  MLIR `matchLoop` now collects one region per distinct output
  container (multi-insert loops: `tensor_multi` regions=2 with
  distinct outputs; same-container secondaries first-only).
  Ranked/multi-index destinations explicitly refused in both
  MLIR matchers (`tensor_2d_negative`) — previously a 2-D dest
  emitted a wrong-model flat-stream region (schema has no
  row-offset binding). Linalg tensor-body RMW assessed/refused
  (parallel-op semantics). LLVM dynamic wavefront: positive
  column offsets to +32 with bound-slack margin proof
  (`wavefront_dyn_widepos`; negatives for margin and for
  anti-diagonal dependence). P4 reassessed by fresh WSL2
  measurement (prep 9.5 ms dominates; validator 1.3 ms — fusion
  not pursued); P5 host-launch/TMA assessed deferred. Suites
  green (LLVM + MLIR, WSL2).
- Windows installer variant + PE embedded metadata (2026-12-13):
  `scripts/install.ps1` wraps `scripts/install.sh` under MSYS2
  (UCRT64 clang/LLVM 23.1.7; discovery incl. `%USERPROFILE%\msys64`).
  MSYS2 specifics fixed and verified: plugin builds as `.dll` with
  g++ (clang++ breaks on libstdc++ `#include_next`; `-isystem`
  breaks GCC's chain — keep `-I`; link LLVM import libs); the
  driver builds its cached runtime archive with g++ + `-lgomp`
  (MSYS2 clang has no libomp) and stages GCC's `omp.h` alone for
  clang source parsing; `shasum` replaced by portable
  `sha256_fp`. Embedded SEML records now readable on PE/COFF:
  the pass names the section `sem_leas` on Windows triples and
  `metadata.cpp` walks the main image's section table — A1
  automation takes the leased path on Windows (auto_demo
  CF=500, `[SL_DISPATCH] int committed`, results identical;
  benefit demo via shim correct). POSIX regression green (WSL2
  plugin + compiler suite + executor/stage5). `install.ps1`
  verified end-to-end from PowerShell. Native cmd.exe/MSVC
  builds remain unsupported (MSYS2-shell builds only).
- WP4 Coq delta-equivalence (2026-12-13):
  `scripts/mechanisation/coq/DeltaEquivalence.v` proves
  order-independence of deltaapplication (`fold_perm_eq`),
  level-grouped ≡ sequential (`grouped_fold_eq`), distinct-batch
  ≡ simultaneous update (`batch_fold_simultaneous`), and the
  mod-2^64 corollary — all axiom-free (`Print Assumptions`
  clean), gated in the per-push mechanisation CI job
  (`run_coqc.sh`, Coq 8.18). Statement-level only (unbounded-int
  algebra; bounds/ownership remain runtime preconditions).
- PIC F3 certificate reuse + cache-hit bug fix (2026-12-13):
  sim `--reuse` (RegionCache + persistent leases) under
  `--freeze`: FP leased ~30% faster (570 vs ~850 ms/10 steps at
  λ=10), int neutral within noise. Found via F3: pipeline cache
  hit path rejected FP-relaxed regions on lease re-issue
  eligibility (miss path tolerates via sequential fallback) —
  fixed hit/miss parity in `pipeline.cpp` +
  `test_pipeline_cache_fp_hit` regression; gate green (209 PASS).
- PIC F2 FP plan reuse (2026-12-13): digest-keyed
  `FpSegmentPlan` cache inside `build_fp_segment_plan` (key:
  hash+window+index witness+delta+initial digests+tolerances/
  flags; FIFO 64; `SL_FP_PLAN_CACHE=0` disables) + sim
  `--freeze` repeated-kernel mode. Freeze A/B at λ=10: 850 ms
  (cache on) vs 927 ms (off) over 10 steps — ~8% only; plan
  builds were not the dominant FP leased cost (per-window
  pipeline machinery is). Stage-6 FP suites + full gate green
  in WSL2 (207 PASS).
- PIC CIC-4 follow-up F1 (2026-12-13): `--scheme cic4` flat
  interleaved deposition (exact fixed-point bilinear split) +
  four-store probe corpus `pic_cic4` (4 regions). Recogniser
  fixes from the probe: named-index alloca chase in
  `findIndexLoad` (single-store guard) and dedup key gains
  `deltaBase`. Sweep: leased still loses everywhere (~2.6–4×
  sequential at λ≥10; NVPTX transfer-bound; FP ~12–19× from
  per-window plan builds) — CIC work scales linearly on both
  sides. Tables in `demo/pic_sim/README.md`.
- Threat model + mechanisation scoping (2026-12-13):
  `docs/THREAT_MODEL.md` written (T1–T12: forged contract/cert,
  tamper, replay, TOCTOU, lifecycle abuse, numeric forgery,
  resource exhaustion, backend injection; key custody; residual
  risks stated). `docs/plans/MECHANISATION_SCOPING.md` scopes
  WP0–WP4 from the current exhaustive models (692-state FSM /
  144-state lifecycle / deadline-cancel / plan cross-check,
  weakened variants rejected): WP0 implemented — `--formal-model`
  now runs in `make gate` and CTest (`formal` target/test, gate
  re-verified green in Docker). WP1 implemented 2026-12-13:
  lifecycle audit drives the real `LeaseManager` through 30,940
  operation sequences (121,186 steps, 0 mismatches after extending
  the model with four adjudicated transitions — cancel from
  Issued/Expired/RevokedIssued, fail from RevokedSubmitted,
  retire-in-place after keep-completion). WP2+WP3 implemented
  2026-12-13: `scripts/mechanisation/` single-source spec
  BFS-asserts counts vs `formal_model.cpp` (144/552, weakened
  391/1454/247), generates C FSM; CBMC 5.95.1 verifies the real
  model and refutes the weakened one (~10 s); per-push
  `mechanisation` CI job runs it. WP4 optional Lean statement
  remains scoped, not implemented. gem5 explicitly deferred.
- Cross-platform re-verification + release + nightly
  (2026-12-13): P4 runtime changes rebuilt and gate-green on
  WSL2 (`make gate`) and MSYS2 Windows (fresh Ninja build +
  ctest 4/4). Release tarball regenerated at HEAD from current
  `export_latest` (`dist/semantic-leases-20261212.tar.gz`;
  sha256 in `dist/*.sha256` and `Formula/semantic-leases.rb`;
  fresh-extract RELEASE VERIFIED) and Homebrew formula SHA
  updated to match; asset upload to the existing
  `v2026.12.12` tag remains the user's step. Nightly 10^6 mutation tier added
  (`.github/workflows/nightly-mutation.yml`): deterministic
  seed, `CERT_MUTATION_TRIALS=1000000` verified locally
  (0 accepted, 3.4 s).
- Container-indirect assessment (2026-12-13): probes measured —
  field-pointer and fixed member-array forms refused by the
  alias policy (both bases resolve to the container root);
  `std::vector` operator[] refused (calls at -O0, field-loaded
  bases after inlining). All stay refused: the schema has no
  base-offset/field binding, so the buffer evidence cannot be
  made exact (negative corpus `container_field_ptr`,
  `container_member_array`, `container_vector_op`). Fixed one
  pre-existing false naming emission: a distinct-container form
  (`out->buf[in->idx[i]]`, corpus `container_two_fields`) was
  emitted naming the containers as buffers; the new
  `baseChainIsExact` check refuses bases whose load address
  chain contains a field GEP, preserving argument-slot naming
  for OpenMP-outlined and `**` bases (compiler suite +
  `omp_parallel_for` green, indirect parity unchanged 100%).
- FP error-budget carry-over (stream budget, 2026-12-13):
  opt-in `fp_error_stream_budget` contract flag (parsed from
  `requirements.numerical`, like the tolerances). SEG-CERT planner carries unused tolerance
  as PER-DESTINATION credit (`std::vector<double>` invariant:
  bound(dest) <= allowed(dest) + credit_in(dest), credit never
  crosses destinations, so cumulative per-element bounds stay
  within cumulative allowances). Cache bypassed while credit is
  active (F2 key has no credit state); `validate_fp_certification`
  rebuilds with the same credit-in; `execute_region_fp` threads
  credit across windows and across calls via caller state.
  Stage-6 test: benign window banks ~10/destination, harsh
  cancelling window (exact ~0, S ~510000) keeps Partial4 under
  stream (promoted 0) vs all-promoted legacy, per-destination
  cumulative invariant checked, flag-off bit-identical.
  Harness `--fp-stream`: W=65536, zipf tol 1e-4 promotion
  10.68% legacy -> 5.56% stream, uniform 2.41% -> 0.25%,
  0 violations vs double-double oracle (WSL2). Not yet wired
  into the C-API `SlContext` (planner/executor/dispatcher APIs
  only); PIC `--freeze` streams are the natural next consumer.
  End-to-end wiring done same day: PIC `--stream-budget`
  (credit threaded across steps, `stream_credit_sum` reported;
  positive-weight deposition banks credit but Partial4 already
  certifies, and pool activation bypasses the F2 plan cache so
  freeze+reuse runs slower — measured, documented) and additive
  C-API `sl_run_fp_workload_ex/_inplace` (dispatcher-pattern
  relaxed post-load, contract tolerances with 1e-4/4ulp
  defaults, persistent per-context credit; stage-6 test green).
- FP span-native NVPTX submits (2026-12-13): `run_nvptx_fp_plan`
  and `run_nvptx_fp_reproducible` now take caller spans and
  operate in place on the output buffer (no host temp copies of
  index/output at the submit layer; CPU backend was already
  span-native). Metal submit unchanged (no local toolchain;
  its copies feed GPU buffers inherently). Executor 159 +
  NVPTX 66 PASS (WSL2/RTX 5090).
- LLVM ranked emission (schema v2, 2026-12-13): the LLVM pass
  now recognises nested `A[i*C + idx[j]]` stores and emits
  `row_stride_elems=C` with inner `trip_count`, matching the
  MLIR ranked form (runtime materialisation unchanged).
  Structurally-ranked-but-unprovable shapes (dynamic inner
  trip, scaled inner subscript) are refused outright — never
  emitted as wrong-model flat regions. Corpus
  `ranked_indirect` + negatives `ranked_dynamic_trip`,
  `ranked_bad_inner`; ranked regions excluded from A1
  automation (annotation-only). Scalar `-O2` standalone IR
  still refuses (base-chase exactness), PipelineStartEP is the
  supported path. Also fixed pre-existing validator/schema
  drift: `validate_contracts.py` and the JSON schema now admit
  the emitted additive fields (`memory_classes`, `delta`,
  `value_width_bits`, `saturating`/`masked`, `density`,
  `wavefront`, numerical tolerance keys) with shape checks;
  contract-shape gate green incl. ranked emission (the gate
  was failing on `memory_classes` before this fix).
- Cubin via ptxas (2026-12-13): `nvptx_load_module` centralises
  module loading for all NVPTX kernels — PTX JIT by default;
  when `SL_PTXAS` names a ptxas binary it first assembles a
  device-arch cubin (retargeting `.target` and bumping
  `.version` to 8.8 for sm_100+) and loads via
  `cuModuleLoadData`, falling back to PTX JIT on any failure
  (`SL_NVPTX_DEBUG=1` logs the path taken). Verified on RTX
  5090: all 25 suite module loads via cubin (sm_120), bad-path
  fallback green; WSL interop invocation of the Windows
  ptxas.exe works with plain /tmp paths.
- TMA data path proven (2026-12-13): `sl_tma_tile_copy` probe
  kernel copies a 4x1024 UINT64 tensor global->shared->global
  via cp.async.bulk.tensor + mbarrier, oracle-verified in the
  NVPTX suite (`nvptx_tma_tile_copy_probe`, skip-prefixed when
  unavailable). Findings: box inner dim 1024 rejected by
  encode (256 works); ISA >= 8.6 required; sm_90a PTX cannot
  JIT to sm_120 (retarget sm_120a); tensormaps passed as kernel
  parameters fault with an illegal instruction on driver
  621.40 — tensormaps staged in global memory work. Production
  staged-backend wiring still needs a shape-bearing request
  (staged requests are flat spans; TMA needs tensor geometry
  + item partitioning by tile), so the data path is proven
  capability surface, not yet a backend mode.
- PIC criterion-7 scale sweep DONE (2026-12-13):
  `demo/pic_sim/run_sweep2.sh` extends the regime map (grid
  1024, λ=1000, CIC-4, freeze/reuse/stream over 10–20 steps).
  Result: no wall-time win regime at any tested scale —
  leased CPU 4–6× slower than sequential (freeze FP 52×;
  reuse recovers ~8%; stream budget banks credit but bypasses
  the plan cache and slows freeze+reuse 891→1550 ms; NVPTX
  transfer-bound 20–52× at grid1024, 6.6× at λ=1000).
  Quantified: ≈54 ns/particle leased overhead vs 1–15 ns
  deposit work; break-even needs ≳200 ns/particle of
  parallelisable in-kernel work. Correctness exact/maxdiff=0
  in every row. Tables + interpretation in
  `demo/pic_sim/README.md` (scale-sweep extension section);
  EVIDENCE §5 updated. Criterion-7 systematic table complete
  as a documented negative for scatter-deposit speed.
- Plan P Phase 0 done + two runtime fixes (2026-12-13):
  `demo/agentic/` harness (scripted mutator, no LLM) drives
  the real pipeline/executors with proposal JSON; 65
  proposals over 5 workloads, **0 oracle violations**.
  Mode adaptation verified by data (cf/atomic by content);
  FP certified accepted (unprofitable vs bare loop at
  n=200k, as expected). Findings fixed: (1) multi-window FP
  preflight planned against initial state — bounds violated
  when destinations grow across windows; fixed by scratch
  simulation preflight with shared `fp_apply_segment_plan`
  + `test_fp_multiwindow_growth` regression. (2) Legacy tree
  kernels silently ignore caller deltas — executor now fails
  closed (uncertified + deltas). Executor 165 + NVPTX 67
  PASS. Phase 1 (feedback policy) is next when resumed.
- Plan P Phases 1-2 (2026-12-13): Phase 1 feedback policy
  (`demo/agentic/policy.py` reason-directed repair +
  verdict memoisation) reaches profitable accepts in exactly
  2 steps from refuted starts on both int workloads, but
  **K3 not met as pre-registered**: random search median
  steps-to-first-profitable is 1 on these small spaces
  (policy worst-case bounded at 2; random has censored tails
  on int_dup in earlier runs). Phase 2 smoke (session LLM
  as proposer, one-shot from Phase 0/1 verdicts): round 1
  0/4 (window > contract evidence budget, region_rejected),
  round 2 4/4 accepted (int profitable 1.56x/3.20x, FP
  certified-legal), 0 oracle violations throughout.
  Next: Phase 3 gated-clone transforms (fusion first) or
  external-LLM benchmarking under the same protocol.
- Plan P Phase 3 (2026-12-13, scoped): executor-level fusion
  behind the verifier. New `dual_fp` harness workload + `fuse`
  proposal kind: fused proposals share one pipeline/evidence
  pass across two outputs (second certs via evaluate_window,
  per-output bounds simulated/certified separately); unfused
  pays two pipelines. CPU fused total 41.71ms vs unfused
  44.28ms (0.942x, gate met); NVPTX fused 1.029x (no win,
  transfer-bound). 0 oracle violations. IR-level body fusion
  deferred (executor fusion captures the evidence saving).
  Remaining Plan P: Phase 4 cost-aware acceptance +
  generalisation split, external-LLM benchmarking.
- Plan P Phase 4 (2026-12-13): confirmation-holdout
  acceptance (calibration + unseen-seed streams must both
  pass), split A/B generalisation (B geomean holdout speedup
  2.369 >= 0.8*A=1.478 PASS, single-workload geomeans), K3
  re-measured in enlarged space (fuse kind included): still
  not met on median steps (random median 1 everywhere;
  policy bounded at <=2 steps from bad starts, random
  censored tails). Harness timings hardened to median-of-3
  after a noise-flipped int_dup chain (diagnosed, not
  hidden). K4: 1 confirmation evaluation per win; amortises
  to ~0 over repeated executions. Plan P phases 0-4 complete
  as scoped; remaining: Phase 3b IR-level fusion, external
  LLM benchmarking, K3 re-test in Phase 3b's larger space.
- Plan P Phase 3b IR-level fusion (2026-12-13): new
  `indirect-update-fuse` function pass fuses adjacent
  dual-scatter loops on promoted IR under proved conditions
  (equal SCEV trip/index, AA-disjoint outputs, no cross-loop
  load aliasing, single-store straight-line bodies, no
  escaping SSA; shared exit/header block handled). Fused
  loop emits 2 regions. Gates: positive fuses + runtime
  equivalence vs unfused binary; alias/diff-trip/cross-read
  negatives refuse. LLVM suite 79 PASS (WSL2/18); plugin
  compile-verified MSYS2/LLVM 23. Remaining: K3 re-test in
  this larger space, external-LLM benchmarking.
- Plan P K3 re-test PASS (2026-12-13): enlarged proposal
  space (legacy tolerances, unavailable backends, over-budget
  windows, fuse kind) drops random hit-rates; policy reaches
  confirmed wins in 2 steps on int_dup/int_cf/dual_fp vs
  random medians 4/3/3 (tails to 11). First attempt exposed
  sub-ms timing noise flipping confirmations (median-of-5
  harness timings + policy window-escalation budget cap
  fixed it, disclosed). Session-LLM arm: dual_fp fused
  first-shot accept; int 2 rounds (Phase 2 smoke). Plan P
  phases 0-4 + 3b complete; remaining: external-LLM
  benchmarking, pattern-specialised executors.
- Pattern-specialised prefetch experiment (2026-12-13):
  lookahead prefetch in CPU CF scatter loops (AVX2+scalar),
  `SL_PREFETCH_DIST` opt-in, default OFF. Sequential A/B
  first suggested a CF win; interleaved median-of-3 A/B
  (span 1M, 4M iters) showed none (off 32.2ms vs auto
  34.1ms) - drift artefact, disclosed. Atomic-loop prefetch
  measurably hurt (cacheline bouncing) and was removed.
  Mechanism kept for quiet-hardware measurement; executor
  suite 165 PASS unchanged.
- Plan P LLM arm wired (2026-12-13): `run_llm_arm.py`
  drives headless `opencode run` (dedicated archived
  session per workload, ^ses ids validated; session model
  default, --model overridable). Diagnosed wiring traps:
  conversational mis-framing without machine-protocol
  prompt, event-nested text extraction, bogus refuted
  speedups in feedback. With verdict-semantics guidance:
  round-1 confirmed wins on int_dup (6.77x), int_cf (1.56x),
  dual_fp (fused accepted) - beats policy (2 steps) and
  random medians (4/3/3) on steps-to-win, single-sample.
- NVPTX resident backend (2026-12-13): `make_nvptx_resident_backend`
  skips host-to-device copy-ins when (source pointer, offset,
  length) matches the BufferSet's resident keys (direct
  CF/atomic path; staged path unchanged). Contract mirrors
  Metal resident: caller must not modify buffers between
  submits on the same instance. Stats test proves byte
  savings exactly (80 -> 32 bytes on repeat submit); PIC
  freeze leased-nvptx median 1461 vs 1501 ms (~3%, copy-ins
  are a small slice vs pipeline). NVPTX suite 72 PASS.
  Debugging note: an apparent first-submit doubling was a
  test bug (snapshot taken after submit 2), diagnosed via
  pre-launch device-value prints - backend was correct.
- FP preflight cost cut + FP cache + TMA staged wiring
  (2026-12-13): (1) SL_PROFILE split showed FP preflight
  (plan build+validate+simulate) is ~90% of FP execute cost,
  submits ~1ms - batching submits would be pointless.
  Cache-hit plans now get structural validation instead of a
  tautological rebuild (fresh plans keep full deep
  validation): preflight 7.4->4.4ms/step PIC freeze.
  (2) NVPTX FP runners cache module+allocations in the
  backend instance (copy-ins unchanged): dual_fp NVPTX
  execute 12.4s -> ~60ms (per-submit JIT was the cost).
  (3) TMA production wiring: tensor_cols/rows on
  ExecutionRequest (executor sets from ranked contracts);
  staged backend takes a TMA tile path (sorted pairs +
  host tile bounds + cp.async.bulk.tensor load/store with
  shared atomics) when shape present, else dense/sparse
  fallback. Oracle-verified in suite (76 PASS); bench at
  parity with flat staged (4.68 vs 4.76ms dense, 7.21 vs
  7.37ms sparse-regime) - managed copy-ins dominate here.
- Plan P K3 at scale (2026-12-13): 20 seeds x 5 workloads,
  bootstrap CIs. Policy (2 steps everywhere) beats random
  medians int_dup 9.5 [4.5,12], int_cf 3.5 [2,6.5], dual_fp
  3.0 [1.5,5] - K3 PASS where discriminating; FP accepted-mode
  saturates at median 1 (no discrimination, reported).
  Int confirmations needed n=400k + one same-stream holdout
  retry (sub-ms timing noise diagnosed twice). Fusion
  extensions (FP bodies, multi-block CFG cloning) shipped
  same day: LLVM suite 82 PASS, MSYS2/LLVM23 compile-verified.
- Trustworthiness batch (2026-12-13): (1) lease-deadline test
  de-flaked (window 1024 + 10ms deadline vs 3ms sleepy waits;
  was 1ms wall-clock, flaked once on macOS CI). (2) Proposal
  fuzz tier (`demo/agentic/fuzz_proposals.py` + nightly
  workflow, 20k default): first run crashed the harness on
  type-mismatched JSON (`get<int>` on strings) - fixed with
  type-checked getters + per-proposal exception backstop;
  1500 mutated proposals then pass with 0 violations.
  (3) Ranked emission on scalar -O2 IR: chained-GEP detector
  (row-mul/shl level + index-load level, unrolled inner
  loops via logical trip = SE trip x step) - parity script
  ranked_* exclusion removed, indirect parity 96% with
  ranked counted (WSL2/LLVM18; LLVM23 compile-verified).
  macOS CI initially failed the scalar-O2 gate: LLVM 23 uses
  byte-sized GEPs, so chain stride is now converted through
  GEP element sizes to output-element units (MSYS2-verified
  row_stride=64 trip=64).
- FP preflight digest memoisation: `build_fp_segment_plan` /
  `validate_fp_certification` accept an optional caller-owned
  `FpDigestMemo`; within one `execute_region_fp` call the index /
  delta FNV digests are memoised by (buffer pointer, range) and
  reused by the validation rebuild (2 of 3 digest passes saved on
  the rebuild). The initial-values digest is deliberately not
  memoised (executor scratch state evolves between windows);
  a buffer-pointer change invalidates the memo. Executor suite
  171 PASS (6 new memo checks incl. pointer-switch invalidation).
- FP digest memo v2: the memo also carries the initial-values
  digest, keyed within one (initial ptr, index ptr,
  initial_version) triple; the executor bumps the version after
  each simulated window application, and any buffer-pointer
  change invalidates. Validation rebuilds now reuse all three
  digests. Executor suite 173 PASS.
- Plan P publication scale-up: K3 at 50 seeds x 5 workloads,
  budget 30, fresh seed offsets (`demo/agentic/run_k3pub.py`) -
  policy 2 steps vs random medians 5.0 [3.0,6.5] / 3.0 [2.0,3.0]
  / 3.0 [2.0,5.0] on int_dup/int_cf/dual_fp: K3 PASS and
  K3-strong PASS on all three; FP accepted-mode saturates
  (median 1); random win-rate 50/50 everywhere (Wilson lower
  0.93). LLM arm repeated 3 chains/workload
  (`run_llm_arm_rep.py`): 9/9 wins, int_dup rounds [1,1,2],
  int_cf/dual_fp all round 1.
- Plan P external-model arm: repeated LLM protocol with
  `opencode-go/gpt-6-luna` (OpenCode Go chosen by user; DeepSeek
  V4 Pro first pick but region-blocked - China-hosted models
  need the org console privacy toggle). 9/9 chains won
  (int_dup [1,1,1] at 3.75x/5.73x/1.56x, int_cf [1,1,1],
  dual_fp [1,1,2]), indistinguishable from the session model's
  9/9 - guidance-loaded prompt protocol discriminates, not
  model choice, at this task size.
- MLIR-side fusion (opt-in `SEMANTIC_LEASES_MLIR_FUSE=1`): port of
  the LLVM `indirect-update-fuse` criteria to adjacent `scf.for`
  pairs - equal bounds, step 1, single-store add-reload bodies,
  index expressions structurally equal modulo IV, distinct
  outputs, every touched memref a `noalias` function argument
  (disjoint except the shared index memref). Runs before region
  detection; fused loop emits one region per store. New FileCheck
  tests (positive / no-noalias refusal / trip-mismatch refusal);
  MLIR suite 49 PASS. Completion of the fusion story on both
  frontends (LLVM + MLIR).
- Metal span-native FP submits: `run_metal_fp_reproducible_span`
  and `run_metal_fp_plan` take caller spans and operate in place
  (mirrors the NVPTX FP runners); the public vector API is a thin
  wrapper with identical semantics. `MetalFpBackend::submit_fp`
  no longer copies subindex/output through host temp vectors or
  memcpys results back. Compile-verified on macOS CI / LLVM 23.
- NVPTX TMA staged graph capture: `submit_staged_tma` now routes
  through `launch_or_graph` (mode 4; tile geometry added to
  `GraphKey`) like every other staged path - copy-ins incl. the
  tensormap run on the stream before capture, only the kernel
  launch is captured, capture failure falls back to direct launch.
  NVPTX suite 76 PASS (new repeat-submission oracle check).
- Hosted CI at this HEAD: Linux + macOS + Mechanisation green
  (one fix along the way: MLIR 20 removed `Attribute::dyn_cast`;
  free-function form used, valid on LLVM 18 and 23).
- Lifecycle formal model: 144 states / 408 transitions / 0 violations;
  the weakened model (expiry of an in-flight lease and completion before
  submission) is correctly rejected with 178 violations.
- Runtime gate: `Result correct: YES` (200k mixed, 49 windows, 49/49/0
  leases submitted/completed/failed).
- PC portability re-check: after the Linux/WSL2 changes, the macOS Make
  and CMake builds, `make gate`, `make sanitize`/`make tsan` executor
  runs, and the full `tests/run_tests.sh` (LLVM + MLIR +
  equivalence/fuzz + end-to-end) were re-run green. The non-Apple path
  was inspected with `make -n UNAME_S=Linux` (no Metal object, no
  `-fobjc-arc`, no framework link).
- Stage 11 (loose ends + Tier-3): persistent CF thread pool and NEON
  re-verified (executor/stage5/gate; TSan warnings at 4 threads are
  the known uninstrumented-libomp false positives in the evidence
  stage, none in the pool); sparse Metal staging direct+executor
  tests pass (`--metal-tests` now 55 checks); MLIR strided-view
  proofs pass; `--metal-holdout` refit adopted as the Metal cost
  defaults (held-out wide-span error 0.5%); `--pe-cores` reports a
  modelled greedy P/E schedule (~50% modelled gain at the measured
  1.43x QoS ratio; placement not enforceable on macOS);
  `scripts/energy_check.sh` needs passwordless sudo in this
  environment (SKIP path verified). Linux verification is now
  executed: `scripts/verify_linux_vm.sh` boots Ubuntu 24.04 ARM64
  (LLVM 18) under QEMU/HVF and passes plugin+make+executor+stage5+
  gate with Metal SKIP -- it caught and we fixed the PassPlugin.h
  location and CondBrInst-vs-BranchInst portability breaks.
  libFuzzer parser campaign: 353k runs, no crashes. Signed
  contracts: HMAC vector, sign/verify, tamper, unsigned-required
  and no-key paths all pass (Stage 5 tests + CLI end-to-end).
- Sanitizers: ASan+UBSan executor, Stage 5 and Metal tests pass; TSan
  passes the executor/Stage 5/Metal tests with `OMP_NUM_THREADS=1` (the
  system libomp is not TSan-instrumented, so multi-threaded OpenMP runs
  report false positives on its reduction/barrier internals).
- Packaging: plugin builds into `compiler/` and into the exported
  `llvm/` tree via the same script; the exported LLVM test suite passes
  with the plugin built outside the archive.
- Export snapshot: `export_latest.zip` regenerated after Stage 9/V7.0
  (119 entries, including the root `README.md` and
  `TECHNICAL_REPORT.md`). The SHA-256 is recorded in
  `export_latest.zip.sha256` beside the archive. A fresh extraction
  builds the plugin, the MLIR driver and the runtime, then passes
  `make gate`, `--executor-tests`, `--metal-tests` (Apple M4), the
  embedded-metadata run and the full `tests/run_tests.sh` suite.
- Fuzz: `failures=0` (200 cases on the v2 contract); adversarial: all pass;
  numerical modes: all pass.

## Remaining/future work (not part of this fix plan)

The prioritised feature roadmap (arithmetic-efficiency goal,
phased F1-F6 backlog with acceptance criteria) lives in
`FEATURE_LIST.md`. Highlights: roofline-grounded cost model +
CPU kernel auto-selection, executor fusion + cache blocking,
FP association modes + Blelloch scan, speculative prefix-commit
v2, inspector persistence, mechanised semantics.

A second, independent proposal (software-only, no hardware
changes) is in `SEG_CERT_PROPOSAL.md`: error-certified
deterministic scattered FP reduction — per-segment
association/precision selection against a contract error
bound, with phased implementation plan (Phases 0-6), bound
formulas, pre-registered success/kill criteria, and venue
targets (CGO/CC 2027).

A literature survey for the hardware-channel proposal
(augmenting binaries with semantic hints for the processor)
is in `SEMANTIC_HINTS_SURVEY.md`: 15 candidate optimisations
mapped to prior art (Prodigy DIG, ATP metadata instructions,
LoopFrog, Themis, Magellan, PG-MDP), transfer mechanisms
(NOP-space hint instructions, sidecar sections, PTE bits,
MPAM/CAT), and the defensible contribution core (verified
 descriptors licensing speculation/energy gating).

A third proposal, `DISTANCE_PROPOSAL.md`, is a different
pass family: runtime-verified dependence-distance contracts
for loop-carried loops (wavefront/DOACROSS scheduling),
with phased implementation plan and pre-registered criteria.

A fourth proposal, `GUARD_PROPOSAL.md`, changes the carrier
rather than the pattern: compiler knowledge preserved in-band
as self-checking guard branches + cloned specialised loop
bodies (vs out-of-band sidecar records), deployable on
shipping ARM64/x86-64 with no new hardware.

`INTEGRATION_PLANS.md` measures benefit headroom per mechanism
(CPU + Metal, M4) before planning: separate plan + test suite
per mechanism (GUARD, DISTANCE, prefetch pipeline, SEG-CERT),
with §7 device-benefit matrix (ARM CPU / x86 CPU / Apple GPU /
discrete GPU / near-memory).

Standalone detailed plans (concept, phases, test suites,
interference analysis): `docs/plans/PLAN_A_GUARD.md`, `docs/plans/PLAN_B_DISTANCE.md`,
`docs/plans/PLAN_C_PREFETCH.md`, `docs/plans/PLAN_D_SEG_CERT.md`; cross-plan
interference matrix in `INTEGRATION_PLANS.md` §8.

A fifth plan, `docs/plans/PLAN_E_DENSITY.md`, was added later:
sparsity-adaptive compaction (measured 4.8x @1% density CPU,
crossover ~15-20%); see `INTEGRATION_PLANS.md` §11.

PC transfer: `pc_transfer/` is the assembled equivalence bundle
(built 2026-12-12, fresh-copy build+gate verified) with
`pc_transfer/MANIFEST.md` listing contents and the PC-only files
(NVPTX backend/tests, GPU spike proofs, Dockerfile)
that must be preserved from the Windows tree.

A sixth plan, `docs/plans/PLAN_F_DEFER.md`, emerged from the PhD-proposal
theme analysis: deferred lowering of hot regions from signed
embedded IR at first execution (fact-signature-keyed JIT
specialisation with AOT fallback).

An eighth, radical proposal, `docs/plans/PLAN_H_CONSTRAINT_BINARY.md`,
rethinks the translation model itself: ship dependence
constraints + transformation alternatives + numeric contracts
as the primary artifact, with conventional machine code demoted
to one fallback linearization. Includes assumptions audit,
random-schedule equivalence testing, and gem5 oracle headroom
as Phase-0 kill gate.

A ninth plan, `docs/plans/PLAN_I_ML.md`, applies ML inside the brief:
learned prediction of runtime facts/mode rankings with the
lease inspector as verifier ("ML proposes, verification
disposes"), prior-art-audited against MLGO/LOOPer/LLM-Compiler/
Verified-Learning/Seer/Pythia. Branch plan (Phases 0-2,
flag-gated, shadow-mode kill gate before any live path):
`docs/plans/PLAN_I_BRANCH.md` (working copy in `ml-work/`). Executed
2026-12-12 on branch `semantic-leases-ml/`: dataset (1600 rows)
+ trainer + shadow mode built; kill gate FAILS on fact recall
(LOPO 0.75 < 0.95, stride fold 0) while dispatch regret beats
priors 4x (0.15 vs 0.62) — branch stopped at shadow stage per
plan, mainline untouched, records in `ml-work/RESULTS.md`.

Theory of ML-in-verification (taxonomy vs premise selection/
Graph-Q-SAT/ICE/conformal deferral, formal safety invariant,
fact classes by certificate structure, sampling-geometry
diagnosis of the stride fold, 2-week starting experiment):
`THEORY_ML_VERIFICATION.md`.

Plan P (`docs/plans/PLAN_P_VERIFIED_AGENTIC.md`, expanded
2026-12-13, not yet implemented): verified agentic
optimisation - an external proposer (LLM/RL/mutator) emits
transform descriptors; the evidence layer discharges each as
a runtime proof obligation per window (bounds/distinctness/
level/FP bounds) with fail-closed fallback. Positioned
against ComPilot (PACT'25: 36.1% runnable, static polyhedral
legality), Pearl (ICS'25 RL in Tiramisu) and LOOPRAG
(ASPLOS'26: empirical differential testing): the delta is
runtime-verified acceptance for data-dependent transforms
static checkers must refuse, plus certified FP proposals.
Phases: 0 schema+mutator+harness, 1 feedback policy,
2 LLM agent, 3 gated clones, 4 cost-aware acceptance;
kill criteria K1-K4 pre-registered.

A tenth plan, `docs/plans/PLAN_J_MEMORY_SEMANTICS.md`, implements the
memory-semantics channel on the test compiler: per-object
semantic classes (read-only-shared, thread-private,
producer-consumer, streaming/persistent/index) emitted by both
frontends, runtime-verified with existing evidence machinery
(index-range disjointness, generations, lease sequence),
consumed by a policy model now and a gem5 coherence model
later. Prior-art position: DeNovo/MPK/MPAM exist; the verified
per-object class channel from a general compiler is the delta.

The brief-conforming distillation of that idea is
`PROPOSAL_SPECULATION_FREE.md`: verified independence
descriptors licensing speculation-free memory ordering in
OoO cores (hint-buffer MDP bypass + predictor gating),
mapped question-by-question to the brief, with PG-MDP as
the asserted predecessor to beat.

A seventh, deliberately broad proposal, `docs/plans/PLAN_G_LIVING_BINARY.md`:
whole-program semantic manifest (signed ELF section) +
embedded hot IR + deferred fact-driven lowering with AOT
fallback + persistent signed specialisation cache across runs
("living binary"). Prior-art audit vs BinRec/ShareJIT/fat-LTO/
BOLT/DWARF found the composition unoccupied (ingredients all
published).

Theory foundations + prior-art doubt-check for B and D:
`THEORY_B_D.md` (level-schedule legality/blocked-wavefront
theorems, FP bitwise conditions, inspector soundness; FP
error-model derivations, adaptive-selection optimality,
reproducibility conditions; honest audits: B's core concept
is published for sparse codes SC'16/PLDI'19 - the contribution is the
verified distance-bound contracts + generality; D has no
direct scoop found, FPAN'25 caveat on Neumaier bounds).

Implementation readiness per plan (anchors, substrate, first spike, blockers, order): `IMPLEMENTATION_OUTLOOK.md`.

Active focus narrowed to D, B, E, N, J, C: `FOCUS_SIX.md`
(shared certv3/fused-inspector substrate first, then D∥B, N, E, J,
C gated on its Phase-0 measurement). Executed first pass 2026-12-12: certv3+coverage substrate and
Plan D Phase 1 (`src/fp_segment.cpp`, 400-config bound harness,
0 violations) landed; `make gate` green. Status in
`FOCUS_SIX.md`. Second pass same day: D Phase 2 (CPU planned
FP execution, legacy bitwise) and B Phase 1-lite (`--wavefront`
in-tree, 2.13x @4096^2 bitwise) landed; `make gate` green. Third pass: D Phase 3 (executor preflight certification,
fail-closed tested) and B full Phase 1 (permission, evidence,
leased level execution) landed; gate green. Fourth pass: D Phases 4-5 (Metal kernels; reassociation
finding -> deterministic contracts fail closed on Metal;
`--fp-certified` 0 violations, promotion gate missed only at
1e-5) and N consumption (`--write-coverage`) landed; gate green. Fifth pass: B Phase 2 frontend recognizer (GS/1-D corpus, Sixth pass: C stopped at its gate (1.06x @256MB), N sparse
corpus, D 20k-config campaign (0 violations), J Phase 2
verification, E Phase 0 @64M (4.5x @1%), B per-diagonal
baseline (tiled 31x faster). Seventh pass: J Phase 3 emission, B dynamic-width (nested-GEP;
sqrt inference), E `--density` mode (elementwise 3.3x@1%). Scaling S0-S7 executed 2026-12-12 (pipeline EP registration with
LLVM-version-conditional callback - VM caught the LLVM18 break;
multi-TU driver; ABI version gate; coverage report; kid key
rotation; release packaging + VM re-verified). Status in
`SCALING_PLAN.md`.

Completion pass: D campaign tier + tightened bounds + contract
e2e, B boundary/flattened-dynamic, E executor compaction, N
sectors, J MLIR emission (null-def crash fixed); TSan delta
101 vs 89 baseline (disjointness-invisible), Linux VM PASSED
on final export. Analysis: `PERFORMANCE_ANALYSIS.md` (substrate +10% validation tax measured).
Scaling path to a full compiler (S0 pipeline integration -> S8
evidence, with exit gates): `SCALING_PLAN.md`.
(substrate +10% validation, feature wins as measured).
(1,-1) correctly refused; runtime smoke proves distance).

Detailed per-feature implemented summary (what/how/verified/measured/limitations per feature): `FEATURE_SUMMARY.md`. Split version: `docs/features/01..13_*.md` (one document per
feature) plus `FILE_GUIDE.md` (every implemented file: form,
functionality, rationale).

Rigorous test-suite design for all plans A-O (oracle hierarchy,
per-plan invariants/oracles/cases, metamorphic + adversarial +
fault suites, statistical gates, CI tiers):
`TEST_SUITE_PLAN.md`.

- Alias analysis: MLIR proves disjoint static, strided, and
  dynamic-adjacent view ranges (disjoint/strided/dynamic tests);
  LLVM relies on AA NoAlias (restrict test). General dynamic
  offsets without an affine relation remain conservative refusals.
- Real accelerator backends exist: the V7.0 Metal adapter executes
  conflict-free, integer-atomic and staged windows on the Apple M4
  with cost-aware CPU/Metal mechanism choice, and the NVPTX adapter
  (PC Stages 18-20) executes conflict-free, integer-atomic and
  staged windows on an RTX 5090 with cost-aware CPU/NVPTX choice,
  CUDA graphs, PDL and 2-stream pipelining. Remaining NVPTX
  refinements: hardware-test the CC 8.x (sm_80) PTX variant,
  bare-metal (non-container) cost calibration (holdout refit
  currently rejected on held-out outliers), an explicit-allocation
  path on a driver that accepts it (621.40 rejects both cuMemAlloc
  and cuMemCreate in every environment probed; the probe-gated
  fallback handles this correctly), and TMA bulk-tensor copies
  (encode verified; copy path deferred).
- Energy correlation is measured at N=1M (median ~68 mJ/MB mixed
  activity, range 63-89 across three runs, user-run powermetrics
  under sudo); N=200k samples are noise-dominated. Re-measure on
  other machines before generalising.
- Enforced P/E-core placement is not possible via public macOS APIs
  (QoS hint only); `--pe-cores` remains a modelled estimate.
- Hardware (gem5) evaluation remains the roadmap's next stage.
