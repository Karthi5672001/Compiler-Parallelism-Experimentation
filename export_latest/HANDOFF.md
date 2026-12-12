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
  Delta-buffer frontends on this PC tree (implemented on the Mac
  branch, its Stage 16 -- transplant pending Mac sources), gem5,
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
MPAM/CAT), and the defensible novelty core (verified
 descriptors licensing speculation/energy gating).

A third proposal, `DISTANCE_PROPOSAL.md`, is a different
pass family: runtime-verified dependence-distance contracts
for loop-carried loops (wavefront/DOACROSS scheduling),
with phased implementation plan and pre-registered criteria.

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
