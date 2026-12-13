# File Guide — every implemented file, its form, function, and rationale

Companion to `FEATURE_SUMMARY.md` (features) and `docs/features/`
(one document per feature). Line counts as of 2026-12-12.
"Why" states the design reason the file exists in this form.

## `semantic-leases-v5_16/include/`

| File | Form | Functionality | Why this way |
|---|---|---|---|
| `semantic_leases.hpp` (1646 lines) | Single shared header: all structs/enums/declarations | Contract types (`SemanticRequirements`), `Certificate`, permission lattice, lease types, backend interfaces (integer + FP slot), SEG-CERT plan types, wavefront helpers, experiment entry points | One header so every TU sees identical layouts (the original single-file prototype split mechanically); new features append fields with legacy defaults instead of breaking ABI |
| `semantic_leases_c.h` (39 lines) | C ABI declarations (`extern "C"`) | Minimal stable interface for other languages: create/run/destroy context, thread-local error | C linkage + opaque context: Python/other-language drivers need no C++ ABI coupling |

## `semantic-leases-v5_16/src/`

| File | Form | Functionality | Why this way |
|---|---|---|---|
| `leases.cpp` (1187) | Parser + lattice + lease manager + scheduler | Contract JSON parsing/validation (incl. FP tolerances, wavefront, memory classes); `permission_rank/join/meet/allows`; `LeaseManager` lifecycle; `verify_plan`; `schedule_window` | Legality, eligibility, profitability kept in separate functions; fail-closed parsing mirrors schema rules |
| `evidence.cpp` (907) | Inspector + validator + wavefront evidence | `evaluate_window`, `evaluate_wavefront_window`, `evaluate_region`, `validate_certificate`, `determine_permission`, certv3 serialisation, level arithmetic | Evaluator/validator split with different data structures is the independence mechanism; fused single scan avoids scan-stacking |
| `pipeline.cpp` (364) | Glue pipeline | evidence → certificates → plans → leases → executor; RegionCache | The pipeline is the only place policy meets evidence; cache keyed by contract hash + generations |
| `execution.cpp` (1925) | Executor core | `execute_region_v5` (batching, pipelining, speculation, wavefront branch), `execute_region_fp` (SEG-CERT preflight), inspector–executor baseline, signpost intervals | Completion-gated retirement lives here because only the executor knows submission vs completion; preflight-before-lease is what makes certification fail-closed |
| `backends.cpp` (1184) | Backend adapters | CPU pool (CF/NEON/atomic), near-memory model, hybrid, CPU FP backend + `fp_apply_plan_range` (Plan D kernels), `run_cpu_fp_reproducible` | Adapters contain no policy by construction (header comment states it); mode kernels mirror THEORY definitions exactly |
| `metal_backend.mm` (2042) | Metal kernels + backends (Obj-C++) | CF/atomic/staged/sparse/pipelined/resident backends, FP tree kernels, Plan D seg kernels (two-kernel split), pipeline cache, stats | Shader-source-as-string + runtime compilation avoids offline build steps; pipeline cache because compile latency dominated small windows |
| `metal_backend_stub.cpp` (56) | Non-Apple fallback | Same factory signatures returning "unavailable" | Keeps scheduler/executor reference-free of Apple frameworks on Linux/WSL2 |
| `metal_tests.cpp` (1297) | Hardware test suite | 20+ checks incl. FP slot, certified-plan CPU≡Metal/bound tests, deterministic fail-closed test | Hardware-only tests are opt-in and never in the CPU gate (honest SKIP semantics) |
| `fp_segment.cpp` (285) | SEG-CERT library | `build_fp_segment_plan`, `fp_mode_bound`, `fp_mode_summary_of`, `validate_fp_certification` | Standalone library so executor, tests and future frontends share one bound implementation; null-plan = legacy |
| `experiments.cpp` (3100) | Experiment modes | Benchmarks, sweeps, autotune, energy/hybrid/fusion/speculation/cache, `--wavefront`, `--fp-certified`, `--write-coverage`, holdout | Experiments are the measurement lab; each mode prints CSV and asserts correctness before timing (no perf claims from wrong runs) |
| `main.cpp` (713) | CLI dispatcher | Flag parsing (metal modes, region selection, experiment modes), cost-model env loading | Thin dispatcher: all logic in libraries, main only routes |
| `numerical.cpp` (308) | Numerical-mode experiment | Strict/relaxed FP permission consequences, reproducible reduction | Isolates FP permission semantics from the executor (see FEATURE_SUMMARY §11) |
| `metadata.cpp` (84) | Embedded-record reader | Parses ELF/Mach-O `__sem_leases`/`sem_leases` sections emitted by passes | Backward-compatible fallback to sidecar JSON when no section exists |
| `c_api.cpp` (120) | C ABI implementation | Context lifecycle, workload runner, thread-local errors | One context per thread by contract; errors via thread-local string (no exceptions across ABI) |
| `stage5_tests.cpp` (458) | Contract-side tests | Parsing/selection, digest-first validation, alias evidence, plans, lease/cache binding, signing, sampled evidence, memory-classes parsing | Pins the contract guarantees that adversarial/fuzz suites assume |
| `stage6_tests.cpp` (1291) | Executor tests | Backend equivalence, lease lifecycle, async gating, no-retry, broadened ops, hints, deadline/cancel, recalibration, speculation, coverage, SEG-CERT harness + executor, wavefront evidence, FP preflight | Execution-side contract: every lifecycle rule has a named test |
| `adversarial.cpp` (519) | Forgery suite | Forged certificates, stale/revoked leases, weakened-permission attempts | Security posture is tested, not asserted |
| `fuzz.cpp` (246) | Differential fuzzer | Random small regions vs brute-force oracle (certificates, permissions) | Oracle-comparison fuzzing catches evaluator/validator divergence |
| `formal_model.cpp` (691) | Exhaustive model checker | Abstract lease state machine (692 states; 9-state deadline/cancel model), invariant checking | Mechanised evidence that lifecycle rules hold for all interleavings, not just tested ones |
| `profile_timers.hpp` | Header-only timers | Env-gated (`SL_PROFILE=1`) accumulators for lease/backend/executor and pipeline stages | P4 overhead attribution evidence; zero-cost when disabled, never policy |

## Build files (`semantic-leases-v5_16/`)

| File | Form | Functionality | Why |
|---|---|---|---|
| `Makefile` (230) | make rules | Toolchain discovery, `gate`/`stage5`/`executor`/`metal`/`sanitize`/`tsan`/`fuzz-*` targets; Linux `-ldl`; contract mirroring | One coherent LLVM toolchain per host (mixed clang/opt breaks IR); gate target is the single pre-merge command |
| `CMakeLists.txt` (203) | CMake build | Same targets for CMake users; presets | Alternative build path must not drift: same sources, same flags intent |
| `CMakePresets.json` (36) | CMake presets | macOS/Linux preset configurations | Reproducible configuring across machines |

## `compiler/` (LLVM frontend)

| File | Form | Functionality | Why |
|---|---|---|---|
| `indirect_update_pass.cpp` (1717) | LLVM module pass plugin | Indirect-update recognition (broadened ops/deltas/masked), contract JSON + embedded records + signing, wavefront recognizer v1 | Pass runs on -O0 IR (no pipeline assumptions beyond analyses); heuristic emission is safe because runtime verification is authoritative |
| `BUGS.md` | Bug ledger | Canonical known-bug list with reproducers | Bugs are documented with evidence rather than silently fixed or hidden |
| `tests/run_tests.sh` (379) | Test driver | Positive/negative corpora, embedded-metadata check | Positive = must emit expected fields; negative = empty regions; wavefront cases have dedicated checks |
| `tests/positive/*.cpp`, `tests/negative/*.cpp` | Corpus inputs | One pattern per file (incl. wavefront_gs/1d/bad) | Minimal reproducers make failures attributable to one pattern |

## `mlir/`

| File | Form | Functionality | Why |
|---|---|---|---|
| `lib/SemanticLeasesPass.cpp` (1535) | MLIR pass | Memref RMW recognition, alias range proofs, same contract emission | Same contract shape as LLVM enables equivalence testing; affine dialect gives stronger range proofs |
| `tests/run_tests.sh` (183) | FileCheck runner | Executes each .mlir RUN line | Standard MLIR test idiom |
| `tests/*.mlir` (~25) | Corpus | Disjoint/strided/dynamic views, masked, xor/min/sub/overwrite forms | Each proof capability has a positive and a refusal case |

## `tests/`

| File | Form | Functionality | Why |
|---|---|---|---|
| `contract/run_tests.sh` (106) | Schema gate | Both frontends' documents accepted by `validate_contracts.py`, incl. empty-region case | Schema conformance is a gate, not documentation |
| `end_to_end/run_tests.sh` (172) | E2E gate | Frontend contracts consumed by runtime per region, hash-bound plans, fail-closed paths | Proves the two halves actually compose |
| `equivalence/` (py + cpp/mlir pairs) | Cross-frontend equivalence | Normalised contract equality LLVM≡MLIR | One contract language, two producers — drift is a test failure |

## `scripts/`

| File | Form | Functionality | Why |
|---|---|---|---|
| `build_llvm_plugin.sh` (87) | bash | Builds the pass plugin against discovered LLVM | Layout-tolerant (compiler/ or llvm/) |
| `llvm_env.sh` (84) | sourced bash | Toolchain discovery shared by scripts | Single source of truth for LLVM_BIN/CLANGXX/OPT |
| `semantic-leases-clang.sh` (90) | Driver wrapper | One-TU compile→pass→link (single-TU v1, documented) | Makes contract emission a drop-in compiler feature |
| `mechanisation/` | Spec + CBMC harness | `lifecycle_spec.py` (single-source transitions, BFS count gate vs `formal_model.cpp`, C codegen), `lifecycle_harness.c`, `run_cbmc.sh` | Independent mechanical checker for lifecycle invariants; drift fails CI |
| `verify_linux_vm.sh` (176) | VM verification | Boots ARM64 Ubuntu VM, builds export inside, runs suites | Linux equivalence evidence without claiming native x86 runs |
| `energy_check.sh` (133) | Power correlation | Median-of-rounds powermetrics correlation (sudo, user-run) | Energy claims require measured activity, not proxies alone |
| `windows/setup_wsl2.ps1` (32) | PowerShell | WSL2 + Ubuntu setup with tarball fallback | Windows path is WSL2 by design (native MSVC unsupported) |

## `schema/`

| File | Form | Functionality | Why |
|---|---|---|---|
| `semantic_requirements.schema.json` (201) | JSON Schema (2020-12) | Contract grammar incl. wavefront/memory_classes extensions | Machine-checked conformance gate for both frontends |

## Root documentation (selected)

| File | Form | Functionality | Why |
|---|---|---|---|
| `HANDOFF.md` | Status snapshot | Build/test state, verification record, remaining work, pointers | Single entry point after any session break |
| `FIX_PLAN.md` | Staged plan | Stage gates 0–17 (Mac) and 18–20 (PC/NVPTX) | Stage discipline: no stage without its gate |
| `FEATURE_LIST.md` | Roadmap | Phases F1–F6 backlog with acceptance criteria | Prioritised future work, separate from status |
| `FEATURE_SUMMARY.md` + `docs/features/N*.md` | Summaries | Per-feature implemented descriptions (this set) | Each feature independently describable/auditable |
| `FILE_GUIDE.md` | This file | Per-file form/function/rationale | File-level audit trail |
| `RESULTS_2026-12-12.md` | Test artifact | Fresh suite outputs for the current state | Evidence snapshot, regenerable |
| `FOCUS_SIX.md`, `IMPLEMENTATION_OUTLOOK.md`, `TEST_SUITE_PLAN.md` | Focus docs | Active-set sequencing, readiness, test architecture | Keeps current priorities explicit vs parked plans |
| `TECHNICAL_REPORT.md` | Long-form report | Methodology/results of the original programme | Archival record; summaries point here for depth |
| `THREAT_MODEL.md` | Security model | Assets, adversary, mitigations T1–T12, key custody, verification matrix | Security claims and residual risks stated explicitly, each tied to enforcement/tests |
| `WINDOWS.md` | Platform guide | WSL2 setup + continuing development | Windows path is a supported, documented route |
| `CUDA_BACKEND_NOTES.md` | Constraints note | Why CUDA is deferred (no hardware/toolkit) | Prevents repeated rediscovery of blocked work |
| `FILES_NEEDED.md` + `pc_transfer/MANIFEST.md` | Transfer docs | What the PC needs, what exists only there, handover steps | Two-machine continuity without git history |

## Deliberately excluded from this guide

Build artifacts (`*.o`, binaries), checkpoints
(`_*_checkpoints/`), superseded versions (`v5_12`–`v5_15`),
the ML experiment branch sources (`semantic-leases-ml/`, see
`docs/features/13_ml_branch.md`), demo apps, `github_commit/`
(stale duplicate), and root scratch data — all excluded from
`pc_transfer/` by design (see its MANIFEST.md).
