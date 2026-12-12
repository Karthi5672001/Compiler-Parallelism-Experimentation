# PC transfer bundle — manifest (rebuilt 2026-12-12)

Read `COPY_VERIFICATION.md` first (sentinel hashes + merge proof),
then `AGENT_MESSAGE.md` (what's missing and why), then
`DECISION_LIST.md` (autonomous decisions D1–D10).

Purpose: bring the PC tree to equivalence with the current macOS
version (Semantic Leases Stage 17 + Focus-6 + Scaling S0–S4/S6/S7),
then continue PC work (NVPTX stages 18–20 per `FIX_PLAN.md`).

## Contents (203 files, ~2.2 MB, sources + docs only)

| Path | Notes |
|---|---|
| `semantic-leases-v5_16/` | Full current runtime: header, executor, backends (CPU/NM/Metal+stub), evidence, leases, pipeline, fp_segment, experiments, all test suites, Makefile/CMake/Presets. No build artifacts. |
| `compiler/` | LLVM pass (incl. wavefront recognizer, EP registration, FP recognition) + `BUGS.md` + test corpora. In `export_latest/` this dir is `llvm/`. |
| `mlir/` | MLIR pass (incl. memory classes + wavefront) + tests. Build dir excluded — rebuild with CMake. |
| `scripts/` | build_llvm_plugin, llvm_env, semantic-leases-clang (multi-TU v2), o2_parity, verify_linux_vm, energy_check, package_release, windows/setup_wsl2.ps1 |
| `tests/` | contract / end_to_end / equivalence suites |
| `schema/` | Contract JSON schema v2 (incl. wavefront/memory_classes) |
| `.github/workflows/ci.yml`, `.gitignore`, `.gitattributes`, `contract_from_llvm.json` | CI + repo hygiene + sample contract |
| Root docs | HANDOFF, FIX_PLAN, FEATURE_LIST, FEATURE_SUMMARY, FILE_GUIDE, IMPLEMENTATION_OUTLOOK, TEST_SUITE_PLAN, PERFORMANCE_ANALYSIS, RESULTS_2026-12-12, SCALING_PLAN, FOCUS_SIX, INTEGRATION_PLANS, README, TECHNICAL_REPORT, WINDOWS, CUDA_BACKEND_NOTES, THEORY_*, all PLAN_*/proposal docs |
| `docs/features/01–13_*.md` | Per-feature implemented summaries |
| `BUGS.md` | Canonical bug list (from `compiler/BUGS.md`) |

Verified before bundling: fresh copy builds plugin + runtime;
executor tests pass; workload correct. (Mac-side also: full gate,
LLVM/MLIR suites, ASan, fuzz campaign, Linux VM — see
`RESULTS_2026-12-12.md` + `PERFORMANCE_ANALYSIS.md`.)

## CRITICAL: files that exist ONLY on the PC (preserve + merge)

| File | Why |
|---|---|
| `semantic-leases-v5_16/src/nvptx_backend.cpp` | NVPTX backend (PC transplant; Mac has no CUDA hw/toolkit) |
| `semantic-leases-v5_16/src/nvptx_tests.cpp` | Its hardware test suite |
| `NEXT_AGENT_HANDOFF.md`, `session_id.txt` | PC session artifacts |
| `mlir/tests/gpu_lowering_check.sh`, `gpu_kernel_launch.mlir` | MLIR→NVPTX spike proofs |
| `scripts/docker/Dockerfile.dev` | PC dev-container recipe |

Also preserve PC edits inside shared files (NVPTX registration,
`-ldl`, CLI flags). Merge rule: PC additions kept, bundle wins
elsewhere (`DECISION_LIST.md` D1).

## Excluded (deliberately)

Old versions (`v5_12`–`v5_15`), ML experiment branch
(`semantic-leases-ml/`, `ml-work/`), checkpoints, `github_commit/`,
build artifacts (`*.o`, binaries, `mlir/build/`, `__pycache__`),
demo apps (except `demo/multi_tu` sources if present — check),
root scratch data. `export_latest/` is regenerated on PC after
merge (`scripts/package_release.sh` automates + verifies).

## Equivalence checklist (PC agent)

1. Verify copy via `COPY_VERIFICATION.md` sentinel hashes.
2. Merge over workspace root preserving PC-only files (above).
3. `bash scripts/build_llvm_plugin.sh` (see hint in Step 4 of
   COPY_VERIFICATION for LLVM version conditionals).
4. `make -C semantic-leases-v5_16 gate` green.
5. `nvptx_tests` on the Nvidia machine; record results; claim
   GPU wins only for what ran (`DECISION_LIST.md` D3/D4).
6. Native x86_64 run if available (first non-VM x86 evidence).
7. Resync `export_latest/` + regenerate zip; fresh-extract verify.
8. Update `HANDOFF.md` + this manifest's PC-only table.
