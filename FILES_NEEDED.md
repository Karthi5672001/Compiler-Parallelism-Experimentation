# Files needed to resume this work

Workspace: `C:\Users\Karthi\Compiler work`
Previous session ID: `session_id.txt` → `ses_d9cf08e10ffeA9Px4bz5zMoILi`
Full narrative handoff: `NEXT_AGENT_HANDOFF.md` (read that second).

## Tier 1 — must read first (context)

| File | Why |
|---|---|
| `HANDOFF.md` | Overall project status, verification snapshot, remaining work |
| `FIX_PLAN.md` | Stage plan: Mac 0–17, PC NVPTX 18–20 (Mac 15–17 inserted this session) |
| `FEATURE_LIST.md` | Roadmap F1–F7 with acceptance criteria — what to do after the transplant |
| `WINDOWS.md` | PC environment setup (WSL2 tarball import, Docker, MSYS2 paths) |
| `compiler/BUGS.md` | Canonical bug list (also copied to `export_latest/BUGS.md`) |
| `MERGE_PLAN.md`, `AGENT_MESSAGE.md`, `MANIFEST.md` | Mac-transfer merge decisions + bundle instructions (added 2026-12-12) |
| `PLAN_A..PLAN_O_*.md`, `THEORY_*.md`, `FOCUS_B_D.md`, `INTEGRATION_PLANS.md`, `PROPOSAL_SPECULATION_FREE.md` | Proposal/theory docs copied from the Mac bundle 2026-12-12 |

## Tier 2 — runtime sources (the transplant lives here, all uncommitted)

| File | Why |
|---|---|
| `semantic-leases-v5_16/include/semantic_leases.hpp` | Merged Mac+PC header: delta kinds, reduction ops, width/saturating, FP slot, NVPTX decls |
| `semantic-leases-v5_16/src/execution.cpp` | Executor (leases, dispatch, `sl_iteration_delta`, `execute_region_fp`) |
| `semantic-leases-v5_16/src/leases.cpp` | Contract JSON parser/validation (new delta/width/masked fields) |
| `semantic-leases-v5_16/src/backends.cpp` | CPU + near-memory + CPU FP backends (`make_cpu_fp_backend`) |
| `semantic-leases-v5_16/src/nvptx_backend.cpp` | NVPTX backend: delta-aware PTX kernels, graph cache, PDL, `make_nvptx_fp_backend()` |
| `semantic-leases-v5_16/src/nvptx_tests.cpp` | NVPTX hardware suite (54 checks incl. delta + FP slot) |
| `semantic-leases-v5_16/src/metal_backend.mm` | Metal backend (reference for delta/FP semantics; macOS-only build) |
| `semantic-leases-v5_16/src/metal_tests.cpp` | Metal suite incl. `test_fp_executor_slot` (pattern copied for NVPTX) |
| `semantic-leases-v5_16/src/main.cpp` | CLI flags incl. NVPTX dispatch |
| `semantic-leases-v5_16/src/experiments.cpp` | Sweeps/holdout/energy/FP experiments |
| `semantic-leases-v5_16/src/c_api.cpp` + `include/semantic_leases_c.h` | New C API from transplant (untracked) |
| `semantic-leases-v5_16/src/fp_segment.cpp` | SEG-CERT segment-plan library (Focus-6, second transfer) |
| `DECISION_LIST.md`, `COPY_VERIFICATION.md`, `FEATURE_SUMMARY.md`, `FILE_GUIDE.md`, `FOCUS_SIX.md`, `PERFORMANCE_ANALYSIS.md`, `RESULTS_2026-12-12.md`, `docs/features/01-13_*.md` | Second-transfer notes/guides (read before merging/verifying) |
| `semantic-leases-v5_16/CMakeLists.txt`, `Makefile`, `CMakePresets.json` | Build definitions (Linux `-ldl` for NVPTX loader is in the Makefile) |
| `semantic-leases-v5_16/src/stage5_tests.cpp`, `stage6_tests.cpp`, `evidence.cpp`, `formal_model.cpp`, `pipeline.cpp`, `adversarial.cpp`, `fuzz.cpp`, `numerical.cpp`, `metadata.cpp` | Remaining runtime + test suites (`make gate` runs stage5 + executor) |

## Tier 3 — compiler frontends

| File | Why |
|---|---|
| `compiler/indirect_update_pass.cpp` | LLVM pass; emits new contract fields (`delta`, `value_width_bits`, `saturating`, `masked`) |
| `compiler/tests/run_tests.sh` + `compiler/tests/positive/*.cpp` | LLVM test suite; positive dir has new untracked delta/while/omp cases |
| `mlir/lib/SemanticLeasesPass.cpp` | MLIR pass. Has the MLIR-20 `externally_initialized` fix (synced to export 2026-12-12; compile-verify on MLIR 20 still pending) |
| `mlir/tests/run_tests.sh` | MLIR test suite (FileCheck-based) |
| `mlir/tests/gpu_lowering_check.sh` + `mlir/tests/gpu_kernel_launch.mlir` | MLIR→NVPTX spike: host-loop + kernel-only `.entry` proofs |
| `mlir/tests/{masked_if,min_work,xor_array,sub_constant,overwrite_gather}.mlir` | New delta-op MLIR tests (untracked) |

## Tier 4 — build/test scripts and environment

| File | Why |
|---|---|
| `scripts/build_llvm_plugin.sh`, `scripts/llvm_env.sh` | Rebuild the LLVM plugin against LLVM 18/20 |
| `scripts/semantic-leases-clang.sh` | Clang wrapper (untracked, from transplant) |
| `scripts/docker/Dockerfile.dev` | Dev image recipe — used to recreate the corrupted `sl-pc` container |
| `scripts/windows/setup_wsl2.ps1` | WSL2 setup with tarball-import fallback |
| `contract_from_llvm.json` | Sample contract fed to executor/adversarial tests |

## Tier 5 — export tree (what ships)

| File | Why |
|---|---|
| `export_latest/` (whole tree) | Curated snapshot; mirrors root with `compiler/` → `llvm/`. Re-synced 2026-12-12 (incl. MLIR-20 fix) |
| `export_latest/schema/semantic_requirements.schema.json` | Contract JSON schema (updated for new fields; export-only, no root copy) |
| `export_latest/.github/workflows/ci.yml` | Mac Stage-15 CI (untracked; root has only `full-tests.yml`) |
| `export_latest/CUDA_BACKEND_NOTES.md`, `export_latest/GUARD_PROPOSAL.md` | Export-only docs not present at root |
| `export_latest.zip` + `export_latest.zip.sha256` | Regenerated 2026-12-12 host-side (179 entries, incl. MLIR-20 fix) — fresh-extract verify still pending (needs container) |

## Can ignore / do not hand over

- `_stage12_checkpoints/`, `_polish_checkpoints/` — frozen snapshots (gitignored)
- `semantic-leases-v5_16/src/*.o`, any `contract_test` binaries — stale build artifacts
- `demo/` — Swift/python demo from transplant (nice-to-have, not needed to resume)
- `DISTANCE_PROPOSAL.md`, `SEG_CERT_PROPOSAL.md`, `SEMANTIC_HINTS_SURVEY.md` — background proposals

## Minimal transfer set (if sending only part of the tree)

`HANDOFF.md`, `FIX_PLAN.md`, `NEXT_AGENT_HANDOFF.md`, `session_id.txt`,
`semantic-leases-v5_16/` (sources only), `compiler/`, `mlir/`, `scripts/`,
`tests/`, `contract_from_llvm.json`, `.gitignore`, `.gitattributes`.
Then recreate `export_latest/` from those (see `NEXT_AGENT_HANDOFF.md` §6).
