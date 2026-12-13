# Merge plan — Mac transfer bundle → PC tree (2026-12-12)

Source bundle: `Transfer from macOS 121226/pc_transfer/` (Mac Stage 17,
verified on Mac) + `Transfer from macOS 121226/export_latest.zip`.
Rule from bundle `AGENT_MESSAGE.md`: **keep PC additions, take Mac
versions for everything else.** Analysis method: per-file hash + line-diff
(bundle → PC) over mapped dirs (`compiler/`, `mlir/` excl. `build/`,
`semantic-leases-v5_16/`, `scripts/`, `tests/`, `.github/`, `schema/` →
`export_latest/schema/`), plus root docs.

Totals: 112 identical · 22 differing · 30 bundle-only · 38 PC-only
(of which 31 are build artifacts, now cleaned).

## Decisions per differing file

### KEEP_PC (PC is a superset — bundle is the older transplant base)
- `semantic-leases-v5_16/Makefile` (+6/−0: Linux `-ldl`)
- `semantic-leases-v5_16/CMakeLists.txt` (+14/−0: nvptx sources, libdl, CTest nvptx)
- `semantic-leases-v5_16/include/semantic_leases.hpp` (+77/−0: NVPTX decls, `make_nvptx_fp_backend`)
- `semantic-leases-v5_16/src/execution.cpp` (+11/−4: `AcceleratorKind` threading only)
- `semantic-leases-v5_16/src/leases.cpp` (+19/−0)
- `semantic-leases-v5_16/src/experiments.cpp` (+588/−0: NVPTX sweep/holdout/energy/FP)
- `semantic-leases-v5_16/src/main.cpp` (+94/−11: NVPTX CLI flags/dispatch only)
- `semantic-leases-v5_16/fuzz_parser.cpp` (+1/−2: trivial, keep PC)
- `semantic-leases-v5_16/metadata/contract_from_llvm.json` (generated sample; keep PC)
- `mlir/lib/SemanticLeasesPass.cpp` (+67/−3: dynamic-gap proofs + MLIR 18/20/23 GlobalOp branches)
- `mlir/tools/semantic-leases-opt/CMakeLists.txt` (+32/−13: distro-MLIR fallback, works on 23 too)
- `mlir/tests/run_tests.sh` (+2/−0)
- `scripts/build_llvm_plugin.sh` (1 line; keep PC)
- `scripts/windows/setup_wsl2.ps1` (+71/−11: elevation, DISM, `--web-download`, tarball fallback)
- `export_latest/schema/semantic_requirements.schema.json` (+43/−4: delta/width/masked fields — bundle schema predates them)
- Root docs `FIX_PLAN.md`, `TECHNICAL_REPORT.md`, `WINDOWS.md`: keep PC
  (PC versions supersede bundle: PC stages 18–20, NVPTX paragraphs, WSL2 path).
  `FILES_NEEDED.md`: keep PC version (bundle's "corrections" describe the
  Mac tree, not this one — zip is stale here, MLIR fix missing in export).
- `HANDOFF.md`: **manual doc merge still TODO** — Mac version has
  Stage 15–17 verification detail + proposal inventory; PC version has
  NVPTX/PC bullets. Do not overwrite either; merge at commit time.

### TAKE_MAC (already applied in working tree, pre-Docker)
- `scripts/energy_check.sh` — Mac median-of-3 rounds (`ENERGY_ROUNDS`) supersedes PC single-sample. **Copied.**
- `scripts/verify_linux_vm.sh` — Mac VM-reuse mode (`SL_VM_REUSE`); already contains PC's apt-timer stop. Strict superset. **Copied.**

### COPIED_NEW (bundle-only, safe additions — done)
- Root docs: `PLAN_A..PLAN_O_*.md` family (16 files), `THEORY_B_D.md`,
  `THEORY_ML_VERIFICATION.md`, `FOCUS_B_D.md`, `INTEGRATION_PLANS.md`,
  `PROPOSAL_SPECULATION_FREE.md`, `CUDA_BACKEND_NOTES.md`,
  `GUARD_PROPOSAL.md`, `AGENT_MESSAGE.md`, `MANIFEST.md`
- `.github/workflows/ci.yml` (root `full-tests.yml` also kept)

### SKIPPED deliberately
- Bundle root `BUGS.md` — canonical copy stays at `compiler/BUGS.md`
  (bundle root copy is the same file; avoiding a second diverging copy)
- Bundle `compiler/contract_from_llvm.json`, `semantic-leases-v5_16/metadata/*.ll` — generated samples/artifacts
- Bundle `mlir/build/` (135 files incl. Mach-O `semantic-leases-opt`) — **never copy into a Linux build tree**
- Transfer `export_latest/` binaries (`contract_test_san`, `*.dSYM.pkgf`) — stale Mach-O, removed from our export too

### PC_ONLY_KEEP (preserve; do not overwrite)
- `semantic-leases-v5_16/src/nvptx_backend.cpp`, `nvptx_tests.cpp`
- `mlir/tests/gpu_lowering_check.sh`, `gpu_kernel_launch.mlir`, `dynamic_gap_views.mlir`
- `scripts/docker/Dockerfile.dev`, `scripts/gem5/README.md`
- `.github/workflows/full-tests.yml`, `fuzz_corpus/seed_*`

### Cleaned (stale artifacts, gitignored)
Removed `semantic-leases-v5_16/src/*.o`, `contract_test*`, `fuzz_parser`,
`*.dSYM.pkgf`, `libsemantic_leases.dylib` from root runtime dir and export
copy (~40 MB). Rebuilds regenerate them.

## Remaining steps (Docker-gated, in order)

1. Relaunch Docker Desktop; recreate `sl-pc` from `semantic-leases-dev`
   (old container's overlay is corrupt; its `/work` copy and `/opt/llvm20`
   are lost). Watch `C:` free space (~9.5 GB free at last check).
2. Copy current tree into containers (`docker cp` — no bind mounts):
   changed sources to `sl-pc` (CPU) and `sl-gpu` (GPU).
3. Rebuild + gates: `make gate`, `--executor-tests`, `--stage5-tests`,
   `--adversarial-tests`, LLVM plugin tests (rebuild via
   `scripts/build_llvm_plugin.sh`), MLIR tests on 18 and 20
   (re-download LLVM 20.1.8 tarball; MLIR-20 GlobalOp branch is in the
   PC pass but **not yet compile-verified**), `gpu_lowering_check.sh`.
4. GPU: `--nvptx-tests` in `sl-gpu` (expect 54 PASS).
5. Manual `HANDOFF.md` merge (Mac Stage 15–17 verification + proposal
   inventory into PC HANDOFF, keeping PC bullets).
6. Re-sync `export_latest/` (compiler→llvm layout, include MLIR-20 fix,
   exclude artifacts), regen zip + sha256, fresh-extract verify.
7. WSL2-native and Windows-MSYS2 gates if available.
8. Commit (transplant → NVPTX adaptation → docs/export split suggested).
   No remote configured; push/CI needs the user.

## Second merge — 2026-12-12 evening bundle (`COmpiler export latest/`)

Mac Focus-6 + Scaling S0-S7 merged three-way (DECISION_LIST D1):
Mac base + PC NVPTX additions re-applied. Wholesale Mac takes:
backends/evidence/metal/stage5/stage6, compiler pass + tests,
clang driver v2, PLAN_B/C/D/E/J/N, README (+PC Reproduction para).
Manual unions: header (NVPTX decls/AcceleratorKind/cost terms),
execution (accelerator-kind threading at 3 call sites), leases
(estimate_nvptx_ms), main (NVPTX flags/dispatch/construction/call),
experiments (Mac base + PC 585-line NVPTX block + dlfcn include),
MLIR pass (Mac base + dynamic-gap proofs + 18/20/23 GlobalOp
branches), schema (JSON union), Makefile (-ldl block), CMake
(+fp_segment.cpp -- missing on Mac CMake -- + nvptx lines).
New files copied: fp_segment.cpp, wavefront/FP compiler tests,
wavefront_gs.mlir, o2_parity/package_release scripts, docs/features/*,
DECISION_LIST/COPY_VERIFICATION/FEATURE_SUMMARY/FILE_GUIDE/
FOCUS_SIX/IMPLEMENTATION_OUTLOOK/PERFORMANCE_ANALYSIS/RESULTS/
SCALING_PLAN/TEST_SUITE_PLAN. HANDOFF.md re-merged (Focus-6/Scaling
paras inserted, old B+D focus para removed). Export re-synced,
zip regenerated (214 entries). NOT yet build-verified: Docker
recreation + gates (incl. MLIR 20 compile of merged pass, NVPTX
suite vs new header/execution) are the immediate next steps.

Docker verification (2026-12-12 evening, DONE): `sl-pc`/`sl-gpu`
recovered after restart (overlay errors were transient; `/opt/llvm20`
survived but 42 `bin/` binaries were truncated by the disk-full --
needed tools selectively re-extracted from the intact tarball).
Merged tree: `make gate` green (198 PASS), executor/stage5/
adversarial green, plugin build + LLVM suite green (wavefront/FP
corpora incl.), MLIR suite green on LLVM 18 **and** 20.1.8
(MLIR 20 fixes: `MLIR_VERSION_MAJOR` fallback define since its
mlir-config.h omits the macro; `convert-cf-to-llvm` in lowering
test pipelines; build needs clang + ld.lld + libc++ for the
tarball's bitcode static libs), `--nvptx-tests` 54/54 in Docker
GPU, `--wavefront 4096` correct. Fresh-extract zip verify PASSED
in clean `sl-fresh` (plugin + gate + LLVM + MLIR suites).
Remaining: WSL2-native gate (optional; native Windows runtime +
NVPTX already verified), final commit (still uncommitted).

Pushed 2026-12-12 to https://github.com/Karthi5672001/Compiler-Parallelism-Experimentation
(main, force-with-lease; previous remote main's v5-v10 checkpoints
preserved as `checkpoints/` in this history). CI: check Actions tab.

Update (same evening): NVPTX FP plan integration fixed fail-closed
(`supports_fp_partial4/tree=false`, `fp_bitwise_deterministic=false`,
planned requests rejected in `submit_fp` -- previously the wrapper
would have ignored certified plans/deltas). The merged tree then
**built and passed natively on Windows (MSYS2 UCRT64, `sl-build-win`)**:
full rebuild exit 0; `--executor-tests`, `--stage5-tests`,
`--nvptx-tests` (RTX 5090 via nvcuda.dll), `--wavefront 4096`
(1.30x, correct), `--adversarial-tests` all PASS. Export re-synced
(plan-guard fix) and zip regenerated (214 entries). Still pending:
Docker/Linux gates, MLIR 18+20 suites, plugin tests, fresh-extract
zip verify, WSL2/MSYS2 noted done for runtime only, commit.
