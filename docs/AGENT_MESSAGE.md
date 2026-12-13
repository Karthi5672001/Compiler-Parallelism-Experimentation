# Message to the PC agent taking over this work (updated 2026-12-12)

You are resuming Semantic Leases PC work on Windows/WSL2.
This bundle (`pc_transfer/`) was assembled from the **macOS tree**
and verified there (fresh copy: plugin builds, `make gate`
passes; Linux VM verification passes on the final export).
Read in order: `HANDOFF.md` → `FIX_PLAN.md` → this file →
`MANIFEST.md` → `FEATURE_SUMMARY.md` (what every feature does).

## Current state (Mac side, complete)

Stage 17 plus the Focus-6 programme and Scaling S0–S4/S6/S7:

- Core: contracts (LLVM+MLIR passes, signed, embedded records),
  inspector evidence, independent validator, permission lattice
  (+Wavefront), completion-gated leases, executor with CPU /
  near-memory / Metal backends, cost-aware dispatch.
- SEG-CERT (Plan D): certified FP segment plans — library,
  CPU+Metal execution, executor preflight; 100k-config bound
  campaign clean. **Metal finding:** Apple's compiler
  reassociates FP adds; deterministic FP contracts fail closed
  on Metal (by design, tested).
- DISTANCE (Plan B): wavefront permission/evidence/executor,
  frontend recognizers (const-width, nested-GEP dynamic,
  flattened-dynamic), `--wavefront` mode (2.13× @4096² DP).
- CWS (Plan N): coverage certificates + modelled elision stats.
- DENSITY (Plan E): `--density` mode (3.3× @1% elementwise);
  compaction live in inspector + main executor Sequential path.
- MEMORY (Plan J): classes parsed + verified + emitted
  (LLVM+MLIR); policy consumption is accounting only so far.
- ML branch stopped at shadow stage (gate failed on fact
  recall; `semantic-leases-ml/` NOT in bundle — see below).
- Scaling: S0 EP pipeline registration (LLVM-version-conditional
  callback — do not simplify), S1 multi-TU driver, S2 schema
  version gate, S6 kid key rotation, S7 release packaging.

## Files that DO NOT exist in this bundle — PC-only, preserve them

Created by the PC transplant; absent on Mac (no NVIDIA
hardware/toolkit there). **Copy this bundle around them; never
overwrite them.**

| Missing file | What it is | Why absent | Action |
|---|---|---|---|
| `semantic-leases-v5_16/src/nvptx_backend.cpp` | NVPTX backend (PTX kernels, graph cache, PDL, FP slot) | PC transplant product; Mac deferred CUDA | Preserve; re-register in Makefile/CMake if bundle versions dropped it |
| `semantic-leases-v5_16/src/nvptx_tests.cpp` | NVPTX hardware suite (54 checks) | Same | Preserve; keep in build |
| `NEXT_AGENT_HANDOFF.md` | Previous PC agent narrative | Written on PC | Read first for PC history |
| `session_id.txt` | Previous PC session id | PC artifact | Keep; update at your session end |
| `mlir/tests/gpu_lowering_check.sh`, `gpu_kernel_launch.mlir` | MLIR→NVPTX spike proofs | PC spike work | Preserve |
| `scripts/docker/Dockerfile.dev` | Dev container recipe | PC used Docker; Mac used VM/WSL2 | Preserve if still used |

Also preserve **PC edits inside shared files** (NVPTX source
registration, `-ldl` link, CLI flags in `main.cpp`, header
declarations): diff against this bundle — keep PC additions,
take bundle versions for everything else (Mac advanced through
Stages 16–17 + Focus-6 + Scaling after the transplant base).

## Excluded from bundle (deliberately)

Old versions (`v5_12`–`v5_15`), frozen checkpoints, ML branch
(`semantic-leases-ml/`, `ml-work/` — experiment stopped at its
gate; ask Mac side if needed), `github_commit/`, demo apps,
build artifacts (`*.o`, binaries, `__pycache__`), root scratch
data files. Rationale: `MANIFEST.md` §Excluded.

## Takeover sequence

1. Copy bundle over `C:\Users\Karthi\Compiler work`, preserving
   the PC-only files above and PC edits to shared files.
2. Read `NEXT_AGENT_HANDOFF.md` (yours) then `HANDOFF.md` (Mac truth).
3. Build Linux path (`scripts/verify_linux_vm.sh` or presets);
   confirm `-ldl` NVPTX loader link intact.
4. Run gate-equivalent (stage5 + executor), then `nvptx_tests`
   on the Nvidia machine. Report separately; claim GPU results
   only for what ran on the GPU.
5. If your LLVM differs (18 vs 20 vs 23): rebuild plugin first
   (`scripts/build_llvm_plugin.sh`). The EP callback in
   `indirect_update_pass.cpp` is version-conditional
   (`LLVM_VERSION_MAJOR >= 19`) — keep both branches.
6. Re-sync `export_latest/` (with `compiler/`→`llvm/` layout),
   regenerate zip + `.sha256`, fresh-extract verify
   (`scripts/package_release.sh` automates most of this).
7. Update `HANDOFF.md` + this table as the PC-only set changes;
   write your session id.

## Known pitfalls (learned on Mac, save yourself the rediscovery)

- **LLVM version API drift is real**: EP callback signature
  changed at LLVM 19 (ThinOrFullLTOPhase). The VM gate caught
  exactly this once. Always run the Linux VM check after
  toolchain changes.
- **Metal FP reassociation**: do not expect bitwise CPU≡GPU
  for accumulation modes on Apple; NVPTX may differ — measure
  before claiming determinism there.
- **Validation tax**: certv3 fields cost ~10% on validation
  (≈3–4% e2e). Don't "optimise" by weakening the validator.
- **Contract JSON**: `numerical.mode` must pair with semantics
  (strict↔integer, relaxed↔FP-relaxed); schemaVersion >2 is
  rejected at load by design.
- **Driver**: separate-form `-I dir`/`-D NAME` are handled;
  text-IR through llvm-link fails in some versions — the
  driver routes via `opt` bitcode conversion for this reason.
