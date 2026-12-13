# Handoff for the next agent — Semantic Leases (PC tree, Mac transplant in progress)

- **Workspace:** `C:\Users\Karthi\Compiler work` (git repo, branch state below)
- **Date written:** 2026-12-12
- **Previous session ID:** see `session_id.txt` in this directory (`ses_d9cf08e10ffeA9Px4bz5zMoILi`)
- **Read this file first**, then `HANDOFF.md` and `FIX_PLAN.md` in the same directory.

## 1. What this project is

Semantic Leases: a compiler/runtime prototype that recognizes indirect-update
loops (`A[index[i]] += delta(i)`), proves bounds/aliasing properties, emits a
JSON contract, and executes windows under runtime leases on CPU / Metal /
NVPTX backends.

Two branches collided and were merged by hand:

- **Mac branch** — Stages 0–17 (Stage 15 = CI/CTest/fuzz hygiene, 16 =
  pattern broadening incl. delta kinds + FP executor slot, 17 =
  cache/speculation). Metal backend (`metal_backend.mm`, needs macOS).
- **PC branch** — renumbered to **Stages 18–20** in the merge commit
  (18 = NVPTX phase 1, 19 = atomics/staged/cost/pipelining, 20 = Tier 3–4
  extensions). NVPTX backend on an RTX 5090.

The Mac Stage 15–17 code was transplanted into this PC tree (delta
semantics, FP slot, hybrid/resident backends, C API, demo, CI). That
transplant is **uncommitted** and is the immediate work left to finish
(Section 6).

## 2. Directory map (verified 2026-12-12)

| Path | Purpose | Key files |
|---|---|---|
| `semantic-leases-v5_16/` | Runtime (all backends). Start here. | `include/semantic_leases.hpp` (merged Mac+PC header: delta/width/FP fields, NVPTX decls), `src/execution.cpp` (executor), `src/leases.cpp` (contract parser), `src/backends.cpp` (CPU/near-memory/FP), `src/nvptx_backend.cpp` (NVPTX PTX backend), `src/nvptx_tests.cpp`, `src/metal_backend.mm` + `metal_tests.cpp` (macOS only), `src/main.cpp`, `src/experiments.cpp`, `src/c_api.cpp`, `Makefile`, `CMakeLists.txt`, `CMakePresets.json` |
| `compiler/` | LLVM pass plugin (exported as `llvm/` in export tree) | `indirect_update_pass.cpp` (C++20; emits `delta{kind,constant}`, `value_width_bits`, `saturating`, `masked`), `tests/run_tests.sh`, `tests/positive/*.cpp` (new delta/while/omp cases, untracked), `BUGS.md` (canonical bug list) |
| `mlir/` | MLIR pass + tests | `lib/SemanticLeasesPass.cpp` (version-gated `LLVM::GlobalOp` builder; see §5), `tests/run_tests.sh`, `tests/gpu_lowering_check.sh`, `tests/gpu_kernel_launch.mlir`, new delta tests (`masked_if`, `min_work`, `xor_array`, `sub_constant`, `overwrite_gather`) |
| `scripts/` | Build/verify helpers | `build_llvm_plugin.sh`, `llvm_env.sh`, `semantic-leases-clang.sh`, `docker/Dockerfile.dev`, `windows/setup_wsl2.ps1`, `verify_linux_vm.sh` |
| `tests/` | End-to-end / equivalence / contract tests | `run_tests.sh`, `equivalence/`, `end_to_end/`, `contract/` |
| `demo/` | Mac Swift demo + python demo (untracked, from transplant) | `macos/`, `python/demo.py` |
| `export_latest/` | **Curated export snapshot** (what ships in the zip). Mirrors root with `compiler/` → `llvm/`. Export-only: `schema/`, `.github/workflows/ci.yml`, `CUDA_BACKEND_NOTES.md`, `GUARD_PROPOSAL.md`, root `BUGS.md`. No sync script — copy manually (see §6 step 4). | `schema/semantic_requirements.schema.json` (updated for new contract fields), `export_latest.zip` is at repo root |
| Root docs | `HANDOFF.md` (status), `FIX_PLAN.md` (stages 0–14, Mac 15–17, PC 18–20), `FEATURE_LIST.md` (roadmap F1–F7), `TECHNICAL_REPORT.md`, `README.md`, `WINDOWS.md`, `BUGS` lives at `compiler/BUGS.md` | |
| `.github/workflows/full-tests.yml` | CI (tracked at root; Mac `ci.yml` exists only under `export_latest/`, untracked) | |
| `_stage12_checkpoints/`, `_polish_checkpoints/` | Frozen snapshots — ignore (gitignored) | |

Stale build artifacts to ignore/delete if they confuse a build:
`semantic-leases-v5_16/src/*.o` (gitignored `*.o`), any `contract_test` binaries.

## 3. Git state (verified)

- HEAD: `42ce643` "Merge Mac handoff: renumber PC stages 18-20…" (then `c0b7379` vec4 is *before* it in history — check `git log`).
- **Everything from the Mac transplant + NVPTX delta/FP adaptation is uncommitted**: 52 files changed in `git diff --stat` (~12,948 insertions), plus untracked: new LLVM positive tests, new MLIR tests, `demo/`, `scripts/semantic-leases-clang.sh`, `semantic-leases-v5_16/src/c_api.cpp`, `include/semantic_leases_c.h`, `CMakePresets.json`, `export_latest/.github/workflows/ci.yml`, `export_latest/CUDA_BACKEND_NOTES.md`, `GUARD_PROPOSAL.md`, `session_id.txt`, this handoff.
- No `"(2)"` duplicate files remain anywhere (verified: 0).
- CRLF warnings on touched files are normal (`.gitattributes`).
- No git remote is configured — CI cannot run until the user pushes.

## 4. Work completed and verified (evidence)

All of this was executed and observed, not assumed:

- **PC cleanup + NVPTX backend (Stages 18–20)** — in HEAD history:
  CUDA driver-API backend via dlopen/LoadLibrary (no toolkit build dep),
  embedded PTX `.target sm_90` JIT-compiled by the host driver, conflict-free
  + native u64 atomics, dense/sparse staged, cost-aware dispatch, 2-stream
  pipelining, CUDA graphs, PDL, vec2/vec4 contiguous kernels, FP-reproducible
  kernels. Validated in Docker, native WSL2, and native Windows (MSYS2).
- **Mac transplant (Stages 15–17)** — applied to working tree, built green in
  Docker (`sl-pc` CPU gate, `sl-gpu`) before the disk incident (§5):
  delta kinds (work/constant/array), reduction ops (add/sub/xor/min/max/
  overwrite), width/saturating/masking/row-width end-to-end (LLVM + MLIR
  frontends → contract JSON → parser → executor → backends).
- **NVPTX adaptation to the transplanted runtime** (this session):
  PTX kernels rewritten delta-aware (CF/atomic/stage-add/dense-merge/
  sparse-merge), host wiring for delta-array buffers + predicate buffers +
  graph-cache keys, Metal-identical restrictions (atomic: add/sub/xor,
  64-bit, non-saturating; staged: `row_width=1`, add/sub/xor; sparse uses
  `sl_iteration_delta` + predicate skip). `atom.global.xor` needs `.b64`.
  Result: **NVPTX suite 54 PASS / ALL PASSED** in `sl-gpu`, including new
  delta-array CF, constant-sub atomic, xor-array atomic, masked CF,
  staged-delta, and atomic-min-rejection checks.
- **NVPTX FP executor slot** (this session): `make_nvptx_fp_backend()` in
  `nvptx_backend.cpp` (synchronous wrapper over `run_nvptx_fp_reproducible`,
  mirroring `MetalFpBackend`), declared in `semantic_leases.hpp`; test
  `test_fp_executor_slot()` in `nvptx_tests.cpp` (CPU tree oracle bitwise,
  lease lifecycle 1/1/0) — passing.
- **`sl-pc` CPU gate**: `make -C semantic-leases-v5_16 gate` exit 0
  (150 PASS lines); executor/stage5/adversarial suites pass; Metal and
  NVPTX correctly SKIP without hardware. (There are no `--stage6-tests` or
  `--fuzz-tests` flags — `--executor-tests` is the Stage 6 suite; unknown
  flags fall through to `stoll` parse errors.)
- **LLVM plugin tests**: `compiler/tests/run_tests.sh` → ALL PASS (21 PASS).
- **MLIR→NVPTX lowering** (`mlir/tests/gpu_lowering_check.sh`, MLIR 18):
  two proofs pass — (1) pass output → PTX host `.func` with SEML record;
  (2) `gpu.launch` → `gpu-kernel-outlining` → gpu.module-scoped NVVM
  lowering → kernel-only extraction → `.visible .entry
  launch_indirect_update_kernel(`. Host launch/cubin plumbing (needs
  ptxas) is explicitly future work.
- **Docs/schema**: Mac Stages 15–17 inserted verbatim into `FIX_PLAN.md`;
  `TECHNICAL_REPORT.md` stale stage/WSL wording fixed; JSON schema updated
  for the new contract fields. `HANDOFF.md` already contained the Mac
  15–17 bullets from the earlier merge commit — only its verification
  snapshot still needs updating (§6).

## 5. Current defects / blockers (verified 2026-12-12)

1. **Disk-full incident**: `C:` hit 0 bytes free during the session.
   ~9.4 GB was freed by clearing Temp (non-`opencode` contents); free space
   is now ~9.4 GB — **watch disk usage; Docker/WSL images are large**.
2. **Docker Desktop is currently DOWN** (daemon pipe not found). The
   `docker desktop restart` launched to recover was cancelled when the
   server restarted. Relaunch Docker Desktop before any container work.
3. **`sl-pc` container is corrupted** (overlay I/O errors) and has **no
   mounts** — its `/work` copy *and* `/opt/llvm20` (validated LLVM 20.1.8
   tarball, 2,021,269,412 bytes, extracted) lived only inside it and are
   presumed lost. Recreate `sl-pc` from the `semantic-leases-dev` image
   (2.58 GB, still present) and re-copy the tree in; re-download LLVM 20
   if needed (resume-capable python script pattern was used; GitHub
   release `llvmorg-20.1.8/LLVM-20.1.8-Linux-X64.tar.xz`).
   `sl-gpu` also uses an in-container `/work` copy — always `docker cp`
   changed sources in explicitly; host edits do **not** propagate.
4. **MLIR 20 fix is host-side only**: `mlir/lib/SemanticLeasesPass.cpp`
   now has three version branches (`>=23` `GlobalOp::create`;
   `>=20` `builder.create` **with** `externally_initialized=false`;
   `<20` old arg list). MLIR 20.1.8 headers added that parameter —
   without it: “no known conversion from StringAttr to bool”. The fix
   compiled-check hit the disk incident before a rebuild, and
   **`export_latest/mlir/lib/SemanticLeasesPass.cpp` does not have it yet**
   (verified hash differs; all other checked root↔export pairs match).
5. **`export_latest.zip` is stale** (pre-transplant). Regenerate after
   re-sync + commit decision (§6). Zip structure: top-level `export_latest/`
   prefix, tracked export files.
6. **Unverified after transplant**: full WSL2-native and Windows-MSYS2
   gates; MLIR `run_tests.sh` under MLIR 20 (and ideally a fresh MLIR 18
   rebuild); schema validation against a freshly emitted contract.

## 6. Next steps, in order

1. **Relaunch Docker Desktop**; confirm `docker ps`. Recreate `sl-pc` from
   `semantic-leases-dev` if still corrupt; copy current sources in
   (`docker cp` per-file or tar the tree excluding `.o`/build dirs).
   Check `C:` free space first and prune if low.
2. **MLIR 20**: in `sl-pc`, re-extract LLVM 20 to `/opt/llvm20`, then
   `cmake -S mlir -B mlir/build20 -DMLIR_DIR=/opt/llvm20/lib/cmake/mlir -DLLVM_DIR=/opt/llvm20/lib/cmake/llvm`
   and build. Fix any further header drift fail-closed. Run
   `bash mlir/tests/run_tests.sh` and `bash mlir/tests/gpu_lowering_check.sh`
   against both MLIR 20 (`mlir/build20/bin/semantic-leases-opt`, tools from
   `/opt/llvm20/bin`) and MLIR 18. Validate one emitted contract JSON
   against `export_latest/schema/semantic_requirements.schema.json`.
3. **Re-run gates**: Docker CPU (`make gate`, `--executor-tests`,
   `--stage5-tests`, `--adversarial-tests contract_from_llvm.json`,
   `compiler/tests/run_tests.sh` after rebuilding the plugin via
   `scripts/build_llvm_plugin.sh`); Docker GPU (`--nvptx-tests` in
   `sl-gpu` after `docker cp` of changed source files); WSL2 native and
   MSYS2 Windows builds if available.
4. **Sync export**: copy root → `export_latest/` (mapping:
   `compiler/` → `llvm/`, plus `mlir/`, `semantic-leases-v5_16/`,
   `scripts/`, `tests/`, `demo/`, root docs; preserve export-only
   `schema/`, `.github/`, `CUDA_BACKEND_NOTES.md`, `GUARD_PROPOSAL.md`).
   **Must include the MLIR-20 pass fix.** Exclude `*.o`, binaries,
   `build/` dirs, and the frozen `indirect_update_pass_v5_3_checkpoint.cpp`.
5. **Update `HANDOFF.md`** verification snapshot, **regenerate**
   `export_latest.zip` + `.sha256`, fresh-extract the zip in a clean
   container and run the full suite from the extracted tree.
6. **Commit** the transplant + NVPTX delta/FP adaptation (suggest splitting:
   transplant, NVPTX adaptation, docs/schema/export). No remote exists —
   pushing/CI needs the user.

## 7. Environment facts (do not re-derive the hard way)

- GPU: RTX 5090 = **CC 12.0 (sm_120)**, 170 SMs, driver 621.40 / CUDA 13.5
  UMD. LLVM 18 cannot target sm_120 → embedded PTX is `.target sm_90`,
  JIT-compiled by the host driver; vec4 uses a second module (PTX ISA 8.8 /
  sm_100) gated on CC ≥ 10; sm_80 retarget exists for CC 8.x (JIT-verified
  only — no CC 8.x hardware here).
- **Managed allocations are primary on this PC**: `cuMemAlloc` → 201 and
  `cuMemCreate` → invalid argument in Docker, WSL, and native Windows.
  Backend probes allocation mode at factory time and falls back.
- Managed-memory hazard: never host-touch fresh managed pages while a
  kernel is in flight (DXG shim segfaults). Backend quiesces streams
  before managed host accesses; async copies into managed mem rejected.
- **PDL works** — earlier “rejected everywhere” was a probe bug. Correct
  form: `cuLaunchKernelEx(&config, f, params, extra)`, attribute 6
  (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`), int at union
  offset 8. Primary kernels: `griddepcontrol.launch_dependents`; merges:
  `griddepcontrol.wait`.
- Cost defaults from `--nvptx-sweep` are kept (holdout refit was rejected
  on held-out shapes): launch ≈59.5 µs, 0.644 ns/iter, 0.0362 ns/B (Docker).
- Environments: Docker `sl-pc` (CPU) / `sl-gpu` (`--gpus all`) /
  `sl-fresh`, `sl-zipcheck` (scratch); WSL2 distro `Ubuntu` (default user
  `karthi`, tarball-imported); MSYS2 UCRT64 GCC at `C:\Users\Karthi\msys64`,
  Windows build dir `C:\Users\Karthi\sl-build-win`.
- compute-sanitizer cannot inject under Docker/WSL DXG passthrough
  (needs bare-metal Linux). TMA: `cuTensorMapEncodeTiled` verified,
  bulk-tensor copy not implemented (deferred).

## 8. Design constraints to preserve

- **Fail-closed everywhere**: unsupported op/width/saturating/mode combos
  are rejected with a reason, never silently approximated. Atomic path:
  add/sub/xor only, 64-bit, non-saturating. Staged: `row_width=1`,
  add/sub/xor. Overwrite is never atomic/staged.
- **Exact oracles**: PTX reproduces `work()` bit-for-bit; tests compare
  against `sl_apply_op` / sequential / CPU-tree oracles exactly (memcmp
  for FP). No tolerance-based GPU checks.
- Delta semantics mirror `sl_iteration_delta` / `sl_pick_delta` and
  `sl_apply_op` in `semantic_leases.hpp` — keep CPU, Metal, NVPTX in sync.
- Graph cache keys must include every launch-determining input (pointers
  + all scalar params incl. new delta/op/mask fields).
- Safety posture: bounds/span checks are authorization checks — a
  destination outside the authorized span must fail the submission.

## 9. Baseline references

- `FEATURE_LIST.md` — roadmap F1–F7 with acceptance criteria (Mac baseline
  Stages 0–17) — continue from here after the transplant commit.
- `BUGS.md` is `compiler/BUGS.md` (also `export_latest/BUGS.md`).
- Deferred items with designs recorded: TMA bulk-tensor path, host launch
  plumbing from MLIR, FP on the staged path, sm_80 hardware validation.

## Post-transfer update (2026-12-12, host-side merge DONE, Docker pending)

The Mac bundle in `Transfer from macOS 121226/pc_transfer/` has been
merged host-side (see `MERGE_PLAN.md` for per-file decisions):

- Share-file diffs analyzed: 112 identical / 22 differing. All differing
  sources are PC supersets (NVPTX additions only) **except**
  `scripts/energy_check.sh` and `scripts/verify_linux_vm.sh`, which took
  the newer Mac versions (already applied in the working tree).
- PLAN/THEORY proposal docs + `AGENT_MESSAGE.md`/`MANIFEST.md` copied to
  the root; `.github/workflows/ci.yml` added at root (`full-tests.yml` kept).
- `HANDOFF.md` manually merged: Mac proposal inventory (GUARD,
  INTEGRATION_PLANS, PLAN_E–O, FOCUS_B_D, THEORY_*) inserted into
  Remaining/future work, stale "delta transplant pending" sentence fixed,
  transfer verification bullet added. PC bullets preserved.
- Stale Mach-O artifacts cleaned from the tree (~40 MB freed).
- `export_latest/` re-synced (incl. the MLIR-20 pass fix) and
  `export_latest.zip` regenerated host-side: 179 entries, sha256 in
  `export_latest.zip.sha256`. **Fresh-extract verify still pending**
  (needs a container build).
- Bundle trap: `pc_transfer/mlir/build/` contains a Mach-O
  `semantic-leases-opt` — never copy it into a Linux tree (excluded here).

Still Docker-gated, in order: relaunch Docker Desktop → recreate `sl-pc`
from `semantic-leases-dev` → rebuild gates (CPU gate, plugin tests,
MLIR 18 + 20 suites incl. gpu_lowering_check, `--nvptx-tests` 54 checks
in `sl-gpu`) → fresh-extract zip verify → WSL/MSYS2 gates → commit.
Docker was DOWN at last check (restart cancelled on server restart);
`C:` free ≈9.5 GB — watch it.

## Second-transfer update (2026-12-12 evening, `COmpiler export latest/`)

A newer Mac bundle (Focus-6: SEG-CERT fp_segment, DISTANCE
wavefront, write coverage, memory classes, density; Scaling
S0-S7; ~3k lines of Mac additions) has been merged host-side
per DECISION_LIST D1 -- see MERGE_PLAN.md 'Second merge' section
for the per-file decisions. Sentinel: fp_segment.cpp sha256
92a54813... (COPY_VERIFICATION.md). Export re-synced, zip
regenerated (214 entries, sha in sidecar). Build verification
is still pending: Docker Desktop daemon was not reachable at
last check; recreate sl-pc from semantic-leases-dev, then run
plugin build, compiler/MLIR suites, make gate, nvptx_tests.
Watch C: free space (~8-9 GB).

Native verification (2026-12-12 evening, no Docker): after fixing
the NVPTX FP backend to fail closed on certified plans
(capability overrides + plan guard in `submit_fp`), the merged
tree rebuilt cleanly under MSYS2/MinGW (`C:\Users\Karthi\sl-build-win`)
and passed `--executor-tests`, `--stage5-tests`, `--nvptx-tests`,
`--wavefront 4096`, `--adversarial-tests` natively.

Docker verification DONE (2026-12-12 evening): `sl-pc` gate green
(198 PASS), plugin + LLVM suite green, MLIR suite green on LLVM 18
**and** 20.1.8 (see HANDOFF bullet for the MLIR-20 fixes:
version-macro fallback, `convert-cf-to-llvm` in test pipelines,
lld/libc++ link, truncated-binaries repair), `--nvptx-tests` 54/54
in `sl-gpu`, fresh-extract zip verify PASSED in clean `sl-fresh`.
Remaining: WSL2-native gate (optional), final commit.

Hosted CI: GREEN (2026-12-13, `cb44a56`) -- both workflows pass,
macOS job included (Metal shader strict-SDK fixes + ASan
container annotator + Makefile sanitize TU fix). P7's hosted-CI
execution proof is satisfied; remaining M1 polish is packaging
(Homebrew/notarization decision).

GitHub (2026-12-12): pushed to
https://github.com/Karthi5672001/Compiler-Parallelism-Experimentation
(origin/main, force-with-lease; previous remote main held only
v5-v10 checkpoints, preserved into this history as `checkpoints/`).
CI workflows (`.github/workflows/ci.yml` macOS+Linux and
`full-tests.yml`) trigger on push; unauthenticated API check was
403, so confirm run status in the Actions tab.
