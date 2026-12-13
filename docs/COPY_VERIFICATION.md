# Copy Verification — read this first (for the PC agent)

## Why you see "no changes"

There is **no git repository** in this project (checked: no
`.git` in the workspace root or in this bundle). All work is
plain working-tree files. `git status` / `git diff` will always
show nothing — that does **not** mean the copy failed.

## What this bundle is

`pc_transfer/` is a **complete, self-contained copy of the
current Mac compiler tree** (202 files, ~2.2 MB, sources + docs
only, no build artifacts), assembled 2026-12-12. It is a
*staging* directory: its contents must be **merged over the
workspace root** (`C:\Users\Karthi\Compiler work`), preserving
the PC-only files listed in `AGENT_MESSAGE.md`. Merely placing
`pc_transfer/` alongside the existing tree changes nothing at
the root — that is the most likely reason you see no changes.

## Step 1 — verify the copy landed (sentinel hashes)

From the workspace root, after copying this bundle in
(PowerShell):

```powershell
Get-FileHash pc_transfer\semantic-leases-v5_16\src\fp_segment.cpp
Get-FileHash pc_transfer\DECISION_LIST.md
Get-FileHash pc_transfer\semantic-leases-v5_16\include\semantic_leases.hpp
```

Expected SHA-256 (Mac-side, from this bundle):

```
fp_segment.cpp        92a54813a7c674ca494874ef43bcefc94cddfa3f99caf255a228175699289b58
DECISION_LIST.md      7abd202d2d2141b370bb5baaac3dd0e2ad029eafcb3922ebd17c8a8ce1f3bebf
AGENT_MESSAGE.md      dbad3daeb42c840a2b9a9402bef416ad13f80088f31a46efd4b335e89aeaa139
wavefront_dynflat.cpp f75c1d1c4d3822bad9b8cf06897e041d671442e1331b0519d6fd7874e9289818
package_release.sh    77230e252daaefad00b657d4746461e617785140d533169b1711233f90e1aaaf
semantic_leases.hpp   eff8a4656aefe22463bf0b62a56e9f5c35158b4aef9740579f3446d9cce4e55a
indirect_update_pass  2c1029594937ab09319cfddc34c17f1a94da65d871b601ad20b298887c3d97e6
SemanticLeasesPass    3df7596d35d5584226f95406961bd3c192d461207f58e1fcb8647df70bc12c01
```

Sentinel files that **only exist in this bundle** (existence
alone proves the copy landed):
`semantic-leases-v5_16/src/fp_segment.cpp`,
`DECISION_LIST.md`, `AGENT_MESSAGE.md`, `COPY_VERIFICATION.md`
(this file), `docs/features/01..13_*.md`,
`compiler/tests/positive/wavefront_dynflat.cpp`,
`scripts/package_release.sh`, `scripts/o2_parity.sh`.

If a sentinel is missing, the copy did not complete or went to
the wrong destination — redo the copy before anything else.

## Step 2 — merge over the workspace root

Copy the *contents* of `pc_transfer/` over
`C:\Users\Karthi\Compiler work\`, **preserving PC-only files**
(`src/nvptx_backend.cpp`, `src/nvptx_tests.cpp`,
`NEXT_AGENT_HANDOFF.md`, `session_id.txt`,
`mlir/tests/gpu_*`, `scripts/docker/Dockerfile.dev`) and PC
edits to shared files (NVPTX registration, `-ldl`, CLI flags).
Full rules: `AGENT_MESSAGE.md` + `DECISION_LIST.md` (D1).

## Step 3 — prove the merge (do not trust timestamps)

```bash
# sentinel at the ROOT (merged) location must now hash-match:
sha256sum semantic-leases-v5_16/src/fp_segment.cpp
# expect 92a54813a7c674ca494874ef43bcefc94cddfa3f99caf255a228175699289b58
ls semantic-leases-v5_16/src/nvptx_backend.cpp   # PC-only: must still exist
```

(PowerShell: `Get-FileHash semantic-leases-v5_16\src\fp_segment.cpp`.)

## Step 4 — build and gate

```bash
bash scripts/build_llvm_plugin.sh
make -C semantic-leases-v5_16 gate      # ALL suites PASS, Result correct: YES
bash compiler/tests/run_tests.sh # ALL LLVM PASS TESTS PASSED
bash mlir/tests/run_tests.sh            # ALL MLIR PASS TESTS PASSED
```

Then follow `DECISION_LIST.md` (D3–D10) for NVPTX triage,
determinism measurement, and parity criteria. If a sentinel
hash above matches but the build fails, that's a real PC-side
issue (toolchain/paths) — debug from the build log, don't
re-copy.
