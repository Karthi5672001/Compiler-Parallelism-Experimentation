# Decision List for the Incoming Agent/Model (PC takeover)

Purpose: let the agent decide autonomously with full context.
Read `AGENT_MESSAGE.md` first (what's missing and why), then this
file. Defaults below are pre-approved by the Mac side; deviate
only when the stated criterion is met, and record deviations in
`HANDOFF.md`.

## 0. Context in 30 lines

- Project: Semantic Leases — a compiler/runtime that converts
  static-analysis facts into **runtime-verified execution
  permissions** (leases) for indirect/loop regions on CPU,
  near-memory model, Metal (Mac), and NVPTX (PC, your side).
- Separations that never merge: legality ≠ eligibility ≠
  profitability ≠ mechanism. Cost model never grants permission.
- Safety invariant: a wrong compiler claim costs performance,
  never correctness (inspector → certificate → independent
  validator → plan → lease → completion-gated executor).
- Mac state: Stage 17 + Focus-6 complete; scaling S0–S4,S6,S7
  done; S5 (this PC merge) and S8 (evidence hardening) remain.
- Verified on Mac: `make gate` green, LLVM+MLIR suites green,
  Linux VM (ARM64/LLVM18) green on final export.
- Your machine adds: NVIDIA GPU + CUDA toolkit, x86_64 Linux/
  WSL2. The NVPTX backend/tests exist **only on your tree**
  (see AGENT_MESSAGE.md) — preserve them.
- Known findings to respect: Metal compiler reassociates FP
  adds (deterministic FP contracts fail closed there — measure
  NVPTX separately, don't assume); certv3 substrate tax ≈10%
  validation (~3–4% e2e) is accepted, don't "fix" by weakening
  the validator; STREAMPAIR prefetching is closed (1.06×).

## 1. Standing decision rules

R1. **Fail-closed wins ties.** If a choice trades safety for
    speed, choose safety and record the lost performance.
R2. **Mac sources win shared files; PC additions are kept.**
    Diff first; never overwrite NVPTX registrations/`-ldl`.
R3. **Measure before claiming.** No GPU/x86/CI claim without a
    run on that hardware in this session. Log raw outputs.
R4. **Gates over opinions.** `make gate` + relevant suite must
    pass before any merge is called done.
R5. **Document negatives.** Failed experiments stay recorded
    (precedent: speculation, STREAMPAIR, ML branch).
R6. **No silent scope growth.** Deferred items (PLAN_*.md
    roadmaps) need their gate criteria met to start.

## 2. Decisions

### D1. Merge conflicts in shared files
Options: (a) take bundle version wholesale; (b) take PC version;
(c) three-way merge. **Default: (c) with rule R2** (PC additions
kept: NVPTX sources in Makefile/CMake, `-ldl`, NVPTX flags in
`main.cpp`, header decls; Mac additions win elsewhere).
Criterion: if a hunk touches both NVPTX registration and Mac
logic in the same lines, keep both behaviours behind the
existing `#if`/runtime checks; escalate only if they truly
conflict semantically.

### D2. LLVM version mismatch (18 vs 20 vs 23)
The EP-callback registration is version-conditional in the pass
source — **keep both branches**. Criterion: if the plugin fails
to build, fix the branch for your version; never delete the
other branch (Mac/VM both must keep building). Verify with
`bash scripts/build_llvm_plugin.sh` + `compiler/tests/run_tests.sh`.

### D3. NVPTX build/test failures
Triage in order: (1) missing `-ldl`/CUDA lib path → fix build;
(2) PTX target/arch mismatch → pass correct `-arch` from
`nvidia-smi`; (3) test failures → first check whether the same
test passes on CPU path (shared harness bug) vs NVPTX-only
(kernel bug). **Default: fix (1)/(2) freely; for (3) NVPTX-only
failures, fix if localised (<1 day), else record + continue —
do not weaken shared tests to make NVPTX green.**

### D4. FP determinism claims on NVPTX
Measure first: run the metal_tests analogue (exists as
`nvptx_tests` FP cases). **Default: claim bitwise determinism
only if tests pass memcmp CPU≡NVPTX; otherwise set the
backend's `fp_bitwise_deterministic()` false** (same pattern as
Metal override) and keep bound-certified execution. Never
assert determinism from documentation.

### D5. Test failure triage (any suite)
- Correctness failure (wrong results, validator accepts forged
  cert, lease completes without completion): **stop, fix,
  escalate in HANDOFF** — these block everything.
- Perf-only failure: record numbers; block only if >10%
  regression on gate workloads vs Mac numbers in
  `PERFORMANCE_ANALYSIS.md` §3 (same machine class caveat:
  x86≠ARM, compare within-PC before/after only).
- Environment failure (missing tool/lib): fix environment,
  don't touch tests.

### D6. Feature defaults on PC
Wavefront/density/FP-certified stay opt-in (contract-driven),
exactly as Mac. **Default: do not change defaults.** Criteria
to revisit: a PC workload where default-on is measured ≥1.3×
with correctness gates green — then propose, don't just flip.

### D7. Signing/keys on PC
Env vars: `SEMANTIC_LEASES_CONTRACT_KEY` (legacy/default kid),
`SEMANTIC_LEASES_CONTRACT_KID`, `SEMANTIC_LEASES_CONTRACT_KEY_<kid>`.
**Default: provision a PC kid** (e.g. `pc2026`) with its own key;
unknown-kid documents must fail closed (already enforced).
Never commit keys to the tree.

### D8. Export resync and zip
After merge: rebuild `export_latest/` from the merged tree
(`compiler/`→`llvm/` layout), regenerate zip + `.sha256`,
fresh-extract verify (`scripts/package_release.sh` does most).
**Default: do this only after D3/D5 gates pass on PC.**

### D9. Next feature order (after PC parity)
From `SCALING_PLAN.md` S8 + parked plans, recommended order:
(1) hosted-CI execution proof, (2) ML feature-v3 spike
(branch exists on Mac side; request its resurrection if wanted),
(3) E executor-in-main-path measurement decision,
(4) gem5 studies if tooling appears. **Default: stop after
parity + CI unless explicitly tasked further** — research
items need their gates, not enthusiasm.

### D10. When is PC parity "done"?
All of: bundle merged preserving PC-only files; plugin builds
on PC LLVM; `make gate` green; `nvptx_tests` green on hardware;
Linux/WSL2 + (if available) native x86 numbers recorded in
HANDOFF; export resynced + verified. Anything short of that is
"parity in progress" — say so plainly.

## 3. Escalation (stop and ask/record for human)

- Any correctness-oracle failure that isn't immediately explained.
- A decision needing to weaken the validator/inspector or the
  fail-closed rules in R1.
- Signing/key custody changes (new root keys, sharing keys).
- Perf regression >10% on gate workloads with no local cause.
- Hardware behaviour contradicting documentation (record raw
  outputs either way; don't paper over).

## 4. Command cheat sheet (expected results on Mac reference)

```bash
bash scripts/build_llvm_plugin.sh        # plugin builds
make -C semantic-leases-v5_16 gate       # ALL ... PASSED, Result correct: YES
bash compiler/tests/run_tests.sh         # ALL LLVM PASS TESTS PASSED
bash mlir/tests/run_tests.sh             # ALL MLIR PASS TESTS PASSED
./semantic-leases-v5_16/contract_test --wavefront 4096
#   speedup≈2.1, correct=yes
./semantic-leases-v5_16/contract_test --fp-certified 1000000 contract_from_llvm.json
#   violations=0 everywhere
bash scripts/verify_linux_vm.sh          # LINUX VM VERIFICATION PASSED
make -C semantic-leases-v5_16 campaign   # 100k FP configs, 0 violations
```
