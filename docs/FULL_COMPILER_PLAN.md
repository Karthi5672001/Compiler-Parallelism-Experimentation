# Full Compiler Implementation Plan

Status: plan drafted 2026-12-12, after the Mac Focus-6/Scaling transfer
merge and Docker/Native verification. Baseline truth: `SCALING_PLAN.md`
(phases S0–S8), `DECISION_LIST.md` (rules R1–R6, decisions D1–D10),
`HANDOFF.md` (verification record), `FEATURE_SUMMARY.md` (what exists).

## 0. Definition of "full compiler" for this project

A drop-in compiler driver (`semantic-leases-clang`) that compiles
ordinary C/C++ (and MLIR) programs such that:

1. Recognised regions (indirect updates, wavefront, certified FP,
   coverage/memory-class claims) execute under runtime-verified
   leases with the same semantics as an unannotated build.
2. Everything else compiles and runs **exactly** as with plain
   Clang — the pass is annotation-only; a wrong static claim can
   only cost performance, never correctness (inspector →
   certificate → independent validator → plan → lease → executor).
3. Distribution is a single install (driver + plugin + runtime +
   docs) usable on macOS, Linux x86_64, Linux ARM64, WSL2, with
   hosted CI green.

Non-goals: replacing Clang's frontend/codegen, weakening the
validator for speed, ML-gated legality (ML branch stays shadow-only
until its gate passes), hardware claims without hardware (gem5 first).

## 1. Architecture (locked)

```
C/C++ ──clang──► LLVM IR ──► semantic-leases pass ──► contracts (sidecar
MLIR  ──mlir-opt──► MLIR ──► semantic-leases pass ──► + embedded SEML)
                              │
                    LLVM codegen (native / NVPTX PTX / Mach-O / ELF)
                              │
        binary + libsemantic_leases runtime (contract load, verify,
        lease, execute on CPU / near-memory model / Metal / NVPTX)
```

- LLVM IR is the single intermediary; MLIR is an alternate frontend.
- The driver (multi-TU v2, `scripts/semantic-leases-clang.sh`) is the
  product surface; the plugin remains usable standalone for tests.
- Runtime negotiation: `schemaVersion` mismatch ⇒ legacy sequential
  execution, never failure (S2, done). Signing: `kid`-scoped keys,
  unknown kid fails closed (S6, done).

## 2. Phases

Ordering respects dependencies; Mac (M) and PC (P) workstreams run
in parallel where independent. Every phase ends at its gate —
no gate, no next phase (DECISION_LIST R4).

### P0 — Baseline freeze (mostly done; close out)
- [x] ABI/format freeze policy (S2): schemaVersion negotiation +
      compatibility tests in stage5.
- [ ] Document the freeze in a `COMPILER_ABI.md` (C ABI v1 additive-only
      rule, cert version bump rules: append-only fields, validator
      accepts current + previous major).
- Gate: compatibility tests green both directions (old contract →
  new runtime, new contract → previous runtime checkout).

### P1 — Driver productization (S1/S7 remainder)
Tasks:
- Driver UX parity: `--help`, depfiles (`-MD`/`-MMD`), response files,
  `-o` for exe + shared lib, sysroot/target forwarding, `-I`/`-D`
  separate-form forwarding (done in v2) locked by tests.
- `demo/multi_tu` promoted to a release smoke test in CI.
- Release packaging: `scripts/package_release.sh` tarball+checksums+
  fresh-extract verify (done, run-verified 2026-12-12) → Homebrew
  formula draft at `Formula/semantic-leases.rb` (source build;
  decision recorded 2026-12-12: source-only distribution, no
  notarization until binary distribution is explicitly decided;
  formula sha256/URL to be refreshed when the release asset is
  uploaded) and tarball install docs (Linux/WSL2).
- Gate: fresh-machine install from artefacts only; 3-TU certified
  demo builds and runs; single-TU path regression green.

### P2 — Pipeline integration hardening (S0 remainder)
Tasks:
- Dedup regions by (function, contract hash) under unrolling —
  currently `-O2` duplicates regions x2–x9 (documented).
- Wavefront at `-O2`: **measured 2026-12-12** — a PipelineStartEP
  wavefront-only instance finds 0 regions on pre-mem2reg IR
  (allocas break the affine analysis, LLVM 18), so detection
  remained standalone-mode only (`-passes=indirect-update` on
  `-O0` IR), documented in the pass registration comment.
  **DONE 2026-12-13** (superseding the standalone-only note above): recognizers hardened for promoted IR (PHI IVs incl. multi-IV candidate trials, GEP-chain accumulation, shl/or-disjoint decomposition, symbolic multipliers, PHI latch bound-peel); in-pipeline emission moved to PipelineStartEP. Verified in `default<O2>` and on scalar `-O2` IR; gates `check_wavefront_o2[_scalar]`. Original note: revisit only with a post-unroll shape recognizer (new matcher,
  not an EP move).
- Lock `-O2` parity corpus (`compiler/tests/o2/`, `o2_parity.sh`)
  into both CI jobs; ≥90% of `-O0` positive corpus recognised at
  `-O2`, per-case diffs documented.
- Gate: parity script green in CI on LLVM 18 (Linux) and current
  Homebrew LLVM (macOS); no silent corpus shrinkage.

### P3 — Coverage expansion (S4, corpus-gated per family)
Order by prevalence × evidence tractability:
1. FP recognition generality. Status 2026-12-13: FAdd RMW at
   float/double with array and constant deltas recognised
   exactly (corpora `fp_indirect_add`, `fp_gather_double`,
   `fp_const` — FP constant encoded as IEEE bits in the integer
   delta constant, recovered by the runtime parser). Measured
   and refused as not exactly representable: FP work-shaped
   deltas (`fp_work`, runtime work delta is integer bits),
   cast gathers int<->fp (`fp_mixed_in/out`, no delta-cast
   schema field), FP subtraction/multiplication/overwrite
   (`fp_sub/mul/overwrite`, no certified segment semantics;
   schema reduction enum has no multiplication). MLIR-side FP
   recognition added 2026-12-13 (scf/affine loops and
   `linalg.generic` bodies; corpora `fp_gather`, `fp_const`,
   `fp_gather_f32`, negatives `fp_work`, `fp_sub`; LLVM 18 + 20
   suites green).
2. Stencil generality: distance vectors beyond ±1 cells (general
   affine offsets), flattened-dynamic width (runtime sqrt inference
   exists for nested-GEP form). Status 2026-12-13: 1-D uniform-
   stride, 2-D strided-column, flattened-dynamic, and wide-residual
   recognition done (corpora `wavefront_strided1d/2d`,
   `wavefront_dynflat`, `wavefront_wide2d`, `wavefront_huge2d`,
   `wavefront_dyn_huge`): rows to ±32 unconditionally, columns
   beyond ±8 only with a no-wrap margin proof (constant-width
   path). Dynamic-path column widening **DONE 2026-12-13** (flat
   form): negative offsets to ±32 with multiplier==bound +
   constant-start margin proof; positive offsets to +32 only
   with bound slack C ≥ k1 **and** an anti-diagonally earlier
   read (the detector's dependence check refuses e.g. `(i-1,
   j+12)` regardless of margin). Corpora `wavefront_dyn_wide`,
   `wavefront_dyn_widepos` + negatives `*_nomargin`, `*_dep`.
3. MLIR linalg/tensor patterns. Status 2026-12-13: single-iterator
   parallel `linalg.generic` recognizer done (`linalg_indirect.mlir`,
   LLVM 18 + 20 green); tensor extract/insert recognizer done
   (scf.for iter_args RMW, int + FP32; corpora `tensor_indirect`,
   `tensor_fp`, `tensor_direct` refusal; LLVM 18 verified,
   LLVM 20 via hosted CI). Broader tensor patterns (linalg bodies
   over tensors, ranked multi-dim) **DONE 2026-12-13 (scoped):**
   multi-insert `scf.for` loops now emit one region per distinct
   output container (`tensor_multi`, regions=2; same-container
   secondaries stay first-only); ranked/multi-index destinations
   are now explicitly refused in both matchers
   (`tensor_2d_negative` — previously emitted a wrong-model
   flat-stream region; schema has no row-offset binding);
   linalg tensor-body RMW assessed and refused (parallel-op
   semantics exclude shared-tensor writes; the certifiable
   scatter form is `scf.for`; locked in by
   `linalg_tensor_negative.mlir`, regions=0 on a parseable
   generic). **Schema v2 ranked destinations DONE 2026-12-13:**
   additive `row_stride_elems` (flat = row·stride + idx,
   row = iter/trip) with MLIR emission for static dim-1 +
   known trip (`tensor_2d`) and runtime materialisation in
   pipeline/executor/inspector cores (alias verdict preserved
   on the caller's buffer); dynamic-shape ranked stays refused
   (`tensor_2d_dynamic_negative`).
4. Container-indirect forms — only where evidence can be exact.
   Status 2026-12-13: assessed; field/member-array/vector forms
   stay refused (no schema base-offset binding; negative corpus
   `container_*`), and one false container-naming emission fixed
   via `baseChainIsExact`. **Schema v2 base offsets DONE
   2026-12-13:** `containerBaseInfo` resolves (root, byte
   offset, known extent) through struct-GEP/pointer-field
   chains; member arrays emit with proved-disjoint extents
   (`container_member_array`), distinct pointer fields emit
   with required alias (`container_two_fields`); same-root
   pointer fields (`container_field_ptr`, pointers may alias)
   and `-O0` vector-op calls (`container_vector_op`) stay
   refused with precise reasons.
Per family: corpus first (positive + negative + `-O2` parity),
then recognizer, then runtime smoke. Exit gate per family: corpus
green, zero new false-positive emissions, runtime disproof rate
measured and reported.

### P4 — Overhead reduction (S3 remainder)
Current measured tax: ~10% validation, ~3–4% end-to-end (M4).
Tasks:
- Fuse validator re-derivation where structures allow (bounds +
  span + distinct + coverage already share scans; distance/FP
  remainders targeted).
- Adaptive inspector budgets by window size/measured benefit;
  sampled evidence as small-window default if the tax gate demands.
- `--coverage-report` published per corpus workload (exists).
- Gate: ≤2% end-to-end overhead vs plain `-O2` execution at
  window 4096 on gate workloads, on both M4 and x86_64; if missed,
  ship with the measured tax documented (no silent weakening).
- Status 2026-12-13 (measured, `SL_PROFILE` timers; supersedes
  the earlier slice-copy/lease attribution, which direct
  measurement refuted — leases cost 0.04 ms and the CPU path
  has no per-batch slice copies): benefit demo (2M iters,
  8 threads) prep ≈9.5 ms (C-API copies/first-touch faults),
  evidence 4.7 ms, validation 2.1 ms, scheduling 0.3 ms,
  backend apply 10.1 ms (scatter-latency bound). Gate workload
  inspection was dominated by per-window sector-bitmap
  allocation churn (mmap/munmap serialising across threads);
  thread-local buffer reuse + conditional sector work cut
  evidence+validation 15.86 ms → ~3.5 ms median (results
  identical, gate green; sparse-sector variant measured and
  reverted). Gate verdict: met at the gate workload on x86_64
  (total below plain sequential); still missed at
  benefit-demo scale — shipped with measured tax documented
  (PERFORMANCE_ANALYSIS §4). NVPTX managed-memory migration
  (~250 ms, driver 621.40) remains environmental.
- Status 2026-12-13 (P4 reassessment, WSL2 benefit demo via
  driver + `SL_PROFILE`): naive 27.78 ms vs leased 40.31 ms.
  Breakdown: prep 9.54 ms, evidence 6.05 ms, validation 1.30 ms,
  scheduling 0.36 ms, backend apply 17.96 ms (scatter latency),
  leases 0.04 ms. Validator fusion could recover at most ~1 ms
  of 40 — it is not the bottleneck; C-API prep (copies +
  first-touch) and evidence dominate the tax, both already
  measured/documented. No further P4 code change: closing the
  benefit-scale gap needs a zero-copy C-API redesign, judged
  out of proportion; gate disposition stands (met at gate
  workload x86_64, documented tax elsewhere).
- **Zero-copy span path DONE 2026-12-13** (superseding the
  "out of proportion" note): pipeline/evidence/executor cores
  are span-based (`const int*` + sizes) with vector wrappers
  preserving public APIs; the C API now validates and executes
  directly on caller buffers (no index copy, no internal
  output allocation/copy-back; legacy zero-init memset
  in place), plus additive `sl_run_workload_inplace`
  (caller-initial-values semantics, no memset). Measured
  prep (showcase, WSL2): legacy 6–15 ms warm variance vs
  inplace ~5 ms stable (scan-only); pipeline dominates
  thereafter. Suites green incl. NVPTX span requests.

### P5 — GPU completion (PC-led; Mac findings as constraints)
- SEG-CERT plan kernels on NVPTX: **DONE 2026-12-13**
  (`sl_fp_seg_plan` PTX kernel: Sequential/Tree/Partial4/
  Neumaier/Fp64Accum, thread-per-segment, CPU-identical
  association; caller deltas honoured). The fail-closed stub is
  replaced by real execution.
- Determinism measurement per DECISION_LIST D4: **done** —
  `fp_bitwise_deterministic=true` claimed on memcmp evidence
  (`test_fp_plan_nvptx`: certified + deterministic variants
  bitwise-equal to CPU backend, Docker/WSL2/Windows 61 checks).
- MLIR host-launch plumbing (optional; executor embedded-PTX path
  already covers execution): `gpu.module` → cubin needs ptxas —
  prefer the driver-API JIT path already in the NVPTX backend.
  **DONE 2026-12-13 (scoped):** with
  `SEMANTIC_LEASES_MLIR_GPU_LAUNCH=1` the pass outlines
  recognised plain memref loops into inline `gpu.launch` form
  (grid from the known trip count, cloned body under a bounds
  if); `gpu_lowering_check.sh` proof 3 verifies the emitted
  launch outlines and lowers to a PTX `.entry`. Cubin
  production for the executor backend **DONE 2026-12-13**:
  `nvptx_load_module` assembles device-arch cubins via ptxas
  when `SL_PTXAS` is set (PTX JIT fallback otherwise; verified
  on RTX 5090 in both modes). MLIR `gpu-module-to-binary`
  cubin emission remains future work.
- TMA bulk-tensor copies: only if a 2-D workload shows the managed
  path is the bottleneck (encode verified, copy deferred).
  **Probed 2026-12-13:** `cuTensorMapEncodeTiled` resolves on
  this driver (621.40) and a 2-D UINT64 tensormap encodes
  successfully (NVPTX suite check `tma=yes`).
  **Data path DONE 2026-12-13 (probe-proven):**
  `sl_tma_tile_copy` copies global->shared->global via
  cp.async.bulk.tensor + mbarrier, oracle-verified
  (`nvptx_tma_tile_copy_probe`). Findings: tensormaps must be
  staged in global memory on this driver (parameter-carried
  tensormaps fault illegal-instruction); box inner dim <= 256;
  ISA >= 8.6; sm_90a PTX retargeted to sm_120a on CC >= 10.
  Wiring into the staged backend awaits a shape-bearing
  request (staged requests are flat spans).
- Gate: `nvptx_tests` green in Docker + WSL2 + native Windows;
  no determinism claim without memcmp numbers in HANDOFF.

### P6 — Trust & evidence hardening (S6 done; S8 remainder)
- Threat-model document: **DONE 2026-12-13**
  (`docs/THREAT_MODEL.md`: forged contract ⇒ degrade to sequential
  only; T1–T12 mitigations with enforcement points; key custody
  via env-only per-`kid` keys, never committed).
- Mechanised executor semantics (Coq/Lean/CBMC harness on the
  lease lifecycle) before safety claims beyond testing. Scoping
  done 2026-12-13 (`docs/plans/MECHANISATION_SCOPING.md`):
  current exhaustive C++ models inventoried (692-state FSM,
  144-state lifecycle, 9-state deadline/cancel, 864-case plan
  cross-check — all weakened variants rejected); WP0 done
  (formal model wired into `make gate` + CTest); WP1 **DONE
  2026-12-13** (lifecycle audit: real `LeaseManager` driven over
  30,940 op sequences / 121,186 steps vs the model under an
  explicit projection, 0 mismatches after adjudicating four
  model-completeness transitions) → WP2+WP3 **DONE 2026-12-13**
  (single-source spec in `scripts/mechanisation/` BFS-asserts
  counts vs the C++ models and generates the C FSM; CBMC 5.95.1
  verifies real lifecycle invariants and refutes the weakened
  model; per-push `mechanisation` CI job) → WP4 **DONE
  2026-12-13** (Coq delta-equivalence: order-independence,
  grouped≡sequential, distinct-batch≡simultaneous, mod-2^64
  corollary; axiom-free, gated in the same CI job).
- Mutation fuzz at 10^6 tier nightly: **DONE 2026-12-13**
  (`.github/workflows/nightly-mutation.yml`, daily 03:17 UTC +
  manual dispatch with trial override; deterministic seed;
  1e6 trials ≈3.4 s locally, 0 accepted; per-commit gate still
  runs 5k via `CERT_MUTATION_TRIALS` default).
- Gate: proof/checker artifacts in repo + CI runs the checker.

### P7 — Platform completion (S5 remainder)
- Hosted CI execution proof: both workflows (`ci.yml`,
  `full-tests.yml`) green on GitHub (macOS + Linux x86_64;
  ARM64 Linux via VM script in release tier).
- Native x86_64 numbers recorded per release (this PC: Docker +
  WSL2 + MSYS2) alongside M4 numbers — never conflated.
- Gate: hosted CI green; HANDOFF records per-platform results
  separately (R3).

### P8 — Hardware studies (gem5; gates Plans H/K/O claims)
- Phase-0 oracle-headroom studies for constraint binaries (H),
  predictor seeding (K), reuse lifetime (O) in gem5.
- Only after a Phase-0 headroom pass does any hardware-facing
  implementation start. Software-only work (advisory classes,
  policy models) proceeds without gem5.

## 3. Sequencing & milestones

| Milestone | Contents | Depends on | Rough effort |
|---|---|---|---|
| M1 "Usable compiler" | P0 docs, P1 packaging, P7 CI green | — | 1–2 weeks |
| M2 "Pipeline-true" | P2 dedup + wavefront-at-O2 decision, parity in CI | M1 | 2–3 weeks |
| M3 "GPU-complete" | P5 NVPTX plan kernels + determinism evidence | M1 | 2–4 weeks (PC) |
| M4 "Coverage+" | P3 families in order, P4 overhead gate | M2 | ongoing, per family |
| M5 "Evidence-grade" | P6 mechanisation + 10^6 mutation, P8 gem5 Phase-0s | M2 | research-paced |

Parallel tracks: Mac continues S4/S8 research items; PC owns
P5/P7-x86 evidence. Shared-file rule stays D1 (Mac wins shared
code, PC additions kept) with merges at each milestone.

## 4. Risks & kill criteria

- **-O2 recognition collapse** (P2): if parity <50% after placement
  experiments, move recognition earlier and re-recognize after
  vectorization; if still failing, ship pipeline-mode for the
  indirect family only and document wavefront as standalone-only.
- **Validation tax stubborn** (P4): if ≤2% gate missed after fusion,
  ship documented tax + sampled-evidence default at small windows;
  do not weaken the validator (R1).
- **NVPTX plan-kernel effort** (P5): if Partial4/Neumaier PTX kernels
  balloon, ship Tree-only certified mode (still bound-certified via
  the tree bound) and keep fail-closed for other modes.
- **Coverage stays synthetic** (P3): corpus must include patterns
  from real-code shapes (CSR/graph/embedding kernels), not only
  invented patterns; disproof rates published per family.
- **Key custody accidents**: keys only via env/secret stores;
  pre-push secret scan in CI (grep for key material) as a tripwire.

## 5. What "done" looks like

Per DECISION_LIST D10, extended for the compiler goal: plugin +
driver build on LLVM 18/20/current; `make gate`, compiler suites,
MLIR suites (18 + current), equivalence + end-to-end green in one
top-level run; `nvptx_tests` green on hardware; hosted CI green on
macOS + Linux; fresh-extract verify from release artefacts only;
per-platform performance recorded in README/HANDOFF with raw
numbers. Anything short of that is "parity in progress" — say so.
