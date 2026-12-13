# Feature Summary — Semantic Leases Compiler (implemented features)

Status: mainline `semantic-leases-v5_16/` at Stage 17 plus the
Focus-6 passes of 2026-12-12. Each feature: what it does, how it is
implemented, contract/certificate surface, verification, measured
results, limitations, closest existing analogue. Test results
artifact: `RESULTS_2026-12-12.md`. This document describes what is
*implemented*, not proposals (Plans A–O in `PLAN_*.md`; parked
plans are marked "not implemented" where relevant).

---

## 1. Contract emission from unmodified C/C++ (LLVM + MLIR passes)

**What.** Two compiler passes recognise indirect-update loops
(`A[index[i]] += f(i)` and broadened variants) in ordinary
C/C++ — no source annotations — and emit a schema-v2 contract
document (`schema/semantic_requirements.schema.json`): memory
bounds/access mode, dependence (conflict-freedom preference,
reduction op, saturation, width, masking, delta kind),
numerical semantics, evidence budgets, scheduling policy.
Broadened recognition covers sub/xor/min/max/overwrite ops,
constant/array/work deltas, gather-add, masked loops, and
OpenMP-outlined loops.

**Implementation.** LLVM pass: `compiler/indirect_update_pass.cpp`
(walk stores, match RMW shapes, MemorySSA/SCEV/AA queries).
MLIR pass: `mlir/lib/SemanticLeasesPass.cpp` (`scf.for`/
`affine.for` over memrefs, alias range proofs). Output modes:
JSON sidecar, embedded ELF/Mach-O section records (legacy
loaders ignore them), and HMAC-SHA256 producer signing over the
canonical JSON when `SEMANTIC_LEASES_CONTRACT_KEY` is set at
compile time (verified against the runtime and an independent
Python HMAC).

**Closest analogue.** LLVM's LoopVectorize runtime alias checks —
but those are ephemeral in-binary guards for one transform,
whereas these contracts are standalone, signed, versioned
documents consumed by a general executor.

## 2. Runtime evidence (inspector)

**What.** Before any application work, a bounded evaluator scans
each window's index stream and records evidence: bounds
(min/max scan), distinctness (span bitmap or sort), alias
(index/output buffer overlap), footprint span. Budget
exhaustion yields `Unknown`, never a false disproof. Extensions
landed: sampled evidence (clean sample = `Unknown`, never
`Proved`), static-affine shortcut for caller-asserted direct
contracts (frontend emission for indirect patterns was reverted
as unsound — subscript scale proves load injectivity, not
destination distinctness), and (Focus-6) write-coverage and
wavefront-distance evidence computed in the same fused scan.

**Implementation.** `evaluate_window` /
`evaluate_wavefront_window` / `evaluate_region` in
`src/evidence.cpp`; witness digests bind evidence to the exact
input buffers (`witness_digest`, generation stamps).

**Closest analogue.** Inspector–executor sparse libraries
(Intel MKL inspector for SpMV) and the Sparse Polyhedral
Framework — but those inspect for *scheduling*, and their
inspectors are not independent validators with budgets and
fail-closed semantics.

## 3. Certificates and independent validation

**What.** Per-window certificates (bounds/distinct/alias
statuses, span, generations, claims, wire address of serialized
size) are re-derived by an independent validator using
deliberately different data structures (open addressing vs
bitmap/sort). Serialised-size mismatch, digest mismatch, forged
claims all reject. certv3 (Focus-6) adds coverage, distance,
and FP-certification fields with the same re-derivation
discipline; a forged coverage or level-count claim is rejected
by test.

**Implementation.** `serialize_certificate` /
`measure_certificate_bytes` / `validate_certificate` in
`src/evidence.cpp`; adversarial suite (`src/adversarial.cpp`,
27 checks) + fuzz campaign (`src/fuzz.cpp`).

## 4. Permission lattice, plans, and leases

**What.** Evidence maps to graded permissions
(`None < Sequential < Wavefront < Atomic < Reproducible <
ConflictFree`; wavefront incomparability with Atomic enforced
by an equality guard in plan verification, since the lattice is
a total order). Verified `ExecutionPlan`s bind certificate,
mode, permission and component (`verify_plan`). Leases are
scoped (Window/Invocation/Process), carry authorised actions
(Compute/StageData/Prefetch/OwnObject), support deadlines and
cancellation, and follow `Issued → Submitted → Completed/Failed`
— retirement is gated on *completion*, and failed asynchronous
work is never silently retried. The lifecycle has a mechanised
finite-state model (692 states, 0 violations; deadline/cancel
model: 9 states).

**Implementation.** `src/leases.cpp` (permission lattice,
parser, `LeaseManager`, `schedule_window`), `src/pipeline.cpp`.

**Closest analogue.** Nothing mainstream: capability/lease
systems exist in OS kernels, but no compiler runtime issues
per-window, evidence-bound, completion-gated execution leases.

## 5. Backend-independent executor

**What.** One executor drives CPU (persistent thread pool, NEON
kernels), a near-memory staging model, and — on Apple silicon —
Metal backends (conflict-free, integer atomics via 32-bit
atomic pairs because Apple GPUs reject 64-bit atomics, staged
dense+sparse, multi-queue pipelining, residency), with
cost-aware mechanism choice, online recalibration (EMA), and a
hybrid CPU+GPU split. The same leased windows execute on any
backend; plans are verified before submission.

**Implementation.** `ExecutionBackend` interface
(`semantic_leases.hpp`), `execute_region_v5` (`src/execution.cpp`),
`src/backends.cpp`, `src/metal_backend.mm`
(measured on Apple M4: conflict-free/atomic/staged/pipelined/
residency all oracle-verified).

**Closest analogue.** OpenMP runtimes and GPU offload stacks —
but neither carries per-window verified permissions or
completion-gated lease retirement across heterogeneous backends.

## 6. Speculation, caching, and scheduling aids

- **LRPD-style speculative segments** for sequentially-scheduled
  windows (pre-validated distinct-prefix commit; correct,
  measured slower on M4 — documented negative result).
- **RegionCache**: certified schedules reused across invocations
  (~33% faster repeats at N=200k); keyed by generation stamps.
- **Reorder/guided hints**, prefetch and own-object actions
  threaded end-to-end (CPU prefetch, near-memory serial-dense).
- **Inspector–executor baseline** mode for comparison.

## 7. SEG-CERT: error-certified scattered FP reduction (Plan D, Phases 1–5)

**What.** For `out[idx[i]] += delta[i]` in float, the contract
states an error tolerance (`error_tolerance_rel`,
`error_tolerance_abs_ulps`). The executor builds a one-sort
**segment plan** (`src/fp_segment.cpp`): per-destination segments
with scale `S`, compensated-fp64 exact estimates, and the
cheapest mode (Partial4 → Fp64Accum → Neumaier ladder, filtered
by backend capability) whose Higham-γ bound meets the contract.
Plans are deep-validated before any lease; unmeetable tolerances
fail closed with no work started.

**Measured.** 400-config randomized harness: 0 bound violations
(vs double-double oracle). `--fp-certified` at N=1M: adaptive
≈2.5 ms vs legacy-tree submit ≈69 ms (plan build excluded);
promotion ≤25% at rel_tol=1e-4, exceeded at 1e-5 (26% uniform,
44% zipf) — recorded, not tuned away. **Finding:** Apple's
Metal compiler reassociates FP adds (Partial4 *and* Neumaier
regroup despite volatile/barrier/two-kernel attempts), so
cross-device bitwise determinism is unattainable there:
deterministic contracts fail closed on Metal; certified Metal
execution is bound-compliant vs oracle (tested). Legacy
null-plan path remains bitwise-identical everywhere.

**Closest analogue.** ReproBLAS/CUB reproducible reductions
(dense only, uniform policy) and FPTuner/Chassis (static,
expression-level) — none combines scattered patterns, runtime
conditioning evidence, per-segment adaptivity, and certificates.

## 8. DISTANCE: verified wavefront execution (Plan B, Phases 1–2 lite/full)

**What.** Loop-carried loops (DP, Gauss–Seidel, blocked
recurrences) execute in anti-diagonal levels: sequential across
levels, parallel within. The contract claims distance structure;
`evaluate_wavefront_window` verifies intra-level distinctness
and level arithmetic; a forged level count is rejected.
Frontend recognizer v1 emits `wavefront_direct` regions for
constant-width stencil nests and 1-D constant-distance
recurrences — heuristic emission, runtime verification
authoritative (over-claims degrade to sequential).

**Measured.** In-tree `--wavefront`: 0.45× @512², 1.47× @2048²,
**2.13× @4096²** (tiled-64, persistent pool), bitwise-correct
everywhere; per-diagonal scheduling measured catastrophic and
rejected by design. Corpus: GS and 1-D recognised; (1,−1)
dependence correctly refused.

**Closest analogue.** SC'16/PLDI'19 inspector-generated
wavefront parallelisation for sparse codes (the foundation —
DISTANCE adds distance-*bound* contracts, general LLVM loops,
and leased cross-backend execution) and OpenMP DOACROSS
(programmer-annotated).

## 9. Certified Write Streams (Plan N, certificate + accounting)

**What.** Windows proved to write every position of their span
(`distinct == span`) certify write coverage; the near-memory
model accounts modelled read-for-ownership bytes elided
(`coverage_saved_bytes`), and `--write-coverage` reports
coverage statistics. Forged coverage claims are rejected by
the validator. Hardware consumption (gem5) is future work.

## 10. Memory classes (Plan J, Phase 1 only)

**What.** `requirements.memory.memory_classes`: closed grammar
(`read_only_shared`, `thread_private`, `producer_consumer`,
`streaming`, `persistent`, `index_stream`), fail-closed
parsing (duplicates, read-only-on-output, window order).
Advisory today; exact verification is Phase 2 (not yet
implemented). See `docs/plans/PLAN_J_MEMORY_SEMANTICS.md`.

## 11. Numerical semantics modes

`src/numerical.cpp` (`--numerical-modes`): strict/relaxed FP
experiments distinguishing bitwise-sequential, atomic, staged
and reproducible-reduction permissions; foundation for Plan D.

## 12. Experimentation and tooling surface

- Modes: `--benchmark`, `--conflict-sweep`, `--span-sweep`,
  `--estimator-holdout`, `--autotune`, `--energy-aware`,
  `--hybrid-split`, `--fused-regions`, `--speculative`,
  `--schedule-cache`, `--real-kernels`, `--metal-sweep`,
  `--metal-holdout`, `--wavefront`, `--fp-certified`,
  `--write-coverage`, `--numerical-modes`, `--adversarial-tests`.
- `scripts/semantic-leases-clang.sh` driver wrapper;
  `semantic_leases_c.h` C ABI + shared-library targets and a
  Python ctypes demo (CPU verified; Metal-from-Python has a
  documented GPUCompiler quirk).
- **PC portability** is Stage 8 is Stage 8 (Makefile/CMake toolchain
  discovery, non-Apple Metal stub, bash scripts, ELF/Mach-O
  handling; PE/COFF returns no embedded records). Windows path
  is WSL2 (VM-verified Linux build); native MSVC/PE is
  unsupported by design (`WINDOWS.md`).

## 13. ML experiment branch (not in mainline)

`semantic-leases-ml/` (isolated copy): dataset export
(1600 rows), nominal-fact + cost models, shadow mode. Kill gate:
dispatch regret **passed** (0.148 vs 0.618 priors, LOPO);
fact recall **failed** (0.75 < 0.95) → stopped at shadow stage
per plan, mainline untouched. Records: `ml-work/RESULTS.md`,
theory in `THEORY_ML_VERIFICATION.md`. The safety invariant
held by construction (predictions never acted on).

## 14. Not implemented (proposals only)

Plans A (GUARD), C (STREAMPAIR executor), E (DENSITY executor),
F (DEFER), G (Living Binaries), H (constraint binaries),
K (SEEDED), L (ARD), M (NSB), O (RLD) exist as documents in
`PLAN_*.md` with measurements where noted; none is in the
mainline build. E's benefit was measured standalone (4.8× @1%
density); C's at cache-resident sizes only (1.20×).
