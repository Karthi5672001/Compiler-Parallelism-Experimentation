# Feature List — toward the best possible scientific-computing compiler

Status: planning document (no code implied). Date: 2026-12-11.
Baseline: Stages 0–17 implemented and verified (see `HANDOFF.md`).

## Goal and success metric

**Maximise attained arithmetic efficiency — achieved flops as a
percentage of the roofline peak — per backend and per pattern,
without surrendering the lease safety guarantees.**

Every feature below is judged by one or more of:

- `% of roofline peak` on a fixed intensity-ladder benchmark suite
  (see F1.1), per backend (CPU NEON/scalar, near-memory model, Metal);
- coverage: fraction of a pattern corpus the frontends recognise;
- overhead: validation + dispatch cost as % of total runtime;
- reproducibility: bitwise-identical results across runs/devices
  where the contract claims them.

## Design principles (non-negotiable)

1. Legality / eligibility / profitability / mechanism stay separate.
2. Arithmetic choices that change results (reassociation, FMA
   contraction, precision, saturation) are **contract fields**,
   never silent compiler flags.
3. Every performance claim ships with a measurement mode and an
   oracle-checked test; no speculative feature lands without its
   experiment demonstrating the win condition (cf. speculation,
   which measured slower and is documented as such).
4. Fail-closed: anything a backend cannot honour is rejected at
   submit/preflight, never silently ignored or retried.

Effort key: **S** days, **M** ~1 week, **L** multi-week.

---

## Phase 1 — Arithmetic performance core

### F1.1 Roofline efficiency reporting + ceiling-clamped cost model
- **What**: derive per-contract arithmetic intensity (ops/byte from
  op, delta kind, row width); measure per-backend compute and
  bandwidth ceilings from existing sweeps; clamp cost estimates to
  `max(compute_time, memory_time)`; print `% of peak` in
  `--benchmark`, `--metal-sweep`, `--autotune`.
- **Why**: current ns/iter priors extrapolate linearly into regimes
  where they are wrong (launch-bound, bandwidth-bound). Roofline
  (Williams et al., CACM 2009) is the standard ceiling discipline.
- **Effort**: M. **Acceptance**: efficiency column on all sweep
  modes; cost-model predictions within a stated error band on
  held-out shapes (extend `--metal-holdout` pattern to CPU).

### F1.2 CPU kernel auto-selection (scalar-unroll vs NEON)
- **What**: at backend init, microbenchmark the conflict-free and
  sequential kernels in scalar-unrolled (4 independent chains),
  NEON-decomposed, and pooled variants on the actual `work()` shape;
  cache the winner per backend instance. Unroll the sequential
  fallback loop (multiple independent accumulators where the op is
  commutative; order-preserving unroll otherwise).
- **Why**: measured NEON-decomposed multiply is break-even vs
  scalar (no u64×u64 NEON lane multiply); scalar ILP is likely the
  peak path. Selecting empirically beats guessing.
- **Effort**: M. **Acceptance**: microbenchmark mode shows the
  chosen kernel ≥ each alternative on this machine; gate unchanged.

### F1.3 Executor-level loop fusion
- **What**: promote the API-level fusion prototype
  (`--fused-regions`) into `execute_region_v5`: consecutive regions
  sharing an index stream execute window-by-window interleaved
  through one backend submission sequence (one index load feeding
  multiple accumulations where the executor can prove sharing).
- **Why**: fusion raises arithmetic intensity — the single biggest
  lever for memory-bound scientific kernels.
- **Effort**: L. **Acceptance**: fused mode beats sequential
  two-region execution on multi-output workloads; oracle equality;
  lease semantics per region preserved.

### F1.4 Cache-blocked destination partitioning
- **What**: for large spans, partition iterations by destination
  block so each pass's working set fits L2; schedule blocks
  sequentially in the executor (cert spans already computed).
- **Why**: scattered writes are latency-bound; blocking converts
  them into locality-friendly passes.
- **Effort**: M. **Acceptance**: measurable gain on wide-span
  scatter patterns in `--real-kernels` (csr_scatter/bfs shapes).

### F1.5 First-touch autotune dispatch
- **What**: generalise online recalibration: on first sight of a
  contract shape, run the autotune sweep internally (backend ×
  threads × block size), store the winner in the inspector cache,
  reuse thereafter. `--autotune` becomes the production dispatch
  path instead of an experiment.
- **Effort**: M. **Acceptance**: cold-start overhead bounded and
  reported; warm runs match offline-autotuned choices.

---

## Phase 2 — Numerics completeness

### F2.1 FP association modes in the FP executor
- **What**: contract-selectable association for FP regions:
  `tree` (current), `partial4` (four interleaved accumulators,
  fixed combine order), `sequential`. CPU + Metal implementations
  must agree bitwise per mode.
- **Effort**: M. **Acceptance**: `partial4` ≥2× faster than
  sequential association on reduction-shaped FP workloads;
  bitwise cross-backend equality per mode.

### F2.2 Compensated summation mode (Neumaier)
- **What**: Neumaier/Kahan compensation as an association mode
  (per-segment compensation carried through the tree, or serial
  compensated segment kernel). Error bound ~independent of n.
- **Why**: accuracy is a correctness property for scientific
  computing; compensated summation is the standard answer
  (Kahan 1965; Neumaier 1974; ReproBLAS indexed-FP if bounds
  must be guaranteed rather than improved).
- **Effort**: M. **Acceptance**: ill-conditioned suites
  (1e16/1/−1e16 patterns) show ≥10× error reduction vs plain tree;
  deterministic across runs.

### F2.3 Blelloch segmented scan for FP segment reduction
- **What**: replace ping-pong tree rounds (O(N·log max-seg) work)
  with work-efficient up/down-sweep segmented scan (O(N)).
- **Effort**: M. **Acceptance**: FP kernel time improves on
  hot-destination patterns; bitwise association documented as the
  scan's fixed tree (replaces current oracle mirrors).

### F2.4 FP frontend recognition
- **What**: LLVM `fadd`/`fmul` RMW patterns and MLIR `arith.addf`
  etc. emit relaxed-FP contracts, making the FP executor slot
  reachable from real code. Include `allow_fma` and precision
  (fp32 compute / fp64 accumulate) contract fields.
- **Effort**: L. **Acceptance**: FP test corpus compiles through
  both frontends; end-to-end FP run verified vs tree oracle.

### F2.5 Mixed-precision execution
- **What**: precision as a contract dimension (compute fp32,
  accumulate fp64) in CPU/Metal FP backends; dispatch chooses by
  contract, never silently.
- **Effort**: M (after F2.4). **Acceptance**: ~2× FP throughput at
  declared precision with error reports vs fp64 reference.

### F2.6 Overflow-checked semantics for `nsw`/`nuw` regions
- **What**: instead of refusing wrap-flagged adds, emit
  `signed_wrap_required` contracts; executor checks overflow per
  update (UBSan-style, fail-closed traps to sequential/error).
- **Effort**: M. **Acceptance**: previously-refused `nsw` test
  corpus executes with checked semantics; overflow cases fail
  closed with defined status.

---

## Phase 3 — Pattern coverage

### F3.1 Saturating-arithmetic recognition (LLVM select idiom)
- **What**: recognise select-clamp saturation idioms at −O2 →
  `saturating: true` contracts (runtime semantics exist).
- **Effort**: S. **Acceptance**: saturation test corpus emits
  saturating contracts; runtime results match clamped oracle.

### F3.2 Value-width inference from types
- **What**: frontends emit `value_width_bits` from load/store
  integer types (i8/i16/i32) instead of hardcoding 64.
- **Effort**: S. **Acceptance**: i32 test corpus emits width 32 and
  executes with masked semantics.

### F3.3 Affine delta kind (`a·i+b`)
- **What**: recognise affine-in-IV deltas in both frontends;
  executor computes incrementally (strength reduction) on CPU.
- **Effort**: M. **Acceptance**: affine-delta corpus recognised;
  CPU sequential/CF paths show the increment win vs recomputation.

### F3.4 Masked-index recognition (`& (2^k−1)`, `% 2^k`)
- **What**: frontends emit `index_mask`; evidence + kernels apply
  mask instead of modulo (strength reduction of div/mod).
- **Effort**: S/M. **Acceptance**: masked-index corpus recognised;
  results match modulo oracle.

### F3.5 Division/modulo-by-constant index transforms
- **What**: contract-carried index transforms for `/C`, `%C`
  (magic-multiply division in executor preprocessing,
  Granlund–Montgomery) where profitable.
- **Effort**: M. **Acceptance**: measurable only on index-heavy
  shapes; skip if benchmarks show no win (documented decision).

### F3.6 MLIR linalg/tensor patterns
- **What**: recognise `linalg.generic` RMW bodies and tensor
  extract/insert idioms, lowering to the same contract shape.
- **Effort**: L. **Acceptance**: linalg test corpus emits contracts
  equivalent to the memref forms.

### F3.7 Loop-carried (DOACROSS) patterns
- **What**: dependence-distance analysis for carried dependences;
  wavefront/sequential-segment scheduling in the executor with
  contracts carrying distance vectors.
- **Effort**: L. **Acceptance**: carried-pattern corpus executes
  with sequential-equivalent results and measured parallelism.

### F3.8 STL parallel-algorithm recognition
- **What**: recognise `std::for_each(par)`/libstdc++ parallel-mode
  loop shapes in LLVM IR (currently no loop shape survives to IR).
- **Effort**: L, may be infeasible at −O0; evaluate at −O2 first.
  **Acceptance**: corpus test or a documented negative result.

---

## Phase 4 — Scheduling sophistication

### F4.1 Inspector cache v2
- **What**: persist schedules across processes (file cache keyed by
  contract hash + index digest), versioned format with invalidation
  rules; current cache is in-process only.
- **Effort**: M. **Acceptance**: cold-process run hits persisted
  schedule; digest mismatch invalidates fail-closed.

### F4.2 Proper LRPD prefix-commit speculation
- **What**: upgrade segment speculation with an undo log (record
  first-write old values) so the speculative prefix commits without
  re-execution; bounded overhead guarantee per R-LRPD.
- **Effort**: L. **Acceptance**: beats sequential on rare-duplicate
  heavy-workload shapes where current v1/v3 loses; never slower
  than sequential + stated bound on duplicate-heavy shapes.

### F4.3 Guided/dynamic scheduling in the thread pool
- **What**: pool chunks become guided (shrinking) for irregular
  mixes instead of static partitioning.
- **Effort**: M. **Acceptance**: frontier-shaped workloads improve
  imbalance metrics vs static.

### F4.4 Persistent Metal residency in the executor path
- **What**: residency with executor-tracked invalidation (host
  writes between batches clear residency automatically), making it
  safe for the default `--metal` path, not just direct API use.
- **Effort**: M. **Acceptance**: benchmark loops show reduced
  transfer bytes with correctness under interleaved CPU windows.

### F4.5 Multi-queue pipelining for atomic/staged modes
- **What**: extend disjoint-span pipelining beyond conflict-free
  batches (staged/atomic with span-disjointness + buffer rules).
- **Effort**: M. **Acceptance**: pipeline tests per mode; no
  cross-batch interference.

### F4.6 Energy-aware closed-loop dispatch
- **What**: feed measured activity (not just proxy estimates) into
  dispatch; requires a power-sampling path beyond sudo powermetrics
  (blocked on macOS APIs — see Blocked).
- **Effort**: M + platform dependency.

---

## Phase 5 — Verification depth

### F5.1 Mechanised executor semantics
- **What**: formalise execute_region transitions in Coq/Lean and
  prove per-mode sequential-equivalence; connect (even loosely) to
  the C++ via extraction or CBMC harness on the lease lifecycle.
- **Effort**: L. **Acceptance**: proof artifacts in repo; CI runs
  the checker.

### F5.2 General affine alias inequalities
- **What**: prove sliced disjointness for symbolic offsets via
  affine inequality solving (beyond adjacent/constant gaps),
  with the nonnegativity side-conditions made explicit.
- **Effort**: M. **Acceptance**: dynamic-offset corpus beyond
  adjacency proves disjoint or refuses correctly (soundness tests).

### F5.3 Confidence-bounded sampled evidence
- **What**: sampled distinctness with statistical confidence
  statements in certificates (still never CF-grade proof; quantifies
  the atomic-downgrade risk instead of hiding it).
- **Effort**: S/M. **Acceptance**: certificates carry sample size +
  confidence; tests pin the accounting.

### F5.4 Signing hardening
- **What**: key ids (`kid`), rotation support, signing in the
  driver wrapper; verify staged/embedded docs in CI.
- **Effort**: S. **Acceptance**: rotated-key contracts verify;
  unknown-kid contracts fail closed.

---

## Phase 6 — Platform and product completeness

### F6.1 CUDA backend (notes ready, hardware-gated)
- Implement per `CUDA_BACKEND_NOTES.md` when an NVIDIA machine is
  available; capability-query design already accommodates it.
- **Effort**: L + hardware.

### F6.2 gem5 evaluation
- Simulated-hardware validation of cost-model assumptions
  (cache/bandwidth behaviour) inside the Linux VM.
- **Effort**: L. **Acceptance**: gem5 numbers compared against
  M4 measurements with a written divergence analysis.

### F6.3 Swift GUI demo
- Promote the CLI demo to a small app: live workload picker,
  signpost timeline, contract inspector. (CLI demo exists.)
- **Effort**: M.

### F6.4 Driver wrapper v2
- Multi-TU linking (llvm-link), flag forwarding for −I/−D at IR
  generation, response-file support.
- **Effort**: M. **Acceptance**: multi-file demo program builds
  and runs through the wrapper.

### F6.5 Editor/CI integration
- VS Code diagnostics from pass remarks; CI actually executing on
  a remote (workflow exists, needs a git remote + push).
- **Effort**: S/M + remote.

### F6.6 Release packaging
- Signed/notarised macOS build, Homebrew formula, versioned
  release archives with checksums.
- **Effort**: M.

---

## Appendix A — Full optimization taxonomy (decades of compiler research)

The list above (F1-F6) was scoped to this project's pattern. The
complete optimization landscape — as catalogued by LLVM 23's pass
registry (500+ passes), the Dragon Book / Muchnick / Cooper &
Torczon taxonomies, and the loop-optimization literature — falls
into the groups below. Status key:

- **REUSE**: already implemented upstream (LLVM/MLIR); the correct
  move is pipeline integration (F7.1), not reimplementation.
- **HERE**: implemented in this project already.
- **BUILD**: pattern-relevant gaps worth implementing here (F7.x).
- **OUT**: general-compiler territory (backend, linking, OS) that
  clang/LLVM already provides when this pass runs in-pipeline.

### A.1 Local / basic-block optimizations
Constant folding & propagation (SCCP, IPSCCP), CSE/GVN/PRE, DCE,
dead-store elimination, jump threading, simplifycfg, tail
duplication, correlated-value propagation, BDCE, aggressive
instcombine algebraic simplification, peephole optimization.
**Status: REUSE** (all upstream; our pass currently runs standalone
on -O0 IR, which is why F7.1 matters).

### A.2 Scalar/loop optimizations
LICM, loop unrolling (+jam), loop rotation, loop deletion, loop
splitting/peeling, unswitching, predictive commoning, IV
simplification & strength reduction, loop fusion/distribution,
interchange, tiling/blocking, loop flattening, loop pipelining
(software pipelining), loop data prefetching, loop vectorization
(runtime alias checks, scatter/gather, reductions, if-conversion),
SLP vectorization, idiom recognition (memcpy/memset/popcount/
counting loops), speculative hoisting, sinking/hoisting (partial
redundancy elimination family).
**Status: mostly REUSE** via pipeline ordering; **HERE** for the
runtime analogues (cache blocking F1.4, guided scheduling,
prefetch action). **BUILD**: F7.2 multi-store loops (MLIR currently
first-match-per-loop), F7.3 data-layout inspector (AoS->SoA for
row-vector updates, Sparse Polyhedral Framework style).

### A.3 Arithmetic-specific optimizations
Algebraic simplification & reassociation (Reassociate pass),
strength reduction (mul->shift/add; div/mod-by-constant magic
multiply; modulo-by-power-of-two masking), range/known-bits
exploitation (poison-aware folding), overflow folding, FMA
formation/contraction, fast-math reassociation for vectorized
reductions (partial sums / multiple accumulators), horizontal
(vector) reductions, saturation & abs/min/max idiom recognition,
popcount/clz/ctz & funnel-shift/rotate recognition, reciprocal
multiplication, exact-division elimination, widening/narrowing
arithmetic selection.
**Status: REUSE** for IR-level rewrites (InstCombine/Aggressive-
InstCombine/Reassociate/LoopVectorize already form most idioms at
-O2, which is why several recognizers only fire on optimized IR);
**BUILD**: F3.1 saturation recognition, F2.x association modes +
Neumaier, F3.3 affine delta, F3.4 index masking.

### A.4 Interprocedural optimizations
Inlining (always/full), IPSCCP, argument promotion, dead-argument
elimination, function specialization, attributor-based deduction
(noundef/nonnull/willreturn), devirtualization, partial inlining,
function merging/outlining, LTO/whole-program optimization,
interprocedural register allocation (IPA-RA).
**Status: REUSE** (pipeline integration gives us inlined/recognised
callee patterns for free; F7.1). **BUILD**: none specific beyond
ordering — our recognizer already walks all functions.

### A.5 Dependence & alias analysis infrastructure
BasicAA/TBAA/GlobalsAA/SCEVAA/CFL-AA, scoped-noalias & restrict
metadata, assumption builder, GCD/Banerjee/Delta/I-tests, Omega
test, direction/distance vectors, polyhedral dependence analysis
(ISL), memory SSA.
**Status: REUSE** (AA + SCEV already consumed); **BUILD**: F5.2
general affine inequalities, GCD/Banerjee static proofs (Stage 17
runtime shortcut is the runtime-side fragment of this).

### A.6 Parallelization
Automatic parallelization (dependence-driven), OpenMP lowering &
runtime, GPU offloading (OpenMP target / SYCL / CUDA), task
parallelism, speculative parallelization + rollback (LRPD/TLS),
inspector-executor (ours), sparse polyhedral scheduling (SPF),
runtime multiversioning/dispatch (IFUNC-style, ours via cost model).
**Status: HERE** (inspector-executor core, speculation v3,
hybrid/pipelined dispatch); **BUILD**: F4.2 proper LRPD prefix
commit, F6.1 CUDA backend.

### A.7 Machine/backend optimizations (OUT for this project)
Instruction selection, register allocation, instruction scheduling,
software pipelining (modulo scheduling), peephole backend,
machine LICM/sinking, frame lowering, stack protector/CFI,
branch-probability layout (BB sections), shrink wrapping.
**Status: OUT** — provided by LLVM/clang when our annotated IR is
compiled; our kernels are hand-written where the backend cannot
express the pattern (Metal).

### A.8 Profile-guided & autotuning optimizations
PGO instrumentation, AutoFDO/sample profiles, BOLT post-link,
profile-guided inlining/vectorization, FFTW-style runtime planners,
empirical autotuning (ours: --autotune, recalibration).
**Status: BUILD** F7.4: feed autotune results back as contract
hints (closed loop), and consume standard PGO profdata in
profitability decisions when available.

### A.9 Safety/verification transformations
Sanitizers (ASan/UBSan/MSan/TSan passes), bounds checking,
hardware-assisted poisoning, CFI, signed contracts (ours),
translation validation, verified compilation (CompCert line).
**Status: REUSE** for sanitizer passes around our pass;
**HERE** for signed contracts + formal models; **BUILD** F5.1
mechanised semantics.

## Appendix B — New implementable items from the taxonomy (F7.x)

### F7.1 Optimization-pipeline integration (highest leverage)
- **What**: register the pass into LLVM's PassBuilder
  (OptimizerLastEP / after-vectorization callbacks) and document/
  script the canonical pipeline: mem2reg, sccp, simplifycfg,
  instcombine, loop-simplify, licm, loop-unroll (bounded),
  gvn, then indirect-update. MLIR equivalent: canonicalize +
  affine/scf simplification before the pass.
- **Why**: decades of optimizations then run *for* us — patterns
  appear in recognisable form (intrinsics, promoted loads,
  strength-reduced IVs) without reimplementing any of them.
- **Effort**: M. **Acceptance**: -O2 pipeline corpus recognised at
  parity with -O0 corpus on the positive suites; driver wrapper
  gains a `--semantic-leases-pipeline` mode.

### F7.2 Multi-store loops (MLIR)
- **What**: MLIR matchLoop currently takes the first store per
  loop; emit one region per store (coupled scientific updates in
  one nest are common). LLVM side already iterates stores.
- **Effort**: S/M. **Acceptance**: coupled-update MLIR corpus emits
  both regions with correct distinct contracts.

### F7.3 Data-layout inspector (AoS<->SoA for row-vector updates)
- **What**: Sparse-Polyhedral-style runtime layout conversion when
  row_width is large: deinterleave to planar temp, execute,
  interleave back, chosen by autotune.
- **Effort**: M. **Acceptance**: wide-row workloads beat strided
  execution measurably or the feature stays off by default with
  documented negative results.

### F7.4 Autotune-to-contract feedback (PGO-style loop)
- **What**: --autotune can export chosen configs as contract hint
  sidecars the pipeline consumes (window/backend/association),
  closing the measure->compile loop.
- **Effort**: S. **Acceptance**: hinted run skips re-tuning and
  matches the autotuned choice.

### F7.5 Explicit multi-version contracts
- **What**: emit fast-path + fallback region variants in one
  document (LoopVersioning shape); runtime selects per window by
  evidence -- formalises the current per-window downgrade.
- **Effort**: M. **Acceptance**: versioned contracts execute both
  paths correctly; equivalence tests cover variant selection.

### F7.6 Software-pipelined sequential loop
- **What**: sequential fallback overlaps next-iteration delta
  computation with current scatter (double-buffered delta), the
  executor analogue of modulo scheduling for the serial path.
- **Effort**: S/M. **Acceptance**: sequential-schedule windows
  measurably faster at high work_scale, identical results.

## Blocked / explicit non-goals

- **Enforced P/E-core placement**: no public macOS pinning API
  (QoS hint only, already implemented).
- **Native MSVC/PE execution**: unsupported by design; WSL2 is the
  Windows path (`WINDOWS.md`). Native experimental route documented.
- **Native x86_64 Linux execution**: ARM64 VM-verified only;
  x86_64 under QEMU TCG is possible but slow (operator decision).
- **Silent fast-math**: reassociation/FMA/precision changes are
  contract-explicit only — never global flags.
- **CUDA/NVPTX on this machine**: no hardware/toolkit (F6.1 waits).

## Recommended sequence

1. **F1.1 + F1.2** — measure efficiency honestly, then take the
   free CPU-kernel win it reveals.
2. **F3.1 + F3.2** (quick frontend wins on existing semantics),
   then **F2.4 + F2.1/F2.3** (FP reachability + association modes).
3. **F1.3 fusion → F1.4 blocking → F1.5 first-touch autotune** —
   the intensity-raising trio, in that order.
4. **F4.2** only if a workload shows speculation can win there;
   otherwise keep the measured-negative result documented.
5. **F5.x / F6.x** as hardware and time allow.
