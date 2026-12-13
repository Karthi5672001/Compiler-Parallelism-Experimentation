# Evidence: where Semantic Leases is beneficial

*For problems where the alternatives are serial execution,
incorrect parallelisation, or expert hand-proofs per kernel.
Each regime: the realistic problem, why alternatives are weak,
our mechanism, and measured evidence (machine-labelled).
Honest negative regimes §5. Companion: `docs/DEMO_GALLERY.md`
(runnable commands), `docs/PERFORMANCE_ANALYSIS.md` (full tables).*

## R1. Dependence-carrying DP and stencils (wavefront)

**Realistic problems.** Edit-distance/sequence-alignment DP,
Gauss–Seidel sweeps, triangular solves — loops where iteration
`(i,j)` reads results written by `(i−1,j)` and `(i,j−1)`.

**Why alternatives are weak.** A naive `#pragma omp parallel for`
over rows is a **data race** (undefined behaviour, wrong
answers). Serial execution is the only generally safe default.
Hand-tiled wavefront scheduling works but requires a per-kernel
dependence proof by an expert — it does not scale across a
codebase.

**Our mechanism.** The compiler recognises the stencil shape and
emits a wavefront contract (dependence offsets, width, minimum
distance); the runtime *verifies* the level property from
evidence per window before executing anti-diagonals in parallel,
and falls back to sequential on any failure. The programmer
writes the plain sequential loop.

**Evidence.**
- `demo/wavefront_example.cpp`: naive parallel-for is a
  ThreadSanitizer-proven data race (`WARNING: ThreadSanitizer:
  data race` under `-fsanitize=thread`, deterministic);
  tiled wavefront order is correct by construction.
- `contract_test --wavefront N` (bitwise-checked vs sequential):
  M4 Mac — 2.40× @4096², **2.71× @8192²**; WSL2 x86 sweep
  0.10× @512² → 0.62× @2048² → 1.05× @4096² → **1.75× @8192²**
  (small sizes are barrier/launch-dominated; the trend with N
  is the signal). Per-diagonal untiled baseline: 586 ms @8192²
  vs tiled 25–78 ms — the scheduling *discipline* is the win,
  and the contract automates its discovery.

## R2. Certified floating-point scatter (SEG-CERT)

**Realistic problems.** FP particle deposition, histogramming,
and sparse assembly where accumulated rounding error must be
*bounded by contract* (reproducibility requirements, scientific
validation pipelines), not merely hoped small.

**Why alternatives are weak.** Sequential FP is exact-order but
serial. Atomic reassociation is fast but **uncertified**:
rounding error depends on thread timing and is unbounded by
any checked quantity. The legacy tree-reduction submit path
re-sorts per submission (~67–117 ms at N=10⁶) to buy
determinism at prohibitive cost.

**Our mechanism.** Per-segment association/precision selection
against a proven error bound (gamma-function ladder:
Sequential/Tree/Partial4/Neumaier/Fp64Accum), planned once and
cached across steps (`--freeze`), executed identically on CPU
and GPU (memcmp-verified in `test_fp_plan_nvptx`).

**Evidence.** `contract_test --fp-certified 1000000` (WSL2,
2026-12-13): adaptive **~2–3 ms vs legacy tree ~67–117 ms
(≈28–38×)**, **0 bound violations** at tolerances
10⁻³/10⁻⁴/10⁻⁵ across uniform and zipf patterns; randomised
soundness harness: 100,000 configs, 0 violations
(`PERFORMANCE_ANALYSIS.md` §2). The alternative landscape has
no other certified-fast point. Multi-window streams can also
*bank* unused tolerance as per-destination credit
(`fp_error_stream_budget`, `--fp-stream`): at W=65536, tol
10⁻⁴, promotion falls 10.68%→5.56% (zipf) and 2.41%→0.25%
(uniform) with 0 violations — cumulative per-element error
stays within cumulative allowance by construction.

## R3. Data-dependent indirect updates (PIC deposition, sparse assembly)

**Realistic problems.** Particle-in-cell charge deposition
(`rho[idx[p]] += w[p]`), FEM sparse assembly, graph frontier
updates — destinations are *data*, so legality of parallel
execution cannot be decided statically; it varies per window
as particles move/cluster.

**Why alternatives are weak.** Atomics are correct but collapse
under contention (measured: contended PIC int64,
λ=64/cluster=0.5: atomic 66.6 ms ≈ sequential 67.7 ms — no
gain). Privatisation costs memory and merge passes. Static
analysis must serialise or demand programmer proof per kernel,
per dataset.

**Our mechanism.** Per-window evidence decides the mode:
conflict-free windows run plain parallel stores, contended
windows run the atomic executor, unprovable windows run
sequentially — *the same binary adapts as the data moves*,
with bounds/distinctness verified before any write.

**Evidence.** `demo/pic_sim` (all methods exact +
charge-conserved in every configuration run):
- Benefit-shaped scatter (conflict-free blocks): leased
  executes **CF=2048 windows** (`SL_PROFILE`), no atomics in
  source; Mac M4 end-to-end **1.08× vs sequential**,
  bit-identical (showcase demo).
- Contended PIC (λ=64, cluster=0.5): leased profile switches
  to **Atomic=768 windows** automatically — mode adaptation
  to measured contention, zero source changes.
- Honest limit: at these scales leased wall-time still trails
  hand atomics (overhead-bound, §5). The benefit claimed here
  is *automatic verified adaptation*, not raw scatter speed.

## R4. GPU offload decisions per window

**Realistic problems.** Irregular scatter workloads on
heterogeneous machines where some windows are GPU-profitable
(dense, large) and others are not (sparse, small) — a
per-dataset, per-window decision.

**Why alternatives are weak.** Manual CUDA ports are
all-or-nothing per kernel and age poorly across GPU
generations; OpenMP target offload commits whole loops.

**Our mechanism.** Cost-model dispatch per window (calibrated
by sweep + held-out refit), embedded-PTX JIT via the driver
API (no toolkit, works across `sm_90` PTX on newer hardware),
atomic/staged/FP-plan kernels on device.

**Evidence.** NVPTX suite: 65 checks PASS incl. FP-plan
bitwise determinism vs CPU (`--nvptx-tests`, RTX 5090 via
WSL2); cost-aware mode selects GPU only where the calibrated
model predicts a win (deterministic synthetic-model tests in
both Metal/NVPTX suites). Honest limit: at benefit-demo scale
managed-memory transfers keep GPU scatter overhead-bound —
the dispatcher's value is *not* choosing the GPU there.

## R5. Zero-change automation for legacy loops

**Realistic problems.** Existing sequential scatter/stencil
loops in production codes that cannot be rewritten with
pragmas/atomics (certified codebases, vendor libraries,
audited sources).

**Evidence.** `demo/automated`: identical source, three
behaviours — plain loop; driver-automated (`SL_PROFILE`:
**CF=500** leased windows at n=2·10⁶, results identical);
kill-switch fallback (`SEMANTIC_LEASES_DISABLE=1` runs the
original loop). The compiler extracts parallelism the source
never asked for, with fail-closed revert.

## 5. Where we do *not* claim a win (documented negatives)

- **Trivial-work conflict-free scatter vs hand atomics**:
  atomics are one pass; leased pays evidence+validation+prep
  passes → 0.6–1.1× depending on host load (measured). We do
  not claim to beat uncontended atomics; we claim to match
  their *parallelism* automatically when the legality proof
  is the expensive part.
- **Small problems**: launch/barrier overheads dominate below
  ~1024² wavefront cells / ~10⁵ scatter iterations.
- **PIC at tested scales**: leased trails privatisation/
  atomics in wall time (overhead-bound). The criterion-7 sweep
  is now complete (`demo/pic_sim/run_sweep2.sh`): across
  λ∈[0.1,1000], grid {256,1024}, cluster {0,0.5,0.9}, CIC-1/4,
  freeze/reuse/stream-budget, int/FP, CPU/NVPTX, **no wall-time
  win regime exists** — leased overhead ≈54 ns/particle vs
  1–15 ns of deposit work; a win needs ≳200 ns/particle of
  parallelisable in-kernel work. Correctness was exact in
  every row. Scatter-deposit is thus a documented negative
  for speed; the R3 claim is verified mode adaptation only.
- **Fully-vectorized IR**: recognizers correctly find nothing
  (no scalar nest remains); in-pipeline emission
  (PipelineStartEP) is the supported path.

## 6. Overhead budget (why wins survive the tax)

Per window: prep (now zero-copy span path: scan + in-place
zeroing, ~5 ms at 8.4M iterations), evidence inspection
(thread-local buffers; 15.9 ms → ~3.5 ms after optimisation),
independent validation (~1.3 ms), scheduling (~0.4 ms),
leases (~0.04 ms), then the parallel apply itself. Every term
is linear in window size with a small constant and capped by
contract budgets (`max_inspected_elements`,
`max_certificate_bytes`); leases are ~0.1% of runtime. The
break-even condition is therefore explicit: leased execution
wins iff per-element work ≫ inspection cost, *or* the
parallelism is otherwise unobtainable (R1), *or* certification
replaces a costlier mechanism (R2). Outside those regimes the
system degrades to the sequential loop with bounded overhead —
never to incorrect results.
