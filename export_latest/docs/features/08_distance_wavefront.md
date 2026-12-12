# 08 — DISTANCE: Verified Wavefront Execution (Plan B)

## What it does
Loop-carried loops (DP, Gauss–Seidel, blocked recurrences)
execute in anti-diagonal levels: sequential across levels,
parallel within (pairwise independent by verified distance
evidence). The frontend emits `wavefront_direct` regions for
constant-width stencil nests and 1-D constant-distance
recurrences; the runtime re-derives intra-level distinctness
and level arithmetic and fails closed to sequential.

## Files
- Frontend: recognizer in `compiler/indirect_update_pass.cpp`
  (structural affine decomposition; stencil ±1 offsets;
  (1,−1)-dependence correctly refused).
- Evidence: `evaluate_wavefront_window`, `wavefront_partition`,
  `wavefront_level_of` in `src/evidence.cpp`; validator uses
  bitmap-per-level (different structure from evaluator's sort).
- Executor: level-ordered path in `execute_region_v5`
  (`src/execution.cpp`), leased like CF windows.
- Experiment: `--wavefront N` in `src/experiments.cpp`
  (persistent-pool tiled DP, bitwise-checked).

## Why written this way
- **Tiled, never per-diagonal.** Measured: per-diagonal
  scheduling loses 100× (barrier-dominated); tile-64 recovers
  2.13× @4096². Tile size is a consequence of measured barrier
  economics, hard-coded as the policy floor.
- **Heuristic emission, exact verification.** The recognizer
  may over-claim safely because the inspector disproves it;
  that asymmetry is what makes a simple recognizer acceptable.
- **Permission incomparability made explicit** (equality guard
  in `verify_plan`) rather than hidden in rank arithmetic.

## Measured
0.45× @512², 1.47× @2048², 2.13× @4096², bitwise vs sequential
everywhere. Metal wavefront: per-level launches measured
catastrophic (217 ms @1024²) — deferred to a persistent-kernel
spike; CPU is the v1 target.

## Limitations
Constant-width nests only (dynamic width cannot be emitted);
1-D blocked mode via measured min-gap; FP bitwise claim
restricted to (1,1) weights.
