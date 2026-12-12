# 11 — Numerical Semantics Modes (experiment foundation for Plan D)

## What it does
`--numerical-modes`: swaps the data type to double so that
non-associative FP addition exposes permission consequences —
strict mode forbids reordering colliding updates (sequential
only), relaxed permits atomic/staged, reproducible reduction
is deterministic across repeats. Reports bitwise equality and
max relative error per implementation.

## Files
- `src/numerical.cpp` (308 lines): `run_numerical_modes`,
  sequential/atomic/staged/reproducible reference kernels.

## Why written this way
It isolates the *permission semantics* of FP from the
executor: the same evidence machinery, different data type,
so the mode→permission mapping can be measured without the
full pipeline. Plan D (SEG-CERT) later added certified bounds
on top; this experiment remains the semantic baseline.
