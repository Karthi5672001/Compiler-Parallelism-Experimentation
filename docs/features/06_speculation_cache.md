# 06 — Speculation, RegionCache, and Scheduling Aids

## What it does
Three orthogonal aids by default-off or cache-hit:
1. **LRPD-style speculative segments** for sequential windows:
   pre-validate a distinct prefix, CF-execute it, single-step
   the duplicate, continue. Correct; measured *slower* than
   sequential on M4/work() in both duplicate regimes (scan +
   submit overhead dominates; pooled NEON CF is only break-even
   vs scalar) — kept as a documented negative result, opt-in.
2. **RegionCache**: certified plans reused across invocations
   keyed by contract hash + generation stamps (~33% faster
   repeats at N=200k). Precondition: callers bump generations
   when mutating index/output in place.
3. **Hints**: reorder (destination-sorted), guided scheduling,
   prefetch, own-object — threaded from contract through
   pipeline to backends.

## Files
- Speculation + cache: `src/execution.cpp`, `src/pipeline.cpp`.
- Tests: `test_speculative_segments`, `test_cache_binding`
  (stage6/stage5), `--schedule-cache` / `--speculative` modes
  in `experiments.cpp`.

## Why written this way
- Speculation is *segment-commit*, not classic LRPD undo-log,
  because backends are black-box submits: you cannot roll back
  a submitted batch, so the validated-prefix design is the
  sound option available.
- Cache keys include generations so stale reuse is a caller
  contract violation, not a silent wrong answer path.
