# 07 — SEG-CERT: Error-Certified Scattered FP Reduction (Plan D)

## What it does
For float scatter-accumulation, the contract states an error
tolerance. The executor builds a one-sort **segment plan**
(per-destination segments, scale S, compensated-fp64 exact
estimates), selects per segment the cheapest mode whose proven
Higham-γ bound meets the allowance (Partial4 → Fp64Accum →
Neumaier ladder, capability-filtered), deep-validates it in
preflight, and records bound/mode summary in the certificate.
Unmeetable tolerances fail closed before any lease.

## Files
- `src/fp_segment.cpp` (285 lines): `build_fp_segment_plan`,
  `fp_mode_bound`, `validate_fp_certification`,
  `fp_mode_summary_of`.
- CPU kernels: `fp_apply_plan_range` in `src/backends.cpp`.
- Metal kernels: `sl_fp_seg_partial`/`sl_fp_seg_combine` in
  `src/metal_backend.mm`.
- Executor preflight: `execute_region_fp` in `src/execution.cpp`.

## Why written this way
- **One sort serves statistics, selection and execution** —
  the backends previously re-sorted per submit (O(N log N) to
  enable O(N) adds; the plan removes a duplicate sort).
- **Null plan = legacy.** Tolerances absent ⇒ today's tree
  kernel bitwise-identical; certification is additive.
- **Bounds are engineering claims, empirically fenced.** The
  Neumaier bound carries a ×2 safety factor (published FPAN
  bounds have been wrong before) and is validated by a
  randomized harness vs a double-double oracle (400 configs,
  0 violations; campaign target 10^5 in docs/TEST_SUITE_PLAN.md).

## Measured
`--fp-certified` N=1M: adaptive ≈2.5 ms vs legacy submit ≈69 ms
(plan build excluded); promotion @1e-4: 2.5%/13.7% (uniform/
zipf), @1e-5: 26%/44% (gate miss recorded). **Metal finding:**
Apple's compiler reassociates FP adds (Partial4 and Neumaier
both regroup despite volatile/barrier/two-kernel attempts) —
bitwise cross-device determinism is unattainable there;
deterministic contracts fail closed on Metal, certified
execution stays within bounds (both tested).

## Limitations
No `double` in Metal Shading Language (verified compile error)
⇒ no Fp64Accum on GPU; thread-per-segment serialises very long
segments (Blelloch scan is the follow-up).
