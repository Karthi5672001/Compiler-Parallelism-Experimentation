# 04 — Permission Lattice, Plans, and Leases

## What it does
Evidence maps to graded permissions (None < Sequential <
Wavefront < Atomic < Reproducible < ConflictFree; wavefront is
incomparable with Atomic in truth, enforced by an equality
guard in `verify_plan` because the lattice is a total order).
Verified `ExecutionPlan`s bind certificate+mode+permission+
component. Leases are scoped (Window/Invocation/Process),
action-authorised, deadline/cancellable, and follow
Issued → Submitted → Completed/Failed: retirement requires
completion; failed async work is never retried.

## Files
- `include/semantic_leases.hpp`: `Permission`, `ScheduleMode`,
  `Lease`, `LeaseManager`, `Component` declarations.
- `src/leases.cpp` (1187 lines): permission lattice
  (`permission_rank/join/meet/allows`), contract parser,
  `LeaseManager`, `verify_plan`, `schedule_window` (profitability
  only — it can never grant legality).
- `src/formal_model.cpp` (691 lines): exhaustive finite-state
  checker (692 states; deadline/cancel model 9 states).

## Why written this way
- **Legality / eligibility / profitability / mechanism stay
  separate types.** The scheduler (`schedule_window`) returns
  Sequential below thresholds regardless of permission; the
  cost model never appears in legality paths. This separation
  is the project's core invariant.
- **Completion-gated retirement** because async submission
  success says nothing about execution success (the original
  design bug this fixed).
- **Wavefront rank placement + equality guard:** a total-order
  lattice cannot express incomparability, so the guard makes
  the one incomparable pair explicit instead of pretending.

## Verification
`stage6_tests.cpp` (lifecycle, async gating, no-retry, deadline,
cancel, reuse), `formal_model.cpp` exhaustive checks,
`adversarial.cpp` lease forgery/revocation cases.
