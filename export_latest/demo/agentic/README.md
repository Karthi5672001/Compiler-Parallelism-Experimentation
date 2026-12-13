# Verified agentic optimisation — Phase 0 harness (Plan P)

`docs/plans/PLAN_P_VERIFIED_AGENTIC.md` is the design. This
directory is its Phase 0: a **scripted mutator** (no LLM)
enumerates transform proposals per workload; `agentic_harness`
drives each through the real Semantic Leases pipeline and
executors, oracle-checks every accepted execution, and records
a verdict per proposal:

- `ACCEPTED` (with `profitable` flag; unprofitable accepts are
  labelled `legal_unprofitable` in the reason field)
- `REFUTED_RUNTIME:<reason>` — evidence refuted the claim on
  this data (region rejected, FP plan unmeetable / stream
  budget exhausted, executor fail-closed, backend unavailable)
- `INVALID:<reason>` — schema/range violation (closed keys)
- `ORACLE_VIOLATION` — execution completed but breaches the
  oracle/bound. **Gate: must stay 0.**

Proposal kinds (Phase 0): `fp_plan` (rel_tol/abs_ulps/
stream_budget/deterministic_cross_device), `parallelise`
(mode auto/cf/atomic/staged/sequential), `backend`
(cpu/metal/nvptx), `window` (size). Tolerances in proposals
are clamped to contract values when the contract sets them
(proposals may spend budget, never raise it). Wavefront,
density and fuse kinds are schema-reserved for later phases.

## Build and run

```bash
bash scripts/build_llvm_plugin.sh
bash demo/agentic/run_phase0.sh   # contracts + harness + grids + summary
```

Workloads: `fp_uniform`, `fp_zipf` (fp-certified generator
shape), `fp_cancel` (stream-budget demo pattern), `int_cf`
(distinct-in-window), `int_dup` (duplicate-heavy). Contracts
are pass-generated from `compiler/tests/positive/indirect_add`
(int) and `fp_indirect_add` (FP).

## Phase 0 results (2026-12-13, WSL2 x86_64 + RTX 5090)

65 proposals (15 FP x3 workloads, 10 int x2). **Oracle
violations: 0** (gate met). Summary per workload:

| workload | accepted | profitable | refuted | invalid | best speedup |
|---|---:|---:|---:|---:|---:|
| fp_uniform | 9 | 0 | 4 | 2 | 0.08x |
| fp_zipf | 9 | 0 | 4 | 2 | 0.07x |
| fp_cancel | 9 | 0 | 4 | 2 | 0.10x |
| int_cf | 6 | 3 | 2 | 2 | 1.56x |
| int_dup | 6 | 3 | 2 | 2 | 6.28x |

Behaviour notes (all verdicts oracle-checked):
- **Mode adaptation by data**: explicit `cf` accepted on
  int_cf, refuted (`executor_not_started`) on int_dup;
  explicit `atomic` vice-versa. `auto` profitable on both.
- **FP certified proposals accepted but unprofitable** vs the
  bare sequential loop at n=200k (pipeline/executor overhead
  dominates; the certified win is vs the legacy submit path,
  28-38x in `--fp-certified`, not vs a bare loop).
- Adversarial: tolerance 1e-12 refuted (region rejected);
  negative tolerance and unknown kind `INVALID`; metal
  backend refuted unavailable off-macOS; legacy proposal
  (no fp_plan) refuted `legacy_tree_ignores_caller_deltas`.
- NVPTX-backend proposals accepted but transfer-bound at
  these scales (0.25-0.36x int, ~0.00x FP).

Two runtime findings from Phase 0, both fixed same-day:
1. **Multi-window FP soundness**: executor preflight planned
   every window against the initial state; when a destination
   accumulates across windows, planned bounds underestimate
   (harness oracle violations pre-fix). Fixed by simulating
   execution on a scratch copy during preflight
   (`fp_apply_segment_plan` shared between backends and
   executor); regression test `test_fp_multiwindow_growth`.
2. **Legacy tree kernels ignore caller deltas** (recompute
   `work()` deltas): executor now fails closed when
   uncertified + caller deltas are combined instead of
   silently misexecuting.
