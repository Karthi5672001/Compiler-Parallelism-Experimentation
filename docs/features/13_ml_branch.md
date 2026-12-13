# 13 — ML-Gated Verification Experiment Branch (not in mainline)

## What it is
Isolated copy `semantic-leases-ml/` implementing Plan I
Phases 0–1: dataset export (`--ml-export`, 1600 labelled rows
over 5 stream families), tabular linear heads (logistic fact
heads + ridge cost heads), deterministic pure-C++ inference
(`src/ml_model.cpp`), and shadow mode (`--ml-shadow`:
predictions logged, decisions unchanged).

## Safety invariant (held throughout)
ML output never creates facts: it may only order inspector
checks and rank inspector-feasible modes. With no weights
file, predictions are invalid and the priors path is
byte-identical (verified: `make gate` green on the branch).

## Measured outcome (kill gate, pre-registered)
- Dispatch regret (leave-one-pattern-out): model 0.148 vs
  prior 0.618 — PASS.
- Fact recall: 0.750 vs required 0.95 — FAIL (stride fold 0.0;
  evenly-spaced sampling destroys adjacency structure —
  diagnosed in `docs/THEORY_ML_VERIFICATION.md` §5 with simulation).

Decision: stopped at shadow stage per plan; mainline untouched.
Next step if revisited: feature v3 (adjacent-64 sample +
modal-diff feature) + GBM heads, same gate.

## Files
`semantic-leases-ml/src/ml_model.cpp`,
`semantic-leases-ml/tools/train_model.py`,
`ml-work/{RESULTS.md,BASELINE.md,data/,model/}`.
