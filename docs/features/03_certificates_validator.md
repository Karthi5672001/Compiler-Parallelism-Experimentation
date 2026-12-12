# 03 — Certificates and Independent Validation

## What it does
Per-window certificates carry statuses, span, generations,
claims, and a measured serialised size. The validator re-derives
bounds/distinctness/footprint/coverage/distance claims from the
actual data using deliberately different structures (open
addressing vs the evaluator's bitmap/sort; bitmap-per-level vs
sort-per-level), checks digest-first binding, budgets, and
claim/status consistency. Forgery of any checked field rejects.

## Files
- `src/evidence.cpp`: `serialize_certificate` (certv3),
  `measure_certificate_bytes`, `validate_certificate`.
- `src/adversarial.cpp` (519 lines): forgery/revocation suite.
- `src/stage5_tests.cpp`: digest-first validation, alias
  evidence, cache binding pins.

## Why written this way
- **Independence over strength.** The validator's value is that
  it does not share implementation bugs with the evaluator;
  different data structures make correlated bugs unlikely.
- **Serialised size is measured, not declared.** The recorded
  `certificate_bytes` must equal the actual serialisation, so
  size forgery is detectable without a second channel.
- **certv3 appends, never rewrites.** New fields appear as
  suffixes (`|coverage=…|dist=…|fp=…`) so legacy consumers and
  the size measure stay consistent by construction.

## Measured
Adversarial suite green (27 checks + Focus-6 coverage/distance/
FP forgery cases); fuzz campaign clean.
