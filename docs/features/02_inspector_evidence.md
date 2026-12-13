# 02 — Runtime Evidence (Inspector)

## What it does
Before any application work, scans each window's index stream and
records evidence without mutating data: bounds (min/max scan),
distinctness (span bitmap or sort), destination span, alias
(index/output overlap), plus Focus-6 additions computed in the
same fused pass (write coverage, wavefront levels/distances).
Budget exhaustion yields `Unknown`, never a false disproof.

## Files
- `src/evidence.cpp` (907 lines): `evaluate_window`,
  `evaluate_wavefront_window`, `evaluate_region`,
  `determine_permission`, witness/alias digests.
- Shared scan helpers live in the same file by design: one pass
  over the stream serves bounds, span, coverage and distance
  statistics (scan-stacking avoided deliberately).

## Why written this way
- **Fused single scan.** Every extra pass over the index stream
  costs as much as the checks it saves; the inspector therefore
  computes all statistics in one sweep (the substrate decision
  of docs/FOCUS_SIX.md).
- **Sampled evidence never proves.** A clean sample stays
  `Unknown` (only weaker permissions); a duplicate in-sample is
  a sound disproof. This asymmetry is the whole point of
  sampling: refutation is cheap, proof is exhaustive.
- **Static shortcut is caller-asserted only.** Frontend emission
  of `static_conflict_free` for indirect patterns was reverted
  as unsound (subscript scale proves load injectivity, not
  destination distinctness); the runtime shortcut remains for
  direct-affine contracts.

## Verification
`src/fuzz.cpp` (differential vs brute-force oracle),
`stage6_tests.cpp` (coverage/wavefront cases), adversarial suite.

## Limitations
Evidence is per-window; cross-window aliasing is handled by
sequential window order + generation binding, not by proof.
