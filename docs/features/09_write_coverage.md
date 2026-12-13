# 09 — Certified Write Streams (Plan N)

## What it does
Windows proved to write every position of their destination
span (`distinct == span`) obtain a coverage certificate.
The near-memory staging model accounts modelled
read-for-ownership bytes elided (`coverage_saved_bytes`), and
`--write-coverage` reports coverage statistics per pattern.

## Files
- Evidence: coverage fields computed in the existing scan in
  `src/evidence.cpp` (`evaluate_window` full path), certv3
  serialisation, validator re-derivation.
- Accounting: `NearMemoryStats::coverage_saved_bytes`
  (`semantic_leases.hpp`), incremented in the staged path of
  `src/execution.cpp`.
- Mode: `--write-coverage` in `src/experiments.cpp`.

## Why written this way
- **Free evidence.** Distinctness and span are already computed;
  coverage is a comparison, not a scan — zero extra passes.
- **Modelled, labelled as modelled.** The saving is a staging
  byte count (proxy), not a hardware counter claim; the
  certificate is exact, the traffic figure is a model.

## Measured
100% modelled elision on current generators (unique/mixed/
compact/wide at N=1M). Sparse-span corpora (where coverage
should drop) still owed — recorded in docs/FOCUS_SIX.md.

## Limitations
Write-allocate elision itself needs cache support (gem5/hardware
phase); today it is accounting + policy signal only.
