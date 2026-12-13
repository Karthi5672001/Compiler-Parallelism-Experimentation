# Plan N — CWS: Certified Write Streams

Standalone plan. Devices: **CPU ✓ (near-memory staging model),
Metal ✓ (staged transfers), hardware model ◐ (gem5)**.

Differentiation: medium. Write-allocate policies and non-temporal stores
are old; the unclaimed point is runtime-certified coverage
evidence licensing write-allocate elision, with the certificate
as trust root.

---

## 1. Concept

In scatter/RMW loops (`out[idx[i]] += delta[i]`) every write miss
fetches the line first (read-for-ownership) even when the loop is
about to overwrite it completely: up to a third to a half of the
traffic and energy wasted for write-dominated windows. Hardware
cannot know whether a line will be fully written; non-temporal
stores are compiler-*asserted* and corrupt data silently if the
assertion is wrong.

The inspector already computes the deciding evidence per window:
distinct destinations and destination span. If
`distinct_destinations == destination_span` (with row-width and
value-width folded in), every element of every covered line is
written in that window, so the fetch is provably useless. At
sector granularity (64B line = 2x32B sectors) the same scan gives
per-sector coverage, so partially covered lines fetch only the
missing sector.

This is correctness-bearing (unlike advisory hints): a wrong
coverage claim corrupts data. Therefore the mechanism is legal
only with exact, independently re-derived evidence (the existing
evaluator/validator split), fail-closed, generation-bound.

## 2. Contract and certificate

- `requirements.memory.write_coverage`: `"certified"` (default
  legacy `"none"`); optional `sector_granular: true`.
- Certificate: `coverage_status` (Proved/Disproved/Unknown),
  covered bytes, uncovered sectors, witness digest of the
  destination stream. Validator re-derives from the index stream
  with a different structure (existing pattern).
- Disposition rules: Proved only when the full window is
  inspected and the bitmap shows every position of the span
  written at least once (for the declared row width); Disproved
  when a hole exists; Unknown under budget exhaustion.

## 3. Hardware/executor consumption

- v1 (software model): near-memory staging model counts bytes
  moved with/without elision: covered lines skip the read-back of
  the staging buffer (`NearMemoryStats` fields extended);
  Metal staged path reports the corresponding transfer bytes.
- Policy table: covered window -> "no-fetch-on-write-miss" +
  write-prefetch (`pstl1keep` equivalent) issued ahead of the
  first touch; uncovered -> current behaviour.
- gem5 (later): cache parameter `no_fetch_on_write_miss` enabled
  only for certified regions via a descriptor flag.

## 4. Benefit estimation (method)

- Count bytes: for dense-span scatter windows, read+write ->
  write-only: up to 2x on the write stream; end-to-end expected
  1.2-1.5x on scatter-heavy kernels (measured on the staging
  model in Phase 2).
- Sector effect: expected smaller (sectored caches already fetch
  per sector on many designs) - measure, do not assume.
- Kill gate: <20% traffic reduction on the dense-span corpus in
  the model, or >2% overhead elsewhere.

## 5. Phases

0. (1 wk) Spec freeze + checkpoint; coverage semantics for row
   width/sectors pinned.
1. (1-2 wk) Contract/schema parser + certificate fields +
   validator re-derivation.
2. (2 wk) Staging-model consumption + stats; Metal transfer
   accounting; `--write-coverage` experiment mode.
3. (1-2 wk) Evaluation on dense-span vs sparse spans; NT-store
   comparison baseline.

## 6. Tests

- Coverage proof exactness: crafted streams (full, one hole, sector-
  partial, duplicates with full span, row_width>1) vs oracle.
- Forged certificate (coverage Proved with a hole) rejected by
  validator.
- Correctness: elision applied only when Proved; model output
  values unaffected (elision is a traffic policy; the final memory
  content must equal the un-elided run bitwise).
- Garbage classes: random coverage claims cannot change results.
- Regression: legacy contracts byte-identical; gate green;
  sanitizers.

## 7. Prior-art audit

| Prior art | Delta |
|---|---|
| Adaptive write-allocate policies (hardware, 2007-) | Hardware heuristics; CWS uses exact runtime-proved coverage |
| Non-temporal stores (compiler-issued) | Asserted, unsafe on partial writes; CWS is certified and sector-aware |
| Write-combining buffers / no-fetch-on-write-miss designs | Fixed policies; CWS gates them per certified region |
| Prefetching literature (read side) | CWS addresses the write/RFO side with evidence rather than hints |

## 8. Interactions

- x B: wavefront windows produce the same destination span data.
- x D: FP segment plan already sorts the destination stream -
  coverage computed from the same plan, one sort.
- x E: compaction reduces written positions; coverage rule must
  count only actual writes (compacted stream).
- x J: memory classes and coverage share the certv3 bump.

## Completion roadmap (2026-12-12) — steps to done

Status: certificate evidence + staging-model accounting +
sparse corpus implemented. Remaining:

1. **Sector granularity.** 32B-sector coverage (line=2 sectors):
   cert fields per sector class, model counts missing-sector
   fetches only. Gate: sector corpus (half-covered lines)
   exactness tests pass.
2. **Row-width semantics.** Coverage definition/tests for
   row_width>1 (executor writes rows; coverage per element
   position vs per row - pin semantics in test).
3. **Metal transfer accounting.** Staged-path bytes_transferred
   reduction measured on Metal (model claim -> transfer claim).
4. **gem5 cache model (later).** no_fetch_on_write_miss policy
   behind descriptor flag; compare vs adaptive write-allocate.
Close-out: steps 1-3 done; 4 scoped as future hardware work.
