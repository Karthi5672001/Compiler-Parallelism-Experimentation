# 01 — Contract Emission (LLVM + MLIR passes)

## What it does
Recognises indirect-update regions in unmodified C/C++ and emits a
schema-v2 requirements document: memory bounds/access mode,
dependence (conflict-freedom preference, reduction op, delta kind,
value width, saturation, masking, wavefront claim), numerical
semantics, evidence budgets, scheduling policy. Properties the
compiler cannot prove statically become explicit runtime
obligations (`index_output_alias: "required"`).

## Files
- `compiler/indirect_update_pass.cpp` (1717 lines) — LLVM pass:
  store-shape matching, AA/SCEV/MemorySSA queries, JSON emission,
  wavefront recognizer (Plan B Phase 2).
- `mlir/lib/SemanticLeasesPass.cpp` (1535 lines) — MLIR pass over
  `scf.for`/`affine.for` memrefs; alias range proofs.
- `schema/semantic_requirements.schema.json` (201 lines) — the
  contract grammar both frontends emit.
- `semantic-leases-v5_16/src/metadata.cpp` (84 lines) — reader for
  embedded ELF/Mach-O section records the pass emits.

## Why written this way
- **Emit obligations, not verdicts.** Static facts that are exact
  go in as proved; everything data-dependent is emitted as a
  runtime obligation. This is what makes the runtime checker the
  authority and keeps compiler bugs fail-safe.
- **One document shape for both frontends** (schemaVersion 2 with
  a top-level compatibility view): cross-frontend equivalence is
  testable byte-wise after normalisation (`tests/equivalence/`).
- **Wavefront recognition is heuristic-by-design:** the pass
  emits a claim; `evaluate_wavefront_window` re-derives it. A
  wrong claim degrades to sequential, never to wrong results —
  so the recognizer can be simple (stencil ±1 offsets, constant
  width) without risking soundness.
- **Signing is opt-in** (env key at compile time): unsigned
  documents still parse; signed ones are tamper-evident.

## Verification
`compiler/tests/run_tests.sh` (positive/negative corpora incl.
wavefront_gs/1d/bad), `mlir/tests/run_tests.sh` (FileCheck),
`tests/contract/` + `tests/end_to_end/` (runtime consumption),
`tests/equivalence/` (LLVM≡MLIR after normalisation).

## Limitations
Region kinds are closed (`indirect_update`, `wavefront_direct`);
STL parallel algorithms produce no recognisable loop shape at IR
level and are a documented refusal. Single-iterator parallel
`linalg.generic` is recognised (MLIR side); other tensor-dialect
patterns are not. Container-indirect forms (struct pointer/array
fields, `std::vector` element access) are refusals: their bases
resolve to the container root, and the schema has no
base-offset/field binding to name the buffers exactly
(`baseChainIsExact` enforces this in the LLVM pass; negative
corpus `container_*`).
