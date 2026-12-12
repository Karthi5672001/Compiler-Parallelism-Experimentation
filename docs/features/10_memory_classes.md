# 10 — Memory Classes (Plan J, Phase 1)

## What it does
Per-object semantic classes carried in the contract
(`requirements.memory.memory_classes`): correctness-bearing
(`read_only_shared`, `thread_private`, `producer_consumer`)
and advisory (`streaming`, `persistent`, `index_stream`).
Phase 1 (implemented): schema grammar + fail-closed parser
(closed class set, duplicate-object rejection,
read-only-on-output rejection, producer<consumer window
order). Verification (Phase 2) and frontend emission
(Phase 3) are not yet implemented.

## Files
- Schema: `schema/semantic_requirements.schema.json`
  (`Memory.memory_classes`).
- Types: `MemoryClassClaim` + `SemanticRequirements::memory_classes`
  in `semantic_leases.hpp`.
- Parser: `src/leases.cpp` (beside existing memory parsing;
  follows its validate-everything style).
- Tests: `test_memory_classes_parsing` in `src/stage5_tests.cpp`.

## Why written this way
- **Trust split in the grammar.** Advisory classes can never
  affect correctness paths (garbage-class tests assert this);
  exact classes will be discharged by the inspector (index
  ranges, generations, lease sequence) before any policy use.
- **Absent = legacy.** Empty by default; existing contracts
  parse byte-identically (tested).

## Prior art position
DeNovo (region coherence), MPK/MPAM/MTE/CHERI (metadata
channels), Memento (compiler cache policy) — delta is
verified per-object classes from a general compiler.

## Limitations
No verification or policy consumption yet; frontends do not
emit classes yet.
