# Semantic Leases MLIR front-end

Out-of-tree MLIR pass (`semantic-leases`) that recognises
indirect-update regions in structured IR and emits the same
requirements JSON the runtime consumes. Both `scf.for` and
`affine.for` are supported.

## What it does

Matches, inside a loop:

```mlir
%idx   = memref.load %index[%i] : memref<...xi32>
%idxIx = arith.index_cast %idx : i32 to index
%old   = memref.load %A[%idxIx] : memref<...xi64>
%new   = arith.addi %old, %delta : i64
memref.store %new, %A[%idxIx] : memref<...xi64>
```

- Matching walks every block and nested region, so the update may sit
  inside an `scf.if`; nested loops are attributed to the innermost
  loop.
- The reload and store may name the same element through
  `memref.cast` and index-width casts.
- The index-array subscript is classified in terms of the induction
  variable: `offset` (`i + c`), `scaled` (`s * i`), `affine`
  (`s * i + c`) or `unknown`, and emitted as `index_expression`.
- The stored value must reload the address being stored to (a true
  read-modify-write).
- Unknown calls (`func.call`, `func.call_indirect`) are recorded as
  `effects.unknown_calls`; the analysis is scoped to the matched loop,
  so a call in one loop does not poison another.
- If the index read and the output write resolve to the same
  underlying buffer (through any view/cast), the region is refused:
  the two accesses may alias.

Because loop bounds are structured, the emitted contract derives:

| Field | Derivation |
|---|---|
| `region.trip_count` | constant trip count; `-1` unknown/dynamic, `0` provably empty |
| `evidence.window_size` | `min(4096, trip count)`; 4096 when unknown |
| `evidence.max_inspected_elements` | same as window |
| `scheduling_policy.minimum_parallel_iterations` | `min(1024, window)` |

Bounds and distinctness remain runtime obligations; the pass never
claims more than it can justify.

## Output

One JSON document is always produced:

```json
{
  "schemaVersion": 2,
  "producer": "mlir",
  "regions": [ { "region_id": 1, ... } ],
  "region_id": 1,
  "region": { ... },
  "requirements": { ... },
  "evidence": { ... },
  "scheduling_policy": { ... }
}
```

`regions` lists every matched region (empty array when none matched),
across every `func.func` in the module. Each region records its owning
`function`. The first region's fields are duplicated at top level so
the V5.16 runtime, which reads a single-region object, keeps working
unchanged.

- `SEMANTIC_LEASES_MLIR_OUT=-` prints `semantic-leases: regions=N`
  followed by the document to stdout.
- Otherwise the document is written to `SEMANTIC_LEASES_MLIR_OUT` or
  `contract_from_mlir.json`.

Invoke it as a module pass:

```bash
semantic-leases-opt input.mlir \
  -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null
```

## Build

Requires an MLIR-enabled LLVM (`llvm-config`/`mlir-config` CMake
packages) and CMake >= 3.20. On macOS Homebrew LLVM ships MLIR; on
Debian/Ubuntu install `mlir-<version>-tools` or a full LLVM build and
point `MLIR_DIR`/`LLVM_DIR` at its `lib/cmake/mlir` and `lib/cmake/llvm`:

```bash
cmake -S . -B build \
  -DMLIR_DIR="$(llvm-config --prefix)/lib/cmake/mlir" \
  -DLLVM_DIR="$(llvm-config --prefix)/lib/cmake/llvm"
cmake --build build --target semantic-leases-opt -j 4
```

The tool is written to `build/bin/semantic-leases-opt`.

## Test

```bash
bash tests/run_tests.sh
```

Runs each `.mlir` file's first `RUN:` line through the built tool and
LLVM's `FileCheck` (found on `PATH`, in `LLVM_BIN`, or via `FILECHECK`):

- `indirect_update.mlir` — positive, trip-count-derived budgets
- `affine_for.mlir` — positive, `affine.for` recognition
- `affine_load_index.mlir` — positive, `affine.load` index source
- `affine_index_expr.mlir` / `scaled_subscript.mlir` — index classification
- `scaled_index.mlir` — index expression peels to a load
- `nested_if.mlir` / `nested_loop.mlir` — nested-region and nested-loop matching
- `multi_function.mlir` — both functions' regions in one document
- `rmw_cast.mlir` — reload through `memref.cast` and index casts
- `aliased_bases.mlir` — negative, index/output share a buffer
- `direct_index.mlir` — negative, no region emitted
- `unknown_call_scoping.mlir` — per-loop call scoping
- `trip_count_empty.mlir` — empty loop reports trip count 0

Cross-frontend equivalence (including randomized affine subscripts)
lives in `../tests/equivalence/`.

## Limitations

- Reduction recognition is limited to i64 `arith.addi` read-modify-write.
- MLIR `arith.addi` carries no overflow flags; emitted `overflow`
  fields are therefore always `false`. The LLVM frontend refuses
  `nsw`/`nuw` reductions because wrapping is unproven there.
- Alias analysis resolves views to their base; same-base views are
  refused unless their static ranges are provably disjoint (unit-
  stride rank-1 subviews/casts), which emits `proved_disjoint`.
  Dynamic or strided views stay conservative refusals.
- Region records are also embedded as `llvm.mlir.global` string
  constants (`__semantic_leases_region_N`) with the platform section
  (`__DATA,__sem_leases` on Mach-O, `sem_leases` on ELF), in region
  order. Translate with `mlir-translate --mlir-to-llvmir` and
  assemble to place the records where the runtime reader finds them;
  `tests/run_tests.sh` verifies this end to end.
