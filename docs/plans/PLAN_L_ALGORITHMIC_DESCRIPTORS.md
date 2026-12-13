# Plan L — ARD: Algorithmic Region Descriptors

Standalone plan. Devices: **CPU ✓ (software substitution + bounds),
Metal ✓ (FP32 kernel substitution with SEG-CERT bound checks),
tensor engines ◐ (modelled/substituted where available)**.

Differentiation: medium. Adjacent prior art is substantial (skeletons,
MLIR named ops, AMX/SME, GPU work graphs, DX100, TACO);
the unclaimed composition is descriptors extracted from
unmodified C loops, surviving into the binary, bearing
checkable refinement contracts, and licensing runtime
substitution across heterogeneous engines. Sweep was partial
(Crossref rate-limited) - treat as provisional.

---

## 1. Concept

A region in the binary carries: (1) an **algorithm descriptor**
(e.g., dense matmul with shapes/strides/precision; prefix scan
with operator id; segmented reduction; sort with comparator
contract), (2) a **refinement contract** (bitwise, bounded-error
with SEG-CERT tolerance fields, or observable-output
equivalence), and (3) the **reference body** (ordinary compiled
code). Any consumer - library, tensor engine, DMA, near-memory
unit, accelerator - may *substitute* an implementation that
satisfies the contract; a checker validates the substitution on
the actual data or by construction. The reference body keeps the
binary compatible everywhere, exactly like L0 in Plan H.

Why this matters: tensor engines (AMX/SME) and accelerators
*change FP association*, so substitution is only sound with a
refinement contract that admits bounded error - which is
SEG-CERT's machinery (Plan D). ARD without numeric contracts is
unsound for FP; with them it becomes a coherent programme:
the binary states algorithmic intent, engines propose
implementations, numeric contracts decide admissibility.

## 2. Descriptor families (v1)

```json
"algorithm_descriptors": [
  { "region": 0, "family": "matmul",
    "m": 1024, "n": 1024, "k": 1024, "dtype": "f32",
    "a_stride": [1024, 1], "b_stride": [1024, 1],
    "refinement": { "kind": "bounded",
                    "rel_tol": 1e-5, "abs_ulps": 2.0 } },
  { "region": 1, "family": "scan", "op": "add",
    "refinement": { "kind": "bitwise" } },
  { "region": 2, "family": "segmented_reduce", "op": "add",
    "refinement": { "kind": "bounded", "rel_tol": 1e-6 } }
]
```

v1 families: `matmul`, `scan` (exclusive/inclusive, op id),
`segmented_reduce`. Later: `sort` (comparator contract +
stability), `fft`, `spmv` (structure descriptor).

## 3. Substitution and checking

- **Candidate implementations:** reference body (always legal);
  library call (BLAS/oneDNN via dlopen with fallback);
  hardware engine (Metal simdgroup GEMM in this workspace;
  AMX/SME in a hardware model); alternate association modes
  (SEG-CERT tree/partial4/fp64accum).
- **Admissibility check:**
  - bitwise contract: run both on the window, memcmp (or per-mode
    fixed-association argument + spot check);
  - bounded contract: SEG-CERT's bound machinery certifies the
    substitute's error bound against the contract (per segment),
    fail-closed;
  - observable contract: compare declared outputs only.
- **Binding record:** chosen implementation, contract, check
  result, and oracle digest recorded in the certificate.
- **Fallback ladder:** engine rejects (unsupported shape) →
  library → reference. Never a silent downgrade of a *bitwise*
  contract.

## 4. Benefit estimation (method)

- **Engine speedup**: measured per family on this M4 - matmul
  (Metal simdgroup vs scalar/NEON CPU), scan (tree vs sequential
  measured earlier 0.83 vs 0.54 ms for tree/seq - note tree is
  slower; partial4 0.32), segmented reduce (SEG-CERT measurements).
  Report achieved vs reference per shape.
- **Contract cost**: bitwise checking = 2x execution (run both)
  unless association-fixed argument applies; bounded checking =
  bound computation only (no reference run) - this is ARD's
  practical advantage over bitwise-only substitution.
- **Admissibility rate**: fraction of regions whose contract
  admits the fastest available engine (e.g., tensor engine FP32
  passes 1e-5 but not 1e-7).
- Kill gate: engine substitution must beat reference by ≥1.3× on
  at least one family while admissibility ≥50% of regions.

## 5. Phases

**Phase 0 (1 wk):** freeze descriptor schema v1 + refinement
contract fields (reuse SEG-CERT's tolerance grammar); corpus of
matmul/scan/segmented-reduce kernels; baseline measurements.
**Phase 1 (3-4 wk):** LLVM pass recognises the three families
(loop-shape + access-pattern matching, reuse the existing
indirect pass infrastructure); emits descriptors + reference body
untouched; MLIR pass optional later.
**Phase 2 (3-4 wk):** runtime binding + checking: library
substitution (dlopen BLAS/accelerate) and Metal simdgroup matmul;
SEG-CERT bound check for FP families; certificate fields.
**Phase 3 (2-3 wk):** evaluation: shapes sweep, refinement
tightness sweep (which tolerances admit tensor engine), overhead
of checking, vs reference.

## 6. Test suite

- **Contract soundness:** for each family, substitute an
  intentionally wrong implementation (off-by-one scan, transposed
  matmul, wrong comparator) - checker must reject; substitute a
  correct-but-different-association implementation - accepted
  only under bounded contract, rejected under bitwise.
- **Bound never violated:** randomized FP corpora: achieved error
  (double-double oracle) ≤ contract bound for every accepted
  substitution.
- **Fallback:** engine unsupported shape ⇒ library ⇒ reference,
  results oracle-identical; certificate records the ladder.
- **Determinism:** binding decisions deterministic given inputs
  and model version; certificate digest stable.
- **Regression:** gate suite green, legacy path (no descriptors)
  byte-identical.
- **Security:** forged descriptor/contract rejected by signature;
  a descriptor cannot widen the contract it was signed with.

## 7. Prior-art audit

| Prior art | Delta |
|---|---|
| Algorithmic skeletons (Cole) | Functional-language patterns, compile-time; no binary carrier, no refinement checking, no engine substitution |
| MLIR linalg named ops | Compiler-internal IR that is lowered away; ARD survives into the binary |
| Intel AMX / ARM SME | Hardware matmul instructions targeted by compilers; ARD is a region-level contract, engine-agnostic, with a reference body |
| GPU work graphs | Dynamic dispatch among shader nodes; no verified algorithm descriptors from a general compiler |
| DX100 (ISCA'25) | Programmable data access for indirection; not algorithm-level intent |
| TACO / Tensator | DSL-driven sparse codegen/hardware; ARD starts from unmodified C |
| Loop-idiom recognition (LLVM) | Compile-time substitution to library calls (memcpy etc.); ARD defers substitution to runtime with contracts |

## 8. Risks

- Engine shapes mismatch (tensor engines need specific tiles) →
  fallback ladder, admissibility metric.
- FP contract looseness (bound too tight for tensor engine) →
  measured admissibility rate decides.
- Prior art adjacency (skeletons, work graphs) → position as
  verified substitution, not descriptor invention.
- Hardware engines absent on M4 → Metal simdgroup as the
  stand-in; AMX/SME only modelled.

## 9. Interactions

- × SEG-CERT: bound machinery is the admissibility checker for
  FP substitution - one theory, two papers (D = the contract;
  L = the consumer).
- × B/D: descriptors are another region fact in the shared
  certv3 substrate.
- × H: ARD descriptors are a special case of H's `alternatives`;
  if H lands, L becomes its engine-binding consumer.
