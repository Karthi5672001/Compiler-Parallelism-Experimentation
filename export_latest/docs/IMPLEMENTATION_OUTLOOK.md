# Implementation Outlook — plans A–O against the current compiler

Question: how can each plan be looked into *in this compiler*
(Stage 17, `semantic-leases-v5_16/`)? Per plan: anchors that
already exist, missing substrate, smallest first spike, blocker.
Order at the end. Cross-plan rules from `INTEGRATION_PLANS.md` §8
and `FOCUS_B_D.md` apply throughout (one fused inspector scan,
one certv3 bump, classifications recomputed post-transform).

## Tier 1 — anchors exist, spike now

### D. SEG-CERT — start with Phase 1 library (no frontend needed)
Anchors: `FloatExecutionBackend` (hpp:921-944),
`execute_region_fp` (`execution.cpp:1482`), fixed-tree kernel
`fp_tree_apply_range` (`backends.cpp:783`), Metal FP kernels +
`test_fp_executor_slot` (`metal_tests.cpp:646`), NumericalModes
experiment (`numerical.cpp`) as bound-harness seed.
Missing: `deltas` generalisation (delta is hard-wired
`float(work(i))*2^-10`, `backends.cpp:794`), segment plan
(new `src/fp_segment.cpp`), cert FP fields.
First spike (days): standalone segment-plan + bounds library
with mpmath goldens and randomized bound harness — zero changes
to existing paths (`plan==nullptr` keeps legacy bitwise).
Blocker: none for Phase 1; Metal Fp64Accum impossible (no
`double` in MSL) — ladder is capability-filtered by design.

### B. DISTANCE — Phase 1 on hand contracts
Anchors: `evaluate_window` (`evidence.cpp:98`) + validator split
(`evidence.cpp:354`), permission lattice + `determine_permission`,
`CfThreadPool` (`backends.cpp:361`), Metal CF submit path,
`run_v5_pipeline` (`pipeline.cpp`).
Missing: `WavefrontParallel` permission, distance cert fields,
tiled level executor.
First spike: DP/GS oracles + tiled executor behind hand-built
contracts in an experiments mode (`--wavefront`); gate ≥2x @4096²
through the real pipeline (prototype was standalone OpenMP).
Blocker: certv3 design shared with D (do once, FOCUS_B_D).

### E. DENSITY — Phase 0 already measured; Phase 1 executor mode
Anchors: fused inspector scan (density counts ride along),
`generate_workload` patterns, sequential/CF execution loops.
Missing: compact-stream execution mode, density cert fields,
signed-zero handling.
First spike: re-measure at ≥8x-cache sizes (Phase 0 gate),
then compact executor path in experiments.
Blocker: sampling must not be fooled by clustered zeros near θ
(exact count before committing — designed in).

### N. CERTIFIED WRITE STREAMS — smallest cert consumer
Anchors: distinctness bitmap + span already computed
(`evidence.cpp:231-249`); near-memory staging/`NearMemoryStats`;
Metal staged transfer accounting.
Missing: coverage cert fields + validator re-derivation.
First spike: coverage disposition + staging-model byte counts
(2-3 days after certv3). Validates the shared substrate cheaply.
Blocker: none structural.

### J. MEMORY SEMANTICS — Phases 1-2 are parser+evidence work
Anchors: `requirements.memory` parsing (`leases.cpp:306-321`),
`ObjectGenerations`, index min/max already in the scan,
lease lifecycle for producer-consumer.
Missing: `memory_classes` grammar, advisory/exact split,
policy model.
First spike: schema+parser+advisory-only classes (no policy
effect) with garbage-class safety tests; then exact read-only
verification. Frontend emission last (Phase 3).
Blocker: hardware half is gem5-only (Phase 6) — software phases
stand alone.

### C. STREAMPAIR — measurement first, code second
Anchors: CPU loops in `backends.cpp`, inspector index stream.
Missing: nothing structural; benefit unproven at DRAM sizes.
First spike: Phase 0 rerun at ≥256 MB working sets (days);
only then a `prefetch_distance` knob in CPU loops.
Blocker: benefit gate (1.20x measured only at cache-resident 32 MB).

## Tier 2 — substrate-gated or demonstrator-gated

### Shared substrate (do before Tier-1 cert work): certv3 + fused inspector
One serialization bump carrying B/D/E/J/N fields; one scan
computing bounds+segments+distances+coverage+classes.
Files: `evidence.cpp:17-52` (serialize/measure), `hpp:174-203`
(Certificate), `pipeline.cpp`, `execution.cpp` preflight.
This is FOCUS_B_D's locked first step - everything Tier 1
except D's standalone library waits on the field layout.

### I. ML-GATED VERIFICATION — branch exists, gate failed
State: `semantic-leases-ml/` shadow stage complete
(1600-row dataset, trainer, LOPO: dispatch PASS 0.148 vs 0.618,
fact recall FAIL 0.75). Next step defined in
`THEORY_ML_VERIFICATION.md` §7: feature v3 (adjacent-64 sample,
modal-diff) + GBM, same gate. Spike: ~1 week in the branch.
Blocker: none technical; discipline (no live mode before gate).

### A. GUARD — demonstrator before pass
Anchors: LAA runtime-check machinery (in LLVM, reusable),
existing pass plugin build. Missing: everything (no versioning
code today).
First spike: hand-written multi-body integrad in experiments
(Phase 1 of PLAN_A) with kill gate ≥1.3x geomean vs best single
body. Only then the pass.
Blocker: measured dispatch-only benefit ~1.05x - NT-body term
unproven on ARM.

### L. ARD — reuse D, add recognition
Anchors: SEG-CERT bounds (admissibility), existing pass
infrastructure, Metal simdgroup matmul as substitute engine.
Missing: descriptor recognition (matmul/scan/reduce shapes),
binding/checking runtime.
First spike: hand descriptors + substitution checker for
segmented_reduce only (D's plan makes this nearly free).

## Tier 3 — infrastructure or hardware blocked

### F. DEFER / G. LIVING BINARY — JIT + persistence infrastructure
Anchors: ORC JIT available via LLVM libs; Stage-16 HMAC signing;
Plan G manifest = unified B/D/E/J contracts.
Missing: IR-blob emission with size caps, signature-keyed cache,
background compilation thread, on-disk signed cache.
Realistic first step: G Phase 0-1 (schema + emitter + executor
reading from manifest) - all software, no JIT yet.

### H. CONSTRAINT BINARIES — Phase 0 is a gem5 study
Anchors: receptor analyses (MemorySSA/SCEV) already run by the
existing pass; B/D/E as consumers.
Missing: encoding emission (region DAG templates), random-schedule
equivalence fuzzer, gem5 constraint scheduler.
First step: Phase 0 oracle headroom in gem5 (2-3 wks) decides if
the hardware term exists; software scheduler (Phase 1) does not
need gem5.

### K. SEEDED — gem5-gated
Anchors: pass machinery for section emission; profile data.
Missing: gem5 predictor-seeding hooks (nonexistent today),
loader seed writer.
First step: oracle-seed headroom in gem5 (Phase 0 of PLAN_K).

### M. NEGOTIATED BINDINGS — needs ≥2 mechanisms landed
Anchors: cost model (scoring), certificate (binding record),
executor dispatch.
Missing: intent algebra (derivable from §8 interactions today),
solver.
First step: conflict matrix document + solver skeleton over
hand capability tables; real evaluation waits for B+D.

### O. REUSE LIFETIME — policy model now, gem5 for the claim
Anchors: same evidence machinery as J (shares Phase 1-2 work);
static reuse estimation techniques (2024/25) for advisory half.
Missing: reuse/last-use descriptors, hybrid policy model.
First step: fold advisory classes into J's Phase 1 grammar;
exact last-use verification as a Phase 2 extension.

## Recommended order to look into implementation

1. certv3 + fused-inspector substrate (days, unblocks 5 plans)
2. D Phase 1 segment library (standalone, parallel with 1)
3. N coverage (validates substrate end-to-end, days)
4. B Phase 1 tiled executor on hand contracts
5. E Phase 0 rerun + Phase 1 compact mode
6. J Phases 1-2 (schema, verification; advisory-first)
7. C Phase 0 measurement (cheap go/no-go)
8. I feature-v3 spike in existing branch (theory-prescribed)
9. A Phase 1 demonstrator (kill-gated)
10. G Phase 0-1 schema/emitter; L segmented-reduce binding
11. H Phase 0 gem5 study; K Phase 0 gem5 study; M after B+D; O with J/gem5

## PC note

`pc_transfer/` carries all plan docs. Implementation should land
on the Mac mainline first (source of truth), then merge to PC
preserving NVPTX files (see pc_transfer/MANIFEST.md). The
`semantic-leases-ml/` branch is the only diverged code; keep it
isolated until its gate passes.
