# DISTANCE — Runtime-Verified Dependence-Distance Contracts for Loop-Carried Loops

Status: proposal + implementation plan (no code yet). Date: 2026-12-12.
Baseline: Semantic Leases Stage 17 / `semantic-leases-v5_16` (`HANDOFF.md`).
Relationship: sibling to the indirect-update pass (this codebase) and
to `SEG_CERT_PROPOSAL.md` (FP numerics) — different pattern class,
different permission, same pass→contract→inspector→leased-executor shape.

---

## 1. One-liner and thesis

Your existing LLVM pass recognises loops whose iterations are
provably **independent** and leases them out conflict-free/atomic.
DISTANCE handles the complementary, currently-serialised class:
loops with **loop-carried dependences of known or measurable
structure** — 2-D dynamic programming, Gauss–Seidel sweeps,
blocked recurrences, sparse triangular solves — by emitting a
**dependence-distance contract** instead of an independence claim:

> "All carried dependences jump at least distance **d** in
> dimension(s) …; therefore iterations may execute in wavefront
> order (levels), parallel within a level, sequential across levels."

The runtime inspector **verifies the claimed distances from the
actual index/data stream** (fail-closed to sequential execution,
exactly like today's leases), and the executor schedules levels
through the existing backends. The compiler extracts the structure
before it is lost in lowering (§9 of `SEMANTIC_HINTS_SURVEY.md`);
the runtime re-checks it because distances through indirect
accesses are data-dependent and no static analysis can settle them.

**Why this is the most useful next pass:** carried loops are the
largest class of loops production compilers serialise outright.
LLVM's auto-paralleliser requires provable independence; OpenMP
DOACROSS requires the programmer to annotate and prove it. Scientific
codes are full of unannotated carried loops (DP tables, GS smoothers
in multigrid, triangular solves, recurrences) that today run
single-threaded. Unlocking them — without source changes, with a
sequential fallback that is *checked*, not assumed — is a bigger
win than another independence sub-pattern.

## 2. Prior-art positioning (checked against recent literature)

| Prior work | What it does | Gap DISTANCE occupies |
|---|---|---|
| Polyhedral compilers (Pluto, Pochoir, Tiramisu) | Static affine dependence analysis + proved scheduling/tiling | Requires static affine dependences and a recognised nest; fails on indirect/data-dependent distances; no runtime verification, no fail-closed fallback |
| OpenMP DOACROSS / `ordered` + taskloop | Programmer-annotated wavefront execution | Needs source modification + human proof; speculative-DOACROSS eval (arXiv '23) is programmer-driven with taskloop overheads |
| LoopFrog (MICRO '25) | In-core hardware hints for loop parallelisation | Core-internal hint mechanism; no compiler contract, no runtime-verified distances, no cross-device (CPU/GPU) scheduling |
| Speculative polyhedral multi-versioning ('20) | Runtime-versioned polyhedral transforms for repeated kernels | Repeated-kernel memoisation niche; static affine shapes only |
| Sparse fusion (SC '23), SpTRSV level accelerators (FPGA '24+) | Level-schedule *specific sparse kernels* | Library/format-specific (CSR triangular solves), not a general C-loop pass with contracts |
| Tensor/graph compilers (WingSpan '26, GALA '25) | Domain-specific sparse/graph scheduling | DSL-bound, not unmodified C/C++ loops through LLVM |

**The unoccupied combination:** (a) general C/C++ loop recognition
via LLVM SCEV/memory-dependence analysis, (b) contracts carrying
distance *bounds* rather than exact affine dependences, (c) runtime
measurement of actual distances through indirect streams (the
inspector machinery Semantic Leases already has), (d) leased
wavefront execution on CPU thread pool *and* Metal with
completion-gated levels, (e) fail-closed sequential fallback when
measured distances violate the contract.

## 3. Semantics: what a distance contract claims

For a loop nest over iteration vector `i` (1-D or 2-D in v1), a
carried dependence from iteration `i` to `j` (RAW/WAR/WAW through
memory) has **distance vector** `j − i`. The contract claims, per
dependence kind:

- `min_distance[d]` ≥ 1 per dimension `d` (or a lexicographic
  lower bound for triangular/2-D cases), and
- a **level function** `L(i) = Σ w_d · i_d` (weights from the
  contract, e.g. `w=(1,1)` anti-diagonals) such that every carried
  dependence goes from a strictly lower level to a higher one.

Execution rule: levels in increasing order; iterations within a
level are pairwise independent *by the claim* (verified, §4), so
they execute as an ordinary conflict-free leased window. Correctness
argument is the classical wavefront proof; crucially for FP
Gauss–Seidel, each cell still reads exactly the same
already-updated neighbours as in sequential order (west/north
neighbours lie on strictly earlier anti-diagonals), so the
per-cell operation sequence — and hence the bitwise result — is
identical to sequential execution. For DP (integer/exact ops)
equality is immediate.

**Blocked variant (distance > 1):** if `min_distance ≥ B` in the
loop dimension, chunks of ≤ B consecutive iterations are mutually
independent and may run in parallel internally, with chunks
committed sequentially — the 1-D generalisation (diamond/blocked
wavefront). This covers recurrences like `x[i] = f(x[i−d])` and
reduces level count by factor B (critical for GPU launch overhead).

**Indirect variant:** when dependences flow through an index array
(`x[idx[i]]` reads `x[idx[i−1]]`-style, or CSR triangular rows),
static distance does not exist; the inspector computes *levels*
directly: longest-path levelisation of the measured dependence
relation over the window (the SpTRSV trick, generalised to any
index stream the pass recognises). Claim becomes "levelisation
computed by inspector is a valid topological order", verified by
construction + a checker pass.

## 4. Architecture

```
LLVM pass (compiler/indirect_update_pass.cpp sibling analysis)
  SCEV + MemoryDependenceAnalysis on the nest:
    - carried dependences with affine subscripts -> distance vectors
    - indirect recurrence shape  x[idx[i]] = f(... x[idx[i-1]] ...)
      -> indirect-distance contract
  emits contract v2 extension:
    dependence: { carried: true,
                  min_distance: [d0, d1],       // or "measured"
                  level_weights: [w0, w1],
                  block_max: B }
        │
evidence (evidence.cpp): evaluate_window unchanged for bounds;
  NEW evaluate_wavefront(req, index stream...) -> Certificate
    fields: distance_status (Proved/Disproved/Unknown),
            measured_min_distance, level_count, max_level_width
  Inspector re-derives distances independently (validator pattern):
    affine case: check subscripts against claimed lower bounds
    indirect case: levelise + verify no intra-level dependence
        │  fail / Unknown -> Sequential permission (today's behaviour)
        ▼
pipeline: new permission WavefrontParallel in the lattice
  (Sequential < Wavefront < Atomic < Reproducible < ConflictFree
   in precedence of *preference*, orthogonal in legality:
   a wavefront lease requires distance evidence, not distinctness)
        │
executor (execution.cpp):
  per window: partition iterations by level (or B-blocks)
  for each level: submit as conflict-free leased batch
    CPU: CfThreadPool (backends.cpp)   Metal: CF batches (pipeline
    depth not usable across levels; levels are hard
    completion barriers - lease completes before next level issues)
  level width < threshold -> execute level inline sequentially
  (avoids launch/pool overhead on skinny fronts)
```

Key reuse: level batches are ordinary conflict-free windows, so the
pool, Metal CF path, lease lifecycle, abi/C-API and cost model all
apply unchanged. The new machinery is (i) frontend recognition,
(ii) distance evidence + validator, (iii) the level partitioner.

## 5. Implementation plan by phase

### Phase 0 — Spec freeze + corpus (1 week)
- [ ] Freeze contract extension (JSON under `requirements.dependence`),
  permission lattice change, level-function semantics for 1-D/2-D.
- [ ] Corpus: hand-written C loops — 2-D DP (edit-distance/NW
  alignment), Gauss–Seidel 5-point, blocked recurrence (d=4),
  LU-style triangular loop; each with sequential oracle.
  Negative corpus: distance-0 loop-carried (true recurrence),
  indirect-carried with runtime-violated distance.
- [ ] Checkpoint `_distance_checkpoints/pre_phase1/`.

### Phase 1 — Evidence + permission + CPU executor (no frontend) (4 weeks)
Files: `include/semantic_leases.hpp` (contract fields,
`Permission::WavefrontParallel`, cert fields `distance_status`,
`measured_min_distance`, `level_count`), `src/evidence.cpp`
(`evaluate_wavefront_window` + independent validator re-derivation;
serialize cert as `certv4` only if fields force it — decide by
audit), `src/pipeline.cpp` (permission mapping), `src/execution.cpp`
(level partitioner + per-level leased submission; sequential
fallback inline per level), `src/leases.cpp` (parse new fields,
reject `min_distance < 1` when claimed carried).
Input: hand-built contracts (experiments/tests), not yet the pass.
- [ ] Level partitioner: given index stream + level weights (affine
  iteration order = program order), group by `L(i)`; verify
  intra-level distinctness of destinations using existing bitmap.
- [ ] Tests in `stage6_tests.cpp`: DP/GS oracles bitwise-equal
  (integer DP exact; FP GS per-cell argument checked bitwise),
  violated-distance corpus falls back sequential and stays correct,
  skinny-front threshold path.
**Exit:** `--executor-tests` green; CPU wavefront ≥3× sequential
single-thread on 2048×2048 DP.

### Phase 2 — LLVM frontend recognition (4–6 weeks)
Files: `compiler/indirect_update_pass.cpp` (new recogniser alongside
the existing one — same pass, second pattern family; MLIR in Phase 5).
- [ ] Affine case: walk loop nests (1-D/2-D), collect memory
  accesses with SCEV subscript expressions; use
  MemoryDependenceAnalysis queries for carried dependences between
  iterations; compute GCD/Banerjee-style distance lower bounds for
  affine subscripts `A[a*i+b]` pairs; accept only when every carried
  dependence has a proved lower bound ≥ claimed `min_distance` and
  a valid level weighting exists (small linear check over ≤2 dims).
  Emit claim; runtime still verifies (defence in depth — a buggy
  frontend proof degrades to sequential, never to a wrong answer).
- [ ] Indirect case (stretch, gate on Phase-1 results): recognise
  `x[idx[i]]` read/write recurrence shape with monotonic `i`-order
  dependence through `idx[i−1]`-class accesses; emit
  `carried: "measured"` contract.
- [ ] Corpus through `opt -passes=indirect-update`: DP/GS/blocked
  recurrence emit distance contracts; negative corpus emits none
  (or emits with `measured` + runtime disproof -> sequential).
**Exit:** frontend corpus recognised; runtime executes end-to-end
from unmodified C++ (oracle-checked), `make gate` green.

### Phase 3 — Metal wavefront (3–4 weeks)
Files: `src/metal_backend.mm` (reuse CF submit path per level),
`src/execution.cpp` (level→batch mapping; `pipeline_depth` does
not apply across levels since levels are dependent — hard barrier
per level, measure launch overhead vs block size B).
- [ ] Level batches submitted as today's conflict-free Metal
  batches; host-side level partition uploaded once per window.
- [ ] Blocked wavefront (`block_max=B`) to cut level count; sweep B.
**Exit:** `--metal-tests` wavefront case bitwise vs sequential;
2000×2000 DP on Metal ≥ CPU pool time at equal core count claim
(measured, reported honestly if launch overhead dominates).

### Phase 4 — Evaluation (3 weeks)
New experiment `--wavefront` in `experiments.cpp`:
- Workloads: DP 512²–4096², GS 5-point sweeps (many iterations,
  FP bitwise check), blocked recurrence d∈{2,4,16,64}, skinny DP
  (64×16384 — narrow front, expect sequential win; report it),
  indirect triangular recurrence (hand CSR, levelised).
- Baselines: sequential single-thread; OpenMP `ordered` DOACROSS
  hand-written version (the programmer-annotated incumbent);
  naive `#pragma omp parallel for` (incorrect — shown only to
  quantify the race the contract prevents, clearly labelled).
- Metrics: time, speedup vs sequential, level-width histogram,
  inspector overhead %, fallback rate on violated-distance inputs.
**Pre-registered criteria:** (a) bitwise-equal to sequential on all
exact corpora, 0 violations; (b) ≥3× vs sequential on square DP at
2048² on CPU pool; (c) within 20% of hand-written OpenMP DOACROSS
on DP/GS (automation parity is the claim — beating a hand-tuned
baseline is not required); (d) skinny-front case correctly falls
back / stays within 10% of sequential.

### Phase 5 — Optional extensions (only on Phase-4 evidence)
- [ ] MLIR affine-dialect recognition (MLIR affine dependence
  utilities make this cheaper than LLVM; do MLIR *first* if Phase-2
  LLVM analysis proves painful — decide at Phase-2 start).
- [ ] CSR triangular-solve levelisation as an experiments-only
  backend path (SpTRSV-shaped contract from sparsity pattern).
- [ ] Diamond tiling (2-D blocked wavefront with tile ≥ cache) —
  subsumes blocked variant for stencils; overlaps FEATURE_LIST F1.4.

## 6. Risks and kill criteria

| Risk | Mitigation / kill rule |
|---|---|
| Frontier too narrow (skinny problems serialise anyway) | Level-width threshold → sequential path; report negative case (criterion d) |
| Metal launch overhead per level (2048 levels = 2048 launches) | Blocked wavefront B; if Metal still loses at B=64, ship CPU-only wavefront and say so |
| LLVM dependence analysis too weak to recognise real nests | Pivot recognition to MLIR affine (Phase 5 item pulled forward); or accept hand-contract API + experiments (still publishable executor result) |
| LoopFrog reviewers: "in-core hints already parallelise loops" | Position on *verified distances + cross-device + indirect*, benchmark against sequential/OpenMP-DOACROSS, cite LoopFrog explicitly |
| FP GS order sensitivity | Per-cell operand argument (§3) holds only for anti-diagonal order; restrict FP claim to weights (1,1) and verify bitwise in tests; other weights integer/exact only |

## 7. Timeline

| Phase | Weeks (cum.) | Deliverable |
|---|---|---|
| 0 Spec + corpus | 1 (1) | frozen contract, oracles |
| 1 Evidence + CPU executor | 4 (5) | hand-contract wavefront on CPU pool |
| 2 LLVM recognition | 4–6 (11) | unmodified C++ → contract → correct parallel run |
| 3 Metal wavefront | 3–4 (15) | GPU level batches, launch-overhead data |
| 4 Evaluation | 3 (18) | `--wavefront` CSVs vs criteria |
| 5 Optional (MLIR/CSR/diamond) | 4+ (22+) | only on evidence |

Target venues: CGO/CC (pass + runtime systems fit) after Phase 4;
workshop earlier on Phase-1/2 results. Artifact: existing gate +
`--wavefront` mode + corpora.

## 8. Alternatives considered and rejected (for the record)

- **Gather-rescue pass** (`y[i]=A[idx[i]]` dense-out, sort-for-locality):
  useful and easy (reuses segment-sort machinery), but same theme as
  the existing indirect pass — not "something different".
- **Stencil temporal-blocking pass**: overlaps mature polyhedral
  (Pochoir/Pluto) and FEATURE_LIST F1.4; contribution claim weak.
- **Pure-kernel memoisation pass** (cache invariant loop results across
  calls, generation-verified): sparse prior art but narrow win
  condition (only repeated identical inputs) and correctness rests on
  digest strength — weaker story.
- **Atomic-reduction determinisation pass**: valuable, but it is
  SEG_CERT_PROPOSAL's frontend rather than a new pass family.

## Appendix — file-change inventory

| File | Phase | Change |
|---|---|---|
| `semantic-leases-v5_16/include/semantic_leases.hpp` | 1 | distance contract fields, `WavefrontParallel` permission, cert fields |
| `semantic-leases-v5_16/src/evidence.cpp` | 1 | `evaluate_wavefront_window`, independent distance validator, serialization audit |
| `semantic-leases-v5_16/src/execution.cpp` | 1,3 | level partitioner, per-level leased submission, inline-sequential small levels |
| `semantic-leases-v5_16/src/pipeline.cpp` | 1 | permission mapping for distance evidence |
| `semantic-leases-v5_16/src/leases.cpp` | 1 | parse/validate new dependence fields |
| `semantic-leases-v5_16/src/backends.cpp` | 1 | none expected (CF pool reused) |
| `semantic-leases-v5_16/src/metal_backend.mm` | 3 | level→CF-batch mapping, partition upload |
| `compiler/indirect_update_pass.cpp` | 2 | SCEV/MemoryDependence carried-dependence recogniser |
| `mlir/lib/SemanticLeasesPass.cpp` | 5 | affine recognition (optional pull-forward) |
| `semantic-leases-v5_16/src/experiments.cpp` | 4 | `--wavefront` mode |
| `schema/semantic_requirements.schema.json` | 1 | optional distance fields |
