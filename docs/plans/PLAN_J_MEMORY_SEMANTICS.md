# Plan J — SEMANTIC MEMORY SPACES: Implementation Plan for the Test Compiler

Standalone plan. Target: the Semantic Leases test compiler
(`semantic-leases-v5_16/`, Stage 17) with its LLVM/MLIR
frontends. Devices: **ARM64/x86-64 CPU ✓ (software-verified
classes + policy model) · Metal ◐ (only residency/policy that
Metal exposes) · coherence hardware ✗ on this machine (gem5/
RTL phase, if ever)**.

Prior-art position (surveyed 2021–2026): hardware metadata
channels exist (Intel MPK, CAT; ARM MPAM; MTE; CHERI), coherence
protocols are actively redesigned (HeteroGen HPCA'22, Concordia
FAST'21, federated coherence '25), and compiler-directed
coherence was studied (IPDPS'02, COMPSAC'17) with DeNovo
(PACT'11) as the conceptual ancestor. The unoccupied point this
plan targets: **per-object semantic classes extracted by a
general C/C++ compiler, carried as signed binary descriptors,
runtime-verified before use, and consumed for coherence/cache
policy decisions with AOT fallback.** The hardware half is
explicitly a later modelling phase; the compiler/runtime half is
fully implementable here.

---

## 1. Concept (short recap)

The compiler already knows, per object and per region: is it
written here at all (read-only), which object does an index
stream write into (index vs payload), is it shared across
windows or private, is it streamed once or reused, does a
producer window feed a consumer window with a happens-before
edge. Today those facts die after one optimisation. SEMANTIC
MEMORY SPACES preserves them as a `memory_classes` contract
extension, verified by the runtime (the same evidence pattern as
bounds/distinctness), and consumed by (a) the executor's policy
model now, (b) a coherence model later.

## 2. Split: what is implementable where

| Half | Where | This plan |
|---|---|---|
| Class extraction in frontends (LLVM + MLIR) | test compiler | ✓ Phase 3 |
| Contract/schema/certificate fields | `semantic-leases-v5_16` | ✓ Phases 1–2 |
| Runtime verification (fail-closed) | inspector/validator | ✓ Phase 2 |
| Executor policy consumption + stats | CPU/near-memory/Metal backends | ✓ Phase 4 |
| Coherence controller (directory states, class buffer, handoff) | gem5/RTL | ✗ not available here; Phase 6 is a modelling plan only |

## 3. Contract extension design (Phase 1)

`requirements.memory` gains an optional array (absent = legacy,
byte-identical):

```json
"memory_classes": [
  { "object": "x",   "class": "read_only_shared" },
  { "object": "idx", "class": "index_stream" },
  { "object": "y",   "class": "streaming" },
  { "object": "out", "class": "producer_consumer",
    "producer_window": 0, "consumer_window": 1 }
]
```

Class grammar v1 (closed set, fail-closed on anything else):

- correctness-bearing (must be verified before use):
  `read_only_shared`, `thread_private`, `producer_consumer`
- advisory (policy only, never correctness):
  `streaming`, `persistent`, `index_stream`

Rules: objects are the region's declared inputs/outputs (no new
name grammar); `producer_consumer` requires distinct window ids
and a declared ordering; `read_only_shared` is incompatible with
being an output; duplicates are rejected. Parser lives beside
the existing `requirements.memory` parsing (`leases.cpp:306-321`)
and follows its style: validate everything, throw on the first
violation, default to legacy.

## 4. Verification semantics (Phase 2)

Per class, the runtime discharges a check using data it already
inspects. None of these are new scans in v1.

**read_only_shared (index-stream based).** The only writes to an
object in this executor are through the region's own indirect
stores. The inspector already scans the whole index stream for
bounds and distinctness; the same pass records
`min/max(index[i])`. The claim is proved iff the object's
`[base, base+size)` range does not intersect
`[min_index, max_index]` of the writing stream, or the object is
not the store target at all. This is exact and free (fused into
the existing scan). Any intersection ⇒ Disproved ⇒ fallback to
default policy (never executes a policy that assumes read-only).
Cross-window mutation is covered by the existing
`ObjectGenerations`: a generation change between certification
and use invalidates the class exactly like a lease.

**thread_private (generation based).** In the executor's model,
windows run under the lease manager; a private object must show
`data_generation` unchanged across the window and no other
window in the invocation listing it as shared. Verified from
generations + per-window object lists; violation ⇒ fallback.

**producer_consumer (sequence based).** Verify window order
`producer_window < consumer_window`, that both touch the object,
and (when the executor pipelines) that the consumer's lease is
issued only after the producer's completion transition. This is
the existing lease lifecycle check, applied to a declared pair;
violation ⇒ fallback to default coherence policy.

**Advisory classes** are recorded only; they influence the policy
model and are *never* read by any correctness path (tested by the
garbage-class test, §7).

Certificate fields (`Certificate`, hpp:174-203): extend the
existing certv3 work item (FOCUS_B_D shared substrate) with
`memory_classes` summary: class name, disposition
(Proved/Disproved/Advisory), witness digest of the deciding data
(index range digest for read-only, generations for private,
sequence ids for handoff). Serialization and
`measure_certificate_bytes` audit as usual; the validator
(`evidence.cpp:354`) re-derives each disposition independently
(different loop shape from the evaluator, per the existing
pattern).

## 5. Executor/policy consumption (Phase 4)

**CPU + near-memory (software model):** policy table per class
consumed by the cost model and the near-memory staging model:

| Class | Modelled policy | Measured counter |
|---|---|---|
| read_only_shared | no write-back / directory hits for object | simulated coherence accesses saved |
| thread_private | no sharing traffic | simulated invalidations saved |
| producer_consumer | forward instead of invalidate | handoff events |
| streaming | bypass / no reuse allocation | misses avoided (model) |
| persistent | pin / protected ways | hit-rate delta |
| index_stream | separate from payload conflict-wise | conflict misses |

These are model-level numbers (honestly labelled: simulated, not
hardware counters) reported in `--benchmark`-style CSV via a new
`--memory-classes` experiment mode.

**Metal:** only what Metal exposes can be honoured (residency
mode for persistent classes; staging decisions). Metal has no
cache-control API, so the backend records classes and applies
only residency/staging; the rest is advisory (documented).

## 6. Frontend emission (Phase 3)

LLVM pass (`compiler/indirect_update_pass.cpp`, sibling analysis):
- read-only object: `MemoryLocation`/AA ModRef over the region's
  accesses (no write to the object in the nest) + not an output.
- index vs payload: GEP base identity of the stream feeding a
  load/store target.
- streaming vs persistent: loop nesting depth / reuse distance
  estimate (access count vs footprint) as an advisory heuristic,
  marked advisory in the contract.
- producer_consumer: carried dependence distance between windows
  (reuse DISTANCE's SCEV machinery when it lands; v1 uses
  window-order indices).
MLIR pass: same via `affine`/`scf` memory effects (`MemoryEffectOpInterface`).

## 7. Phases, gates, files

**Phase 0 (1 wk):** spec freeze + pristine checkpoint
`_memclass_checkpoints/pre_branch/`; record `make gate` baseline.

**Phase 1 (1–2 wks):** schema + parser + `SemanticRequirements`
fields. Files: `include/semantic_leases.hpp`, `src/leases.cpp`,
`schema/semantic_requirements.schema.json`. Gate: legacy
contracts parse identically (stage5 tests green), round-trip
tests.

**Phase 2 (2–3 wks):** verification in `evidence.cpp` (fused into
the existing window scan) + certificate fields + validator
re-derivation. Gate: forged/mutated class certificates rejected;
legacy certificates byte-identical (certv3 audit).

**Phase 3 (3–4 wks):** frontend emission both passes. Gate:
corpus emits expected classes; negative corpus emits none.

**Phase 4 (2–3 wks):** policy model + stats in `backends.cpp` /
near-memory model + Metal advisory handling + `--memory-classes`
experiment mode. Gate: model outputs deterministic; class
dispositions match the policy table.

**Phase 5 (2 wks):** evaluation: workloads SpMV (index/payload),
stencil (streaming), pipeline (producer-consumer), thread-local
reduction (private). Metrics: simulated directory/invalidation
traffic, modelled misses, verification overhead, correctness.
Pre-registered: no regression >2% on gate benchmarks at equal
correctness; ≥30% simulated coherence-traffic reduction on SpMV/
pipeline classes for the claim to stand.

**Phase 6 (later, hardware):** gem5 coherence model (directory
states per class, class buffer keyed by PC, handoff path). Out of
scope until the software half passes Phase 5.

## 8. Test suite

- **Parser:** legacy default; all classes accept/reject table;
  duplicate object/class rejection; producer/consumer window
  rules; schema validation.
- **Verification (core):** read-only proved when index range is
  disjoint from object; disproved when intersecting (crafted
  index); private disproved by generation bump between certify
  and execute; handoff disproved by reversed window order;
  every disproval ⇒ default policy and correct execution.
- **Garbage classes:** random/adversarial class sets on the
  corpus ⇒ results oracle-identical (advisory classes and
  fallback path can only change policy, never values).
- **Forged certificates:** tampered disposition/witness digest
  rejected by `validate_certificate`.
- **Determinism:** policy model and certificate serialisation
  byte-identical across repeated runs.
- **Regression:** `make gate` green, legacy output bitwise
  identical, sanitizer build clean, Linux VM CPU run.
- **Performance/overhead:** verification adds no extra scan in
  v1 (fused) — assert measured inspector delta <2% at N=200k.

## 9. Positioning and risks (honest)

- Must cite and differentiate from DeNovo (region coherence),
  COMPSAC'17 compiler-coherence work, MPK/MPAM/MTE/CHERI
  (metadata channels), Memento (compiler-assisted cache policy).
- The defensible contribution: per-object semantic classes from a
  general compiler, verified at runtime with the existing evidence
  machinery, consumed as policy with AOT fallback. It is a
  systems composition (medium differentiation), not a new concept.
- Main risks: MPK/MPAM reviewers ("16 keys are enough"); model-
  level results dismissed as simulation; class extraction
  precision (streaming/persistent heuristics are advisory by
  design, so they cannot break correctness).
- Kill criterion: Phase 5 <30% simulated traffic reduction on the
  claim workloads or >2% gate regression ⇒ document negative,
  keep classes as metadata only.

## 10. Interactions with B/D/E

Shared certv3 bump and fused inspector (one scan computes bounds,
span, index range, segments, distances, classes). No shared mutable
state; classes are per-object policy, independent of FP association
and level schedules. Combined FP+wavefront corpora keep the
composition rules from INTEGRATION_PLANS §8 (bitwise claims only
where association is pinned).

## 11. Crowding audit (double-checked 2026-12-12, arXiv + OpenAlex)

How crowded is each component? Scale: ●●● saturated,
●● active but open niches, ● sparse.

| Component | Crowding | Representative recent work |
|---|---|---|
| Hardware metadata/protection channels | ●●● | libmpk (arXiv:1811.07276, 2018), ERIM (arXiv:1801.06822), Intel CAT, Arm MPAM (IEEE TC 2022), MTE compilers (arXiv:1802.09517; Multi-Tag AsiaCCS'23; GPUArmor arXiv:2502.17780), CHERI-SIMT (ASPLOS'25), Arm Permission Overlay Extension (Complets, arXiv:2607.05569, 2026) |
| Coherence protocol redesign | ●●● | DeNovo (PACT'11), Concordia in-network coherence (FAST'21), HeteroGen (HPCA'22), Neat coherence (arXiv:2107.05453), federated coherence for disaggregation (arXiv:2504.16324, 2025) |
| Compiler-guided cache partitioning | ●● | "Effective Cache Apportioning for Performance Isolation Under Compiler Guidance" (arXiv:2102.09673, 2021) - closest hit: compiler guidance already drives cache partitioning |
| Compiler-assisted cache policy | ●● | Memento register-file cache (ISCA'24); NUMA placement hints (CLUSTER'24) |
| Compiler-directed coherence | ● | COMPSAC'17; IPDPS'02 - old hits, no 2021+ follow-up found |
| Producer-consumer handoff in coherence | ● | only broad disaggregation/CXL coherence work (arxiv:2504.16324); no compiler-descriptor version found |

**Verdict: moderately crowded overall, with the intersection
narrow but unoccupied.** The two closest threats are
2021 cache apportioning (compiler guidance already reaches the
cache partitioning decision) and DeNovo (region-based coherence
already uses program discipline). Plain "compiler hints to
memory policy" is therefore taken; what remains defensible is
the *verified per-object class descriptor* (checked before use,
fail-closed - unlike MPK/MPAM which are OS-assigned trusts) plus
producer-consumer *handoff* as a first-class class, evaluated
against a baseline coherence protocol. Without the verification
angle and a measured gem5 win, this would be judged an
incremental composition of MPK + DeNovo + Memento; with them it
is a medium-differentiation systems paper (workshop-to-main-track
realistic, ISCA/ASPLOS main track unlikely without the hardware
result).

## Completion roadmap (2026-12-12) — steps to done

Status: Phases 1-3 implemented (grammar, verification, LLVM
emission); Phase 4 mode exists (`--memory-classes`, reporting).
Remaining:

1. **Executor enforcement.** Dispositions currently recorded;
   make them load-bearing: thread_private windows skip sharing
   traffic model paths, producer_consumer gates consumer lease
   issue on producer completion (already sequential by window
   order - assert + test), read_only lines excluded from
   writeback accounting in the model.
2. **MLIR emission.** Memory-effect-based classification in
   SemanticLeasesPass (same classes from memref effects).
3. **Frontend precision.** Replace heuristic streaming/
   persistent labels with static reuse-profile estimation
   (2024/25 techniques); measure class accuracy vs runtime
   truth on corpus.
4. **Phase 6 gem5 coherence model.** Directory states per class,
   class buffer, handoff path; evaluate vs baseline coherence
   (the hardware claim). Timeboxed; negative result acceptable.
Close-out: steps 1-3 done; 4 scoped/decided with measurements.
