# Plan H — Constraint-Carrying Binaries (Full Plan)

Standalone implementation plan for the radical proposal:
**the binary's primary content is constraints; machine code is
one advisory linearization.** Work from this file alone.
Companions: `docs/SEMANTIC_HINTS_SURVEY.md` §9 (loss taxonomy),
`docs/INTEGRATION_PLANS.md` (measured terms reused in §7),
`docs/THEORY_B_D.md` (level-schedule proofs), `PLAN_G_LIVING_BINARY.md`
(persistence layer this plan plugs into).

---

## 1. Concept in detail

### 1.1 The inversion

Today the compiler answers every question (order, tiling,
algorithm, precision) at build time with the least information,
encodes only the answers, and modern hardware then spends
enormous transistor/energy budget re-guessing the questions
(dependence speculation, prediction, replay). Constraint-
carrying binaries invert the primacy:

- **Constraints are the program.** Per region, the compiler
  emits exact dependences, legal alternatives, and numeric
  freedom — everything a scheduler needs, nothing it must guess.
- **Machine code is one linearization.** A conventional AOT
  body is included per region: it runs anywhere today, is the
  correctness reference, and is what legacy loaders execute.
  It is demoted from "the program" to "one legal schedule,
  precomputed for machines that cannot schedule."

Any execution respecting the constraints is equivalent to
sequential semantics (theorem obligations in §3). Freedom is
safe by construction — no speculation, no rollback needed for
covered dependences. Consumers escalate: software scheduler
(Phase 1) → deferred JIT schedule compilation (Phase 3) →
hardware constraint scheduler (Phase 4 study). Each layer
works without the next existing.

### 1.2 Worked miniature

Source: Gauss–Seidel 5-point sweep `a[i][j] += (a[i-1][j] +
a[i][j-1] + a[i+1][j] + a[i][j+1]) * 0.25` executed in place.

- **L0:** today's sequential loop, verbatim.
- **D:** nodes = per-cell update templates + boundary classes;
  edges: cell must follow west/north neighbours (flow), must
  precede east/south reads of its old value (anti, discharged
  by the same edges in level terms). Compact encoding: one
  stencil edge pattern, not N² edges (§2.2).
- **A:** schedule alternatives — level weights (1,1) or (1,0)/
  (0,1) sequential-band forms; tile sizes {32,64,128,256} with
  cache-size preconditions; red–black ordering (a different
  legal schedule of the same DAG after edge analysis).
- **N:** bitwise-required (per-cell operand freshness argument
  holds for (1,1) — THEORY_B_D §B.4) ⇒ any D-respecting
  execution is bitwise-identical FP. Explicitly *not* claimed
  for reassociating alternatives, which are absent from A here.

A software scheduler reads D, picks tile=64 levels, executes
through the existing thread pool (Plan B machinery). A gem5
constraint core reads the same D and issues ready cells with
no dependence speculation at all.

## 2. Encoding format v1

Region-granularity (never per-instruction: size budget in §6).
One signed section (`.semantic.constraints`) of region records.
JSON-canonical for v1 prototyping (binary encoding later;
existing contracts already JSON):

```json
{
  "region_id": 7,
  "kind": "stencil_wavefront",
  "l0_ref": "func._Z2gsPfiif",              // AOT body symbol
  "nodes": [ {"id":"cell", "accesses":[
                {"array":"a","offset":[-1,0],"kind":"read"},
                {"array":"a","offset":[0,-1],"kind":"read"},
                {"array":"a","offset":[0,0],"kind":"readwrite"},
                {"array":"a","offset":[1,0],"kind":"read"},
                {"array":"a","offset":[0,1],"kind":"read"} ]} ],
  "edges": [ {"from":"cell","to":"cell","delta":[1,0],"kind":"flow"},
             {"from":"cell","to":"cell","delta":[0,1],"kind":"flow"} ],
  "conditional_edges": [ {"id":"noalias_out_in","predicate":"ranges_disjoint","on_fail":"l0"} ],
  "alternatives": [
     {"id":"level11_tile64","schedule":"levels","weights":[1,1],"tile":64,
      "requires":["conditional:noalias_out_in"]},
     {"id":"sequential","schedule":"program_order","requires":[]} ],
  "numeric": {"mode":"bitwise_vs_l0"},
  "signature": "hmac-sha256:…"
}
```

Design rules: (i) patterns, not enumerations — stencil/loop
edges are delta-templates expanded by the scheduler;
(ii) every conditional edge names a runtime predicate from the
existing obligation vocabulary (bounds, distinctness, ranges,
distance minima — Plans B/D/E predicates reused verbatim);
(iii) `on_fail` is always `l0` in v1 (no partial schedules);
(iv) alternatives are *closed* sets per region (scheduler may
not invent transformations — the contribution dies if it must).

## 3. Correctness obligations (what the compiler must guarantee)

1. **D ⊇ true dependences** (sound over-approximation at
   access-site level): every real flow/anti/output dependence
   is represented by an edge or edge-template instance.
   *Checked empirically* (§5 trace-completeness fuzzer) and by
   construction rules (unknown access ⇒ refuse region).
2. **A-transforms legal under preconditions:** each alternative
   lists its predicates; scheduler may select it only when
   discharged (runtime check) or proved statically.
3. **N honesty:** bitwise claimed only where order-independence
   of values is proved (level argument / exact ops); otherwise
   bound-mode with SEG-CERT tolerance fields.
4. **L0 equivalence:** L0 is the untransformed compilation —
   the reference every schedule is tested against.

Theorem (schedule legality): any execution respecting D edges
with A-transforms applied under discharged preconditions
refines sequential semantics — proof per region family, with
the level/bocked-wavefront cases proved in THEORY_B_D §B.2
and the general case by induction on topological order
(each node's inputs are exactly its sequential predecessors'
values, since every writer that must precede it does, and no
other writer can interleave on its locations).

## 4. Compiler emission (pass design)

New sibling pass in `compiler/` (plugin shared with
`indirect_update_pass.cpp`), running after loop analyses are
available:

1. **Region selection:** loops/nests with (a) MemorySSA
   dependence structure summarisable as templates, (b) size
   budget headroom. Refuse: irreducible control flow, unknown
   indirect writes without site enumeration, calls with
   unknown effects (unknown_calls_allowed=false path).
2. **Dependence extraction:** MemorySSA + SCEV subscripts →
   edge templates with delta vectors (affine case) or
   site-pair classes (indirect case, conditional on runtime
   levelisation as in Plan B).
3. **Alternative generation:** per family — schedules
   (levels/tiles), idiom substitutions (Phase 2 families:
   dedup, membership — §5 Phase 2), layout/precision options
   referencing Plans D/E contracts by id.
4. **Numeric classification:** bitwise vs bound per region
   (reuse Plan D mode analysis where FP accumulation appears).
5. **Emission:** L0 untouched (pass only *adds* the section +
   a region-id stub symbol); HMAC sign; respect size budget
   (skip region if companion > L0 size — measured gate).

The pass never changes L0 codegen in v1. (Later: L0 may be
shrunk to a minimal interpreter loop once consumers trust D —
explicit non-goal for v1.)

## 5. Consumer implementations

**C1 — Software scheduler (Phase 1).** Runtime reader:
verify signature → expand templates for the invocation →
discharge conditional predicates via fused inspector
(FOCUS_B_D substrate) → levels/groups → existing executor
backends (CPU pool / Metal CF). Random-legal-schedule mode
for testing (§6).

**C2 — Deferred JIT (Phase 3).** Loader/JIT lowers D+A for
the actual target (Plan F machinery, generalised input):
schedule + alternatives selected by measured facts
(tile by cache size, substitution by measured n/density),
compiled body cached by (binary-hash, fact-signature).

**C3 — Hardware model (Phase 4, study).** gem5: constraint
fetch from region descriptor, ready-node issue, resource
model per functional unit; dependences in D never speculated.
Compare IPC + speculation-event counts + energy proxy vs
OoO baseline with perfect predictor (upper bound) — the
brief's "less complex processor" quantified.

## 6. Phases, gates, and file map

**Phase 0 — Headroom oracle study (2–3 wks, KILL GATE).**
gem5 perfect-dependence vs speculative-OoO on DP/GS/SpMV-like
kernels; plus encoding-size measurement (template DAG sizes
on corpus vs L0 size). *Kill/de-scope:* oracle headroom <20%
on corpus AND software-scheduler term (below) <1.2× ⇒ stop at
manifest-only (Plan G consumer), publish measurement.

**Phase 1 — Emission + software scheduler, one family (6–8 wks).**
Family: indirect-update + GS-stencil regions (analyses exist).
Files: `compiler/constraint_pass.cpp` (new), `src/execution.cpp`
(scheduler consumer), `src/evidence.cpp` (conditional-edge
discharge in fused inspector), schema + `leases.cpp` parsing,
CMake/Makefile wiring (wildcard covers runtime; pass plugin
build updated). *Gate:* corpus regions execute via D-scheduler
bitwise-equal to L0; companion ≤ L0 size; overhead vs L0
reported per region.

**Phase 2 — Idiom alternatives (4–6 wks).** Dedup + membership
recognisers (nested-loop patterns); A-set entries with
preconditions (equality semantics incl. NaN policy, stability);
runtime selection by measured n against measured crossovers
(hash ≤~100k, sort above for membership in our data — learn,
don't hardcode: autotune sweep per shape).
*Gate:* ≥10× on dedup/membership corpus at large n vs L0 naive
loops, exact semantic match incl. NaN corpora.

**Phase 3 — Deferred JIT consumer (4 wks).** D→native lowering
via ORC with fact-signature caching (Plan F substrate);
persistent cache deferred to Plan G Phase 3 integration.

**Phase 4 — Hardware model study (4–6 wks, research).** gem5
constraint scheduler; publishable either way (positive: OoO
simplification quantified; negative: where reconstruction
actually pays — a result the brief's proponents need).

Total to Phase 1 evidence: ~10–12 weeks. Phases 2–4 parallelisable
after Phase 1 gates.

## 7. Benefit estimation (method)

Three separable terms, each measured before claimed:

1. **Scheduler-freedom (HW):** Phase-0 gem5 oracle (perfect
   dependences) minus achievable-with-D (encoding limits) —
   reported as IPC headroom + speculation events eliminated.
   Unmeasured until Phase 0; no number claimed in advance.
2. **Decision-deferral (SW):** oracle-best-body gaps already
   measured per mechanism (GUARD ≤1.31×, DISTANCE 2.27×,
   DENSITY 4.8×@1%, SEG-CERT 1.5×@bound, idiom substitutions
   2600–3400× on naive-loop corpora — the last being the
   strongest argument that *intent* preservation dwarfs
   instruction tuning where it applies).
3. **Encoding cost:** companion bytes vs L0 bytes per region
   (budget ≤1.0×), fetch/decode cost in HW model, JIT cost
   amortisation for C2 (Plan F gates: >100 invocations).

Expected composition on suitable workloads: **1.2–3×** from
software consumers alone (terms are per-region max, not sums);
HW term additive if Phase 0/4 confirm. All headline numbers
in any paper must state which term and which consumer.

## 8. Test suite

- **Random-schedule equivalence (signature test):** fuzzer
  generates random legal linearisations of D (+ random A
  choices within discharged preconditions) per region;
  all must match L0 oracle (bitwise under N=bitwise regions;
  within bound under N=bound regions with double-double
  oracle). This tests the central theorem empirically.
- **Trace-completeness checker:** instrumented run records
  actual dependence edges on corpus inputs; assert recorded
  edges ⊆ D-instances. A missing edge = pass bug, caught here
  before the random-scheduler (equation: completeness first,
  schedule equivalence second).
- **Conditional-edge discharge:** violated predicates
  (aliasing buffers, violated distance, density flip) ⇒ L0
  fallback, correct results, mode counters assert fallback.
- **Forged artefacts:** bad signature, tampered D/A/N,
  oversized companion, unknown predicate ids ⇒ region refused,
  L0 executes; stripped companion ⇒ plain L0 binary semantics.
- **Idiom precondition corpora:** NaN/±0.0 dedup-membership,
  stability-required sorts, duplicate-heavy distributions —
  substitution must match naive semantics exactly or refuse.
- **Size/perf budgets as gates:** companion ≤ L0 size;
  scheduler overhead vs L0 per region reported; gem5 oracle
  numbers recorded at Phase 0 gate.
- **Platform:** ARM64 native gate suite; x86-64 cross-compile
  audit (scheduler path is portable C++); Linux VM runtime;
  ASan/UBSan on scheduler + parser (untrusted-input surface).

## 9. Prior-art audit (summary; detail in §6 of the survey pass)

Dataflow machines and multiscalar research had the graphs but
no shippable format and no fallback; BinRec recovers graphs
lossily post-hoc; Halide separates schedule only inside DSLs;
Juggler schedules runtime tasks, not binary content. The
unoccupied claim: **constraints as the primary, signed,
region-level binary content with L0 demoted to advisory
linearization, consumed progressively (software → JIT →
hardware) with equivalence guaranteed by construction.**
Ingress risk is adoption (encoding/tooling), addressed by
Phase-0/1 gates keeping scope to what measurements justify.

## 10. Interactions with Plans A–G

Constraint records *subsume* the carriers of A–E (guards →
conditional edges; distance/density/segment contracts →
D/A annotations; pairing hints → A-choices) while reusing
their executors as C1 consumers — one fused inspector
(INTEGRATION_PLANS §8 rule), classifications recomputed
post-transform, numeric claims explicit per region (bitwise
vs bound). Plan F's JIT becomes consumer C2; Plan G's
manifest/persistence becomes the distribution layer for
compiled schedules. If Phase 0 kills the HW term, Plans A–G
proceed unchanged and H shrinks to their unified carrier —
a graceful degradation path, designed in from the start.
