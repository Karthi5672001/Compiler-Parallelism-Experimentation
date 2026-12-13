# Focused Proposal — Speculation-Free Regions via Verified Independence Descriptors

One optimisation, shaped exactly by the brief ("Augmenting
Compiler Optimisations through Source-to-Source Injection of
Runtime Information-aware Transformations" call text).
Everything else in this directory (Plans A–H) is background;
this is the brief-conforming distillation.

---

## 1. The optimisation in one paragraph

For indirect-update and stencil-like regions, the compiler
emits a **region descriptor** stating independence facts it
proved or conditionally proved: destinations are distinct,
index/output streams do not alias, footprint span is bounded.
A small runtime checker **re-verifies those facts from the
actual data** (the Semantic Leases inspector: O(N) scans,
generation-bound) and, on success, activates the descriptor in
the processor via a NOP-compatible hint instruction. Inside an
activated region, the core **stops speculating on memory
ordering**: covered loads bypass memory-dependence prediction
and associative LSQ searches, the MDP/predictor structures are
clock-gated for covered accesses, and iterations may issue
across the region without replay risk. Wrong or expired
descriptors simply never activate — the core speculates
exactly as it does today.

## 2. Mapping to the brief's four questions

**Q1. What does the compiler know that is discarded today?**
Per-region: (a) destination distinctness/independence class,
(b) stream non-aliasing (index vs output ranges), (c) footprint
span + access regularity (stream/indirect pairing), (d) trip/
phase length. All are computed by today's analyses
(LoopAccessAnalysis, SCEV) and thrown away after one decision;
the binary retains only the resulting instruction order.

**Q2. How is it transferred?**
Two channels, both backward-compatible: (i) a signed sidecar
section (`.semantics`) holding region descriptors — ignored
by legacy loaders, exactly as debug/PGO sections are ignored
today; (ii) activation by a `region.enter <id>` /
`region.exit` pair encoded in the architectural NOP hint space
(ARM64 `HINT`, RISC-V canonical hints, x86 multi-byte NOPs) —
executed as NOPs on every existing core. Descriptors are
*activated by the runtime checker*, not by the binary alone:
the hint instruction from code selects the descriptor, the
runtime's verified signal arms it (see §3). Feature discovery
via ID register; hint buffer is dark silicon on parts without
this proposal.

**Q3. How do microarchitectures exploit it without penalising
non-augmented binaries?**
A small hint buffer (32-entry CAM keyed by PC range, clock-
gated) holds active descriptors. On a covered load, the memory
pipeline (a) skips the MDP lookup and associated replay
machinery checks that the descriptor's proof covers, (b) gates
predictor array accesses for covered PCs, (c) may issue the
load ahead of older uncovered stores whose address ranges the
descriptor proves disjoint. Non-augmented binaries never
populate the buffer: identical fetch/decode/execute, verified
by construction (hint = NOP, section ignored) and by test
(legacy-binary performance must be bit-identical in gem5).

**Q4. New forms of parallelism?**
Yes, two. (i) *Safe runahead within a region:* proven
independence removes the rollback requirement that limits how
far ahead a core may execute memory operations, exposing
memory-level parallelism in indirect loops that speculation
currently throttles. (ii) *Deterministic parallel reduction:*
the descriptor carries the association contract (Plan D), so
covered FP reductions parallelise across cores/threads with
bitwise-reproducible results instead of serialising or using
nondeterministic atomics.

## 3. Trust model (the part prior work doesn't have)

| System | Descriptor source | If wrong |
|---|---|---|
| PG-MDP ('26) | Profile labels on load opcodes | Rollback (speculation retained as backstop) |
| ATP/Prodigy | Compiler-asserted traversal knowledge | Wasted prefetch bandwidth only |
| LoopFrog ('25) | Compiler hints to core | Parallelisation may be unsafe/illegal — hints trusted |
| **This proposal** | **Runtime checker re-derives facts from actual streams; core only bypasses speculation for checker-armed regions** | **Cannot happen by construction for covered accesses: checker failure = no activation = today's speculation. Malicious descriptors degrade to no-bypass, never to incorrectness.** |

This is the brief's "widened channel" with a proof obligation
attached — closer to proof-carrying code than to hint bits:
the descriptor is a *claim*, the checker is small and trusted,
the hardware action (skipping speculation) is licensed only
by verified claims. Side-channel note: bypass decisions reveal
nothing beyond what timing already reveals about the region's
own accesses; malicious descriptors cannot cause wrong-path
data exposure because they cannot cause speculation *removal*
without checker activation, and cannot cause speculation
*addition* at all.

## 4. Benefit estimation (method, honestly bounded)

**Primary lever is energy/complexity, not peak IPC** — stated
plainly because the brief asks for performance-efficiency and
power, and PG-MDP's published numbers calibrate expectations:

- PG-MDP (profile-asserted version of a slice of this idea):
  −80% MDP load queries, −84% false dependencies, **+4.6% IPC**
  on a small ROB=128 core, within 1.2% of an 8× larger predictor,
  zero area cost. Our verified, region-level version should be
  compared against exactly these numbers.
- **Measurement plan (gem5):** OoO baseline (TAGE + MDP) vs
  (a) oracle-descriptor (upper bound), (b) real descriptors
  from our compiler+checker pipeline. Metrics: IPC, MDP
  accesses, replay/flush count, LSQ search energy proxy
  (accesses × per-access energy, constants stated), area proxy
  (hint buffer ≤32 entries × descriptor bits — report it).
  Expect: IPC +0–5% (small cores +, large OoO ≈0), MDP/LSQ
  dynamic energy −50–80% *within covered regions*, replay
  events →0 for covered accesses.
- **Software-side sanity (already measured in this project):**
  the checker scans cost O(N) cheap ops vs the region work;
  descriptor reuse via generations amortises across invocations
  (RegionCache measured ~33% on repeats).

Kill criterion: if gem5 shows <30% reduction in speculation-
structure accesses at ≤2% IPC cost on the corpus, the energy
claim fails and the proposal shrinks to a measurement paper.

## 5. Implementation plan (12–14 weeks to evidence)

**Phase 0 — Descriptor schema + checker reuse (2 wks).**
Schema v1 = existing Semantic Leases contract fields needed
here (distinctness class, span, alias ranges, trip class)
+ descriptor-id allocation. Checker = existing inspector
(evidence.cpp) + generation binding; activation signal =
new runtime call `sl_activate_region(id)` consumed by the
gem5 bridge (socket/flag file in simulation; real HW would
clear the hint-buffer entry on the signal address).

**Phase 1 — Compiler emission (3 wks).** Pass (sibling to
`indirect_update_pass.cpp`): for recognised regions emit
sidecar descriptors + `region.enter/exit` hint instructions
(ARM `hint #n` via inline asm intrinsic in emitted code path;
x86 multi-byte NOP encoding) around the region. L0 code
unchanged otherwise — this is additive, unlike Plans F/H.

**Phase 2 — gem5 microarchitecture (4–5 wks).** Hint buffer
(CAM on PC range), MDP-bypass + predictor gating for covered
accesses, descriptor expiry on region.exit / context switch /
generation mismatch signal. Ablations: bypass only / gating
only / runahead only.

**Phase 3 — Evaluation (3 wks).** Corpus: indirect-update
suite (existing patterns), GS stencil, DP wavefront inside
regions. Baselines: stock OoO, PG-MDP-style oracle labels
(upper bound for asserted version), our verified descriptors.
Legacy-binary control: same binaries stripped of descriptors
must measure identical (validates Q3).

## 6. Test suite

- **Correctness (the licence to remove speculation):**
  gem5 runs with adversarial descriptors (lying distinctness,
  stale generations, wrong ranges): checker must refuse
  activation in every crafted case; activated regions must
  never violate memory ordering on randomized corpora
  (compare against sequential reference in simulation).
- **Differential fuzz:** random regions × facts; descriptor
  activation iff checker proves facts (truth-table test);
  any activation-without-proof = release blocker.
- **Compatibility:** legacy binaries (no section, hint bytes
  stripped) run gem5-identical IPC/events; binaries with
  hints on a no-descriptor core = NOP behaviour verified.
- **Security:** forged signatures rejected; descriptor for
  region A cannot activate for region B (PC-range keying);
  cache/descriptor replay across invocations gated by
  generation+context-switch invalidation tests.
- **Performance gates:** §4 metrics as recorded thresholds;
  hint-buffer occupancy/lookup latency reported (must be
  off the critical path: lookup in parallel with decode).

## 7. Positioning statement (post-audit, honest)

Published neighbours: PG-MDP (asserted load labels bypass MDP —
closest, differs by verification + region granularity +
energy gating), LoopFrog (parallelism hints, trusted),
ATP/Prodigy (prefetch-only descriptors), classical
inspector-executor (software-only consumption).
**Unoccupied:** verified (runtime re-derived) region
descriptors licensing *removal* of memory-ordering
speculation in shipping-style OoO cores, with the checker as
the trust root and legacy-identical behaviour otherwise.
Position the paper exactly there; cite PG-MDP as the
asserted predecessor whose numbers set the bar to beat —
the claim to test is whether verification costs the
checker overhead (amortised, ~O(N) cheap ops) while buying
safety PG-MDP's rollback still pays for.
