# Semantic-Hint Optimisations Fitting the "Augmented Binary" Proposal

Status: literature survey (2026-12-11), ~30 min sweep via OpenAlex +
arXiv APIs (30+ queries; the web-search tool returned empty results
during this session, so publisher/index APIs were queried directly).
Question addressed: which compiler-known-but-discarded information,
transferred through a widened compiler→processor channel, yields
performance/energy wins on *unmodified* C/C++ binaries — and what is
already taken by prior art?

Companion documents: `FEATURE_LIST.md` (this codebase's roadmap),
`SEG_CERT_PROPOSAL.md` (software-only numerics proposal — distinct
from the hardware-channel ideas surveyed here).

---

## 1. Headline findings

1. **The prefetch-seeding version of this idea is already taken,
   three times over.** Prodigy (HPCA '21) has a compiler pass capture
   program semantics as a Data Indirection Graph, *insert it into the
   binary*, and program a 0.8 KB hardware prefetcher from it
   (2.6× over no-prefetch, 1.5–2.3× over modern prefetchers).
   ATP (TACO '20) uses compiler-inserted *metadata instructions* to
   configure an array-tracking prefetcher (2.17× avg).
   Magellan (ISCA '25) is a loop-guided indirect prefetcher.
   Any new proposal whose pitch is "compiler tells hardware the
   indirection pattern so it can prefetch" is scooped unless it adds
   something these lack (see §4).
2. **The area is hot again in 2025–26, from several directions:**
   LoopFrog (MICRO '25, in-core hint-based loop parallelisation),
   Profile-Guided Temporal Prefetching (ISCA '25), Themis
   (software-defined prefetching via page-table hints, '26),
   Ember (CGO '26, compiler for decoupled access-execute),
   Trail (TLB deltas stored in spare page-table bits, '26),
   PG-MDP (profile-guided memory dependence prediction, '26).
3. **Production precedents for widened channels already exist** and
   should be cited as feasibility evidence: Intel CAT / ARM MPAM
   (OS→hardware cache/bandwidth partition descriptors), spare
   page-table bits as a metadata channel (Themis, Trail), GPU
   command processors (already fully descriptor-driven), CHERI/MTE
   (safety metadata channels), array-tracking metadata instructions (ATP).
4. **The clearest unoccupied niche is *verified* hints licensing
   energy/complexity *removal*** — using a runtime-checked
   independence/dependence certificate to relax or disable
   speculation machinery (memory disambiguation, detectors,
   predictor accesses) inside proven-independent regions. Prior art
   asserts hints for prefetch/parallelism; none makes the hardware
   *trust* a checked contract to safely do less prediction.

## 2. Candidate optimisations, mapped to the brief's questions

Info type → consumer mechanism → energy/perf lever. "Taken" = strong
recent prior art (details §5).

| # | Information the compiler/runtime knows | Hardware consumer | Optimisation | Prior-art status |
|---|---|---|---|---|
| 1 | Indirection stream pairing (`A[B[i]]`: index stream → data stream) | Indirect prefetcher | Seed prefetcher at region entry: no training, no false streams | **Taken**: ATP '20, Prodigy '21, Magellan ISCA '25, Tyche '24 |
| 2 | Per-page prefetch usefulness (profile) | Prefetcher throttle | Filter inaccurate prefetches page-granular; saves bandwidth/energy | **Taken**: Themis '26 (PTE hints, no ISA change) |
| 3 | Temporal address correlations (profile) | Temporal prefetcher | Replay logged deltas; on-chip metadata budgeting | **Taken**: Triangel ISCA '24, PGTP ISCA '25 |
| 4 | Loop structure + independence hints | In-core loop paralleliser | Exploit medium-grain loop parallelism without big OoO window | **Taken/clashing**: LoopFrog MICRO '25 |
| 5 | Access/execute split (strands) | Decoupled queues | DAE: address generation runs ahead, execute consumes | **Active**: Ember CGO '26, CC '25 DAE speculation |
| 6 | **Proven independence (conflict-free) per region** | Memory disambiguation / LSQ control | **Disable/relax dependence speculation + shrink effective LSQ signalling in region; gate predictor/detector structures** (energy) | **Open niche** (PG-MDP '26 is profile-guessed MDP for small cores — asserted, not verified) |
| 7 | Footprint + reuse-distance/lifetime per region | Cache replacement / way partition | Streaming regions bypass or get 1 way; reuse regions protected; Belady-style dead-line hints | Partially taken (SHiP-lineage HW learning; compiler-assisted niche: Memento ISCA '24 for GPU register files). Region-granular + verified = open |
| 8 | Trip-count estimate + phase length | DVFS / race-to-idle / SMT partitioning | Short predictable phases: boost-then-idle; long streaming phases: cap frequency, partition SMT resources | Scattered (OS-level DVFS hints); descriptor-driven core-local version open |
| 9 | Basic-block shape (mem ops, branch density) | Decoupled frontend | Fetch steering, address-generation prefetch, predictor-energy management per block type | Classic (BLISS lineage); JumpStart TACO '26 (x86 front-end) shows renewed interest |
| 10 | Branch/value outcome statistics (profile) | Predictor warm-start | Seed/refresh predictor tables at region entry (cold-start & phase-change recovery); compiler-guided value patterns (CVP '12) | Partially taken; sidecar-seeded warmup is underexplored |
| 11 | Page-locality / stride per region | TLB prefetch + huge-page promotion | Temporal TLB prefetch deltas; promote stable regions to huge pages | Taken-ish: Trail '26 (deltas in PTE spare bits) |
| 12 | Reduction op + association contract | Execution units | **Deterministically parallelise FP reductions** (segmented tree) instead of atomics/serialisation — new parallelism (§3 of brief) | Open in this verified form; dense-only versions exist (P4016, RFA) |
| 13 | Checked-speculation permission | Core/multicore runtime | Execute "likely independent" region across cores with HW destination bitmap; trap→sequential fallback on violation (LRPD in the memory hierarchy) | Software LRPD exists; HW-checker version open |
| 14 | Hot/cold + alignment + layout intent | Instruction fetcher | Fetch steering, BTB-friendly placement without binary rewrite (sidecar consumed by fetcher) | BOLT does this by rewriting; sidecar-consumed version open-ish |
| 15 | Data-structure layout (CSR/CSC, AoS/SoA) | DMA/GPU/near-memory engines | Descriptor-programmed traversal engines (GPU precedent) | Taken for accelerators (Prodigy DIG); CPU-core version = #1 |

## 3. Transfer mechanisms (brief question 2), with production precedents

| Channel | Mechanism | Backward compatibility | Precedent / notes |
|---|---|---|---|
| **A. Hint instructions in NOP encoding space** | ARM64 `HINT #imm` space; RISC-V canonical hints (e.g. `pause`); x86 multi-byte NOPs (`0F 1F /n`) | **Perfect**: architectural NOP on legacy cores; new cores decode meaning | ATP metadata instructions; x86 `ENDBR64` (hint first, CET later); ARM `PRFM` prefetch hints (`__builtin_prefetch` → `llvm.prefetch` intrinsic is a documented hint, LangRef: "insert a prefetch instruction if supported; otherwise, it is a noop") |
| **B. Sidecar binary section** | e.g. `.semantics` region-descriptor table; legacy loader/OS ignores unknown sections | Perfect for execution; activation needs a hint instruction (A) or loader cooperation | **Prodigy DIG inserted into binary**; BOLT; debug/PGO sections routinely stripped/discarded today — exactly the brief's "thrown away" observation |
| **C. Spare page-table bits** | Per-page hint flags/deltas written by OS/runtime | No ISA/binary change; OS-mediated | Themis '26 (prefetch-usefulness bits), Trail '26 (TLB deltas in unused PTE bits) |
| **D. Existing partition/QoS registers** | Intel CAT/MBA, ARM MPAM partition IDs | Shipping hardware; coarse (per-thread/address-space, not per-region) | Production widened channels — feasibility proof, but too coarse for region semantics |
| **E. OS hint interfaces** | `madvise`/`process_madvise`, `sched_setattr` | Shipping; syscall-rate, not per-region | Kernel is the existing "wide channel" that works; too slow/coarse for loop regions |
| **F. Descriptor memory / capability-style** | Region.enter hint → core fetches descriptor from sidecar table (B) into a small hint buffer | Needs new core logic; dark on legacy (hint = NOP) | GPU command processors are the existence proof at scale; CHERI/MTE prove metadata channels can ship |

Design rule that falls out: **A+B+E** — rich descriptors in a sidecar
section (B), activated by NOP-compatible hint instructions (A),
feature-discovered via ID register; nothing changes for
non-augmented binaries (brief question 3) because hint instructions
are NOPs and the section is ignored.

## 4. What is *not* taken — the defensible contribution core

After this sweep, the differentiated contribution available is:

1. **Verified, not asserted, descriptors.** ATP/Prodigy/LoopFrog/
   PG-MDP hints are compiler- or profile-*asserted*. A
   runtime-checked contract (bounds + distinctness re-validated at
   region entry, ~µs, cacheable) changes what hardware may safely
   conclude: proven independence licenses *removing* speculation
   (row 6), proven stream pairing licenses *guaranteed* prefetch
   issue (row 1 without false streams), proven footprint licenses
   cache repartitioning (row 7). Proof-carrying *performance* hints
   with bounded-damage semantics for lying descriptors — including
   the prefetcher side-channel threat model (SplittingSecrets '26
   is a compiler defence against exactly this attack surface) — is
   unoccupied.
2. **One descriptor, many mechanisms.** Prior art is single-purpose
   (a prefetcher config, a loop-parallelism hint). A unified region
   descriptor driving prefetch + cache + speculation-gating +
   DVFS/SMT jointly, with ablations per mechanism, is new as a
   system study.
3. **Deterministic parallel reduction from association contracts**
   (row 12): "new forms of parallelism" (brief question 4) that
   neither ATP/Prodigy (prefetch) nor LoopFrog (loop ILP) address.

## 5. Key prior art to cite / differentiate from

- **Prodigy** (HPCA '21) — DIG in binary → programmed prefetcher; 0.8 KB; 2.6×/1.6× energy. *Closest competitor to any prefetch pitch.*
- **ATP** (TACO '20) — metadata instructions configure array-tracking prefetcher; adaptive distance.
- **Magellan** (ISCA '25) — loop-guided indirect prefetcher.
- **Tyche** (TACO '24), **Triangel** (ISCA '24), **ICP** (ISCA '26) — HW-only indirect/temporal prefetchers (the "reconstruct at runtime" baseline the brief criticises).
- **Profile-Guided Temporal Prefetching** (ISCA '25); **Themis** ('26, PTE-bit hints, profile-guided filtering). *Software-defined prefetching is the current frontier — timing matters.*
- **LoopFrog** (MICRO '25) — in-core hint-based loop parallelisation. *Read full text before claiming loop-parallelism differentiation.*
- **Ember** (CGO '26) + DAE speculation (CC '25) — compiler support for decoupled access-execute is active *now*.
- **PG-MDP** ('26) — profile-guided memory dependence prediction for area-constrained cores. *Closest to row 6; differentiation = verified vs profile-guessed.*
- **Trail** ('26) — temporal TLB prefetch deltas in PTE spare bits (channel-C precedent).
- **Classifying Memory Access Patterns** (ASPLOS '20) — pattern taxonomy any descriptor format should cover.
- **GRP** (ISCA '03), **BLISS** lineage, **DAE** (Smith '84) — classic foundations.
- **Indexed dependence metadata** (thesis '10) — early statement of iteration-indexed dependence descriptors; cite as intellectual ancestor.

## 6. Recommended shortlist for this project (differentiation × solo feasibility)

1. **Verified-independence speculation/energy gating (row 6)** —
   gem5: region descriptor disables/relaxes MDP and predictor
   accesses in proven-independent regions; measure accesses/energy
   proxy + perf. *Most defensible contribution; directly uses the lease
   checker as the trust root.*
2. **Descriptor-seeded indirect prefetch (row 1) as ablation only** —
   must be benchmarked against ATP/Prodigy/Magellan numbers and
   pitched as "verified pairing removes false streams", or dropped.
3. **Footprint/lifetime cache hints (row 7)** — streaming vs reuse
   region classes from certificate span evidence; gem5 cache-way
   partitioning ablation.
4. **Association-contract deterministic reduction (row 12)** —
   overlaps SEG_CERT_PROPOSAL.md's execution semantics; as a
   *hardware* mechanism (core parallelises per contract) it is the
   brief's "new parallelism" answer.

Avoid as primary claims: generic loop-parallelism hints (LoopFrog),
DAE strand compilation (Ember), temporal prefetching (Triangel/PGTP),
profile-filtered prefetching (Themis).

## 7. Threat-model note (from the sweep)

Prefetch/structure hints widen the side-channel surface
(prefetcher-based attacks are an active 2026 topic). Any proposal
must state the bounded-damage guarantee: a malicious descriptor may
waste bandwidth/cache (performance DoS) but must never affect
correctness or leak data — which is precisely what runtime
verification of the descriptor buys over asserted hints. This is a
strengthening argument for the verified design, and reviewers will
ask for it.


## 8. Deep-dive addendum (longer sweep: ISCA/MICRO programmes + full abstracts)

### 8.1 Newest direct precedents (2025-26)

- **Bumper: Hinting Instruction Usefulness for Robust Unified Caches
  (ISCA '26).** ~20% of a large unified L2 is wasted on wrong-path
  instruction lines evicted before committing. Bumper propagates
  *commit-based* usefulness hints dynamically to prioritise useful
  code lines. Lesson for region descriptors: instruction-side hints
  are live research; a compiler-supplied static usefulness hint is
  the complement (predicted, not commit-observed) and must be
  benchmarked against Bumper-style dynamic tracking.
- **DX100: Programmable Data Access Accelerator for Indirection
  (ISCA '25).** Prior indirection schemes (prefetchers, runahead,
  DAE) "still rely on DRAM controllers" with small request buffers;
  DX100 programmably exposes future accesses to the memory system.
  Lesson: the widened channel can terminate at the memory
  controller, not only the core — descriptor consumers are
  negotiable design space.
- **Revelator (ISCA '26).** OS-guided hash-based speculative address
  translation; makes VA→PA predictable by *OS allocation policy* so
  hardware can speculatively translate without huge pages, with
  metadata in cheap structures. Precedent for "software shapes the
  mapping so hardware prediction becomes trivial" — descriptor
  analogue: compiler shapes layout so prefetcher prediction becomes
  trivial.
- **R-Max (ISCA '26)** bounds the remaining prefetch headroom with
  oracular Belady-extension under bandwidth/MSHR constraints:
  up to 299.6% max, 72.6% average ideal gain over current SOTA
  prefetchers on SPEC17/CVP/GAP/XSBench. Use this to size claims:
  even perfect future-access knowledge leaves most headroom in
  *timeliness/bandwidth*, not just prediction accuracy — descriptors
  must carry timing/distance fields, not just addresses.
- **STEP / ICP (ISCA '26)** and **TRIangel-lineage temporal
  prefetchers**: hardware-only inference keeps improving; any
  descriptor scheme must beat *trained* hardware, not a strawman.

### 8.2 Full numbers for the closest competitors

- **PG-MDP (arXiv '26, full text checked).** Profile labels
  consistently memory-independent loads *by opcode*; labeled loads
  bypass MDP and issue immediately (rollback on violation, no entry
  created). SPECspeed'17 small core (ROB=128): **80% fewer MDP
  queries, 84% fewer false dependencies, +4.6% geomean IPC — within
  1.2% of IPC with 8× predictor entries**, no area/instruction cost.
  *Implication:* load-level, profile-asserted bypass is now
  published. The defensible extension is **region-level + runtime-
  verified** independence (no profile staleness problem — cf.
  Stale Profile Matching '24 — and no per-load opcode patching),
  plus energy accounting PG-MDP does not claim.
- **Themis (arXiv '26, full text checked).** Page-level
  prefetch-usefulness hints in PTEs disable the prefetcher per page:
  ~40% fewer useless prefetches; +4.1% (BOP), +3.1% (SPP+PPF),
  +1.4% (Pythia) on datacenter workloads; no binary/ISA changes.
  *Implication:* channel C (PTE bits) is now a citable production-
  style interface design; descriptor work should reuse/extend it or
  justify per-region granularity over per-page.
- **Enabling Ahead Prediction (ISCA '25, Patt group).** Ahead
  prediction energy was feared at 14.6×; observing that most
  intermediate branch directions never materialise cuts it to 1.5×
  for +4.4% performance. *Implication:* even inside pure hardware
  prediction, "most cases never materialise" is the exploitable
  structure — compiler descriptors that enumerate the feasible set
  directly attack the same exponent.
- **Trail ('26).** 200 translation-intensive workloads: per-region
  delta sets are small; >94% of deltas fit in 18 signed bits; spare
  PTE bits store deltas with zero extra memory accesses. *Implication:*
  compact descriptors (≤ a few bytes/region) are empirically
  sufficient for temporal patterns — descriptor-size budgets in
  proposals should cite this.
- **Ember (CGO '26).** DAE is driven by hyperscaler embedding
  lookups; Ember's multi-IR compiler matches hand-written DAE code.
  *Implication:* DAE compilation is solved for its niche — do not
  propose DAE compilation; propose *certificates for* DAE safety
  (which strands may run ahead) if anything.
- **BOLT / Stale Profile Matching.** Profiles are discarded after
  compile/link today (the brief's funnel, concretely), and go stale
  quickly. Sidecar descriptors checked at runtime do not go stale in
  the same way — a selling point vs profile-guided schemes, at the
  cost of runtime validation work.

### 8.3 Updated verdict after the longer sweep

Still open, unchanged: (1) verified region descriptors licensing
speculation *removal*/energy gating (PG-MDP is profile-asserted,
per-load, small-core only); (2) unified multi-mechanism descriptor
(prefetch+cache+speculation+DVFS) vs single-purpose prior art;
(3) association-contract deterministic parallel reduction;
(4) bounded-damage/malicious-descriptor semantics. Newly crowded:
instruction-usefulness cache hints (Bumper), OS-shaped mapping
predictability (Revelator), programmable memory-side indirection
(DX100). Newly quantified: ideal-prefetch headroom remains large
(R-Max) but is bandwidth/timeliness-bound — proposals must include
distance/timing fields and a bandwidth model, or reviewers will
cite R-Max against them.


## 9. Compiler representation -> final binary: what is lost, and what the surveyed work actually taps

Direct answer: **most surveyed techniques do not recover information
from the final binary, because that information is in general
unrecoverable there.** Compilation is many-to-one: distinct source/IR
programs (differing in proofs, intent, types, loop structure) map to
identical machine code. Once lowered and stripped, no analysis of the
binary can distinguish them. The surveyed work splits into three camps:

| Camp | Where info is taken | Examples | Recovers compiler proofs? |
|---|---|---|---|
| **A. Tap the compiler before the loss point, smuggle it through** | IR/source pass emits hints/descriptors *into* the binary | Prodigy DIG (compiler pass -> binary-inserted graph), ATP metadata instructions, LoopFrog hints, Magellan loop-guided software analysis | Access patterns yes; *legality proofs* no (asserted, unchecked) |
| **B. Reconstruct at runtime** (the expensive thing the brief criticises) | Profiles, HW training, page walks, commit tracking | Themis, PGTP, Triangel, Trail, Bumper, ICP, PG-MDP (profile labels), Revelator (OS allocation shaping) | No - relearns approximations dynamically, goes stale, cold-start cost |
| **C. Analyse the final binary post-link** | Disassembly + profile | BOLT (layout/hotness only) | No - layout and hotness only; proofs/intent unrecoverable in principle |

### 9.1 Where the loss happens (LLVM -> ELF, concretely)

1. **Mem2reg/SROA/inlining** erase variables, stack objects, call
   structure: provenance ("this load cannot alias that store") becomes
   just registers and addresses.
2. **AA/SCEV/LoopAccessAnalysis proofs are consumed, not emitted.**
   A proven no-dependence or trip-count bound influences decisions
   (vectorise, unroll) and then evaporates. Exception that proves the
   rule: when LLVM *cannot* prove independence statically it emits
   *runtime alias checks* in the binary - the check survives, the
   proof result does not.
3. **Loop lowering** turns nests into branches + induction variables:
   nest structure, interchangeability, DOALL parallelism intent gone
   (unless an OpenMP outlined call remains as a runtime call).
4. **Reduction recognition** lowers to phi nodes/shuffles/FMA chains:
   the association contract and "this is a reduction" fact are lost.
5. **Instruction selection/scheduling** turns the dependence DAG into a
   linear order; the DAG itself is not encoded.
6. **Link + strip** delete symbol table and DWARF: names, types, source
   lines, variable identities gone. PGO profiles are consumed for
   layout/inlining heuristics and discarded (and go stale: Stale
   Profile Matching '24).

### 9.2 What *can* survive if deliberately preserved

- Explicit hint instructions (prefetch, ATP-style metadata, LoopFrog-style)
- Sidecar sections ignored by legacy loaders (Prodigy DIG is the
  existence proof; this project's embedded contract records are another)
- DWARF debug info (rich, but stripped in production and not
  machine-consumable by hardware)
- Embedded bitcode (`-fembed-bitcode`: full IR in the binary, opt-in)
- ELF notes (`.note.gnu.property` carries CET feature bits - precedent
  for feature bits surviving stripping)
- Runtime checks the compiler already embeds (vectoriser alias checks)

### 9.3 Implication for the proposal in this repo

The extraction point already implemented here - an LLVM/MLIR IR pass
reading LoopAccess-style facts and emitting embedded binary records,
verified by a runtime checker - sits in Camp A at exactly the
pre-loss tap point, but extracts something camps A/B/C mostly do not:
**legality proofs and their runtime obligations** (bounds,
distinctness, aliasing, reduction association), not merely access
patterns or profiles. The proposal should be framed as
*extraction-before-loss + verified preservation*, never as
recovery from the final binary: recovery of proofs from stripped
machine code is information-theoretically impossible, and reviewers
with BOLT/binary-lifting knowledge will say so.
