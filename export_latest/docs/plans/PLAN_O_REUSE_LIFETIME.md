# Plan O — RLD: Reuse-Lifetime Descriptors

Standalone plan. Supersedes the chat-only "Deadness-Carrying
Binaries" sketch (which was never saved): the 2016-2026 literature
sweep showed binary deadness alone is too thin against hardware
dead-block prediction, so the fact set is broadened to a reuse
profile with an explicit trust split.

Devices: **CPU ✓ (policy model + stats) · Metal ◐ (residency only)
· hardware model ◐ (gemm5)**.

Differentiation: medium-low to medium. The *goal* (drop/reprioritise dead
lines) is researched in hardware; the *channel* (verified per-object
lifetime/reuse descriptors from a compiler) was not found.

---

## 1. Supporting literature (2016-2026 sweep, this session)

| Area | Key papers | What it establishes |
|---|---|---|
| Dead-block prediction (HW) | Leeway (PACT'17, DOI:10.1109/pact.2017.32); DDBPR (2026); ancestor Sampling Dead Block (MICRO'10) | Hardware predicts line death well; first access and phase change remain hard |
| Writeback/flush prediction | PreFlush (PACT'23, DOI:10.1109/pact58117.2023.00015); SHARP sharing-aware writeback bypass (TECS'25, DOI:10.1145/3760746); rank-idle writeback scheduling (PACT'11, MSPC'12) | Skipping writebacks is an active hardware goal |
| Compiler reuse estimation | Static Reuse Profile Estimation for Array Applications (arXiv:2411.13854, 2024); Static Estimation of Reuse Profiles for Arrays in Nested Loops (arXiv:2509.18684, 2025) | Compilers can estimate reuse profiles statically - the advisory half is feasible |
| Compiler cache policy | Memento (ISCA'24) compiler-assisted RF cache; cache bypass surveys | Compiler guidance for cache policy exists in narrow forms |
| Silent stores | Compile-time silent-store elimination (Rapido'18, DOI:10.1145/3180665.3180666) | Instruction-level dead-store work exists; line-level descriptor channel does not |
| Security interaction | Dirty-state cache leakage (HPCA'22, DOI:10.1109/hpca53966.2022.00015) | Early drops are observable; policy must be declared |

## 2. Concept

Per object/region, the binary carries:

- **advisory reuse class** (performance only): zero-reuse stream,
  short/long reuse, expected footprint, estimated by the pass from
  static reuse-profile estimation (2024/25 techniques) + loop
  structure. Consumers: insertion policy (bypass/LIP for zero-reuse,
  MRU for high reuse), eviction priority, prefetch gating (never
  prefetch zero-reuse).
- **exact last-use epoch** (correctness-bearing): from
  MemorySSA/liveness + `llvm.lifetime.end` + free/stack-exit. Only
  this may license dropping a dirty line without writeback, and only
  after independent re-derivation, bound to `ObjectGenerations`,
  fail-closed (uncertain liveness ⇒ no descriptor).

## 3. Why the hybrid beats either side (the claim to test)

Hardware predictors (Leeway, PreFlush) infer lifetime from history:
they cannot see the first access, a phase change, or a rare object
seen once per process. Compiler descriptors are exact for last use
and known ahead for reuse class, but cover only code the compiler
analysed. The paper's claim: a hybrid (descriptor-covered lines
managed by exact facts; everything else by the predictor) beats
predictor-only by X% and oracle by construction in covered regions.

## 4. Phases

0. (1 wk) Checkpoint + baseline; pin comparison points from
   Leeway/PreFlush/SHARP abstracts (full texts if accessible).
1. (2 wk) Contract/certificate extension: `memory_classes` entries
   `reuse: {class, reuse_distance_est}` (advisory) and
   `last_use: {epoch, object}` (exact) + parser + validator
   re-derivation.
2. (2-3 wk) Policy model in the near-memory/staging model:
   insertion/eviction/writeback-elision simulation + per-class stats;
   Meta advisory only.
3. (2-3 wk) gem5 model (if/when available): compare vs Leeway-like
   dead-block predictor and PreFlush-like writeback predictor,
   ablations per descriptor type; oracle upper bound.
4. (1-2 wk) Evaluation + write-up data.

## 5. Test suite

- Exactness: last-use descriptor wrong (object reused after epoch)
  ⇒ generation bump invalidates; crafted violation must never drop
  live dirty data (oracle comparison of final memory).
- Advisory safety: random reuse classes ⇒ results oracle-identical.
- Validator: forged epoch/class/witness rejected.
- Hybrid: predictor-only vs descriptor-covered vs hybrid vs oracle
  on LLC-sensitive corpora; regression gate on existing suite.
- Security: declared policy includes timing effects; test that
  drop-without-writeback occurs only for certified-dead objects.

## 6. Kill criteria

<10% traffic reduction in the model, or hybrid not beating
predictor-only on the corpus, or descriptor coverage <20% of
dynamic lines → document negative; keep as metadata only.
