# Advanced Test Suite for Plans A–O — Rigorous Design

Scope: a test architecture covering every plan (A GUARD,
B DISTANCE, C STREAMPAIR, D SEG-CERT, E DENSITY, F DEFER,
G LIVING, H CONSTRAINT, I ML, J MEMORY, K SEEDED, L ARD,
M NSB, N CWS, O RLD) on top of the existing gates.
Entry points today: `make gate` (stage5 `run_stage5_tests`,
executor `run_stage6_tests`, metal `run_metal_tests`),
`make sanitize` (ASan/UBSan), `make tsan`,
`make fuzz-campaign` / `fuzz-clean`, `tests/{contract,
end_to_end,equivalence}/run_tests.sh`,
`compiler/tests/run_tests.sh`, `mlir/tests/run_tests.sh`,
`scripts/verify_linux_vm.sh`. New tests must plug into these,
not invent parallel runners.

---

## 1. Principles (non-negotiable)

1. **Oracle hierarchy, strongest first:**
   (a) sequential reference implementation (existing
   `run_sequential` / per-test oracles);
   (b) exact arithmetic oracle (double-double compensated;
   mpmath goldens committed as test data);
   (c) independent re-derivation (validator pattern: different
   data structure than the evaluator);
   (d) cross-implementation agreement (CPU vs Metal vs
   near-memory model, memcmp bitwise);
   (e) metamorphic relations where no oracle exists (§4).
2. **Fail-closed is tested, not assumed.** Every mechanism has
   a crafted-invalid input whose *only* acceptable outcome is
   fallback/degradation with correct results — asserted
   explicitly (mode counters, `application_work_started`).
3. **Correctness before performance.** A perf number from a
   run whose correctness oracle failed is discarded, and the
   perf run is recorded as FAIL, never as data.
4. **Pre-registered thresholds.** Every gate number in this
   document (recall, speedup floors, overhead caps) is fixed
   before the experiment runs. Post-hoc threshold edits
   require a written rationale commit (doc change), never a
   silent edit. (Precedent: ML branch kill gate held.)
5. **Seeded everything.** All generators take explicit seeds;
   failures print the seed + minimal shrinking input (§6).
6. **No test may pass by fallback masking.** Where a test
   expects mechanism X, assert X was actually exercised
   (counters/body-ids), not merely that output is correct.

## 2. Test layers

| Layer | What | Where it lives | Runs |
|---|---|---|---|
| L0 Unit + exhaustive-small | Pure functions; exhaustive enumeration over tiny universes (all index streams for N≤8 over alphabet ≤4; all fact-truth tables) | `stage6_tests.cpp` additions; new `src/plan_tests.cpp` | every `make gate` |
| L1 Property/invariant | Metamorphic relations (§4), monotonicity, idempotence, determinism | `stage6_tests.cpp`, `stage5_tests.cpp` | every gate |
| L2 Differential oracle | Bitwise/bound equality vs sequential/exact oracles across implementations | stage6 + `metal_tests.cpp` + `tests/equivalence/` | every gate; metal on Apple |
| L3 Adversarial/forgery | Forged certs/contracts/descriptors, garbage ML, tampered caches; must reject or degrade safely | `adversarial.cpp` pattern + new cases per plan | every gate |
| L4 Randomized fuzz campaigns | Seeded large campaigns (streams, contracts, fact signatures) with shrinking; corpus hygiene via `fuzz_corpus_out/` only | `fuzz.cpp`, `make fuzz-campaign` | nightly / manual |
| L5 Performance gates | Median-of-k timings with correctness precondition; thresholds from plan docs; CSV artefacts committed | `experiments.cpp` modes + `scripts/` | release + on-demand |
| L6 Platform/release | Sanitizers, TSan races, Linux VM, fresh-extract build, cross-compile audit (x86 counts, no timing claims) | Makefile targets, `verify_linux_vm.sh` | pre-merge, release |

## 3. Per-plan matrices

### A. GUARD
- Invariant: selected body ≡ scalar oracle (bitwise) for every
  guard outcome; guard predicates equivalent to their truth tables.
- Cases: alignment/varied n (0,1,63,64,65,boundary±1), aliasing
  buffers, tiny/empty trips; each body forced in isolation
  (env override) and via guards. Body-id assertion via
  instrumentation hook (Principle 6).
- Perf: dispatch overhead by disassembly (instructions/invocation),
  ≥0.9× best-single floor per swept point (Phase-1 kill gate).

### B. DISTANCE
- Invariants: (i) any legal level schedule ≡ sequential
  (bitwise FP for (1,1) GS; exact for integer DP);
  (ii) trace completeness: recorded dependences ⊆ contract edges.
- Oracles: sequential DP/GS/blocked-recurrence; instrumented
  dependence recorder for (ii).
- Cases: square/skinny/odd sizes, tile boundaries (±1), d∈{1,2,4,16},
  violated-distance inputs (claimed d=4, actual d=1 ⇒ sequential
  fallback, `application_work_started==false` when preflight-failed),
  forged distance cert fields rejected.
- Perf: ≥2× @4096² through real executor; small/skinny ≥0.9× seq;
  inspector overhead <15% @2048².

### C. STREAMPAIR
- Invariant: bitwise vs no-prefetch run for all D (prefetch inert),
  `i+D<N` guard exact (ASan-clean).
- Cases: distances {0,8,32,128,512,1024}, OOB-adjacent streams
  rejected by bounds evidence before any issue; mutated-after-
  inspection streams (generation) never prefetched unsafely.
- Perf: ≥1.3× @≥256 MB gate; **negative assertion** that Metal
  dispatch never enables pipeline (dispatch test).

### D. SEG-CERT
- Invariant: claimed bound ≥ achieved error, always (vs
  double-double oracle); CPU≡Metal bitwise per mode.
- Soundness campaign: ≥10⁵ randomized configs (pattern, N,
  exponent spread 2^±40, signs, tol ∈ {1e-3..1e-6}, segment
  histograms incl. singletons, all-zero, subnormal-adjacent) —
  violations = release blocker. mpmath goldens: named cases
  (1e16-pattern, −0.0 segments, cancellation-to-zero).
- Fail-closed: NaN/Inf, overflow S, unmeetable tol,
  Fp64Accum-only tol on Metal (emulate-with-oracle or refuse),
  forged bound/bytes, negative tol in JSON.
- Perf: promotion ≤25% @rel_tol=1e-5; adaptive ≥1.5× uniform
  Fp64Accum; benign within 10% of fastest uniform mode.

### E. DENSITY
- Invariant: compact ≡ dense bitwise, incl. FP signed-zero
  corner (−0.0 initial + skipped +0.0 must stay −0.0; corpus
  asserted elementwise with signbit checks).
- Adversarial sampling: clustered zeros (sample reads dense
  region, truth sparse and vice versa) — commit requires exact
  count near θ; densities {0,0.1,1,5,15,20,50,100}%.
- Mutated array between list-build and execute (generation bump)
  ⇒ rebuild/dense, never stale list.
- Perf: ≥2× @≤5% incl. scan; ≥0.95× @≥50% (fallback overhead).

### F. DEFER
- Invariant: JIT body ≡ AOT body (bitwise / bound-equal per
  numeric contract); signature mismatch/corruption ⇒ AOT.
- Fault injection: disable JIT, corrupt blob, strip cache,
  drift facts mid-run (dispatch falls back, re-specialises);
  W^X instruction-fetch test; unsigned blob refused.
- Perf: first-call JIT latency distribution; steady-state
  ≥90% of `-march=native` ceiling; <100-invocation regions
  never JIT (counter assert); binary ≤3×.

### G. LIVING BINARY
- Invariant: manifest/cache corruption, deletion, version skew
  (binary hash change) ⇒ AOT operation, correct results;
  cache never returns body for different fact signature.
- Round-trip: emit→parse→validate per corpus; tamper each field.
- Compatibility matrix: stripped section, missing cache, old
  loader ⇒ identical semantics (perf differs, results don't).
- Perf: cold/warm/steady reported separately, always.

### H. CONSTRAINT BINARY
- **Signature test — random-schedule equivalence:** fuzzer
  generates random legal linearisations of D (+random valid
  A-choices); every run must match L0 oracle (bitwise or
  bound). A missing edge fails loudly here.
- Trace-completeness checker (as B) precedes it: recorded
  edges ⊆ D-instances on instrumented runs.
- Conditional-edge violation ⇒ L0; forged D/A/N ⇒ L0;
  companion > L0 size ⇒ region refused (size gate test).
- Idiom substitutions: NaN/±0 corpora, stability-required
  sorts — substitute-or-refuse-oracle-match asserted.

### I. ML-GATED
- **Safety-invariant fuzz (core):** model replaced by zeros,
  random weights, adversarially permuted outputs, stale model
  version ⇒ oracle-identical results on full corpus (feasible
  sets computed independent of predictions — assert via
  feasible-set dump comparison).
- LOPO protocol fixed in repo; leakage audit (features are
  pre-execution measurables — schema-enforced); per-pattern
  regret reported, not only geomean.
- Determinism: same inputs ×200 ⇒ bitwise-identical predictions
  and bound compliance; overhead ≤5% median invocation;
  corrupt/missing weights ⇒ priors fallback test.
- Gates: recall ≥0.95 (train-tuned thr) + skip ≥20% + dispatch
  regret ≤ prior×1.05 (Plan I); failure stops live mode.

### J. MEMORY SEMANTICS
- Exactness: read-only proved iff index range disjoint from
  object (crafted intersecting index ⇒ Disproved ⇒ default
  policy); private disproved by generation bump certify→execute;
  handoff disproved by reversed window order / completion order.
- Garbage classes (random/adversarial) ⇒ oracle-identical
  (advisory classes never read by correctness paths — proven
  by construction test mutating advisory fields only).
- Forged dispositions/digests rejected by validator.

### K. SEEDED
- Architectural equivalence: seeded ≡ unseeded committed trace
  (gem5); malformed/oversized/forged seed records rejected or
  ignored; cross-process isolation (flush/tag test); legacy
  binary (no section) identical.
- Perf: cold-start IPC gain on short-process corpus; long-run
  regression ≤1%; seed size caps asserted.

### L. ARD
- Wrong-impl rejection corpus (transposed matmul, off-by-one
  scan, wrong comparator): checker must reject; correct-but-
  reassociated accepted only under bounded contract.
- Bound compliance vs double-double oracle on FP corpora;
  bitwise contract admits only association-fixed substitutes.
- Fallback ladder asserted via certificate records; forged
  descriptor cannot widen its signed contract.

### M. NSB
- Solver vs brute-force enumeration on small intent sets;
  determinism (binding id stable ×100 runs); every `forbids`
  pair never co-bound (matrix-driven tests from §8 rules);
  capability-mismatch (mock tables) never binds unadvertised
  service; obligation-failure downgrade chain tested stepwise.

### N. CWS
- Coverage exactness: crafted full/hole/sector-partial/
  duplicate-with-full-span/row_width>1 streams vs oracle;
  forged Proved-with-hole rejected; elision only when Proved;
  final memory bitwise vs un-elided run.
- Perf: ≥20% traffic reduction dense-span (model); sparse
  spans unchanged (assert).

### O. RLD
- Last-use exactness: reuse-after-epoch crafted violation must
  never drop live dirty data (final-memory oracle);
  advisory classes garbage-safe (as J); hybrid ablation
  (predictor-only/descriptor/hybrid/oracle) on LLC corpora.

## 4. Metamorphic relations (oracle-free checks)

- Reassociation invariance: fixed-association modes invariant
  under input permutation within segment (bitwise).
- Bound monotonicity: tightening tolerance never increases
  promotion speed (mode rank non-decreasing in strictness).
- Idempotence: binding/dispatch applied twice = once.
- Schedule permutation: B/H legal-schedule permutations all
  refine sequential (§3-B/H signature tests).
- Cache invariance: deleting specialisation/manifest cache
  changes only performance counters, never results.

## 5. Cross-cutting adversarial/fault suites

- **Certificate mutation fuzzing:** bit/numeric mutations of
  cert fields (bounds, spans, digests, generations) ⇒ validator
  rejects or system degrades to safe path; wrong-result count
  must be exactly 0 over ≥10⁶ mutations.
- **Contract schema fuzzing:** random valid/invalid JSON docs
  (parser differential vs schema) ⇒ accept-only-valid, and
  accepted docs execute correctly or fail closed preflight.
- **TOCTOU/generation races:** threaded mutation of index/
  output/delta arrays between certify and execute; generation
  bump ⇒ revalidation or fallback; TSan clean.
- **Environment faults:** missing/corrupt model, cache, blob,
  section; JIT disabled; Metal unavailable (stub path);
  each ⇒ defined fallback, asserted.

## 6. Harness conventions

- Seeded RNG only (record seed on failure; shrink copy-paste
  repro in test output). Corpus writes only to
  `fuzz_corpus_out/` (`make fuzz-campaign`/`fuzz-clean`).
- New tests: stage6 additions for CPU-side; metal_tests for
  GPU parity; `tests/` dirs for contract/e2e/equivalence;
  experiments modes (`--wavefront`, `--fp-certified`,
  `--ml-shadow`, …) for perf gates with CSV artefacts.
- Assertions use existing `check()` style; counters exposed
  via stats structs (Principle 6: exercised-not-masked).

## 7. Statistical methodology (perf gates)

- Median of ≥5 (≥7 large) reps, warm-up excluded, threads fixed
  and recorded; report median + IQR, never best-of.
- Minimum detectable effect stated per gate; inconclusive
  (noise-dominated) results recorded as inconclusive, not
  tuned until pass (precedent: energy N=200k finding).
- Negative results published in-doc (speculation precedent):
  a failed pre-registered gate keeps its numbers.

## 8. CI tiers

| Tier | Contents | Trigger |
|---|---|---|
| Smoke | `make gate` (stage5+executor, metal on Apple) + L0/L1/L3 | every change |
| Nightly | + fuzz campaigns, sanitizers, TSan, large perf sweeps | schedule/manual |
| Release | + Linux VM (`verify_linux_vm.sh`), fresh-extract build, schema/equivalence suites, cross-compile audit | before export zip |

## 9. Coverage obligations

- New code: branch coverage of validator/discharge paths ≥
  exercised-by-construction (every Disproved branch has a
  crafted test); fact-truth coverage: every cert disposition
  (Proved/Disproved/Unknown) produced by at least one test;
  every plan's kill-gate metric has a recorded artefact.
