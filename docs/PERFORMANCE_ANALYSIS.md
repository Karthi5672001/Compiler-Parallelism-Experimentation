# Performance Analysis — Beginning (Stage 17) vs End (Focus-6 complete)

Date: 2026-12-12. Machine: Apple M4. Method: A/B medians of 3
runs, same command/workload; new-feature numbers from the
in-tree experiment modes (correctness asserted before timing).
Full raw outputs: `RESULTS_2026-12-12.md` + this session's logs
(fuzz campaign, TSan, Linux VM below).

## 1. Standard path regression (the cost of the substrate)

Workload: `contract_test 1000000 mixed contract_from_llvm.json`
(evidence + validation + lease time, ms, median of 3):

| Binary | Evidence+validation+lease | Independent validation |
|---|---|---|
| Beginning (Stage 17 checkpoint) | 3.00 (2.96–3.26) | 1.34 |
| End (Focus-6 complete) | 3.31 (3.21–3.50) | 1.51 |
| Delta | **≈ +10%** | **≈ +13%** |

Cause: certv3 fields (coverage, distance, FP summaries) add
serialisation size and validator re-derivation work to every
certificate, including legacy contracts that use none of the
new features. End-to-end on this workload the effect is ~3–4%
(validation is roughly a third of total runtime). This is the
honest price of the substrate; it is bounded, measured, and
only paid where certificates are validated (per window).

Mitigation candidates if it matters: skip distance/coverage
re-derivation when the corresponding claim is absent (already
the case for coverage=Unknown), or fuse validator passes.
Not done in this pass — recorded as follow-up.

## 2. New-feature performance (measured, end state)

| Feature | Measurement | Result |
|---|---|---|
| Wavefront DP (tiled-64) | `--wavefront` vs sequential, bitwise-checked | 0.45× @512², 1.50× @2048², **2.10× @4096²**; per-diagonal baseline 293 ms vs tiled 9.4 ms @4096² |
| SEG-CERT adaptive FP | `--fp-certified` N=1M vs legacy tree submit | ≈2.5 ms vs ≈69 ms (plan build excluded; legacy re-sorts per submit); 0 bound violations @ all tolerances; promotion @1e-4: 2.5% uniform / 13.7% zipf |
| SEG-CERT bound soundness | randomized harness (double-double oracle) | 100,000 configs, **0 violations**, 6.6M promoted iterations (~5 s) |
| Density compaction | `--density` elementwise (zero-fill counted) | **3.30× @1%**, 1.98× @5%, loses ≥20% (fallback by θ) |
| Density accumulation shape | correctness + timing probe | 0.79× (loses vs branch-dense) — shape limit recorded |
| Write coverage | `--write-coverage` N=1M | modelled RFO elision 100% on dense-span generators, 0% on sparse-span (honest denominator) |
| Memory classes | `--memory-classes` N=1M | 245/245 windows proved; modelled saved bytes reported |
| Metal certified FP | bound compliance vs oracle | within bounds; **bitwise determinism unattainable** (compiler reassociation) — deterministic contracts fail closed |

## 3. Verification-cost evidence

| Suite | Result |
|---|---|
| `make gate` (stage5 + executor + Metal + 200k run) | ALL PASS |
| LLVM pass tests (incl. wavefront corpus) | ALL PASS |
| MLIR pass tests (incl. wavefront_gs) | ALL PASS |
| Certificate mutation fuzz (seeded, stage6) | 5,000 mutations, **0 accepted** |
| libFuzzer campaign (`make fuzz-campaign`) | 745,153 runs / 61 s, clean |
| ASan/UBSan (`make sanitize` + executor tests) | PASS |
| TSan (`make tsan` + executor tests) | Tests PASS; 101 race summaries vs 89 on the pre-Focus-6 checkpoint — delta is new evidence-disjoint parallel loops TSan cannot prove disjoint (+ libomp reduction noise). No functional failures in either. |
| Linux VM (Ubuntu 24.04 ARM64, LLVM 18, final export) | **PASSED** (GATE_EXIT=0, Metal SKIP by stub) |

## 4. P4 overhead breakdown (x86_64, Docker, 2026-12-13)

Method: `SL_PROFILE=1` executor timers (env-gated, zero-cost when
off) on the benefit demo (2,048,000 unique-index iterations,
window 4096, 500 windows) and the §1 gate workload
(`contract_test 1000000 mixed`, window 4096). Host was noisy
(execution wall-times swung ~5× run-to-run); inspection-stage
medians were stable across runs.

Benefit demo decomposition (8 threads, pre-optimisation):
prep (C-API index copy + scan + output zeroing, first-touch
faults) ≈ 9.5 ms, evidence 4.7 ms, validation 2.1 ms,
scheduling 0.3 ms, backend apply 10.1 ms, leases 0.04 ms.
Leases are negligible; the executor apply itself is
scatter-latency bound (≈2.3× parallel gain on random scatters).

Gate workload, default threads, before → after the fix below:
evidence+validation+lease 15.86 ms → **~3.5 ms median**
(evidence 9.30 → ~2.5 ms, validation 6.33 → ~0.6 ms).
Total time ~15–22 ms vs sequential-execution baseline
~24–25 ms: at this workload the leased pipeline now beats
plain sequential execution (parallel gain exceeds the
inspection tax). At the benefit-demo scale (unique indices,
tiny per-iteration work) it remains overhead-dominated
(~0.4–0.9× across noisy runs) — prep faults and inspection
are not amortised; recorded, not tuned away.

Root cause found and fixed (`evidence.cpp`): the evaluator and
validator allocated a fresh span-proportional sector bitmap
**per window**; on wide spans this exceeds the malloc mmap
threshold, so every window paid mmap/munmap + page faults,
serialising on the kernel mmap lock across OpenMP threads.
Fix: thread-local reusable buffers (`assign` retains capacity,
still zeroes the live range) in both evaluator and validator,
plus skipping the validator's sector buffer entirely when no
coverage claim is enforced. Results identical (gate green).
A sparse sector-id variant (sort+unique ≤4096 ids/window) was
measured ~6× slower (sort cost ≫ memset at these spans) and
reverted. Remaining structural cost is the deliberate
independent re-derivation in validation (TCB separation;
trusted-evaluator mode already exists as the opt-out) and
C-API boundary copies (fail-closed isolation: caller's output
buffer is only written on success).

Gate verdict (FULL_COMPILER_PLAN P4, ≤2% vs plain -O2 at
window 4096): met at the gate workload on x86_64 after this
fix (total below the sequential baseline); missed at
benefit-demo scale where per-iteration work is minimal —
shipped with the measured tax documented here, per plan.

## 5. PIC deposition workload (2026-12-13, WSL2 x86_64)

`demo/pic_sim/` — particle-in-cell deposition
(`rho[idx[p]] += w[p]`) with tunable conflict structure
(λ = mean particles/cell, cluster = Gaussian hot-spot fraction),
five execution methods (sequential, OpenMP atomic,
privatisation-and-merge, leased CPU, leased NVPTX), int and float
weights. Full tables and method in `demo/pic_sim/README.md`.

Headline: correctness exact everywhere (int bitwise; float
charge-conserved, maxdiff=0 at tested scales). Leased CPU never
beats the plain sequential loop at tested scales (best ~1.9×
slower at λ=1 clustered; ~2× at λ=10–100) because windows are
nearly always Atomic (duplicates even at λ=0.1) and pipeline +
atomic-pool overhead exceeds the light scatter's parallel gain.
NVPTX is transfer-bound (7–9× slower at λ≥10, managed-memory
migration per step). Certified FP leased execution is correct
but ~11× slower than sequential at λ=10 (per-window segment-plan
builds dominate — recorded as an optimisation target: plan reuse
across steps). Privatisation-and-merge only competes at high λ.
These are the measured negative/break-even regions the proposal's
criterion 7 asks for; leased wins remain to be demonstrated at
heavier per-particle work or with cross-step certificate reuse.

CIC-4 follow-up (same day): cloud-in-cell deposition (4 scatters
per particle, flat streams + a four-store recogniser probe that
found and fixed two gaps — named-index alloca chasing and dedup
keying by delta base; probe now emits 4 regions). Leased still
loses at every tested scale (~2.6–4× sequential at λ≥10; NVPTX
transfer-bound; FP leased ~12–19× from per-window plan builds) —
work scales linearly on both sides for this latency-bound kernel,
so break-even needs per-item compute or amortised evidence
(plan/cert reuse, `docs/plans/PIC_FOLLOWUPS.md` F2/F3). FP plan cache (F2) gains only ~8% in the freeze regime;
whole-pipeline reuse (F3) gains ~30% there (570 vs ~850 ms),
neutral for int — and exposed a cache-hit lease-eligibility bug
(rejected FP regions on hit), now fixed with hit/miss parity.
Tables in `demo/pic_sim/README.md`.

## 6. Interpretation

- The substrate tax is ~10% on validation and ~3–4% end-to-end
  on the legacy path — the explicit price for carrying
  coverage/distance/FP evidence in every certificate.
- New-feature wins are large where they apply (wavefront 2.1×,
  density 3.3× @1%, adaptive FP ~27× vs per-submit-sort legacy
  at equal bound compliance) and correctly inert where they
  don't (density/cluster fallbacks, wavefront small sizes,
  deterministic-on-Metal refusal).
- Two measured negatives are kept on record rather than tuned
  away: STREAMPAIR prefetching (1.06× @256 MB, closed) and
  Metal FP reassociation (determinism unattainable).
