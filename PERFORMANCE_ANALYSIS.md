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

## 4. Interpretation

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
