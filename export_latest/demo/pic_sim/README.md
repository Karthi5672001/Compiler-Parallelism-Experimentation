# PIC deposition simulation — a real-workload comparison harness

A particle-in-cell deposition loop: particles random-walk on a 2-D
grid and deposit weights into a density array every step,

```c
rho[idx[p]] += w[p];
```

This is the canonical indirect-update kernel of PIC codes (plasma
physics, radiation-transport tallies) and exactly the shape the
Semantic Leases pass recognises. Each step: particles move
(deterministic PRNG stream, identical trajectory for every method),
cell indices are binned, then deposition runs by one of five
methods:

| Method | Implementation |
|---|---|
| `seq` | plain sequential loop (oracle + baseline) |
| `atomic` | OpenMP atomic update |
| `priv` | privatisation-and-merge (thread-private grids, then merge) |
| `leased` | Semantic Leases pipeline, CPU backends (`execute_region_v5`) |
| `leased-nvptx` | Semantic Leases pipeline, NVPTX backend (int weights) |

Weights are `uint64_t` fixed-point (exact oracle; the initial
modular-integer model) or `float` (FP-relaxed contract through the
certified-plan executor `execute_region_fp`, tolerances
rel=1e-4 / 4 ulps as in stage-6 tests).

Conflict structure is tunable: `--lambda` is mean particles per
cell (duplicate destinations ≈ Poisson(λ) per window);
`--cluster` is the fraction of particles in a central Gaussian
beam (hot spots). Grid is `--grid`×`--grid` (256 in the sweep),
`--steps` deposition rounds, `--seed` reproducibility.

## Build and run

```bash
bash scripts/build_llvm_plugin.sh
bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
    --semantic-leases-out=pic_contract.json \
    -I semantic-leases-v5_16/include -O2 -fopenmp \
    -o pic_sim demo/pic_sim/pic_sim.cpp
./pic_sim pic_contract.json --grid 256 --lambda 10 --cluster 0.9 \
    --steps 5 --weights int --mode all
```

Correctness is asserted in-binary: integer results must match the
sequential oracle **exactly** and conserve total charge exactly;
float results must conserve charge and match the oracle within
1e-3 relative (certified-plan bound). Any mismatch exits nonzero.

## Measured results (WSL2 x86_64, 16 threads, RTX 5090 via WSL)

Deposit-phase ms over 5 steps, grid 256². Host was noisy under
load, so treat single figures as ±50% on leased rows; medians of
repeats where noted. All configurations: **correct** (exact for
int; maxdiff=0 for float at these scales).

| λ | cluster | seq | atomic | priv | leased | leased-nvptx |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | 0.55 | 4.5 | 9.3 | 2.3 | 6.5 |
| 0.1 | 0.9 | 0.51 | 17.1 | 203.9* | 1.8 | 10.4 |
| 1 | 0 | 4.7 | 13.1 | 28.9 | ~11.4† | 66.7 |
| 1 | 0.9 | 4.8 | 8.8 | 9.9 | 9.0 | 31.3 |
| 10 | 0 | 47.7 | 70.0 | 137.6 | 89.2 | 433.6 |
| 10 | 0.9 | 47.2 | 86.6 | 161.9 | 89.4 | 398.4 |
| 100 | 0 | 482.3 | 626.6 | 672.5 | 992.5 | 3353.8 |
| 100 | 0.9 | 474.1 | 606.7 | 629.6 | 1010.7 | 3271.0 |

\* first-touch faults on 16 thread-private grids at tiny particle
counts. † median of 3 repeats (11.4 / 41.9 / 12.3 ms; host noise).

Float weights (`leased` = certified-plan executor, sequential
schedules with per-window plan builds):

| λ | cluster | seq | atomic | priv | leased |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 4.6 | 8.9 | 7.7 | 59.9 |
| 1 | 0.9 | 4.6 | 9.0 | 8.6 | 54.5 |
| 10 | 0 | 46.9 | 71.6 | 118.5 | 638.6 |
| 10 | 0.9 | 47.7 | 79.6 | 79.0 | 519.8 |

## Findings (honest negatives included)

- **Correctness:** every method matches the sequential oracle at
  every tested configuration (bitwise for int; bitwise-equal here
  for float, charge conserved within tolerance).
- **Leased CPU never beats the plain sequential loop at these
  scales** (best case ~1.9× slower at λ=1 clustered, ~2× slower at
  λ=10–100). The deposit itself is a light scatter into a
  cache-resident grid; pipeline evidence+validation per step plus
  the atomic-pool backend cost more than the parallelism saves.
  Windows are essentially always Atomic (4096-particle windows
  over 65,536 cells contain duplicates even at λ=0.1), so the
  conflict-free fast path rarely engages here.
- **NVPTX is transfer-bound:** per-step managed-memory migration
  of index/output buffers dominates (7–9× slower than sequential
  at λ≥10) — consistent with the driver-621.40 managed-memory
  behaviour documented in `docs/HANDOFF.md`.
- **Certified FP leased execution is correct but ~11× slower**
  than sequential at λ=10. A digest-keyed segment-plan cache
  (`SL_FP_PLAN_CACHE`, default on) was added and measured in the
  `--freeze` repeated-kernel regime: 850 ms vs 927 ms cache-off
  over 10 steps at λ=10 (~8%) — plan builds were *not* the
  dominant cost; per-window pipeline machinery is. Whole-pipeline
  certificate reuse across steps is the remaining lever
  (`docs/plans/PIC_FOLLOWUPS.md` F3).
- **Privatisation-and-merge** only becomes competitive at high λ
  (merge cost amortises); at λ≤1 it is the slowest method.
- **Cross-step reuse (F3, `--reuse` = pipeline RegionCache +
  persistent leases):** FP freeze regime improves ~30%
  (570 ms vs ~850 ms no-reuse over 10 steps at λ=10); int reuse is
  neutral within host noise (medians ~105 ms both ways). Reuse
  testing also exposed and fixed a runtime bug: the pipeline
  cache-hit path rejected FP-relaxed regions on lease re-issue
  (hit/miss parity) — regression-tested in stage6.
- Break-even hypothesis (tested in the scale-sweep extension
  below): leased execution should win when per-particle work is
  large or when certificate reuse across steps amortises
  evidence. Both were measured; neither flips the sign at any
  tested scale (see extension).

## Scale-sweep extension (2026-12-13, criterion-7 regime map)

`demo/pic_sim/run_sweep2.sh` (WSL2 x86_64, RTX 5090 via WSL,
single runs; correctness exact/maxdiff=0 in **every** row).
Axes beyond the tables above: grid 1024² (cache-exceeding),
λ=1000, CIC-4 at λ=10/100, freeze+reuse amortisation over
10–20 steps, FP stream budget. Deposit ms (totals as run):

| regime | seq | atomic | priv | leased | leased-nvptx |
|---|---:|---:|---:|---:|---:|
| grid1024 λ10 c0 steps3 | 507 | 455 | 535 | 2067 | 26438 |
| grid1024 λ10 c0.5 steps3 | 465 | 453 | 527 | 2118 | 20482 |
| grid256 λ1000 steps2 | 1896 | 1877 | 1870 | 8525 | 12485 |
| cic4 grid256 λ10 steps3 | 82 | 86 | 93 | 489 | 543 |
| cic4 grid256 λ100 steps3 | 822 | 827 | 834 | 4738 | 5601 |
| int freeze λ16 steps20 | 22 | – | – | 1091 (reuse 1006) | – |
| FP freeze λ16 steps10 | 18 | – | – | 938 (reuse 891, +stream 1550) | – |

Findings:
- **No wall-time win regime found.** Leased CPU is 4–6× slower
  than sequential across λ∈[0.1,1000], grid {256,1024},
  cluster {0,0.5,0.9}, CIC-1/4, int and FP. Windows are
  ~always Atomic (int) or Sequential+plan-build (FP), so the
  conflict-free fast path rarely engages for deposition.
- **Freeze+reuse does not amortise enough:** reuse recovers
  only ~8% (int 1091→1006 ms, FP 938→891 ms over 10–20 steps);
  per-window executor dispatch + validation dominate, not
  evidence. The frozen sequential baseline is additionally
  fast (identical access pattern every step).
- **Stream budget in PIC:** banks credit (sum≈2096 over the
  run) but changes no rung (positive-weight deposition:
  Partial4 always certifies) and bypasses the F2 plan cache,
  making freeze+reuse *slower* (1550 vs 891 ms). Measured,
  documented in HANDOFF.
- **NVPTX** remains transfer-bound (20–52× sequential at
  grid1024; closer at λ=1000 where per-step transfers
  amortise, still 6.6× behind).
- Quantified break-even: leased overhead is ≈54 ns/particle
  (evidence+validation+dispatch per 4096-window) vs 1–15 ns of
  deposit work. A win needs ≳200 ns of *parallelisable
  in-kernel* work per particle (e.g. multi-tap stencils with
  expensive interpolation folded into the deposit) — outside
  this harness's deposit phase by construction. The criterion-7
  table therefore reads: scatter-deposit is a **documented
  negative regime** for wall time; leased value there is
  verified mode adaptation (CF↔Atomic per window contents,
  measured in EVIDENCE R3), not speed.

## CIC-4 variant (cloud-in-cell, 4 deposits/particle)

`--scheme cic4` splits each particle's weight over its four
nearest cells (bilinear weights, exact fixed-point split for int,
periodic boundaries) as flat interleaved streams — the same
recognised kernels over 4× iterations. A four-store-per-iteration
probe kernel (`compiler/tests/positive/pic_cic4.cpp`) additionally
verifies the recogniser on the unfused form: it emits **4 regions**
(one per delta array). Two recogniser gaps were found and fixed
along the way: named index variables (`c = idx[p]; rho[c] += ...`
now chased through single-store scalar allocas) and dedup keying
(now includes the delta base, so distinct delta arrays in one
function stay distinct regions while unroll clones still merge).

CIC-4 results (int, deposit ms over 5 steps; float leased is
again ~12–19× sequential — per-window plan builds):

| λ | cluster | seq | atomic | priv | leased | leased-nvptx |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | 1.4 | 5.2 | 38.3 | 72.3* | 99.1 |
| 1 | 0.9 | 14.6 | 27.2 | 30.2 | 59.9 | 633.1 |
| 10 | 0 | 147.2 | 226.9 | 316.2 | 442.0 | 3338.1 |
| 100 | 0 | 1473.8 | 1772.6 | 1877.6 | 4888.0 | 29439.9 |

\* small-size/warmup-dominated. All configurations exact
(int) / within tolerance (float, maxdiff ≤ 2.3e-3 abs).

CIC-4 does **not** flip the break-even: deposition work scales
linearly in both implementations (the kernel is scatter-latency
bound, not compute bound), so the leased pipeline overhead ratio
stays ~2.6–4× at large λ. A leased win needs per-item *compute*
far beyond the scatter itself, or amortised evidence (plan/cert
reuse, PIC_FOLLOWUPS F2/F3) — quantified as future work in
`docs/plans/PIC_FOLLOWUPS.md`.

## Reproducing the sweep

```bash
bash demo/pic_sim/run_sweep.sh ./pic_sim pic_contract.json
```
