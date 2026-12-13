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
  than sequential at λ=10: per-window segment-plan builds in
  `execute_region_fp` dominate. Plan reuse across steps (when
  index generations are unchanged) is the obvious optimisation
  target if this path matters.
- **Privatisation-and-merge** only becomes competitive at high λ
  (merge cost amortises); at λ≤1 it is the slowest method.
- Break-even hypothesis for future work: leased execution should
  win when per-particle work is large (e.g. depositing 8+ values
  per particle, or expensive weight computation folded into the
  kernel) or when certificate reuse across steps with unchanged
  generations amortises evidence. The harness measures both
  regimes by raising `--steps` with static indices (not wired —
  positions currently move every step by design).

## Reproducing the sweep

```bash
bash demo/pic_sim/run_sweep.sh ./pic_sim pic_contract.json
```
