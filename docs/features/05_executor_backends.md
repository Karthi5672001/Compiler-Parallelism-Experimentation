# 05 — Backend-Independent Executor (CPU / Near-Memory / Metal)

## What it does
One executor drives every backend through a capability/
submit/poll/wait interface: CPU (persistent CF thread pool,
NEON kernels, relaxed atomic pool), modelled near-memory
staging (dense+sparse), and Metal (conflict-free, integer
atomics via 32-bit pairs, staged, pipelined multi-queue,
residency, hybrid CPU+GPU). Mechanism choice is cost-aware
(shipped priors + online EMA recalibration); plans are verified
before submission; backends contain no policy.

## Files
- `src/execution.cpp` (1925 lines): `execute_region_v5`,
  dispatch/batching/pipelining/speculation, signposts.
- `src/backends.cpp` (1184 lines): CPU + near-memory + CPU FP
  backends, CF pool, atomic CAS paths, `fp_tree_apply_range`.
- `src/metal_backend.mm` (2042 lines): Metal kernels/backends
  (CF/atomic/staged/sparse/pipelined/resident/FP/plan).
- `src/metal_backend_stub.cpp` (56 lines): non-Apple fallback.
- `src/pipeline.cpp` (364 lines): evidence→certificates→plans→
  leases glue, RegionCache.

## Why written this way
- **Backends execute, never decide.** All policy lives in
  pipeline/executor; a backend that disagrees with a plan fails
  closed at preflight (`backend_matches`).
- **Integer atomics as 32-bit pairs** because Apple GPUs reject
  64-bit `atomic_fetch_add`; the pair decomposition is exact
  modulo 2^64 with carry propagation.
- **Executor-level speculation** exists (LRPD-style segments)
  but is off by default after measuring slower than sequential
  on M4 — mechanisms earn their place by measurement.

## Measured (Apple M4)
Metal conflict-free/atomic/staged oracle-verified; cost-aware
dispatch picks GPU above ~10^5-10^6 iterations; hybrid split
and pipelining exercised in `--metal-tests` (all passing).

## Limitations
Metal: no FP atomics (reproducibility), no cache-control API
(Plan J advisory only), residency requires no host writes
between submits (documented precondition).
