# gem5 evaluation scaffold (design, not yet built)

Status: **design only**. No gem5 build is done in this tree yet; this
note records the concrete plan so the work can start without
re-deriving it. The near-memory component is currently a CPU software
model plus real Metal/NVPTX staged adapters; gem5 remains the
roadmap's hardware-evaluation stage for the *modelled* device
(`docs/HANDOFF.md` "Remaining/future work").

## Two candidate routes

1. **vanilla gem5 + custom SimObject (recommended first step).**
   Model the near-memory/staged device as a gem5 SimObject attached
   to the memory system: a staged accumulation buffer (dense span or
   compact sparse keys) with configurable capacity, bandwidth, and
   merge latency, driven by the same request trace the runtime
   already produces (`ExecutionRequest` spans/iterations, or simpler:
   addresses + deltas replayed from `--real-kernels` datasets).
   This evaluates the *staging policy* (dense vs sparse vs hash,
   span thresholds from `use_dense_staging`) against cycle-level
   memory behaviour, which is the open modelling question. It does
   not simulate the GPU kernels themselves.

2. **gem5-gpu fork (later, if GPU microarchitecture questions
   matter).** The maintained GPGPU-Sim-derived gem5 GPU model can in
   principle execute a compute-shaped workload, but our kernels are
   embedded PTX launched through the lease executor; bridging that
   execution model into gem5-gpu is a research project of its own.

## Route 1 work plan

1. Build gem5 (pinned release) in a dedicated container
   (`scripts/docker/Dockerfile.gem5`, to be written at build time):
   `scons build/ARM/gem5.opt -j$(nproc)` with Python 3.12 deps.
2. Add `src/sim/nvptx_staging.hh/.cc` SimObject:
   - ports: slave (DMA-style requests: op, span, count) + master
     (memory reads/writes) on the classic cache hierarchy path;
   - dense mode: zero `span` counters, accumulate per request pair,
     merge on commit event after `span * bytes / bandwidth` cycles;
   - sparse mode: hash/key table sized by distinct destinations.
   - parameters exposed as gem5 `Param`s mirroring the fitted cost
     terms in `CostModel` (ns/iter, ns/byte) converted at a nominal
     clock, so simulator output can be compared with
     `--nvptx-sweep`/`--metal-sweep` numbers directly.
3. Trace driver: small standalone program emitting the same
   `(destination, delta)` streams as `--real-kernels`
   (zipf/csr/bfs shapes) into the SimObject via the gem5 API or a
   replay file (`scripts/gem5/replay.py` generating addresses from
   the same LCG datasets as `experiments.cpp`).
4. Validation: simulated staged results must match the sequential
   oracle for the replayed streams (the SimObjectmerge must be
   functionally exact for integer-modular addition); timing output
   compared shape-by-shape against CPU staged model and NVPTX
   staged measurements already in `docs/HANDOFF.md`.
5. Sweep: span width x iteration count x staging capacity,
   reporting cycles/iteration and the dense/sparse crossover;
   compare the crossover with `use_dense_staging`'s rule
   (`span <= max(4096, 4*iters)`).

## Non-goals

- No cycle-accurate GPU core modelling (route 2).
- No changes to the lease/permission model: gem5 evaluates the
  staged *mechanism* only, consistent with the legality /
  eligibility / profitability / mechanism separation.

## Cross-process leases (related future work, design sketch)

Lease reuse today is single-process with a software ownership mutex.
A cross-process design would put the lease table in shared memory
(mmap) with generation counters broadcast via a seqlock/epoch word,
so revocation is observed by all processes without a daemon; the
formal lease model (144 states) would need an interleaving extension
for concurrent submitters before implementation. Hardware-enforced
scope (e.g. GPU memory-pool access windows tied to lease epochs) is
a further step beyond that. Neither is implemented.
