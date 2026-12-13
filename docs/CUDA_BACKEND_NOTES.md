# CUDA backend — developer compatibility notes

Status: **no CUDA code exists in this tree** (parked: no NVIDIA
hardware/toolkit on the development machines). This note records the
constraints a future CUDA backend must satisfy so it drops into the
existing executor/lease machinery without weakening its guarantees.
It is written against the Stage-15 broadening design (generalised
delta sources, reduction ops, masks, widths) then in progress.

## 1. Interface contract (non-negotiable)

- Implement `ExecutionBackend` (`component()`, `supports(mode)`,
  `submit()`, `poll()`, `wait()`) exactly as CPU/Metal do.
  Backend selection is by **capability check before any work**:
  the executor verifies `component().id` matches the plan and
  `supports(mode)` for the scheduled mode. A mismatch aborts the
  region fail-closed — there is no silent CPU fallback after a
  backend is chosen, and **failed async work is never retried**.
- Report the **component class your plans use**: scheduler/lease
  plans are CPU-class (id 0) for conflict-free/atomic and
  near-memory-class (id 1) for staged. The Metal adapters report
  those ids because Metal is a *mechanism* for those plans, not a
  new eligibility tier. A CUDA backend must do the same (or the
  pipeline/verify_plan component ids must be extended deliberately,
  with formal-model updates).
- **Completion gates lease retirement**: `submit()` may return
  `Pending`; leases retire only after `wait()` returns true.
  `poll()` reporting `Completed` must imply the host output is
  final (Metal now copies back exactly once on poll-completion;
  keep that semantics or copy back in `wait()` only — but document
  whichever you choose and test it).
- Register via `ExecutionBackendSet` slots (`conflict_free`,
  `atomic`, `staged`) and provide a stub factory for non-CUDA
  builds returning `nullptr` with a `why` string, mirroring
  `metal_backend_stub.cpp`. Non-CUDA builds must not reference
  CUDA headers/libraries.

## 2. Request semantics you must honour (or reject)

New `ExecutionRequest` fields are opt-in per request; a backend that
cannot honour a field must **reject the submit** (`why` set, output
untouched), never silently ignore it:

| Field | Semantics | If unsupported |
|---|---|---|
| `delta_kind` (work / constant / array) | `array` = per-iteration delta in `delta_array` (flat, row-major when `row_width > 1`) | Reject array mode (Metal chunks it via host-sorted pairs in sparse staging) |
| `reduction_op` (add, sub, xor, min, max, overwrite) | Integer ops are mod 2^64 (or mod 2^width) | See per-op rules below |
| `predicate` (uint8 per iteration, may be null) | 0 = skip iteration entirely (all row lanes) | Reject, don't drop the mask |
| `value_width_bits` (8/16/32/64), `saturating` | Mask/clamp after every update | Atomic mode with width < 64 or saturating is **rejected by the pipeline** (downgraded to sequential); direct submits must also reject |
| `row_width` (>1 = embedding-row updates) | Destination element = `index[i]*row_width + lane`; delta flat-indexed likewise | Reject if kernels are scalar-only |

Per-op backend rules already enforced for Metal (mirror them):

- **add/sub**: integer device atomics exact mod 2^64 (subtraction =
  add of two's complement). Safe for atomic/staged.
- **xor**: word-wise XOR atomics exact. Safe.
- **min/max**: no correct 64-bit atomic decomposition on 32-bit
  atomics — Metal rejects atomic min/max at submit and the executor
  only offers the accelerator slot for supported ops. On CUDA,
  `atomicMin/atomicMax` on unsigned long long exist natively, so
  this restriction is Metal-specific; if you use native atomics,
  document the difference rather than copying the rejection.
- **overwrite**: distinct destinations only (pipeline-enforced);
  atomic/staged are never scheduled for it.
- **FP**: never use float atomics for anything labelled
  reproducible. See §3.

## 3. Floating-point reproducibility

- The reproducible-FP path (`run_metal_fp_reproducible`) is a
  **separate float API**, not the uint64 executor: per-iteration
  partials, gathered into (destination, iteration) order, reduced
  by a fixed pairwise tree (offsets 1, 2, 4, …), then added to the
  initial value. Association depends only on segment lengths.
- A CUDA equivalent must use the same fixed association (or define
  and test its own, with the CPU mirror updated to match).
  `atomicAdd(float)` order is nondeterministic — acceptable only
  for relaxed semantics, never for the reproducible tier. The
  experiment (`--metal-fp-repro`) demonstrates naive atomics
  matching the oracle 0/3 at large magnitudes.

## 4. Executor integration points

- The executor chooses accelerator vs CPU **per batch** by cost
  estimate (`estimate_metal_ms` vs `estimate_cpu_parallel_ms`) and
  an op-support guard. Do not hardcode a Metal op list in the
  executor for CUDA: the intended design is a per-backend
  capability query (`supports_request(req)`-style) so each backend
  declares which ops/widths/masks it honours. Cost terms for CUDA
  need their own `CostModel` fields + a calibration sweep
  (mirror `--metal-sweep` / `--metal-holdout`).
- Pipelining (`pipeline_depth`): the executor submits multiple
  batches only when spans are pairwise disjoint, because each
  backend uploads its span slice at submit time. A CUDA backend
  with **persistent device buffers** (no per-submit upload) could
  relax this — but then interleaved CPU windows must be handled
  (stale-device-copy hazard documented in Stage 7/9 notes). Keep
  the disjoint-span rule unless your buffer discipline proves the
  stronger property; test it either way.
- Multi-queue note: round-robin queues are safe only with the
  buffer-cache rule — never reuse a buffer that a pending
  submission still references (fresh allocation while `pending`
  is non-empty). This was a real corruption bug on Metal.

## 5. Testing requirements for acceptance

Mirror the Metal gates (`src/metal_tests.cpp`, 69 checks) adapted
to CUDA: capability declaration, executor regions vs sequential
oracle (exact equality for integer ops), merged-batch counting,
atomic duplicates, staged dense+sparse, mask/delta-array/width
direct submits, invalid-span fail-closed (output untouched),
poll/wait semantics, and stats counters. Hardware tests must SKIP
(exit 0) on machines without CUDA, never FAIL — the CPU gate
(`make gate`) includes them on every platform.

## 6. Platform/build notes

- Guard all CUDA code with `__CUDACC__`/build options so the
  default build (macOS/Linux/Windows-CPU) never requires nvcc.
- The export archive must remain buildable without CUDA present;
  CUDA is an opt-in mechanism exactly like Metal.
- Windows: the WSL2 path (see `WINDOWS.md`) is where a CUDA-on-WSL
  build would live; native Windows CUDA is out of scope initially.
