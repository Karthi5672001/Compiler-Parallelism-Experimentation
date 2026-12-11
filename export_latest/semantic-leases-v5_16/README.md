# Semantic Leases runtime (modular build)

V5.11 is preserved in ../semantic-leases. V5.12 adds embedded
metadata, a checked formal lease model and an explicit permission
lattice, applied in that order.

## V6.1 additions

- Narrow Metal conflict-free adapter (`src/metal_backend.mm`): runtime
  shader compilation, asynchronous submission (`Pending` until the
  command buffer completes), completion-barrier copy-back, and
  fail-closed refusal of every non-conflict-free mode.
- `--metal-tests` runs the hardware gate; `--metal` runs the normal
  experiment with conflict-free windows on the GPU and atomic windows on
  the CPU. Verified on an Apple M4: 16/16 checks pass, and the 200k mixed
  contract run reports `Result correct: YES` with 36 Metal windows.
- Scope is one `A[index[i]] += work(i)` update per thread: no Metal
  atomics, no staged execution on the GPU, and no cost-model
  participation. The adapter executes the CPU-component conflict-free
  plan; it is a mechanism, not a new eligibility tier.

## V7.0 additions

- Metal backend (`make_metal_backend()`; the V6.1 name remains as an
  alias) also executes integer `AtomicParallel` windows with device
  atomics (32-bit atomic pairs with carry propagation; exact modulo
  2^64 for integer-modular addition). Staged/sequential modes are
  still refused.
- Persistent shared buffers: submissions copy only the index slice
  and the authorised destination span (union span for conflict-free
  batches), never all of `A`; pipeline states are cached per device.
  Kernels bounds-guard destinations against the span.
- `--metal` is now cost-aware: `ExecutionBackendSet` gained an
  `atomic` slot, and the executor chooses Metal vs CPU per batch by
  `estimate_metal_ms` vs `estimate_cpu_parallel_ms` (Metal terms in
  `CostModel`). `--metal-force` uses Metal unconditionally.
  `AcceleratorStats` reports Metal windows/iterations. With an
  accelerator present, conflict-free batches may grow to 1M
  iterations (launch-latency amortisation).
- `--metal-sweep` prints the measured Metal/CPU break-even (Apple
  M4: launch floor ~0.19 ms, compact slope ~1.26 ns/iter) and the
  least-squares fit the header defaults were calibrated from.
- `--metal-tests` runs 55 hardware checks (capabilities, merged
  single submission, atomic regions, cost-aware choice, fail-closed
  spans).

Tier-2 (Stage 10) additions on top of the above:

- Staged Metal backend (`make_metal_staged_backend()`, near-memory
  component class) for `NearMemoryStaged` plans via
  `ExecutionBackendSet.staged`: dense staging + merge kernels in one
  command buffer. Executor applies the dense-span guard and the
  same cost-aware choice, falling back to the CPU model.
- `--real-kernels [N] [contract]`: Zipf histogram, CSR column
  stream and BFS frontier distributions through CPU executor,
  forced Metal and naive OpenMP, all oracle-checked.
- `--pe-cores` (macOS): P/E topology plus a libdispatch QoS
  throughput probe (modelled E-core slowdown; no pinning API).
- `scripts/energy_check.sh` correlates activity bytes with
  powermetrics (needs passwordless sudo; SKIPs otherwise).
- NEON (AArch64) two-lane conflict-free CPU kernel; MLIR
  disjoint-view alias proofs (`proved_disjoint` for static
  disjoint subview ranges).

Loose ends + Tier-3 (Stage 11) additions:

- Persistent `CfThreadPool` for large conflict-free CPU submissions
  (OpenMP retained for atomic/sequential modes).
- Sparse-span Metal staging: host-sorted distinct keys + device
  binary-search/atomic accumulation for wide destination spans
  (dense staging retained for narrow spans).
- `--metal-holdout`: least-squares refit of the Metal cost terms
  with held-out validation (adopted as the header defaults).
- Signed contracts: optional HMAC-SHA256 (`hmac_sha256` field),
  verified fail-closed on both load paths when
  `SEMANTIC_LEASES_CONTRACT_KEY` is set;
  `SEMANTIC_LEASES_REQUIRE_SIGNATURE=1` rejects unsigned documents;
  `--sign-contract in.json out.json` signs with the env key.
- `make fuzz-parser`: libFuzzer harness for the contract parser
  (`./fuzz_parser fuzz_corpus -max_total_time=60`).
- Linux verification: `scripts/verify_linux_vm.sh` (QEMU ARM64
  Ubuntu VM; plugin/runtime/gates pass, Metal SKIPs).
- Dynamic-offset MLIR alias proofs (affine SSA ranges; adjacent
  hulls prove disjointness), opt-in P/E QoS pool hint
  (`SEMANTIC_LEASES_PE_QOS=1`), and measured energy correlation:
  median ~68 mJ/MB of mixed accounted activity at N=1M on the M4
  (three powermetrics runs, range 63-89; N=200k noise-dominated).
- Reproducible FP Metal (`--metal-fp-repro`): segmented
  fixed-order summation, bitwise reproducible and oracle-equal
  (naive atomic FP diverges). Multi-queue pipelining
  (`--metal-pipeline`): the executor submits up to
  `pipeline_depth` disjoint-span conflict-free batches across two
  Metal queues before waiting; lease retirement still gates on
  completion of every batch.

## V6.0 additions

- Backend-independent execution: `ExecutionBackend` with capability,
  submit, poll and completion-barrier operations; built-in CPU and
  near-memory adapters; `ExecutionBackendSet` for overrides.
- Lease lifecycle `Issued -> Submitted -> Completed/Failed`. In-flight
  leases cannot be reused, expired or overwritten; only completion may
  retire a window lease, and a failed asynchronous use is never retried.
- `--executor-tests` gate: adapter equivalence, capability mismatch,
  lifecycle transitions, asynchronous completion/failure and lease reuse.
- Exhaustive lifecycle model added to `--formal-model`: 144 states /
  408 transitions / 0 violations for INV7-INV10; a weakened model that
  expires an in-flight lease is correctly rejected (178 violations).
- `make sanitize` and `make tsan` provide sanitizer builds; the Stage 6
  asynchronous test backend is a test double.

## V5.16 additions

- Differential fuzzing (`--fuzz`) against a brute-force oracle, plus a
  `make sanitize` ASan/UBSan target; 3,000 cases over two seeds pass,
  and fuzz/adversarial/formal runs are clean under sanitizers.
- Lease scopes (`Window`, `Invocation`, `Process`) and authorisation
  actions (`Compute`, `StageData`, `Prefetch`, `OwnObject`); staged
  execution requires stage-data authority.
- Fixed `application_work_started`, which was set before the per-window
  lease/action re-check and so could report work that never executed.

## V5.15 additions

- Extended formal lease model: cause-specific revocation (generation
  change, ownership loss, component failure, migration) with INV1-INV6.
  692 states / 2,010 transitions / 0 violations; the weakened model
  yields 240 violations.
- Reproducible-reduction permission tier between atomic and
  conflict-free, with a requirement token and a fixed pairwise-tree
  reduction that is independent of thread count and repetition
  (deterministic by construction, not necessarily equal to the strict
  sequential order).

## V5.14 additions

- Data-movement / activity accounting: staged and merged bytes, peak
  staging buffer, CPU atomic updates (`--activity-report`). A proxy
  for energy-related activity, not joules.
- More revocation triggers: generation change, ownership loss,
  component failure (per component) and migration, with per-cause
  counters and adversarial checks.

## V5.13 additions

Applied in this order, with the full regression battery run after them:

1. Trusted-evaluator vs independent-validator comparison
   (`--validation-compare`): independent validation ~0.86-0.93 ms vs
   trusted ~0.29-0.38 ms at N=1M; a forged certificate is rejected by
   the independent validator and accepted by the trusted evaluator.
2. Floating-point numerical modes (`--numerical-modes`): strict FP
   reduction forbids reassociation, so duplicate-destination windows are
   sequential-only under strict and atomic-safe under relaxed semantics;
   conflict-free FP parallel remains bitwise exact.
3. Sparse/graph kernel families: `csr_spmv` and `bfs_frontier` index
   streams (synthetic, hub-skewed and level-clustered respectively).

## V5.12 additions (applied in this order)

1. **Embedded versioned metadata.** The LLVM pass emits, per region,
   `SEML | u32 version | u32 length | JSON` into
   `__DATA,__sem_leases` (Mach-O; `sem_leases` on ELF). The runtime
   reads it with `contract_test ... embedded`; a binary without the
   section falls back to the conventional JSON path (build
   `contract_test_no_metadata` to demonstrate). Unsupported systems
   ignore the section entirely.
2. **Formal lease model.** `--formal-model` exhaustively explores a
   two-lease state machine (issue, revoke, expire, generation
   mutation, parallel/conventional use) and checks INV1–INV4. The
   real model has 232 reachable states / 660 transitions and zero
   violations; a deliberately weakened model (no generation check at
   use) yields 72 violations, showing the check is not vacuous.
3. **Permission lattice and set-based matching.**
   `None < SequentialConventional < AtomicReduction <
   ConflictFreeParallel` with join/meet/allows, and requirement
   tokens matched by `Required(R,π) ⊆ Guaranteed(H)` in
   `component_eligible()`.

## Layout

```
semantic-leases/
├── CMakeLists.txt
├── Makefile
├── include/
│   └── semantic_leases.hpp   shared types + function declarations
└── src/
    ├── evidence.cpp          evaluator, certificate serialisation,
    │                         independent validator, permissions
    ├── leases.cpp            requirements loading, components,
    │                         lease manager helpers, cost model,
    │                         scheduling
    ├── backends.cpp          CPU and near-memory execution adapters
    ├── metal_backend.mm      Metal conflict-free adapter (Apple only)
    ├── metal_backend_stub.cpp non-Apple unavailable factory
    ├── execution.cpp         work(), executor dispatch, lease
    │                         submission/completion, workload
    │                         generation, inspector–executor
    ├── pipeline.cpp          whole-region pipeline, cache/reuse
    ├── metadata.cpp          embedded requirements metadata reader
    ├── formal_model.cpp      exhaustive lease/lifecycle-model checker
    ├── fuzz.cpp              differential fuzzing
    ├── numerical.cpp         floating-point numerical-mode tests
    ├── experiments.cpp       benchmarks, sweeps, hold-out, profile
    ├── adversarial.cpp       adversarial test suite
    ├── stage5_tests.cpp      contract/plan/lease binding tests
    ├── stage6_tests.cpp      executor and lifecycle tests
    ├── metal_tests.cpp       hardware conflict-free tests
    ├── test_contract.hpp     shared test contract fixture
    └── main.cpp              CLI entry point
```

The header is the single source of truth for shared types; each module
owns one stage of the pipeline. This preserves the project's central
separation (legality / eligibility / profitability / mechanism) as a
file-level boundary as well as a code-level one.

## Build

### macOS (Homebrew LLVM + libomp)

```bash
make gate          # builds, generates metadata, mirrors the contract
./contract_test --adversarial-tests ../contract_from_llvm.json
./contract_test --stage5-tests
./contract_test --executor-tests
./contract_test --metal-tests
```

`--metal-tests` requires an Apple Metal device; `--metal` makes Metal
available and the cost model chooses per batch (`--metal-force` always
uses it); `--metal-sweep` prints the break-even calibration. On
non-Apple targets the Metal factory is a stub and only the
CPU/near-memory adapters exist.

With CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/contract_test --adversarial-tests \
  build/metadata/contract_from_llvm.json
./build/contract_test --executor-tests
./build/contract_test --metal-tests
```

Requires `nlohmann/json.hpp` and OpenMP (`libomp`). The CMake build
falls back to Homebrew's libomp when the compiler's OpenMP support is
not detected. On macOS, CMake enables Objective-C++ and links the Metal
and Foundation frameworks for the V6.1 adapter; other platforms compile
the stub.

### Linux / WSL2 (PC)

The archive is self-contained for a POSIX toolchain and builds without
any Apple framework or Objective-C++ dependency. Prerequisites:

- a C++17 compiler (`clang++` or `g++`);
- LLVM tools `opt`, `clang++`, `llvm-config` (and `FileCheck` for the
  frontend tests) on `PATH` or in `LLVM_BIN`;
- an OpenMP runtime (`libomp` for clang, `libgomp` for gcc);
- `nlohmann/json.hpp`;
- CMake >= 3.20 only if you prefer the CMake path.

Debian/Ubuntu:

```bash
sudo apt install clang llvm libomp-dev nlohmann-json3-dev cmake
```

Build the pass plugin first, from the archive root (the script writes
`llvm/IndirectUpdatePass.so`):

```bash
bash scripts/build_llvm_plugin.sh
```

Then the runtime and the CPU gate:

```bash
make -C semantic-leases-v5_16
make -C semantic-leases-v5_16 gate
```

`make gate` runs the 200k mixed experiment, `--stage5-tests` and
`--executor-tests`. It does **not** run the Metal hardware test on a
non-Apple host. To run that test explicitly:

```bash
./semantic-leases-v5_16/contract_test --metal-tests   # prints SKIP, exit 0
./semantic-leases-v5_16/contract_test --metal ...     # reports unavailable
```

If `opt` reports `Failed to load passes ... Request ignored`, the LLVM
installation was built without exported plugin symbols. Use a
distribution LLVM that supports `-load-pass-plugin` (Debian/Ubuntu
`llvm-dev` does) or rebuild LLVM with
`-DLLVM_EXPORT_SYMBOLS_FOR_PLUGINS=ON`.

Override discovery when the toolchain is not on `PATH`:

```bash
make -C semantic-leases-v5_16 \
  LLVM_BIN=/usr/lib/llvm-18/bin \
  CXX=clang++ \
  EXTRA_INCLUDES=-I/usr/include
```

CMake on Linux:

```bash
cmake -S semantic-leases-v5_16 -B build \
  -DLLVM_BIN="$(llvm-config --bindir)"
cmake --build build -j
./build/contract_test --executor-tests
```

The embedded metadata reader uses `__start_sem_leases`/`__stop_sem_leases`
on ELF and `getsectiondata` on Mach-O. Native PE/COFF (MSVC) is not a
supported target: use WSL2, which provides the ELF path. Scripts are
`#!/usr/bin/env bash`; they no longer require zsh.

The CMake build requires OpenMP and fails with an actionable message if
it is missing; install `libomp` (clang) or `libgomp` (gcc), or pass
`-DOpenMP_CXX_FLAGS=... -DOpenMP_omp_LIBRARY=...`. The Makefile defaults
to `-fopenmp` for the same reason (the shared header includes `<omp.h>`).

