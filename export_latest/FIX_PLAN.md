# Semantic Leases — Consolidated Fix Plan

Status date: 2026-12-08. Executed against the tree at `~/Documents/Compiler test`;
verification snapshot and commands are in `HANDOFF.md`.
Baseline state (before this plan): `semantic-leases-v5_16` built and passed end-to-end
(opt plugin → contract JSON → `contract_test 200000 mixed` → "Result correct: YES",
fuzz 0/500, adversarial + formal-model pass). All stages below have now landed.

Fix order rationale: LLVM correctness first (it defines the reference semantics the runtime
relies on), then MLIR correctness, then equivalence tests to lock both frontends together,
then runtime integration polish.

---

## Stage 0 — Checkpoint & documentation hygiene (do first, ~15 min)

1. Copy `compiler/indirect_update_pass.cpp` → `compiler/indirect_update_pass_checkpoint.cpp`
   (project pattern: `_checkpoint`-suffixed sources; not a git repo).
2. Write the missing BUGS.md entries #13–#15 (the addendum at lines 11–13 promises them;
   the file currently ends at #12). Content to add:
   - **#13 (LLVM) — No loop membership tracking.** The pass matches stores anywhere in the
     function; a store that happens to sit inside a loop is treated identically to one in
     straight-line code, so trip-count inference (`unknownTripCount`) is wrong and index
     expressions are never recognized as induction-derived. *Severity: correctness.*
   - **#14 (LLVM) — Unsound alias check + missing overflow flags.** Two defects in one:
     (a) aliasing is decided by pointer *SSA identity* (lines 273–279), which is unsound —
     `GEP`-derived distinct pointers can alias, and the same logical address can appear as
     distinct SSA values after inlining/optimization; (b) the add is matched without checking
     `nsw`/`nuw`, so the contract can claim well-defined overflow semantics the IR doesn't
     have (or miss it when the flags are present and meaningful). *Severity: soundness.*
   - **#15 (LLVM) — Index-expression information lost at emission.** The matcher recognizes
     the `A[idx] += delta` shape but the emitted JSON records only base pointers; the index
     *expression* (induction variable, affine combination) is discarded, so downstream
     consumers (and the equivalence tests in Stage 3) can't distinguish patterns that differ
     only in index structure. *Severity: information loss.*
   Also carry the reviewer corrections into the entries themselves: #9 is **Low/latent-only**,
   and #11's direction note is inverted (fix the prose).
3. Note: the LLVM pass is byte-identical to `export_latest/llvm/indirect_update_pass.cpp`;
   MLIR `lib/` + `include/` are byte-identical to `export_latest/mlir/`. Keep both copies in
   sync after each stage (diff must stay clean).

## Stage 1 — LLVM pass correctness (`compiler/indirect_update_pass.cpp`, 368 lines)

Ordered by soundness impact. Each fix is local; land them as separate commits/checkpoints.

1. **Alias soundness (#14a).** Replace the SSA-identity equality check (lines 273–279) with a
   conservative points-to test: use `llvm::AA` results via a `ModuleAnalysisManager` +
   `AAManager` (upgrade the pass from `FunctionPass` to preserve `ModuleAnalysisManager`, or
   use the legacy `BasicAAManager`). When `noAliasNo` analysis is unavailable, fall back to:
   same underlying `GlobalVariable` OR identical GEP constant-path — never bare pointer
   equality. Keep the negative test `compiler/tests/negative/potentially_aliased.cpp` passing
   (it must still be refused).
2. **Overflow flags (#14b).** When emitting the contract for a matched store, read
   `add->hasNoSignedWrap()` / `hasNoUnwindWrap` and record them per-region in the JSON schema
   (add fields to `schema/semantic_requirements.schema.json`); refuse (or downgrade to
   `unknown`) rather than silently assuming wrapping semantics.
3. **Loop membership (#13).** Require `LoopInfo`/`LPOld`: classify each matched store as
   loop-nested or not; set `unknownTripCount` from the actual loop trip-count evidence, and
   only claim affine index structure when the index is loop-invariant or a recognized IV.
   This also unblocks #15 (next item).
4. **Index expressions at emission (#15).** Record the index expression tree (base GEP
   indices, IV step, scale) in the JSON, not just base names. Schema change; keep old fields
   so v5_16 keeps working.
5. **Multi-region / multi-function emission (#12 quirks, LLVM issues E).** Replace
   process-global `static int nextRegionId` (line 286) with a pass-managed counter, drop the
   first-store-only early `return` (line ~340) so every matching store is recorded, and emit
   one file per function (or a single file with an array of functions) instead of overwriting
   one path per region. Decision point: keep the `__DATA,__sem_leases` custom-section record
   (macOS) — it currently only sees the first store; fix its content to match the JSON.
6. **Regression gate after each item:** rebuild with Homebrew clang++ `-Wall -Wextra`
   (must stay zero-warning), run `compiler/tests` positive + negative suites, and re-run
   `contract_test 200000 mixed metadata/contract_from_llvm.json` from the v5_16 dir.

## Stage 2 — MLIR pass correctness (`mlir/lib/SemanticLeasesPass.cpp`, 306 lines)

1. **AffineDialect linkage/registration (MLIR-A = BUGS #1).** Confirmed still open:
   `affine.for` fails to parse ("Dialect `affine' not found"). Fix:
   - `mlir/lib/CMakeLists.txt` + `mlir/tools/semantic-leases-opt/CMakeLists.txt`: link
     `MLIRAffineDialect` (and `MLIRAffineUtils` if affine analysis is used).
   - `mlir/tools/semantic-leases-opt/semantic-leases-opt.cpp`: add
     `AffineDialect()` to the `DialectRegistry`.
   - Add a parse test using `affine.for` to `mlir/tests/` (this is why the suite passed while
     the bug was live — no test used affine ops).
2. **Shallow loop matching (MLIR-B = BUGS #3).** The matcher only inspects the first block's
   top-level ops. Generalize: walk all blocks; support nested `affine.for`/`scf.for`; use
   `mlir::scf::forOps`/`affine::AffineForOp` uniformly via a small loop-op interface.
3. **Alias check (MLIR-C = BUGS #4/#2, lines 141–142).** Same policy as Stage 1.1: identity is
   not sound; use the buffer/view analysis available at MLIR level (memref alias analysis or
   conservative same-opaque-pointer + same-shape rule) and document the conservatism.
4. **Placeholder base names (MLIR-D = BUGS #5).** `indexBase="index"` / `outputBase="A"` are
   fabricated. Emit real symbol references (`%arg` names, memref symbol names) or an explicit
   `"name": null` when unknown — never invent identifiers that downstream tooling might key on.
5. **Unknown-call scoping (MLIR-E = BUGS #10, lines 224–229).** `unknownCalls` is currently
   function-wide. Scope it per-region/per-block so a call in one region doesn't poison others;
   decide and document whether calls *before* a matched store should suppress it (current: any
   call anywhere sets it).
6. **Trip-count conflation (MLIR-F).** `findIndexLoad`-adjacent logic returns 0 for both
   "unknown" and "empty loop". Use `std::optional<int64_t>` (or -1 sentinel) and reflect it in
   the JSON; empty loops should emit trip count 0 explicitly.
7. **JSON emission consistency (MLIR-G = BUGS #7).** Normalize to one shape always: a single
   output file containing an array (0 entries = empty array, not "no file"); honor
   `SEMANTIC_LEASES_MLIR_OUT` consistently; make the LLVM side match the same schema (Stage 1.5).

## Stage 3 — Equivalence tests (new)

1. Write paired `.mlir` / `.cpp` inputs that must produce semantically identical contract JSON
   (after schema normalization): direct index, scaled index, affine loop, nested loop,
   aliased-negative, unknown-call-negative.
2. Add a `tests/equivalence/` runner that normalizes both JSONs (sort keys, drop path fields)
   and diffs them. Wire into `tests/run_tests.sh`.
3. Fuzz extension: cross-check the LLVM-produced contract against the MLIR-produced contract
   for the same source pattern once both frontends exist for it.

## Stage 4 — Runtime integration polish

1. Makefile step to copy/link `contract_from_llvm.json` → the cwd the `contract_test` binary
   expects (argv[3] path; currently it exits 1 if run from the wrong dir).
2. Re-verify the full chain after every stage: build → opt plugin → JSON →
   `contract_test 200000 mixed` → fuzz 0/500 → adversarial → formal model.
3. Update `export_latest/` snapshots at stage boundaries so the byte-identity invariant from
   Stage 0.3 holds.

---

## Stage 5 — Verified execution permissions (V5.17)

Goal: make the canonical contract the single source of truth for *what may execute*, and make
the runtime prove it before any application work starts. Every item below is gated by the
frontend suites, the contract-shape gate, cross-frontend equivalence, the runtime stage-5
tests, the adversarial/fuzz suites, and the exhaustive formal lease model.

### 5.1 Canonical v2 contract

- One snake_case document per compilation: `schemaVersion: 2`, `regions` always present
  (`[]` when nothing matched), and the first region's legacy fields duplicated at top level
  so the V5.16 runtime path keeps working during the transition.
- `region.index_expression` carries a canonical `iv` (`"iv"`) and `form`
  (`iv`, `iv+N`, `S*iv`, `S*iv+N`), plus optional `scale`/`offset`.
- `requirements_hash` = FNV-1a 64 over the function, resolved input/output names, trip count,
  index expression, alias policy, overflow flags and unknown-call flag, computed only after
  full name resolution (`multi_function` proves per-function hashes differ). It is a
  fingerprint, not a unique key: duplicate hashes are allowed, duplicate `region_id` is not.
- `semantic_requirements` and `plan_requirements` token arrays. Unknown tokens fail closed in
  `tests/validate_contracts.py` and in the runtime parser.

### 5.2 Frontends

- LLVM: tri-state alias via AA — same storage is refused, `NoAlias` → `proved_disjoint`,
  `MayAlias`/`PartialAlias` → `required`; the required case emits a runtime obligation.
- MLIR: no alias analysis; distinct memref bases that resolve to a shared base are refused,
  everything else emits `required`. Both frontends emit one document, with `"regions": []`
  when nothing matched.

### 5.3 Runtime

- `parse_regions` reads canonical documents; `load_requirements(file, region_index)` and
  `--region N` select a region (default 0 keeps V5.16 behaviour); embedded records are
  selected by index. Out-of-range selection and empty documents fail closed.
- Certificates bind to `requirements_hash`, carry an FNV-1a witness digest over the inspected
  window, and carry alias evidence (`alias_status`, `alias_witness`). Validation is
  digest-first, then re-derives bounds/distinctness; region-level alias evidence compares the
  actual index/output byte ranges.
- `verify_plan` is the eligibility decision: hash/window binding, proved bounds, alias
  disjointness, the permission the mode requires, component capability, and mode-applicable
  obligations (`indices_in_bounds` and `index_output_disjoint` for every plan,
  `distinct_write_indices` for conflict-free). Cost comparison runs only among verified plans.
- `required_mask` no longer accepts a fabricated certificate; component eligibility is a pure
  function of requirements + permission.
- Leases carry `requirements_hash`, plan mode, window bounds, an optional deadline and a
  one-shot `consumed` flag. `is_usable` checks hash/deadline, `consume` enforces single use,
  and execution passes the contract hash on every window check.
- `RegionCache` keys on `requirements_hash` in addition to region/shape/generations.
- `SEMANTIC_LEASES_PLAN_REPORT=<path>` writes the verified plan set as JSON.

### 5.4 Gates

- `./semantic-leases-v5_16/contract_test --stage5-tests`: 38 focused checks (region parsing
  and selection, fail-closed tokens/forms, digest-first rejection, alias ranges, plan
  verification, lease binding/one-shot/deadline, hash-aware cache) plus the formal lease
  model and an exhaustive `verify_plan` safety cross-check (864 states, 0 violations; the
  weakened alias-blind model is correctly rejected).
- `tests/end_to_end/run_tests.sh`: both frontends' multi-region contracts execute per region,
  plan reports are hash-bound and cover every window, and unknown obligations, empty
  contracts and out-of-range selection fail closed. Wired into `tests/run_tests.sh`.
- `tests/contract/run_tests.sh` validates all six emitted documents against the schema.
- Existing adversarial, fuzz, numerical and formal-model suites remain green.

---

## Stage 6 — Backend-independent execution and in-flight leases (V6.0)

Goal: move mechanism behind an explicit interface without changing the
legality/eligibility/profitability split, and make asynchronous
completion a first-class condition for retiring a lease. This stage
keeps the CPU and modelled near-memory adapters as the reference
implementations; an asynchronous test double exercises the completion
protocol. The real Metal adapter follows in Stage 7.

### 6.1 Execution interface

- `ExecutionBackend` exposes a capability query (`component()`,
  `supports(mode)`), `submit()`, non-blocking `poll()`, and a completion
  barrier `wait()`.
- `ExecutionRequest` carries only an already-authorised window or batch,
  the index/output buffers, and model hints. It cannot widen legality,
  choose a component, or change scheduling policy.
- `ExecutionBackendSet` lets a caller override the CPU, near-memory or
  sequential adapter. Missing entries fall back to the built-ins, so all
  existing call sites keep their previous behaviour.
- The CPU adapter preserves the existing conflict-free/atomic/sequential
  OpenMP loops, including conflict-free batching and data-movement
  accounting. The near-memory adapter wraps the existing staged model.

### 6.2 Lease lifecycle

- `LeaseState`: `Issued -> Submitted -> Completed` or `Failed`.
  `submit()` marks the lease in flight. While in flight it cannot be
  reused (`is_usable()` rejects it), retired by expiry
  (`expire_any_component()`/`expire_all()` refuse it), or overwritten by
  a fresh `issue()` for the same identity.
- `complete()` is the only transition that may retire a window-scoped
  lease. `complete(..., retire=false)` preserves it for the existing
  deliberate-reuse experiment; `fail()` revokes it and is never retried
  automatically, because an asynchronous submission may already have
  executed work.
- Revocation while in flight is allowed for future-use safety, but the
  in-flight record survives until completion so the completion is never
  lost.

### 6.3 Executor integration

- `execute_region_v5()` resolves the backend set once, validates each
  plan's component id and mode against the backend capability query
  before any work, submits each window (or conflict-free batch), waits
  for completion, and only then retires the leases.
- On submission or completion failure it fails the submitted leases,
  expires the rest and stops. It does not fall back to another backend
  after a partial asynchronous submission.

### 6.4 Gates

- `./semantic-leases-v5_16/contract_test --executor-tests`: 75 checks
  covering adapter equivalence, capability mismatch, the lifecycle
  transition set, asynchronous completion/failure, deliberate lease
  reuse, in-flight invocation expiry, and the atomic/near-memory
  adapters. Wired into `make gate`.
- `--formal-model` now also exhaustively checks the lifecycle state
  machine (INV7-INV10): 144 states / 408 transitions / 0 violations; the
  weakened model that expires in-flight work is rejected with 178
  violations.
- ASan+UBSan (`make sanitize`) passes the executor and Stage 5 suites.
  A separate `make tsan` target exists; with the system libomp (not
  TSan-instrumented), run it with `OMP_NUM_THREADS=1` to avoid false
  positives in OpenMP reduction/barrier internals.
- Limitation: Stage 6 itself adds no accelerator; the asynchronous
  backend is a test double. Metal arrives in Stage 7.

## Stage 7 — Narrow Metal conflict-free backend (V6.1)

Goal: execute the authorised conflict-free mechanism on real Apple GPU
hardware without widening the policy model or claiming atomic support.

### 7.1 Adapter

- `src/metal_backend.mm` compiles a Metal shader at runtime and implements
  `ExecutionBackend`: capability query (conflict-free only), `submit()`,
  `poll()` and a completion barrier.
- The shader performs exactly `A[index[i]] += work(i, work_scale)` with
  64-bit modular arithmetic matching the CPU helper. It is dispatched per
  window or conflict-free batch; out-of-range threads return.
- Submission copies the index slice and the current output buffer to
  shared-storage Metal buffers, commits the command buffer, and returns
  `Pending`. `wait()` blocks on the command buffer, checks
  `MTLCommandBufferStatusCompleted`, then copies the output back and
  reports `Completed`; on error it leaves `A` untouched and reports
  `Failed`.
- `ExecutionBackendSet` gained a `conflict_free` slot. Defaults are
  unchanged (null falls back to CPU); the scheduler, certificates and
  leases still decide eligibility and legality.

### 7.2 CLI and gates

- `--metal-tests` is the hardware gate. It verifies the capability
  declaration, a full 8,192-element certified conflict-free region against
  the sequential oracle, asynchronous `Pending -> Completed` submission,
  lease retirement, and fail-closed refusal of atomic plans.
- `--metal` runs the standard experiment with Metal for conflict-free
  windows and the CPU for atomic windows. `make gate` includes the Metal
  gate on Darwin only; other platforms build the stub and skip it.
- Hardware result (Apple M4, 10-core GPU, macOS 27.2.1):
  16/16 Metal checks pass; the 200k mixed run executed 36 conflict-free
  windows on Metal and 13 atomic windows on the CPU with
  `Result correct: YES`.

### 7.3 Deliberate limits

- No Metal atomic reduction, no staged near-memory execution on the GPU,
  and no cost-model participation yet. The adapter reports the CPU
  component class because the plan/lease describes the CPU-component
  conflict-free class; Metal is the mechanism, not a new permission or
  eligibility tier.
- One device, synchronous host copy-back after completion, and no
  multi-queue overlap. These are engineering limits, not safety claims.

## Stage 8 — PC export portability (post-V6.1)

Goal: make `export_latest/` buildable on a Linux/WSL2 PC without
weakening any safety gate, while leaving the macOS/Metal path intact.

- The runtime Makefile and CMake project resolve `LLVM_BIN`, `clang++`
  and `opt` through `llvm-config` on non-Apple hosts, default `CXX` to
  the platform compiler, and keep the Homebrew paths as macOS defaults
  only. Metal objects, `-fobjc-arc` and Metal/Foundation framework links
  exist only under Darwin; `src/metal_backend_stub.cpp` supplies the
  unavailable factory everywhere else.
- `CMakeLists.txt` requires OpenMP off Apple too (the shared header
  includes `<omp.h>` and the runtime calls `omp_*` APIs; it is not just
  pragmas) and reports an actionable error if no runtime is found. It
  locates `nlohmann/json.hpp` via package config, common include
  prefixes, or a clear fatal message.
- `src/metadata.cpp` is portable across Mach-O, ELF and other object
  formats: Mach-O uses `getsectiondata`; ELF uses weak
  `__start_sem_leases`/`__stop_sem_leases`; PE/COFF returns no records
  and runs the conventional path. Native MSVC is not a supported target
  (use WSL2).
- Shell entry points are bash, not zsh. `scripts/llvm_env.sh` discovers
  `LLVM_CONFIG`, `LLVM_BIN`, `CLANGXX`, `OPT` and the plugin suffix
  (`.dylib`/`.so`/`.dll`); test scripts and the fuzz driver use those
  paths instead of assuming `$LLVM_BIN/clang++`.
- Metal tests remain Apple-only hardware tests. `--metal-tests` prints
  `SKIP` and exits 0 with the stub, so `make gate` on PC can include it
  safely; it does not turn into a CPU claim.
- Verification limit: only the macOS build was executed. The Linux path
  was reviewed and dry-run (`make -n UNAME_S=Linux`) but not run on PC
  hardware, so no PC execution result is claimed.

## Stage 9 — Tier-1 limits: profitable Metal, integer atomics, MLIR embedded metadata (V7.0)

### 9.1 Batched zero-copy Metal + cost-model dispatch
- Persistent grow-only Shared buffers cached across submissions; each
  submission copies only the index slice and the executor-authorised
  destination span (union span for conflict-free batches), never all
  of `A`. Compiled pipeline states are cached per device.
- `CostModel` gained Metal terms (launch overhead, ns/iter, transfer
  ns/byte), calibrated by the new `--metal-sweep` on the Apple M4
  (launch floor ~0.19 ms; compact slope ~1.26 ns/iter effective).
- Mechanism choice only: with `--metal`, the executor estimates Metal
  vs CPU per batch/window (`estimate_metal_ms` vs
  `estimate_cpu_parallel_ms`) and picks the cheaper; `--metal-force`
  restores unconditional use. Scheduled modes, permissions and leases
  are untouched. With an accelerator slot present the conflict-free
  batch cap rises from 64K to 1M iterations so profitable batches can
  form (GPU launch latency amortisation).
- Measured: 200k mixed stays on CPU under `--metal` (0 Metal windows,
  estimates correct at these batch sizes) and runs all 49 windows on
  Metal under `--metal-force`; 1M unique runs ~all windows on Metal
  under `--metal`. All results `correct: YES`.

### 9.2 Integer Metal atomics
- Second kernel with device atomics. Apple GPUs expose only 32-bit
  atomics, so each uint64 element is a (lo, hi) atomic pair: atomic
  lo-add, then hi-add of hi_delta + carry-out. Exact modulo 2^64 for
  integer-modular addition regardless of interleaving; copy-back only
  after the completion barrier makes torn pairs unobservable.
- `ExecutionBackendSet` gained an `atomic` slot; the adapter now
  declares ConflictFreeParallel + AtomicParallel (CPU component
  class), still refusing staged/sequential. Factory renamed
  `make_metal_backend()` (old name kept as alias).

### 9.3 MLIR embedded-metadata parity
- The MLIR pass appends one `llvm.mlir.global` string constant per
  region (`__semantic_leases_region_N`, payload identical in format
  to the LLVM pass's SEML record) with the platform section
  (__DATA,__sem_leases / sem_leases), in region order.
- Route to object: `mlir-translate --mlir-to-llvmir`, then clang++.
  Both frontends now have scripted embedded-object checks (payload
  hash == sidecar region hash), and the MLIR check also links the
  object with the real runtime reader (`src/metadata.cpp`).
- `--metal-tests` on the M4: 37/37 checks (capability, executor
  regions, merged single submission, atomic executor/direct,
  cost-aware choice determinism, fail-closed paths).

## Stage 10 — Tier-2 coverage: staged Metal, disjoint views, real distributions, P/E probe (V7.0)

### 10.1 Staged Metal execution
- `make_metal_staged_backend()` reports the near-memory component
  and executes NearMemoryStaged plans: zeroed dense staging span,
  atomic-pair accumulation kernel, merge kernel -- one command
  buffer, buffers-scope barrier between dispatches. `Execution-
  BackendSet` gained a `staged` slot; executor choice applies the
  dense-span guard and the same cost-aware comparison, falling back
  to the CPU near-memory model otherwise.
- Arbitrary spans are refused above 2^26 elements (dense staging
  bound); the executor's dense rule keeps ordinary plans far below.

### 10.2 Disjoint-view alias analysis
- MLIR: same-base views with static, unit-stride, disjoint byte
  ranges now emit `index_output_alias: proved_disjoint` instead of
  being refused (new disjoint_views/overlapping_views tests).
  Dynamic/strided/rank-changing views remain refusals.
- LLVM: AA `restrict` parameters already yielded proved_disjoint;
  a regression test now pins it (requires -O2 IR; at -O0 alloca
  copies hide the proof from AA).

### 10.3 Real-distribution kernels (`--real-kernels`)
- Zipf histogram scatter, CSR column stream, BFS frontier expansion
  expressed in the project update model; executor CPU, forced Metal
  and naive OpenMP are all checked against the sequential oracle.
  At N=200k/window 4096 Metal launch latency dominates (~8-10 ms vs
  ~1.1-1.3 ms naive) -- reported as measured, consistent with the
  Stage 9 calibration.

### 10.4 Apple CPU / P-E / energy
- NEON conflict-free kernel on AArch64: two work() lanes per vector,
  64-bit multiply decomposed into 32-bit halves (no NEON u64x2 mul);
  scalar tail and non-ARM fallback unchanged.
- `--pe-cores`: sysctl topology (M4: 4P+6E) plus libdispatch QoS
  throughput probe giving a modelled E-core slowdown (~1.43x here).
  Labelled experimental: macOS has no public pinning API.
- `scripts/energy_check.sh`: correlates --activity-report bytes
  with powermetrics CPU+GPU power. Verified to SKIP cleanly without
  passwordless sudo (unavailable in the dev environment); numeric
  correlation requires an interactive sudo run.

## Stage 11 — Loose ends + Tier-3 verification (V7.0)

### 11.1 Loose ends from Stage 10
- Persistent thread pool (`CfThreadPool`, backends.cpp) for large
  conflict-free submissions: backend-lifetime workers, submitter as
  worker 0, static partitioning, mutex-counted completion (TSan-
  clean by construction); OpenMP retained for atomic/sequential.
- Sparse-span Metal staging: when the span exceeds the dense limit,
  the host sorts (destination, delta) pairs by the exact work()
  arithmetic and uploads distinct keys; kernels binary-search +
  atomic-accumulate into compact staging, then scatter-merge.
  Executor dense guard removed; span cap 2^26 retained.
- MLIR range proofs extended from unit-stride to arbitrary static
  strides via affine hull composition (strided positive/negative
  tests). Dynamic offsets/sizes remain conservative refusals.
- `--metal-holdout`: 3-parameter least-squares refit of the Metal
  cost terms with held-out validation. Fitted defaults adopted
  (launch 259982 ns, 0.796841 ns/iter, 0.0281215 ns/B; held-out
  wide-span error 0.5% vs 35.6% for the sweep fit).
- `--pe-cores` gained a modelled greedy P/E schedule (measured QoS
  slowdown ~1.43x). Enforced placement remains blocked: macOS has
  no public pinning API.
- Energy numeric correlation remains blocked in this environment:
  powermetrics requires root; the script SKIPs cleanly (parser
  verified on synthetic input).

### 11.2 Tier-3 verification and hardening
- Linux verification executed for real: scripts/verify_linux_vm.sh
  boots Ubuntu 24.04 ARM64 minimal under QEMU/HVF on the M4,
  installs the distribution toolchain (clang/LLVM 18), builds the
  export and runs plugin + runtime + executor + stage5 + gate
  (all exit 0; Metal SKIPs). The VM caught two portability bugs,
  both fixed compatibly: PassPlugin.h moved Plugins/ -> Passes/
  in Ubuntu LLVM 18 (__has_include fallback), and llvm::CondBrInst
  exists only from LLVM 19 (BranchInst + isConditional portable
  form). macOS suites re-pass. Remaining platform limits: native
  x86_64 Linux and MSVC/PE not run (MSVC unsupported by design).
- libFuzzer harness (make fuzz-parser): contract parser +
  signature verification under ASan; 353k runs in 31 s, no crashes.
- Signed contracts: portable SHA-256/HMAC-SHA256 (no platform
  crypto dependency), `hmac_sha256` top-level field over the
  canonical document dump, fail-closed verification wired into
  both load paths, `--sign-contract` CLI, Stage 5 tests incl. the
  standard HMAC test vector and tamper rejection.

## Stage 12 — Remaining loose ends: dynamic ranges, P/E QoS hint, measured energy

- MLIR dynamic-offset alias proofs: affine expressions over SSA
  index values (add/sub/const-mul/index_cast) composed through
  subview chains with static strides. Disjointness is proven only
  for adjacent hulls (gap identically zero) or constant
  non-negative gaps -- sound for all assignments, no sign
  assumptions. Tests: dynamic_disjoint_views (shared %sz),
  dynamic_unknown_views (unrelated offset refuses).
- P/E QoS hint in CfThreadPool (opt-in SEMANTIC_LEASES_PE_QOS=1):
  workers past the perf-core count set BACKGROUND QoS, others
  USER_INTERACTIVE. macOS has no pinning API; placement remains
  the scheduler's choice, so this stays a hint, not enforcement.
- Energy measured (user-run powermetrics under sudo, M4): N=1M
  mixed deltas +3.46/+3.21/+4.73 W over idle -> 67.7/62.7/89.3
  mJ/MB of mixed accounted activity (median 67.7). N=200k deltas
  negative (noise-dominated, inconclusive). energy_check.sh now
  selects the mixed activity row (previously averaged 4
  patterns, understating mJ/MB by ~2.25x).

## Stage 13 — Tier-4/5: reproducible FP Metal + multi-queue pipelining

Checkpoint: `_stage12_checkpoints/pre_tier45/` (sources + baseline
export zip `bec44ca1...`) taken before this stage.

### 13.1 Reproducible FP reduction on Metal
- Kernels sl_fp_partial (per-iteration deltas, no atomics) and
  sl_fp_segment_sum (one thread per destination accumulating into
  the initial value in iteration order). Association is fixed by
  iteration order: bitwise reproducible across runs/thread counts
  and bitwise equal to the sequential oracle. Delta scaling uses
  an exact power of two (2^-10) so no FMA-contraction divergence.
- API `run_metal_fp_reproducible()` operates on float arrays
  (the executor Data path is uint64); `--metal-fp-repro` shows
  segmented Metal reproducible+oracle-equal while naive OpenMP
  atomic FP matches the oracle 0/3 runs at large magnitudes.

### 13.2 Multi-queue Metal pipelining
- `make_metal_pipelined_backend()` round-robins submissions across
  two command queues. `ExecutionBackendSet.pipeline_depth > 1`
  makes the executor submit consecutive conflict-free batches with
  pairwise-disjoint spans before waiting on any; leases retire only
  after every wait, and any failure fails all in-flight batches
  terminally (no retry). `--metal-pipeline` wires depth 2 + forced.
- Correctness fix demanded by pipelining: buffer caches must not be
  reused while a submission is pending (a second submit overwrote
  the first's buffers). Caches now allocate fresh buffers whenever
  pending work exists; PendingWork retention makes this safe.
- Verified: direct concurrent submissions, cap-split executor
  region (6 windows, exactly 2 pipelined submissions), 1.6M unique
  --metal-pipeline run correct. Metal checks now 65/65.

## Stage 14 — Polish: dedup, poll safety, stats, signposts, atomic pool, FP tree

- Shader dedup: one sl_atomic_add_pair device helper (was copied
  in three kernels); request/span validation factored into
  resolve_metal_request shared by all submission paths.
- poll() now performs the exactly-once span copy-back when the
  command buffer completes (wait() remains idempotent afterwards),
  closing the poll-without-wait footgun.
- Backend stats counters (submissions/iterations/h2d+d2h bytes per
  Metal backend), queryable via query_metal_backend_stats and
  printed cumulatively by --metal-sweep.
- os_signpost RAII intervals (execute_region/submit/wait) in the
  executor on Apple platforms; no-ops elsewhere.
- Atomic ranges now use the persistent thread pool at scale
  (relaxed __atomic adds; OpenMP retained for small ranges).
- FP segment reduction parallelized as fixed-shape pairwise tree
  rounds (offsets 1,2,4,...; ping-pong buffers): association
  depends only on segment lengths, so bitwise reproducibility is
  preserved while hot segments parallelize. Oracles (experiment
  and tests) mirror the tree association exactly.
- Executor pipelined failure drain factored into one lambda.
- Metal checks now 69/69. Checkpoint for this stage:
  _stage12_checkpoints/pre_tier45/ (taken at Stage 13 start).

## Stage 15 — Polish: CI/CTest, fuzz hygiene, VM reuse, energy median, Swift demo

- CI: .github/workflows/ci.yml (macOS + Linux jobs: plugin build,
  Make gate, CMake+CTest, ASan, MLIR build, full suites).
  CTest registration in the runtime CMakeLists (executor, stage5,
  metal[hardware], fuzz_short when metadata exists) and
  CMakePresets.json (release/debug/relwithdebinfo, Ninja).
- Fuzz hygiene: `make fuzz-campaign` copies seeds to
  fuzz_corpus_out/ (gitignored; `make fuzz-clean` removes it and
  crash artifacts) so the pristine seed corpus is never polluted.
  Verified: 157k-run campaign, seeds unchanged.
- VM reuse mode: SL_VM_REUSE=1 keeps a persistent work dir/run.img;
  the guest apt step is skipped when dpkg sees the toolchain
  (DEPS_REUSED=1, verified end-to-end twice). Also fixed stale
  result/seed handling across reuse runs.
- Energy script: ENERGY_ROUNDS (default 3) idle/loaded rounds with
  median-of-positive-rounds reporting (median awk verified on
  synthetic data; full run still needs interactive sudo).
- Swift demo (demo/macos): SwiftPM executable wrapping
  contract_test with os_signpost intervals, complementing the C++
  runtime intervals in Instruments. Built and ran successfully.

## Stage 16 — Broadening + remaining implemented items

Checkpoint: `_stage14_checkpoints/pre_broaden/` (taken before this
stage; CUDA compatibility constraints in `CUDA_BACKEND_NOTES.md`).

### 16.1 Pattern/type broadening (runtime + frontends)
- Contracts: reduction ops addition/subtraction/xor/min/max/
  overwrite; delta kinds work/constant/array; value_width_bits
  (8/16/32/64) + saturating; masked flag; row_width. Legacy
  documents default to addition/work/64-bit exactly.
- Backends: CPU (all ops; atomic min/max via CAS, overwrite/
  saturating/sub-64 atomic rejected), near-memory model (all ops
  staged; overwrite staged rejected), Metal (add/sub/xor atomic,
  all ops conflict-free, staged add/sub/xor; executor guards route
  unsupported op/mode combos to CPU). Pipeline downgrades
  overwrite/saturating/sub-64 duplicates to sequential.
  Row-vector updates execute through pipeline evidence unchanged
  (bounds/distinctness on row ids) with element-scaled spans.
- Frontends: LLVM + MLIR recognise sub/xor/min/max (intrinsic/
  select on LLVM, arith ops on MLIR), constant deltas, gather-add
  deltas, overwrite gathers, and masked stores (LLVM dominator
  conditional-region detection, MLIR scf.if ancestry). While- and
  OpenMP-outlined loops are recognised (tested). Deferred, with
  reasons recorded: STL parallel algorithms (library calls, no
  loop shape in IR), MLIR linalg/tensor patterns (no memref RMW
  shape to match), producer-side masked contracts already emit
  masked=true but callers must supply the predicate array.
- FP executor slot: FloatExecutionBackend (CPU tree + Metal
  segmented kernels) under leased execute_region_fp; CPU and
  Metal agree bitwise (tree association by construction).

### 16.2 Remaining implemented items
- Producer-side signing in both passes (env key at compile time;
  canonical sorted-key dump verified against runtime + Python).
- semantic-leases-clang driver wrapper (single-TU v1, verified).
- --autotune, --energy-aware (schedule-derived accounted bytes x
  measured 67.7 mJ/MB median, budget pick), --hybrid-split,
  --fused-regions (API-level fusion prototype).
- C ABI + shared library (Make `shared` / CMake target) and
  ctypes Python demo (CPU verified; Metal-from-Python hits a
  GPUCompiler resolution quirk, verified working via native hosts).
- Online recalibration (EMA of measured submit+wait into the
  Metal estimate; tested with a delaying mock backend).
- Lease deadlines (executor region budget; LeaseManager::cancel
  for Issued leases) + formal deadline/cancel model (9 states,
  weakened variant rejected with 5 violations).
- Hybrid CPU+GPU backend (async accelerator half + concurrent CPU
  half + destination merge; snapshot-buffer correctness argument).
- Metal residency mode (index/output slice copy-in skipped on
  sequential repeats; stats-verified; caller precondition).
- Sampled evidence (sampled duplicates disprove; clean samples
  stay Unknown -- never a conflict-free proof).
- Prefetch action implemented in CPU backend; OwnObject forces
  serial-dense staging in the near-memory model. Both threaded
  executor -> backend as action bits (recording tests).
- Buffer-cache growth bug fixed (pow2-of-need allocation; the
  pipelining-era doubling overflowed at window 20 in fusion).

## Stage 17 — Inspector caching, speculation, reordering, static proofs

In your requested order: (3) caching → (4) speculation →
(5) reordering/guided → (2) static proofs.

- Inspector caching completed: the existing RegionCache hit path
  returned no leases (unusable for execution); it now stores
  permissions/eligibility counts and re-issues fresh leases from
  cached plans on every hit. --schedule-cache experiment: ~33%
  faster repeated pipeline+execute (2.25ms -> 1.51ms at N=200k).
- LRPD-style speculation for sequentially-scheduled windows:
  pre-validated distinct-prefix commit (scan for first duplicate,
  CF-execute the prefix, sequential single iteration, continue).
  Measured on M4/work(): slower than plain sequential in both
  duplicate regimes (~1.1x rare, ~1.7x frequent) because pooled
  NEON CF is only break-even vs scalar (no u64x64 NEON multiply)
  and scan/submit overhead dominates. Mechanism correct and
  bounded; win condition is heavy parallelisable per-iteration
  work, not present here. Reported as measured (--speculative).
- Reordering/guided hints: destination-sorted iteration order for
  CF/atomic ranges (opt-in req hints, JSON scheduling_policy),
  guided OpenMP scheduling for unpooled atomic loops.
- Static proofs: runtime shortcut for caller-asserted affine
  injectivity (scale != 0). NOTE: subscript scale proves load
  injectivity, NOT destination distinctness for indirect patterns,
  so frontends deliberately do not emit static_conflict_free for
  indirect regions (an initial emission was caught and reverted);
  the runtime shortcut remains for direct-affine contracts.

## Stage 18 (PC branch) — NVPTX phase 1: narrow conflict-free backend

Goal: execute the authorised conflict-free mechanism on NVIDIA GPUs
without widening the policy model, mirroring the Stage 7 Metal path.

### 18.1 Adapter

- `src/nvptx_backend.cpp` implements `ExecutionBackend` over the CUDA
  driver API, resolved at runtime with `dlopen("libcuda.so.1")` from a
  small self-declared subset — no CUDA toolkit is needed to build, and
  the factory returns nullptr (with `why`) wherever libcuda or a
  suitable device is absent. It fills the existing `conflict_free`
  slot and reports the CPU component class.
- The kernel is embedded PTX (`.version 8.0`, `.target sm_90`) loaded
  with `cuModuleLoadDataEx`; the host driver JIT-compiles it to the
  device architecture (verified on an RTX 5090, sm_120, driver
  621.40). Devices below compute capability 9.0 are refused.
  Parameters and span semantics mirror the Metal kernel exactly
  (index slice + authorised output span only; out-of-span
  destinations skipped), and `work()` is replicated instruction for
  instruction.
- Buffers are grow-only and recopied per submission; sets referenced
  by pending work are never reused. `cuMemAlloc` is probed at factory
  time and managed allocations are used where it is rejected (the
  Docker/WSL DXG shim returns CUDA_ERROR_INVALID_CONTEXT for it).
  One stream serialises submissions; `poll()` performs the
  exactly-once span copy-back on completion and `wait()` stays
  idempotent; failures never copy back.

### 18.2 CLI and gates

- `--nvptx-tests` is the hardware gate (20 checks: capability,
  executor oracle at 8192 iterations, sub-span poll copy-back,
  stats, fail-closed atomic/staged/sequential modes and invalid
  spans). Without libcuda/GPU it prints SKIP and exits 0.
- `--nvptx` runs the standard experiment with conflict-free windows
  on the GPU and atomic windows on the CPU (forced; no cost-model
  choice in this phase). `--metal` and `--nvptx` are mutually
  exclusive. Verified on the RTX 5090: 200k mixed executes 36
  conflict-free windows (147456 iterations) on NVPTX and 13 atomic
  windows on the CPU, `Result correct: YES`; CPU-only gate,
  executor and Stage-5 suites remain green with the NVPTX tests
  SKIPPING.

### 18.3 Deliberate limits

- Conflict-free only: no NVPTX atomics yet (native 64-bit atomics
  make that the natural next increment, without Metal's lo/hi pair),
  no staged execution, no pipelining, no cost-model participation.
- sm_90 PTX floor (CC >= 9.0); single stream; managed-allocation
  performance in GPU-passthrough containers is uncalibrated.

## Stage 19 (PC branch) — NVPTX: atomics, staged execution, cost model, multi-streaming

Goal: bring the NVPTX adapter to parity with the Metal mechanism
surface (Stage 18 was conflict-free only), keeping every widening
behind the same hardware gates.

### 19.1 Integer atomics

- `sl_indirect_add_atomic` PTX kernel: identical addressing and
  `work()` replication to the conflict-free kernel, with a single
  `atom.global.add.u64` per iteration. NVPTX has native 64-bit
  atomics, so no lo/hi pair decomposition (or its carry protocol) is
  needed; exact modulo 2^64 under contention. The CPU-class adapter
  now advertises ConflictFreeParallel + AtomicParallel and fills
  both accelerator slots.

### 19.2 Staged execution

- `make_nvptx_staged_backend()` reports the near-memory component
  and executes NearMemoryStaged plans only: dense staging (zeroed
  span, `sl_stage_add` atomic accumulation, `sl_stage_merge`) for
  narrow spans, sparse staging (`sl_stage_sparse_add` binary search
  + compact atomic staging, `sl_merge_sparse` scatter) for wide
  spans, with the host forming exact `(destination, delta)` pairs
  and distinct keys — the Metal Stage 10/11 design. Spans above
  2^26 are refused fail-closed.

### 19.3 Cost model

- `CostModel` gained NVPTX terms; `--nvptx-sweep` calibrates them
  (compact/wide shape fits; transfer term from the slope
  difference). RTX 5090 in Docker: launch 59472 ns, 0.644 ns/iter,
  0.0362 ns/B. `ExecutionBackendSet::accelerator_kind` selects
  Metal vs NVPTX terms in the executor's mechanism choice (Metal
  remains the default for existing callers). `--nvptx` is now
  cost-aware like `--metal`; `--nvptx-force` is unconditional.
  Measured: cost-aware 200k mixed stays on the 16-thread CPU;
  cost-aware 1M unique runs 244 windows on the GPU.

### 19.4 Multi-stream pipelining

- Submissions round-robin over a stream pool (2 streams for
  `make_nvptx_pipelined_backend()`); `poll()`/`wait()` act on the
  owning stream recorded in the pending work. `--nvptx-pipeline`
  sets executor `pipeline_depth=2` (forced). One environment caveat
  was found and handled: on the Docker/WSL DXG shim, host-touching
  managed pages while a kernel is in flight on another stream
  segfaults the process, and async copies into managed memory are
  rejected — the managed path therefore quiesces all streams before
  managed host accesses and defers `poll()` copy-back while other
  streams run (explicit-allocation path is unaffected).

### 19.5 Gates and limits

- `--nvptx-tests` covers all of the above (38 checks). CPU-only
  builds SKIP; gate/executor/Stage-5 and the full suite stay green.
- Limits: CC >= 9.0 PTX floor, staged/FF kernels are integer-only
  (no FP-reproducible port yet), cost terms calibrated in-container
  (bare-metal recalibration advisable), pipeline depth fixed at 2.

### 19.6 CUDA graphs; PDL/TMA findings

- Launch sequences (direct, staged dense/sparse pairs) are captured
  into CUDA graphs keyed by (mode, buffer pointers, scalar params)
  after a factory-time probe (capture + instantiate + launch of a
  count=0 conflict-free launch on a scratch basis); captures that
  fail at any step disable graphs for that backend and fall back to
  direct launches. `SL_NVPTX_GRAPHS=0` forces the direct path.
  Verified in the Docker/WSL shim (graphs work there; backend
  description reports `, graphs`).
- PDL implemented (CUDA Programming Guide §4.5): primary kernels
  execute `griddepcontrol.launch_dependents` at their end; a
  same-stream successor with a disjoint destination span launches
  early via `cuLaunchKernelEx` (config-first signature, attribute
  ID 6 `PROGRAMMATIC_STREAM_SERIALIZATION=1`), and staged merges
  `griddepcontrol.wait` before reading staging. Earlier probes
  concluding "PDL rejected" (400 invalid resource handle) used the
  wrong argument order (function-first) and wrong attribute IDs —
  corrected probes pass in Docker, native WSL and native Windows.
  Note the managed-path quiesce serializes before copy-in, so PDL
  overlap is mostly latent on managed allocations; it pays off on
  the explicit-allocation path.
- TMA: `cuTensorMapEncodeTiled` exists in the shim, but tensor-map
  copies buy little for 1-D span copies on the managed path;
  deferred to a bare-metal revisit.

## Stage 20 (PC branch) — Tier-3/4 extensions: FP parity, MLIR proofs, lowering spike, energy

### 20.1 NVPTX FP-reproducible kernels (Tier-2 completion)

- PTX ports of the Metal segmented FP design (`sl_fp_partial`,
  `sl_fp_gather`, `sl_fp_tree_round`, `sl_fp_segment_finish`):
  exact `float(work(i)) * 2^-10` partials, host-sorted
  (destination, iteration) order, fixed pairwise tree rounds whose
  association depends only on segment lengths. `--nvptx-fp-repro`
  mirrors `--metal-fp-repro` (bitwise reproducible + tree-oracle
  equal; naive OpenMP atomics 0/3). Two PTX bugs were found and
  fixed via a stepwise Python isolation harness (stale address
  register; partner index must be `gid+offset` in sorted layout).
  `cvt.rn.f32.u64` rounding modifier is required by ptxas.

### 20.2 PTX target floor and adaptive launch

- Devices with CC 8.x load the same PTX text retargeted to
  `sm_80` (all instructions used exist there); CC < 8.0 refused.
  The sm_80 path is untested on hardware (no CC 8.x device here).
- Block size adapts to the device thread limit via
  `cuDeviceGetAttribute` (attr 1; attr 16 = SM count, recorded in
  the backend description; both values verified empirically).

### 20.3 MLIR dynamic alias proofs (Tier-3)

- `affineRangesDisjoint` now also proves gaps that are
  non-negative combinations of atoms known non-negative in valid
  executions (values used directly as subview sizes, `memref.dim`
  results) — e.g. gap `%sz` for [0,%sz) vs [2%sz,3%sz)
  (`dynamic_gap_views.mlir`). Unrelated dynamic offsets still
  refuse (`dynamic_unknown_views.mlir`).

### 20.4 MLIR -> NVPTX lowering spike (Tier-3)

- `mlir/tests/gpu_lowering_check.sh`: pass output -> stock MLIR
  lowering (convert-scf-to-cf, convert-index/arith/func-to-llvm,
  finalize-memref-to-llvm, reconcile) -> mlir-translate -> llc
  nvptx64 reaches PTX with the SEML record embedded. Documented
  limitation: the function is a host-loop `.func`, not a GPU
  `.entry`; GPU-dialect outlining of the recognized region is the
  remaining compiler step. The executor's embedded-PTX backend
  remains the execution path.

### 20.5 Energy (Tier-4, partial)

- `--nvptx-energy`: NVML board-power probe (idle-baseline
  subtracted) over a sustained conflict-free workload. RTX 5090 in
  Docker: idle 56.6 W, active 101.7 W, 4.34 mJ/MB transferred,
  86.9 mJ per million iterations. Container/DXG caveat applies.
- `--nvptx-holdout` implemented; its refit was **rejected** on
  held-out shapes (both fits ~80-90% error; reproducible outliers
  at iters=262144/span=1M and 16384/16384 in the shim environment),
  so the sweep-calibrated defaults stand pending bare-metal data.

### 20.6 Deferred, with designs recorded

- **Delta-buffer pattern** (`A[idx[i]] += B[i]`): needs the delta
  load recognised in both passes, a delta input in the contract,
  `ExecutionRequest` carrying the delta buffer, and kernel variants
  consuming it in CPU/Metal/NVPTX backends — a cross-cutting change
  to the executor data model, deliberately not rushed ahead of the
  synthetic-`work(i)` path it would generalise.
- **gem5**: scaffold and modelling plan in `scripts/gem5/README.md`
  (vanilla gem5 SimObject for the staged device first; gem5-gpu
  later). No gem5 build exists yet.
- **Cross-process leases**: shared-memory lease table + epoch
  broadcast sketch in `scripts/gem5/README.md`; needs a formal-model
  interleaving extension before implementation.
- **Vectorized kernels**: vec2 (`ld.global.v2.u64`) conflict-free
  kernel implemented for host-verified contiguous slices (scalar
  tail; graph-captured as its own mode). v4.u64 loads need PTX ISA
  8.8 / sm_100 (ptxas rejects them on sm_90) — revisit with an
  ISA 8.8 PTX variant. FP frontend patterns (fadd recognition) wait
  on an FP executor workload beyond the standalone FP-repro APIs.

## Flaw → bug cross-reference (external analysis ↔ BUGS.md)

| External analysis | BUGS.md entry | Status verified 2026-12-08 |
|---|---|---|
| LLVM-A loop membership | #13 | Fixed |
| LLVM-B unsound alias check | #14; #4 note refs #15 | Fixed |
| LLVM-C index info lost | #15 | Fixed |
| LLVM-D nsw/nuw unchecked | #14 | Fixed |
| LLVM-E multi-region overwrite | #12 | Fixed (unified document, module scope) |
| MLIR-A AffineDialect | #1 | Fixed |
| MLIR-B shallow matching | #3 | Fixed |
| MLIR-C identity-only alias | #4/#2 | Fixed |
| MLIR-D placeholder names | #5 | Fixed |
| MLIR-E function-wide unknown calls | #10 | Fixed |
| MLIR-F trip-count conflation | #16 | Fixed |
| MLIR-G inconsistent JSON | #7 | Fixed |
| — | #9 | Fixed (per-bound local flags) |
| — | #11 | Documented (LLVM i32/i64, MLIR any integer width) |

All entries are fixed and gated; see `HANDOFF.md` for the verification
snapshot and commands.