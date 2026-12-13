# Semantic Leases: Runtime-Validated Execution Permissions for Indirect-Update Loops

**Abstract.** This artefact investigates whether compiler-derived semantic requirements and bounded runtime evidence can be converted into verified, scoped and revocable execution permissions ("leases") for heterogeneous compute components. The prototype operates on indirect-update regions of the form `A[index[i]] += f(i)` and deliberately separates four concerns: *legality* (which execution behaviours the evidence permits), *component eligibility* (which component can guarantee the required semantics), *profitability* (which legal option is worth scheduling), and *mechanism* (how the authorised work is performed).

## Approach

A minimal LLVM pass recognises the indirect-update pattern and emits device-independent requirements (bounds, access mode, reduction semantics, effect freedom); properties it cannot establish statically are emitted as explicit runtime obligations.

At runtime, a bounded evaluator inspects each window without performing application work and records evidence in per-window **certificates** (`Proved`, `Disproved`, or `Unknown`; budget exhaustion yields `Unknown`, never a false disproof). An **independent validator** re-checks certificate scope, object generations, budgets and serialised size, and re-derives the bounds, distinctness and footprint claims directly from the input data. Evidence yields **graded permissions** — conflict-free parallel, atomic reduction, or conventional sequential execution — which a **lease manager** issues to eligible components as temporary leases, expired after use and revoked when object generations change. A **cost model** selects among legal options; it can never grant permission. Any window that is not proved safe causes the entire region to be rejected before any application computation.

## Principal findings

- **Correctness is enforced structurally.** The adversarial suite (27 checks) rejects forged certificates, prevents execution with stale or revoked leases, and confirms that required conflict-freedom is never silently weakened to an atomic permission.
- **Permission establishment is now a small fraction of execution.** V5.7 parallelised window validation, V5.8 parallelised evidence evaluation, and V5.9 added parallel staged reduction, batched parallel regions, and an epoch-stamped validator. At N = 1,000,000 and 4 threads, total validation is ≈0.8–1.0 ms (vs ≈3.6–5.0 ms in V5.6), split roughly 36% evidence, 60% certificate validation, 4% permission/scheduling.
- **The lease pipeline now beats the strongest baseline at realistic windows.** At N = 1,000,000, 4 threads, window 4096, `mixed`: 4.34 ms (CI95 ±0.06) vs inspector–executor 6.11 ms (±0.05) and sequential 8.38 ms (±0.01); for `unique`: 3.62 ms vs 5.38 ms vs 8.67 ms. At window 256 the pipeline (10.31 ms) also beats inspector–executor (10.94 ms) but not plain sequential execution (8.29 ms), where permission overhead dominates. Across all configurations the medians are effectively tied (10.30 vs 10.27 ms), so the advantage is configuration-dependent.
- **The complete lease pipeline is not yet faster than the strongest baseline.** Relative to interleaved inspector–executor execution, the trustworthiness overhead is approximately 25–40% at window sizes of 4096 or more, and larger for small windows.
- **Cost-aware selection is effective where a near-memory operating region exists.** With a modelled staged-reduction backend, the scheduler selects near-memory execution at window size 1024 under high conflict density (14.7 vs 17.1 ms for CPU atomics) and correctly retains CPU atomics at window size 4096 (8.9 vs 12.9 ms).
- **Estimator generalisation is partial.** On held-out configurations, including a graph workload family, decisions were correct with small regret (mean ≤ 2.2%), but absolute prediction errors remained approximately 10–20% for the CPU and 6–17% for near-memory.

## Artefact contents

- `contract_test_v5_6.cpp` / `contract_v5_6.json` — current runtime prototype and requirements.
- `contract_test_v3.cpp` … `contract_test_v5_6.cpp` with `*_checkpoint.cpp` snapshots — the full version history (V3 interleaved inspection; V4 two-phase execution; V4.1 safety/profitability separation; V5 requirements, certificates and leases; V5.1 adversarial validation and revocation; V5.2 concurrent mutation and modelled heterogeneity; V5.3 LLVM integration; V5.4 LLVM regression suite and conflict-density evaluation; V5.5 dense staging and cost-aware scheduling; V5.6 experimental validity).
- `contract_test_v5_7.cpp` / `contract_v5_7.json` — V5.7: parallel certificate validation with an O(n) bitmap validator (V5.6 preserved as `contract_test_v5_6_checkpoint.cpp`).
- `contract_test_v5_8.cpp` / `contract_v5_8.json` — V5.8: parallel evidence evaluation; estimator refit with separate dense/hash staging coefficients and thread-scaled window overhead, with regret-distribution reporting (V5.7 preserved as `contract_test_v5_7_checkpoint.cpp`).
- `semantic-leases/` — V5.11 modular build (shared header + seven modules, Makefile and CMakeLists); behaviour-identical to the single-file V5.10.
- `semantic-leases-v5_12/` — V5.12: embedded versioned metadata section (compiler → runtime, with backward-compatible fallback), an exhaustively checked formal lease model, and an explicit permission lattice with set-based requirement/guarantee matching.
- `semantic-leases-v5_13/` — V5.13: trusted-evaluator vs independent-validator comparison, floating-point numerical modes (strict reductions forbid reordering), and sparse/graph kernel families (`csr_spmv`, `bfs_frontier`).
- `semantic-leases-v5_14/` — V5.14: data-movement/activity accounting (staged and merged bytes, peak staging buffer, atomic updates) and additional lease revocation causes (ownership loss, component failure, migration) with per-cause accounting.
- `semantic-leases-v5_15/` — V5.15: extended checked lease model (cause-specific revocation, INV1–INV6) and a reproducible-reduction permission tier between atomic and conflict-free.
- `semantic-leases-v5_16/` — V5.16 runtime, extended in V5.17 with verified execution permissions (canonical `requirements_hash`-bound contracts, digest-first certificate validation, region-level alias evidence, explicit `ExecutionPlan`/`verify_plan` eligibility, contract-bound one-shot leases, multi-region selection (`--region N`), hash-aware region caching, lease scopes (`Window`/`Invocation`/`Process`) and data-movement authorisation actions (`Compute`/`StageData`/`Prefetch`/`OwnObject`)), in V6.0 with a backend-independent executor (`ExecutionBackend` capability/submit/poll/wait, CPU and near-memory adapters, and an explicit `Issued -> Submitted -> Completed/Failed` lease lifecycle in which completion, not submission, gates retirement and failed asynchronous work is never retried), and in V6.1 with a narrow Metal conflict-free adapter verified on an Apple M4 (36 conflict-free windows on the GPU alongside 13 CPU atomic windows in the 200k mixed run, `Result correct: YES`).
- `contract_test_v5_10.cpp` / `contract_v5_10.json` — V5.10: maintainability refactor with no behaviour change (globals `g_cost_model`/`g_work_scale` removed in favour of explicit parameters and `SemanticRequirements::work_scale`; duplicated window accounting between the single-run and trial paths unified in `account_decisions()`). V5.9 preserved as `contract_test_v5_9.cpp`.
- `contract_test_v5_9.cpp` / `contract_v5_9.json` — V5.9: O(1) lease identity lookup, certificate + lease reuse across invocations, a second compiler workload family (index expressions and sparse `y[col[j]] += x[j]`), parallel staged reduction with per-thread buffers, batching of consecutive disjoint conflict-free windows into one parallel region, and an epoch-stamped independent validator (V5.8 preserved as `contract_test_v5_8_checkpoint.cpp`; the pre-optimisation V5.9 is `contract_test_v5_9_pre_optimisation.cpp`).
- `compiler/` — the LLVM pass and its positive/negative test suite. In the
  exported archive this directory is named `llvm/`; the build and test
  scripts detect either layout.
- `docs/TECHNICAL_REPORT.md` and `README_semantic_leases.md` — detailed methodology, results and per-version design notes.
- `v5_6_*.txt`, `v5_6_span_sweep.csv`, `v5_7_validation_profile.txt`, `v5_8_validation_profile.txt`, `v5_8_estimator_holdout.txt`, `v5_8_benchmark.csv`, `v5_8_conflict_sweep.csv`, `v5_9_validation_profile.txt`, `v5_9_estimator_holdout.txt`, `v5_9_lease_reuse.txt`, `v5_9_benchmark.csv`, `v5_9_span_sweep.csv`, `cost_model_fitted.json` — saved experimental outputs.

## Focus-6 additions (post-Stage-17, 2026-12-12)

The artefact has since gained a **certv3 substrate**: certificates additionally carry write-coverage evidence (Plan N), dependence-distance evidence (Plan B) and FP-certification summaries (Plan D), all re-derived by the independent validator and serialised in the certificate digest format. Legacy contracts remain byte-compatible (new fields default off). On top of that substrate:

- **SEG-CERT (Plan D)** — error-certified scattered FP reduction. `src/fp_segment.cpp` builds one-sort segment plans and selects per-segment modes (Partial4/Fp64Accum/Neumaier) whose Higham gamma bounds meet a contract tolerance (`error_tolerance_rel`, `error_tolerance_abs_ulps`); the executor preflight certifies every window before any lease is issued and fails closed. Measured: 0 bound violations over randomized campaigns; promotion exceeds the 25% gate only at rel_tol=1e-5 (44% zipf). **Finding:** Apple's Metal compiler reassociates FP adds, so cross-device bitwise determinism for accumulation modes is unattainable there — deterministic contracts fail closed on Metal; certified Metal execution remains within claimed bounds. Try `--fp-certified N contract.json`.
- **DISTANCE (Plan B)** — runtime-verified dependence-distance contracts for loop-carried loops. New `WavefrontParallel` permission (rank-guarded in plan verification), `evaluate_wavefront_window` evidence, leased level-ordered execution, and an LLVM recognizer for constant-width stencil nests and 1-D constant-distance recurrences (`wavefront_direct` regions; a (1,-1)-dependence corpus case is correctly refused). Measured in-tree: tiled wavefront DP 2.13x sequential at 4096^2, bitwise-correct (`--wavefront N`).
- **Certified Write Streams (Plan N)** — coverage-proved windows record modelled read-for-ownership bytes elided (`--write-coverage N contract.json`; 100% modelled elision on current generators).

A separate ML experiment branch (`semantic-leases-ml/`, shadow mode only) explored learned fact prediction under the same verification invariant; its pre-registered gate failed on fact recall (dispatch ranking passed) and it was **not merged** — see `ml-work/RESULTS.md`. A PC transfer bundle (`pc_transfer/`, with `MANIFEST`/`AGENT_MESSAGE` notes) carries this tree to the Windows/WSL2 machine; NVPTX work remains PC-only. Full measured results for this state are in `docs/RESULTS_2026-12-12.md`.

## Performance (measured)

Numbers are per platform and method; correctness is asserted
before timing in every mode (a faster wrong answer is recorded
as a failure, not a result). Full Mac-side methodology and raw
outputs: `docs/PERFORMANCE_ANALYSIS.md` and `docs/RESULTS_2026-12-12.md`.

| Workload | Apple M4 (macOS) | x86_64 (these runs) |
|---|---|---|
| Standard path substrate tax (certv3 evidence+validation+lease, 1M mixed, median of 3) | +10% validation, ~3–4% end-to-end vs Stage-17 checkpoint — the measured price of carrying coverage/distance/FP evidence in every certificate | `make gate` green end-to-end (executor/stage5/adversarial suites pass) |
| Wavefront tiled DP, 4096² (`--wavefront`, bitwise vs sequential) | 2.10× sequential (17.18 ms → 8.18 ms) | 4.5× in Docker (34.5 ms → 7.7 ms, single run); 1.30× native Windows. Per-diagonal scheduling is catastrophic everywhere and rejected by design |
| SEG-CERT adaptive FP, 1M (`--fp-certified`, plan build excluded) | ≈2.5 ms vs ≈69 ms legacy tree submit; 0 bound violations | ≈1.5 ms vs ≈73 ms legacy; 0 violations at all tolerances (promotion 21% uniform / 41% zipf at rel_tol=1e-5) |
| Density compaction, elementwise (`--density`) | 3.30× at 1% density, 1.98× at 5%, loses at ≥20% (fallback by threshold) | experiments-mode only on PC so far |
| NVPTX on RTX 5090 (PC only) | — | Cost terms calibrated by `--nvptx-sweep`: launch ≈59.5 µs, 0.64 ns/iter, 0.036 ns/B. Cost-aware dispatch keeps 200k mixed on CPU and runs 1M-unique (244 windows / 999,424 iterations) on GPU. Energy (NVML): Docker idle 56.6 W → active 101.7 W, 4.34 mJ/MB; native WSL2 4.70 mJ/MB. Managed allocations are the primary path on driver 621.40 (explicit allocation is rejected there) |

Verification scale at this snapshot: runtime gate suites
(staging/executor/adversarial, 198 checks in the Docker gate),
LLVM pass tests incl. wavefront/FP corpora, MLIR suite (27 tests)
green on both LLVM 18 and LLVM 20.1.8, NVPTX hardware suite
(54 checks) green in Docker, native WSL2 and native Windows, and
a fresh-extraction build of `export_latest.zip` passing plugin +
gate + LLVM + MLIR suites in a clean container. Documented
negatives kept on record: executor speculation slower than
sequential on M4, STREAMPAIR prefetching closed at 1.06×, and
Metal FP reassociation (deterministic FP contracts fail closed
on Metal by design).

## Scope and limitations

The near-memory component is a software model rather than hardware; revocation is synchronised in software; numerical semantics are restricted to strict integer-modular addition; and the LLVM analysis covers a narrow family of indirect-update IR patterns (now across multiple regions per function, with loop-membership and trip-count evidence). The V6.0 executor interface is exercised by CPU/near-memory adapters and an asynchronous test double. V6.1 adds one real accelerator path: a narrow Metal conflict-free adapter (one `A[index[i]] += work(i)` per thread) verified on the available Apple M4. It supports integer atomics (exact for integer-modular addition) and participates in mechanism choice through the cost model (`--metal` cost-aware, `--metal-force` unconditional); NVPTX is not claimed. Hardware evaluation (gem5 or a broader accelerator study) is identified as the next stage, contingent on the current software semantics remaining stable.

## MLIR front-end

`mlir/` contains the MLIR frontend: a `semantic-leases` pass on `scf.for`/`affine.for` over memrefs that recognises indirect updates (including nested regions, affine index subscripts, and cast-normalized read-modify-writes), derives evidence budgets from structured trip counts, refuses potentially aliased index/output pairs, and emits the same unified `schemaVersion: 2` requirements document as the LLVM pass. Build and test instructions are in `mlir/README.md` (requires the MLIR toolchain; Homebrew LLVM provides it on macOS). Cross-frontend equivalence and randomized affine-subscript checks live in `tests/equivalence/`.

## Reproduction

Build instructions, CLI modes (`--benchmark`, `--conflict-sweep`, `--estimator-holdout`, `--span-sweep`, `--validation-profile`, `--adversarial-tests`, `--stage5-tests`, `--executor-tests`, `--metal-tests`, `--metal`, `--region N`, `--wavefront N`, `--fp-certified N contract`, `--write-coverage N contract`, `--nvptx-tests`, `--nvptx-sweep`, `--nvptx`, `--nvptx-force`) and LLVM test-suite commands are given in `README.md` and `docs/TECHNICAL_REPORT.md`. The LLVM plugin is built with `scripts/build_llvm_plugin.sh`; the script and the test/CMake/Makefile paths accept both the `compiler/` and `llvm/` layouts.

## Platform support

The runtime and both frontends build with a C++17 compiler and LLVM on
macOS, Linux and WSL2. `export_latest/` is the portable snapshot: from
its root, run `bash scripts/build_llvm_plugin.sh`, then
`make -C semantic-leases-v5_16 gate`. On non-Apple hosts the Metal
adapter is compiled out via `src/metal_backend_stub.cpp`; `--metal-tests`
reports `SKIP` and the CPU/near-memory paths are unaffected. Debian/Ubuntu
prerequisites are `clang llvm libomp-dev nlohmann-json3-dev cmake`.

The Linux build path has been executed in an ARM64 Ubuntu 24.04 VM
on the M4 (`scripts/verify_linux_vm.sh`: plugin, runtime, executor,
Stage 5 and gate all pass under LLVM 18; Metal SKIPs via the stub).
Native x86_64 PC hardware and MSVC/PE remain unrun (MSVC unsupported
by design; use WSL2). Windows setup and continuing-development
instructions are in `docs/WINDOWS.md` (WSL2 path verified via the Linux
VM; native Windows experimental).

