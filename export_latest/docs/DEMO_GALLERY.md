# Demo gallery — an example per implemented plan feature

Every implemented feature in `FULL_COMPILER_PLAN.md` (P0–P7) and the
`FEATURE_LIST.md` highlights, with a runnable example and its measured
benefit. Numbers are cited from `PERFORMANCE_ANALYSIS.md` (M4) or from
verification runs on 2026-12-13 (labelled by machine); timings vary —
re-run locally for your hardware.

## 0. Build once

```bash
bash scripts/build_llvm_plugin.sh
make -C semantic-leases-v5_16 contract_test -j
CT=./semantic-leases-v5_16/contract_test
```

(WSL2/Linux. macOS: same, with Homebrew LLVM via `LLVM_BIN` discovery;
Windows: MSYS2 per `docs/WINDOWS.md`, or `scripts\install.ps1`.)

## 1. P1 — Driver productisation + one-command install

Benefit: plain `clang++` builds get contracts, automatic runtime
linking, and (via shims) contract emission with zero source changes.

```bash
bash scripts/install.sh --prefix /tmp/sl-install
export PATH=/tmp/sl-install/shim:$PATH
clang++ -O2 -I semantic-leases-v5_16/include -o /tmp/auto_demo demo/automated/auto_demo.cpp
/tmp/auto_demo                    # results identical: yes (leased, CF=500 under SL_PROFILE)
```

Mac (brew): `brew install --build-from-source karthi5672001/sl/semantic-leases`
then `semantic-leases-clang` (see §13).

## 2. P2 — Pipeline integration: dedup, parity, wavefront at -O2

```bash
bash scripts/o2_parity.sh
# parity(..., indirect_emission_pct=100)  -- -O2 counts match -O0 (dedup)
```

Wavefront in a real `-O2` pipeline (PipelineStartEP):

```bash
# gate-level (in compiler/tests/run_tests.sh):
#   check_wavefront_o2 wavefront_gs2          (default<O2> on -O0 IR)
#   check_wavefront_o2_scalar wavefront_dyn_widepos  (standalone on scalar -O2 IR)
bash compiler/tests/run_tests.sh   # ALL LLVM PASS TESTS PASSED
```

## 3. P3.1 + P5 — FP recognition & SEG-CERT certified segment plans

Benefit: adaptive per-segment association/precision against a
contract error bound; ~38× vs legacy per-submit tree sorting,
0 bound violations (today, WSL2, N=1M):

```bash
$CT --fp-certified 1000000 contract_from_llvm.json
# uniform,0.001,adaptive,1.96,0,0.25,1
# uniform,0.001,legacy_tree,77.45,0,0,1
```

(M4 reference: ≈2.5 ms vs ≈69 ms; randomised soundness harness
100k configs, 0 violations.)

Stream budget (opt-in `fp_error_stream_budget`): unused tolerance
carries over as per-destination credit across windows, so cumulative
per-element bounds stay within cumulative allowances while later
harsh windows keep cheaper rungs (`--fp-stream`, W=65536 default):

```bash
$CT --fp-stream 1000000 contract_from_llvm.json
# zipf,legacy,…,0,10.68,0,1   (tol 1e-4, promotion %)
# zipf,stream,…,0,5.56,…,1    (0 violations vs oracle)
```

## 4. P3.2 — Stencil generality / DISTANCE wavefront

Benefit: dependence-carrying loops that atomics cannot parallelise
run level-by-level, bitwise-identical to sequential.

```bash
$CT --wavefront 4096
# wavefront,N=4096,seq_ms=…,diag_ms=…,tiled_ms=…,speedup=…,correct=yes
```

Measured: 0.45× @512², 1.50× @2048², **2.10× @4096²** (M4);
user Mac run 2026-12-13: 2.40× @4096 (seq 19.5 ms → tiled 8.1 ms;
per-diagonal baseline 260.9 ms). Noisy shared hosts can swing the
small-N numbers — go larger for a clearer signal.

## 5. P3.3 — MLIR linalg/tensor recognition

```bash
SEMANTIC_LEASES_MLIR_OUT=- mlir/build/bin/semantic-leases-opt \
  mlir/tests/tensor_multi.mlir -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null
# semantic-leases: regions=2   (two accumulator tensors, one loop)
SEMANTIC_LEASES_MLIR_OUT=- mlir/build/bin/semantic-leases-opt \
  mlir/tests/linalg_indirect.mlir -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null
# semantic-leases: regions=1
bash mlir/tests/run_tests.sh   # ALL MLIR PASS TESTS PASSED
```

Benefit: scatter/Gather shapes in tensor form get the same
certified contracts as the LLVM frontend (int, FP32/FP64, mixed
memref/tensor, multi-insert distinct containers). Ranked 2-D
destinations and linalg tensor-body RMW are refused by design
(`tensor_2d_negative`) — the schema has no row-offset binding.

## 6. P3.4 — Container-indirect: sound refusal

```bash
grep -E "container_" compiler/tests/run_tests.sh
bash compiler/tests/run_tests.sh   # container_* negatives: no region emitted
```

Benefit is soundness, not speed: field/member-array/`std::vector`
forms stay refused (no false contracts), verified by negative corpus.

## 7. Dynamic-column widening (P3.2 continued)

```bash
bash compiler/tests/run_tests.sh | grep dyn_wide
# PASS: wavefront_dyn_wide / dyn_widepos; negatives (nomargin, dep) refused
```

Benefit: dynamic-width stencils with column offsets to ±32 execute
level-scheduled instead of serialising, where the margin proof
(multiplier == bound SSA, slack/start conditions) goes through.

## 8. Three-way scatter showcase (new demo: naive vs atomic vs leased)

```bash
semantic-leases-clang --semantic-leases-out=showcase_contract.json \
  -I semantic-leases-v5_16/include -O2 -fopenmp \
  -o /tmp/showcase demo/showcase_optimisation.cpp
/tmp/showcase showcase_contract.json
```

Measured 2026-12-13: Mac M4 — naive 75.4 ms, atomic 15.5 ms (4.87×),
leased 69.9 ms (1.08×, identical: yes); WSL2 x86 — atomic ~5×,
leased 0.6–1.0× (overhead-bound at this per-element work; see §9).
The leased win is automatic verified parallelism (CF windows,
plain stores); hand atomics win on conflict-free data when you
can rewrite the source.

## 9. P4 — Overhead profile (where the time goes)

```bash
SL_PROFILE=1 /tmp/showcase showcase_contract.json
# [SL_PROFILE] modes CF=2048 …  prep/evidence/validation/backend split
```

Reference decomposition (benefit demo, 2M iters): prep ≈9.5 ms,
evidence ≈4.7 ms, validation ≈2.1 ms, scheduling 0.3 ms,
backend apply ≈10.1 ms (scatter-latency bound), leases 0.04 ms.
Gate verdict: ≤2% tax met at the gate workload on x86_64; at
benefit-demo scale the tax is documented, not hidden.

## 10. P5 — NVPTX GPU backend (SEG-CERT kernels, atomics, determinism)

```bash
$CT --nvptx-tests
# 61+ checks PASS incl. FP plan memcmp determinism (bitwise vs CPU)
$CT --nvptx-fp-repro        # reproducible FP association on GPU
$CT 1000000 mixed contract_from_llvm.json --nvptx
# cost-aware dispatch: GPU windows only where the calibrated model wins
```

Benefit: FP segment-plan execution on-device, bitwise-equal to CPU;
whole-workload GPU offload where profitable (RTX 5090 verified).

## 11. Density compaction + write coverage + memory classes

```bash
$CT --density
# 1% density: 5.25x speedup (today, WSL2); 5%: 2.47x; loses >=20% (fallback by theta)
$CT --write-coverage 1000000 contract_from_llvm.json   # RFO elision modelled 100%/0% dense/sparse
$CT --memory-classes 1000000 contract_from_llvm.json   # 245/245 windows proved (M4)
```

## 12. PIC simulation (application workload, honest profile)

```bash
semantic-leases-clang --semantic-leases-out=pic_contract.json \
  -I semantic-leases-v5_16/include -O2 -fopenmp -o /tmp/pic_sim demo/pic_sim/pic_sim.cpp
/tmp/pic_sim pic_contract.json --grid 256 --lambda 16 --steps 3
# seq / atomic / privatisation / leased / leased-NVPTX, all exact + charge-conserved
```

Benefit profile is regime-dependent and documented honestly in
`demo/pic_sim/README.md` (leased loses at small scales; CIC-4
four-store deposition with `--scheme cic4`, certificate reuse
with `--freeze/--reuse`).

## 13. P6 — Trust & evidence (mechanisation ladder WP0–WP4, mutation)

```bash
$CT --formal-model                                    # exhaustive C++ models + WP1 audit
python3 scripts/mechanisation/lifecycle_spec.py       # BFS counts: real 144/552/0, weakened 391/1454/247
cd scripts/mechanisation && bash run_cbmc.sh          # real verifies; weakened refuted
bash scripts/mechanisation/coq/run_coqc.sh            # Coq: all theorems axiom-free
CERT_MUTATION_TRIALS=1000000 $CT --executor-tests     # nightly tier: 0 accepted
```

Benefit: safety claims beyond testing — lifecycle invariants
machine-checked (CBMC), delta-application equivalence proved in
Coq (order-independence, grouped≡sequential, distinct-batch≡
simultaneous, mod-2⁶⁴ corollary), 10⁶ certificate mutations
rejected. Threat model: `docs/THREAT_MODEL.md`.

## 14. P7 — Platform completion (installer, CI, this gallery)

```bash
bash scripts/install.sh --prefix /tmp/sl-install && echo INSTALL OK   # WSL2/Linux
# Windows: powershell -ExecutionPolicy Bypass -File scripts\install.ps1
# macOS:   brew install --build-from-source karthi5672001/sl/semantic-leases
```

All three installs verified end-to-end 2026-12-13 (fresh prefix →
shim/driver build of `demo/automated` with leased execution and
identical results). Hosted CI: runs #41–#66 green; see
`docs/HANDOFF.md` for the per-platform record.

## 15. Automation A0/A1 — zero-change leased execution

```bash
semantic-leases-clang --semantic-leases-automate \
  -I semantic-leases-v5_16/include -O2 -o /tmp/auto_demo demo/automated/auto_demo.cpp
SL_PROFILE=1 /tmp/auto_demo                        # modes CF=500 (Mac/WSL2 verified)
SEMANTIC_LEASES_DISABLE=1 /tmp/auto_demo           # falls back to the original loop
```

Benefit: unmodified loops dispatch through the verified pipeline
(hash-keyed, embedded contract) with fail-closed fallback — the
compiler extracts the parallelism; the source never mentions leases.

## 16. Schema v2, zero-copy C-API, GPU launch emission (2026-12-13)

```bash
# Ranked 2-D tensor scatter (MLIR): regions=1, row_stride_elems: 64
SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt mlir/tests/tensor_2d.mlir \
  -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null
# Container fields (LLVM): member arrays proved_disjoint, distinct
# pointer fields emitted with offsets -- see compiler/tests/run_tests.sh
# Zero-copy inplace path (showcase 4th line; prep ~halved warm):
SL_PROFILE=1 /tmp/showcase showcase_contract.json   # leased-inplace row
# MLIR host-launch plumbing: pass-emitted gpu.launch -> PTX .entry
SEMANTIC_LEASES_MLIR_GPU_LAUNCH=1 semantic-leases-opt mlir/tests/indirect_update.mlir \
  -pass-pipeline='builtin.module(semantic-leases)'   # contains gpu.launch
bash mlir/tests/gpu_lowering_check.sh               # proof 3 PASS
# NVPTX TMA probe: backend description carries tma=yes on this driver
./semantic-leases-v5_16/contract_test --nvptx-tests
```
