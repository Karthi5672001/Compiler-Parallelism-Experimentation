# Semantic Leases Compiler — Identified Bugs

Comparison basis:
- MLIR pass: `export_latest/mlir/lib/SemanticLeasesPass.cpp` (307 lines) + driver `export_latest/mlir/tools/semantic-leases-opt/semantic-leases-opt.cpp`
- Hand-written LLVM baseline (reference behavior): `export_latest/llvm/indirect_update_pass.cpp` (369 lines)
- Runtime contract consumer (not included in export scope; lives at `Files/Compiler test/contract_test_v5_10.cpp` on the source machine):
- Negative test that defines expected refusal behavior: `export_latest/llvm/tests/negative/potentially_aliased.cpp`

Fix order recommended: #1 and #2 first (critical), then #3/#4 (correctness), then #5/#6, then #7–#12 (divergences / cleanup).

External-review addendum (v5.10 review pass) re-assesses several entries and adds
three new defects found in the LLVM frontend. See "Reviewer corrections" below and
new bugs #13–#15.

---

## #1 — CRITICAL: MLIRAffineDialect never linked, never registered

**Where:** `mlir/CMakeLists.txt`, `mlir/lib/CMakeLists.txt`, `mlir/tools/CMakeLists.txt`, `mlir/tools/semantic-leases-opt/CMakeLists.txt`, driver `semantic-leases-opt.cpp`

**What:** The pass includes `mlir/Dialect/Affine/IR/AffineOps.h` and calls `affine::AffineForOp` / `affine::AffineApplyOp` APIs, but no CMakeLists.txt in the tree lists `MLIRAffineDialect` as a dependency of any target (neither the library that defines the pass nor the `semantic-leases-opt` executable). The driver also never calls `mlir::registerAffineDialect()` (nor `mlir::registerAffineTransforms()` where needed) into the registered dialects / pass pipeline registry.

**Symptom:**
- Link errors (undefined `mlir::AffineDialect` / affine op symbols) whenever the pass library is built against an MLIR install that does not transitively pull Affine in, or silent misbehavior when it links "by luck."
- Even when the binary builds, `semantic-leases-opt` cannot parse any input containing `affine.for` / `affine.load` / `affine.apply` — the parser reports an unregistered dialect — so all affine code paths in the pass are dead code. Only `scf`-based inputs work.

**Fix:**
1. In `mlir/lib/CMakeLists.txt`: add `MLIRAffineDialect` (and `MLIRAffineUtils` if affine transforms/patterns are used) to `target_link_libraries` for the pass library.
2. In `mlir/tools/semantic-leases-opt/CMakeLists.txt`: add `MLIRAffineDialect` to the executable's link libraries.
3. In `semantic-leases-opt.cpp`: register the dialects before parsing, e.g. `mlir::registerAffineDialect();` (plus `registerSCFDialect()` / `registerArithDialect()` if not already registered), and make sure the pass pipeline is registered via `mlirPassRegistry` / `registerPassPipeline()` as the driver expects.
4. Add a regression test under `mlir/tests/` that feeds an `affine.for` loop through `semantic-leases-opt` and checks the emitted JSON, so this cannot silently regress.

---

## #2 — CRITICAL: alias-conservatism check missing (V5.4 regression)

**Where:** `mlir/lib/SemanticLeasesPass.cpp` (whole pass; compare `llvm/indirect_update_pass.cpp` lines 273–277)

**What:** The LLVM baseline refuses to emit a requirements record when the indirect index load and the indirect output store resolve to the *same underlying value/pointer* — i.e. it conservatively bails out on potentially-aliased index/output pairs. The MLIR pass has no *sound* equivalent check.

> **Reviewer correction (v5.10 review pass):** Partially correct — the MLIR pass is not entirely without a check. An exact SSA-identity check exists at `SemanticLeasesPass.cpp` lines 141–142 (`load.getMemref() == store.getMemref() && load.getIndices() == store.getIndices()`). However this check is unsound-by-incompleteness in two ways: (1) it only compares the memref operand identity, so two *different* memref SSA values that alias the same storage (e.g. via `memref.cast`, `memref.reinterpret_cast`, or separate allocations passed as the same pointer) are not recognized; (2) different SSA values are not proof of non-aliasing, so the check must not be used as a positive aliasing proof in the other direction either. The bug remains real (no resolved-base comparison, no `affine.load` handling), but the description "no equivalent check" overstates it.

The LLVM baseline also has the inverse weakness: its alias check is SSA-identity via `resolveUnderlying` (`llvm/indirect_update_pass.cpp` lines 276–279), which is unsound for different-but-aliasing pointers (see #15). The negative test `llvm/tests/negative/potentially_aliased.cpp` encodes the expected refusal; there is no MLIR-side counterpart.

**Symptom:** Wrong codegen acceptance: an aliased indirect update (where reading `A[idx]` and writing `A[idx]` may race / overlap) is optimized into a direct-access contract that is unsound at runtime. The consumer may then take the "direct" path and produce wrong results, or the negative-test contract is violated.

**Fix:**
1. In the pass, when the loop is matched, resolve the base operand of the index load and the base operand of the output store to their underlying values (through any `memref.load`/`affine.load` chains and block arguments, cf. #6).
2. If both resolve to the same underlying `Value` (or provably identical memref), refuse emission for that region exactly like the LLVM pass does (see `llvm/indirect_update_pass.cpp` lines 273–277) and mark the region as alias-conservatively rejected — mirror the `potentially_aliased` negative test on the MLIR side with an equivalent `-verify-diagnostics` or FileCheck-style test.

---

## #3 — matchLoop only scans the first block's top-level ops

**Where:** `mlir/lib/SemanticLeasesPass.cpp` `matchLoop` (~line 127)

**What:** The matcher iterates only the top-level operations of the *first* block of the function. It misses:
- ops nested inside regions of the first block (e.g. an `scf.if` inside the loop body — the indirect load/store live inside the `then`/`else` regions), and
- operations in any block after the first (multi-block loops: headers/latches/exit blocks of `scf.for` lowering, or manually split blocks).

**Symptom:** Real-world loops written with nested control flow or multiple blocks are silently not recognized, so no contract is emitted and the runtime falls back to slow generic behavior. Non-deterministic-looking "the same loop works after I unroll it" behavior.

**Fix:** Walk recursively. Prefer `funcOp.walk([](scf::ForOp f){ ... })` or walk all blocks of the function (not just `.front()`), and handle ops nested in `scf.if`/`scf.while` regions by descending into child regions. Keep the "one contract per matched loop region" semantics consistent with the LLVM baseline (which, note, only emits the first matching store per function — see #12).

---

## #4 — RMW detection uses exact SSA equality

**Where:** `mlir/lib/SemanticLeasesPass.cpp` lines 141–142

**What:** The read-modify-write check compares values by exact SSA identity. Two *semantically equal but distinct* values — e.g. the same memref reached via two different load chains, a value produced by `affine.apply` vs. passed as a block argument, or the same value after a no-op cast — will not compare equal, so a genuine RMW pattern is missed.

**Symptom:** False negatives on RMW detection → missed optimization opportunities (conservative but wrong performance expectations vs. the LLVM baseline, which resolves through its value map).

**Fix:** Compare by resolved identity, not SSA value. Build a small equivalence map (like the LLVM pass's value resolution) that maps block arguments to their defining values through `scf.for` iter_args and memref identity, and compare resolved bases. Alternatively use `value == other` *after* normalizing through `memref.cast`/`affine.apply` identity chains.

---

## #5 — requirements JSON never fills indexBase / outputBase

**Where:** `mlir/lib/SemanticLeasesPass.cpp` `requirementsJson` emission

**What:** The emitted JSON always contains the placeholder strings `"index"` and `"A"` for `indexBase`/`outputBase`; the real base names of the underlying memrefs/arrays are never extracted, unlike the LLVM baseline which resolves actual base names from its value map.

**Symptom:** The runtime contract consumer cannot map a lease back to the actual data structure names; any consumer-side logic keyed on base name breaks or silently uses the placeholder. Debugging/profiling tools that group contracts by buffer see fake names.

**Fix:** Extract the base operand of the resolved index load and output store (see #2/#4 resolution) and serialize the real identifier (memref symbol name, global variable name, or a canonical `%N`/SSA fallback) into `indexBase`/`outputBase`. Match whatever key names the consumer `contract_test_v5_10.cpp` expects, and add a positive test that asserts the resolved names appear in the JSON.

---

## #6 — findIndexLoad ignores affine.load and block-argument flow

**Where:** `mlir/lib/SemanticLeasesPass.cpp` `findIndexLoad`

**What:** The index-load finder only recognizes `memref.load`-style ops. It does not handle:
- `affine.load` (the affine dialect form of the same pattern — dead anyway until #1 is fixed, but the finder must be dialect-agnostic), and
- indices delivered via block arguments (loop-carried values, `scf.for` iter_args, region-captured values), which the LLVM baseline resolves through its value map.

**Symptom:** Legitimate indirect-update loops expressed with affine loads or loop-carried index values are not matched → no contract emitted.

**Fix:** Extend `findIndexLoad` to match `affine::AffineLoadOp` as well, and trace the index operand back through block arguments (map iter_args to their defining values) before classification. Add an `affine.load`-based test input and a loop-carried-index test input once #1 is fixed.

---

## #7 — JSON emission is inconsistent for 0/1/N regions

**Where:** `mlir/lib/SemanticLeasesPass.cpp` emission logic

**What:** Emission behavior changes with the number of matched regions:
- count == 0 → no file written at all;
- count == 1 → only the main output path;
- count > 1 → main path plus `path_regionN.json` per region.

Nothing in the docs or driver makes this uniform; a consumer expecting "always one file" or "never surprise side files" will break at the boundaries (especially the 0-region case, which produces no output to inspect).

**Symptom:** Scripts that glob for outputs behave differently for empty vs. single vs. multiple loops; a 0-loop function produces no evidence that the pass ran.

**Fix:** Decide on one contract (recommendation: always emit exactly one file at the requested output path — `-` for stdout, or the env/`contract_from_mlir.json` path — with an empty `regions: []` array for count==0; drop the `path_regionN.json` side files, or gate them behind an explicit flag). Document the choice in `mlir/README.md` and align the LLVM side (`INDIRECT_UPDATE_REQUIREMENTS_OUT` / `contract_from_llvm.json`) so both compilers produce interchangeable JSON.

---

## #8 — trip-count / scheduling-window divergence

**Where:** `mlir/lib/SemanticLeasesPass.cpp` trip-count computation vs. `llvm/indirect_update_pass.cpp`

**What:** MLIR computes the scheduling window/min-parallel from the actual trip count (with a `>0` guard that falls back to 4096); the LLVM baseline hardcodes window=4096, minParallel=4096, something=4096, something-else=1024 regardless of the loop. The two compilers therefore emit different scheduling metadata for identical source loops.

**Symptom:** Performance tuning metadata differs between the MLIR and LLVM outputs for the same input; any consumer-side validation that compares the two (or benchmarks them) shows systematic differences; the hardcoded LLVM values may be stale for modern hardware.

**Fix:** Pick one policy (recommendation: keep the MLIR trip-count-derived values as the intended V5.10 behavior and treat the LLVM hardcodes as legacy), and either update the LLVM baseline to compute trip counts too, or document the divergence in both READMEs. If the trip count is unknown (dynamic bound), make the fallback policy explicit and identical in both compilers.

---

## #9 — scfTripCount shares one 'known' flag across three calls

**Severity: Low (latent fragility, not a functional bug).**

**Where:** `mlir/lib/SemanticLeasesPass.cpp` lines 91–100

**What:** A single `known` boolean is shared across three `constantIndex` calls without being reset between them. Today it happens to work because of short-circuit ordering, but any reordering or additional call makes it wrong (a later call sees `known == true` from an earlier, possibly failed, attempt and skips its own detection).

> **Reviewer correction (v5.10 review pass):** Confirmed as described, but the severity should be recorded as **Low**: the current code is functionally correct (short-circuit ordering guarantees the flag is only read after being set by the immediately preceding attempt in each guarded branch). It is a latent fragility under refactor, not an active miscompile.

**Symptom:** Latent bug: fragile code that silently produces wrong trip counts under refactor.

**Fix:** Give each `constantIndex` call its own local known flag (or have `constantIndex` return an `Optional<int64_t>`/`std::optional` and check emptiness instead of a shared mutable flag).

---

## #10 — unknownCalls is function-wide, not region-scoped

**Where:** `mlir/lib/SemanticLeasesPass.cpp` lines 224–229

**What:** `unknownCalls` is computed via `function.walk` over the *entire* function, so a single unknown call anywhere in the function marks *every* matched region as `unknown_calls=true` — including regions that contain no calls at all.

**Symptom:** Overly conservative output: one unrelated call site in a large function disables all lease regions in that function. The LLVM baseline's scoping (check its exact behavior — it may be per-function too, but verify) is not replicated faithfully.

**Fix:** Scope the unknown-call analysis to the loop region (or the region being matched): walk only the ops inside the matched loop body and check calls there. If the intended contract really is function-wide, document it; otherwise make it region-local and add a test with two loops where only one contains a call.

---

## #11 — index-load type restriction differs (i64 vs i32)

**Where:** `mlir/lib/SemanticLeasesPass.cpp` vs `llvm/indirect_update_pass.cpp`

> **Reviewer correction (v5.10 review pass):** The original description had the direction of the difference **inverted**. Verified facts:
> - The reduction add must be **i64 in both compilers** (LLVM: `llvm/indirect_update_pass.cpp` lines 233–234; MLIR: `SemanticLeasesPass.cpp` lines 133–134, `add.getType().isInteger(64)`).
> - The LLVM baseline explicitly accepts **i32 or i64** index loads (`llvm/indirect_update_pass.cpp` lines 262–264); the MLIR `findIndexLoad` (lines 49–73) imposes **no width restriction** on the index load at all.
> So the actual divergence is the opposite of the original claim: the *LLVM* frontend is the one with an explicit width policy (i32/i64), while the *MLIR* frontend is untyped about the index load (any integer width passes). Neither rejects i32 outright as claimed.

**What:** The two frontends encode different (implicit) width policies for the index load in an index expression: LLVM whitelists i32/i64; MLIR accepts anything. Neither currently requires the index load and the reduction add to have related widths, so an i32 load feeding an i64 add only works if an extension op sits between them (peelable via `isPeelableIntegerOp` on the MLIR side; via `resolveUnderlying` on the LLVM side).

**Symptom:** The width policy is undocumented and asymmetric, so cross-compiler test suites can disagree on edge cases (e.g. i16 or i128 index loads), and future refactors have no stated contract to enforce.

**Fix:** Decide the intended contract (recommendation: accept both i32 and i64 index element types in the MLIR pass, normalizing to i64 internally if needed) and make the type policy identical in both compilers. Add negative/positive tests for i32 indices on both sides.

---

## #12 — LLVM baseline quirks to keep in mind when reconciling

**Where:** `llvm/indirect_update_pass.cpp`

**What:** Known quirks of the hand-written baseline that the MLIR pass should either replicate deliberately or explicitly diverge from (document the decision):
- It emits only the *first* matching store per function (a multi-store function is only partially optimized).
- It uses a global `static int nextRegionId`, so region numbering is process-global and non-deterministic across runs in the same process.
- It overwrites the same output path per region (last region wins) rather than writing per-region files.

**Fix:** When fixing #7 (unified emission) and #3 (matching scope), decide per item whether the MLIR pass should mirror the quirk (for baseline parity in A/B tests) or improve on it (recommended for the static-id and overwrite behaviors). Record the decision in this file's resolution notes and both READMEs.

**Resolution (2026-12-08):** improved on the quirks. The LLVM pass now
uses a pass-managed region counter (deterministic across functions in
module order), records every matching region, and writes one unified
`schemaVersion: 2` document with a `regions` array while keeping the
first region's fields at top level for the V5.16 runtime. Each region
also gets its own embedded `__DATA,__sem_leases` record whose content
matches its JSON entry. Regression: `positive/multi_region.cpp`.

---

## #13 — LLVM: no loop-membership or trip-count tracking

**Where:** `compiler/indirect_update_pass.cpp` matcher (pre-fix)

**What:** The pass matched `A[idx] += delta` stores anywhere in the
function, without asking whether the store belongs to a loop. A
straight-line update and a loop update were treated identically: the
trip count was never derived, so evidence budgets and the parallel
threshold were always defaults, and an update with no loop was
certified as a parallel region.

**Severity:** correctness.

**Fix (landed 2026-12-08):** the store must be contained in a loop
reported by `LoopInfo`; otherwise the region is refused. The trip
count comes from `ScalarEvolution::getSmallConstantTripCount`, with a
structural `-O0` fallback (constant exiting `icmp`, constant start,
constant positive step). `-1` is emitted when the count is unknown,
`0` for a provably empty loop. Evidence budgets derive from the count
(`min(4096, trip)`) instead of always defaulting. Regressions:
`positive/indirect_add_constant_trip.cpp`,
`negative/straight_line_update.cpp`, and the opt-level suite.

---

## #14 — LLVM: unsound alias check and unchecked overflow flags

**Where:** `compiler/indirect_update_pass.cpp` alias/overflow checks
(pre-fix)

**What:**
- (a) Aliasing between the index read and output write was decided by
  pointer SSA identity, which is unsound: two GEP-derived pointers can
  alias, and the same logical address may appear as distinct SSA values
  after inlining or optimisation.
- (b) The reduction `add` was matched without checking `nsw`/`nuw`.
  Those flags make overflow poison, so emitting
  `"semantics": "integer_modular"` would overstate the IR's guarantee.

**Severity:** soundness.

**Fix (landed 2026-12-08):**
- Alias refusal now uses `AAResults` (`MustAlias`), `MemoryLocation`
  `MustAlias`, `getUnderlyingObject` equality, and a
  `resolveUnderlying` fallback that strips GEPs so distinct GEP views
  of one buffer resolve to the same base.
- A reduction add carrying `nsw` or `nuw` is refused (wrapping is not
  proven). The emitted `requirements.dependence.overflow` object
  records `no_signed_wrap`/`no_unsigned_wrap`, and the schema
  documents the refusal policy.

Regressions: `negative/potentially_aliased.cpp`,
`negative/gep_aliased.cpp`, `negative/overflow_nsw.cpp`.

---

## #15 — LLVM: index-expression information lost at emission

**Where:** `compiler/indirect_update_pass.cpp` emission (pre-fix)

**What:** The matcher recognised the `A[idx] += delta` shape but the
JSON recorded only base pointers. The index expression (induction
variable, scale, offset) was discarded, so consumers could not
distinguish patterns that differ only in index structure, and there was
no frontend-independent record to compare against MLIR.

**Severity:** information loss.

**Fix (landed 2026-12-08):** the index-array subscript is classified
as `offset` (`i + c`), `scaled` (`s * i`), `affine` (`s * i + c`) or
`unknown`, and emitted as `region.index_expression` with `kind`,
`scale` and `offset`. Classification first uses a SCEV `AddRec`, then
an `-O0` alloca-IV detector plus a structural affine matcher. The MLIR
frontend emits the same object (SCEV-equivalent structural matcher).
Regression: `positive/indirect_add_affine_index.cpp`,
`positive/indirect_add_scaled_index.cpp`, and the cross-frontend
equivalence suite.

---

## #16 — MLIR: trip-count conflation between "unknown" and "empty"

**Where:** `mlir/lib/SemanticLeasesPass.cpp` trip-count derivation
(pre-fix)

**What:** The trip-count helper returned `0` both for a dynamic bound
it could not resolve and for a loop that provably executes zero
iterations, so the emitted JSON could not distinguish "no evidence"
from "empty loop". A single shared `known` flag also risked silently
wrong counts under refactoring (see #9).

**Severity:** information loss / latent correctness.

**Fix (landed 2026-12-08):** trip counts use
`std::optional<long long>`, emitted as `-1` (unknown/dynamic), `0`
(provably empty) or the positive constant. Each bound is parsed with
its own local flag. Regressions: `mlir/tests/trip_count_empty.mlir`
and `compiler/tests/positive/indirect_add_constant_trip.cpp`.

---

## #17 — multi-function modules overwrote earlier contracts

**Where:** both frontends (`compiler/indirect_update_pass.cpp`,
`mlir/lib/SemanticLeasesPass.cpp`)

**What:** Each frontend emitted its document from a function-scoped
pass. In a module with several recognized functions, every function
wrote the same output path, so the last function won and the earlier
regions disappeared. `regions` therefore described only one function
even though `schemaVersion: 2` claims to list all recognized regions
of the compilation.

**Severity:** information loss / output-contract violation.

**Fix (landed 2026-12-08):** both frontends now run at module scope.
The LLVM pass collects regions from every function in module order
before writing once; the MLIR pass is an `OperationPass<ModuleOp>`
that walks all `func.func` bodies before emitting. Region ids are
assigned across the module, and every region records its owning
`region.function`. Each LLVM region still gets its own embedded
`__DATA,__sem_leases` record. Regressions:
`compiler/tests/positive/multi_function.cpp`,
`mlir/tests/multi_function.mlir`, and the
`tests/equivalence/multi_function` pair.

---

## Resolution status (2026-12-08)

All entries above have landed fixes gated by the LLVM suite, the MLIR
suite, the cross-frontend equivalence suite (fixed pairs plus
randomized affine subscripts), and the V5.16 runtime contract test.

| Entry | Status |
|---|---|
| #1 AffineDialect linkage | Fixed; `affine_for.mlir` |
| #2 alias refusal (MLIR) | Fixed; views resolve to bases, `aliased_bases.mlir` |
| #3 shallow MLIR matching | Fixed; all blocks/regions, nested tests |
| #4 RMW exact SSA equality | Fixed; `memref.cast` + index casts, `rmw_cast.mlir` |
| #5 placeholder MLIR names | Fixed; real SSA operand names, `null` if unresolved |
| #6 `affine.load` index source | Fixed; `affine_load_index.mlir` |
| #7 inconsistent JSON emission | Fixed; one document, `regions` array |
| #8 trip/window divergence | Fixed; identical `min(4096, trip)` policy both frontends |
| #9 shared `known` flag | Fixed; per-bound local flags |
| #10 function-wide unknown calls | Fixed; loop-scoped, `unknown_call_scoping.mlir` |
| #11 index width policy | Documented: LLVM accepts i32/i64; MLIR peels any integer width |
| #12 LLVM emission quirks | Fixed; deterministic IDs, all regions, unified document, per-region sections |
| #13 loop membership / trip count | Fixed; `straight_line_update` negative |
| #14 alias soundness / overflow flags | Fixed; AA-based check + `nsw`/`nuw` refusal |
| #15 index-expression loss | Fixed; `index_expression` in both frontends |
| #16 unknown vs empty trip count | Fixed; `-1`/`0`/positive convention |
| #17 multi-function overwrite | Fixed; module-scope emission both frontends, `function` recorded |
