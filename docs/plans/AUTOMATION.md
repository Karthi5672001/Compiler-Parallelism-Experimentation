# Automation plan — leased execution with zero programmer input

Status: A0 done 2026-12-13; A1 implemented 2026-12-13 for
`indirect_update` regions (int + FP32; wavefront excluded).
Companion: `docs/COMPILER_ABI.md` §6 (annotation-only guarantee —
A1 changes this *only* behind an explicit build flag).

## Goal

Building with the driver (and eventually: just having the shim on
PATH — see installer work) produces binaries whose recognised
loops execute through the leased pipeline automatically: no
source annotations, no runtime API calls in user code. The
conventional loop remains in the binary as the fallback.

## A0 — runtime dispatcher (done)

`semantic-leases-v5_16/src/dispatcher.cpp`, declared in
`semantic_leases.hpp`:

- `sl_dispatch_region_int(contract_path, region, index, n, output,
  capacity, delta_array, fallback)` and `sl_dispatch_region_fp`
  (same shape, `float`), where `output` holds **initial** values.
- `contract_path == nullptr` loads regions from embedded `SEML`
  records (`read_embedded_requirements_records` + `parse_regions`).
- Commit discipline: execution runs on an internal copy of the
  live output range; copy-back only on success. Any failure
  before commit (parse error, OOB/negative index, rejected
  region, array-delta without a delta array, FP preflight
  failure, `SEMANTIC_LEASES_DISABLE=1`) runs the fallback on the
  caller's untouched buffers and returns false.
- FP path sets certified-plan tolerances post-load (1e-4 rel /
  4 ulps, the stage-6 tested values) and routes through
  `execute_region_fp`.
- Tests: `test_dispatcher` in stage-6 (success commit int+FP,
  OOB fallback untouched, disable-env fallback loop) — all green
  in `make gate`.

## A1 — outlining transform (designed, next increment)

Driver flag `--semantic-leases-automate` (default off; annotation-
only behaviour unchanged without it):

1. After recognition, for each recognised `indirect_update`
   region whose operands are all available at the loop preheader
   (index base, output base, delta base/constant/work-scale,
   trip count) and with no unknown calls or landing pads in the
   loop (existing recogniser predicates), outline the loop body
   into a fallback function with explicit parameters, preserving
   debug locations (`!dbg` cloned with the body).
2. Replace the loop with a call to the A0 dispatcher
   (region index/hash constants, fallback = outlined function).
   Contract sidecar/embedded emission unchanged.
3. Dispatcher-side size gate: below a trip-count threshold
   (default 8192, mirroring backend pool thresholds) go straight
   to fallback — the P4 prep/copy costs must not tax small loops.
4. Wavefront regions excluded in A1 (they need level-parallel
   execution of the original body, a different mechanism —
   separate design).

Implementation route: run the transform on mem2reg-canonicalised
IR (the current -O0 alloca form is hostile to outlining); reuse
LLVM's loop-outline utility where possible, else clone-and-rewrite
for the single-store RMW shape only. Gate: benefit demo rebuilt
with the flag and its `sl_run_workload` call removed must produce
identical results with leased modes visible under `SL_PROFILE`;
PIC `leased` modes then switch from explicit pipeline calls to
outlined kernels. Kill switches: `SEMANTIC_LEASES_DISABLE=1`
(runtime), `--semantic-leases-no-automate` (build).

## A1 detailed design (2026-12-13)

Key simplification found during planning: replay-model regions
(`indirect_update`, int and FP) need **no body outlining at all**.
The A0 dispatcher replays the contract semantics from the
index/delta streams — the original loop body is never cloned.
A1 therefore only inserts a *preheader dispatch + conditional
branch over the original loop*:

```
preheader:
  %ok = call i1 @sl_dispatch_region_int_by_hash(ptr null, ptr @hash,
          ptr %index_base, i64 %n, ptr %output_base, ptr %delta_or_null)
  br i1 %ok, label %exit, label %loop_header
```

On `true` the dispatcher has committed results and the loop is
skipped; on `false` the original loop executes untouched
(copy-commit discipline makes this safe). This also avoids any
dependence on LLVM loop-outlining utilities (checked 2026-12-13:
no public `outlineLoop` API in LLVM 18 headers — the clang OpenMP
outliner is internal CodeGen).

Work packages:

- **A1.1 Hash-keyed dispatcher lookup (0.5 d).** Add
  `sl_dispatch_region_{int,fp}_by_hash(hash, ...)`; embedded
  flatten + match `requirements_hash` (robust to record ordering
  and multi-TU linking, unlike positional region indices).
  Stage-6 tests alongside existing dispatcher tests.
- **A1.2 Operand extraction + eligibility (1 d).** Store loop
  preheader operands in `RegionInfo` during collection (index/
  output/delta base SSA values are alloca loads at -O0 — loaded
  once in the preheader, loop-invariant; trip count from the
  exiting comparison bound minus IV start). Transform eligibility
  (all must hold, else annotation-only as today): kind is
  `indirect_update`; not masked (v1); no unknown calls; no
  landing pads in loop; single exit block (`Loop::getExitBlock`);
  deltaKind ∈ {array, constant, work}; FP only when width == 32
  (`execute_region_fp` is float-only; f64 regions stay manual).
  Extract failures refuse the transform, never the region.
- **A1.3 Transform (1–2 d).** In `IndirectUpdateModulePass`, when
  env `INDIRECT_UPDATE_AUTOMATE=1` (set by driver flag
  `--semantic-leases-automate`, mirroring the existing
  `INDIRECT_UPDATE_REQUIREMENTS_OUT` env channel), insert the
  dispatch call + conditional branch per eligible region after
  dedup; return `PreservedAnalyses::none()` if anything changed.
  Dispatcher size gate inside the call (trip < 8192 ⇒ skip leased
  path inside dispatcher via fallback return — actually implement
  as: pass checks `n` against a threshold constant before the
  branch? No: keep threshold in dispatcher so the call is
  unconditional and cheap when disabled).
- **A1.4 Gates + acceptance (1 d).** Corpus: transformed IR
  contains the dispatch call + branch to exit for eligible
  cases, absence for masked/wavefront/unknown-call cases;
  default (flag off) suite byte-identical behaviour (all existing
  tests green). Acceptance demos: benefit demo rebuilt with
  `--semantic-leases-automate` and its `sl_run_workload` call
  removed → identical results, `SL_PROFILE` shows leased modes;
  PIC `leased` methods switch to outlined kernels (sim source
  unchanged apart from removing explicit pipeline calls).

Risks: alloca-form operand edge cases (mitigated by refuse-safe
eligibility), multiple-exit loops (refused), hash collisions
across TUs (64-bit FNV + function name in hash input — verify in
A1.1), debug-info drift (original loop retained verbatim, so
fallback paths keep exact locations; dispatcher frames are
runtime-library frames).

## Risks / open items

- Mid-run backend failures after `started` cannot roll back an
  in-place execution; the copy-commit design avoids this by
  construction (fallback sees untouched buffers) at the measured
  prep-copy cost.
- Windows PE embedded-record reading does not exist yet (ELF/
  Mach-O only); A1 on Windows needs PE section support or a
  sidecar fallback path derived from the executable path.
- Exceptions/unwinding inside a region: refused at outline time
  (landing-pad check), falling back to annotation-only emission.
