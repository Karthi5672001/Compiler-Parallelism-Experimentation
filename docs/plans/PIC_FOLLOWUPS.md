# PIC follow-ups plan (2026-12-13)

**Status: F3 done 2026-12-13** (`--reuse` in pic_sim: pipeline
`RegionCache` + persistent leases with `expire_after_use=false`,
mirroring the experiments pattern. Measured freeze regime λ=10:
FP leased 570 ms reuse vs ~850 ms no-reuse (~30% gain); int reuse
neutral within host noise (medians ~105 ms both). Found and fixed
a runtime bug en route: `run_v5_pipeline_cached` hit path rejected
FP-relaxed regions on lease re-issue eligibility (hit/miss parity
broken) — now falls back sequentially like the miss path;
regression test `test_pipeline_cache_fp_hit` in stage6.
**Status: F2 done 2026-12-13** (digest-keyed FP plan cache in
`build_fp_segment_plan`: key = contract hash + window + index
witness digest + delta digest + initial-slice digest +
tolerances/work-scale/backend flags; FIFO cap 64; disable via
`SL_FP_PLAN_CACHE=0`. Measured in the freeze regime (identical
kernel per step): 850 ms vs 927 ms cache-off over 10 steps at
λ=10 — only ~8%, because per-window pipeline machinery, not plan
builds, dominates the FP leased cost. Cache is correctness-
transparent (stage-6 FP suites green). F3 (whole-pipeline cert
reuse) is the remaining lever for that gap.
**Status: F1 done 2026-12-13** (CIC-4 implemented in
`demo/pic_sim` as `--scheme cic4`; four-store probe
`compiler/tests/positive/pic_cic4.cpp` emits 4 regions after two
recogniser fixes — named-index alloca chase + dedup key by delta
base. Sweep: leased still loses at all scales, ~2.6–4× at λ≥10;
see README). F2/F3 remain scoped below.

Baseline: `demo/pic_sim/` (see its README for the first sweep).
Open questions it left: (1) does leased execution win anywhere at
realistic per-particle work? (2) can FP plan reuse across steps
remove the ~11× FP leased overhead?

## F1 — Cloud-in-cell (CIC) deposition variant

Real PIC codes split each particle's charge over the 4 nearest
grid cells (bilinear weights), so deposition does 4 scatters per
particle. Two forms to test:

- **Flat interleaved (primary):** binning writes interleaved
  `idx4[4p+k]` / `w4[4p+k]` arrays; one loop over `4P` iterations
  = one recognised region (same shape as today, 4× iterations).
- **Four-store loop (probe):** single loop with 4 stores to
  `rho[idx]`, `rho[idx+1]`, `rho[idx+G]`, `rho[idx+G+1]` with
  delta arrays w0..w3. First task: run the pass and record
  whether it emits 4 regions, 1 region, or refuses (corpus
  candidate either way — `compiler/tests/positive|negative/
  pic_cic4.cpp`).

Implementation: `--scheme cic1|cic4` in `pic_sim.cpp` (binning
computes base cell + bilinear weights; flat form reuses existing
leased/seq/atomic/priv paths on the 4× streams). Sweep λ×cluster
as before. Success criterion: a measured break-even statement —
either leased wins at some (λ, scheme) with numbers, or a
documented bound on per-iteration work needed (extrapolated from
CIC-4 vs CIC-1 deltas). Estimate 1–2 days.

## F2 — FP segment-plan reuse across steps

`execute_region_fp` rebuilds a certified segment plan per window
per call (`build_fp_segment_plan` at `execution.cpp` preflight);
the PIC sweep showed this dominating (~11× sequential at λ=10).

Design: bounded plan cache inside `execute_region_fp` keyed by
(requirements_hash, window_begin, window_end, witness_digest of
index slice, delta digest, digest of initial A slice) — the
digests make stale reuse impossible by construction (any input
change misses). Cache cap ~64 entries, FIFO eviction; validation
(`validate_fp_certification`) still runs per call (cheap relative
to plan build's sort/grouping). Sim side: `--freeze-index` flag
(bin once, deposit many steps) creates the reuse opportunity
that subcycling PIC codes have; measure leased-fp with/without
reuse and with/without freeze. Correctness gate: identical
tolerance checks vs sequential oracle with cache on (plan reuse
must not change results beyond the certified bound — assert
maxdiff still 0 at tested scales or within bound). Estimate
1–2 days. Risk: digest computation O(window) per lookup eats
part of the win — measure; if digest cost ≈ build cost at
window 4096, restrict caching to whole-region plans.

## F3 — Cross-step certificate reuse measurement (int)

`RegionCache` exists in the pipeline/experiments but the sim's
leased mode builds a fresh pipeline per step. Add a `--reuse`
variant mirroring the experiments' cache pattern (same
index/delta with `--freeze-index`), measuring evidence+validation
amortisation across steps. This quantifies the "certificate
reuse" term in the proposal's break-even equation. Estimate
1 day including README/PERFORMANCE updates.

## Sequencing

F1 (CIC-4) → F2 (FP plan reuse) → F3 (reuse measurement), each
landing with sweep numbers in `demo/pic_sim/README.md` and a
`PERFORMANCE_ANALYSIS.md` update. No runtime behaviour changes
except F2's cache (gated by digest keying; covered by stage-6
FP tests + sim oracle checks).
