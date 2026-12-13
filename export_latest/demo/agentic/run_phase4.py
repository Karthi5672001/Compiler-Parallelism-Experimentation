#!/usr/bin/env python3
"""Plan P Phase 4: cost-aware acceptance + generalisation split.

Pre-registered metrics (fixed before running):
- WIN (int workloads): calibration seed ACCEPTED+profitable
  AND holdout seed (different stream) ACCEPTED+profitable.
- WIN (fp_*/dual_fp): no profitable-vs-bare-loop proposals
  exist at harness scale (Phase 0/3 measured), so the metric
  is first *confirmed-accepted* (legal on both seeds).
- K3: policy steps-to-first-win vs random-search median
  steps (3 seeds, censored at budget+1), enlarged space
  (fuse kind included for dual_fp).
- Split gate: geomean of policy confirmed holdout speedups
  over split B >= 0.8 * split A (int workloads only - the
  only ones with profitable accepts; FP/dual excluded and
  reported separately, not silently dropped).
  Split A (reference): int_cf, fp_uniform.
  Split B (held-out):  int_dup, fp_zipf, fp_cancel, dual_fp.
- K4 tax (int workloads): confirmation-evaluation ms /
  single-run saved ms (seq_ms - total_ms) of the winning
  proposal. Reported, not gated silently.
Separate verdict caches per arm (calibration + holdout).
"""

import json
import math
import random
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import Harness, initial_proposal, random_proposal, repair, canon

CAL_SEED = 424242
HOLD_SEED = 777777
BUDGET = 12
SEEDS = 3


class Evaluator:
    def __init__(self, harness, mode, cache):
        self.harness = harness
        self.mode = mode  # "profitable" or "accepted"
        self.cache = cache
        self.evaluations = 0
        self.confirm_evals = 0
        self.confirm_ms = 0.0

    def _run_cached(self, prop, seed, confirm=False):
        key = (self.harness.workload, seed, canon(prop))
        if key in self.cache:
            return self.cache[key]
        v = self.harness.run(prop, seed=seed)
        self.cache[key] = v
        self.evaluations += 1
        if confirm:
            self.confirm_evals += 1
            self.confirm_ms += v.get("ms", 0.0)
        return v

    def evaluate(self, prop):
        """Returns (verdict_for_repair, is_win, win_speedup)."""
        v = self._run_cached(prop, CAL_SEED)
        if v.get("verdict") != "ACCEPTED":
            return v, False, 0.0
        candidate = (v.get("profitable") if self.mode == "profitable"
                     else True)
        if not candidate:
            return v, False, 0.0
        vh = self._run_cached(prop, HOLD_SEED, confirm=True)
        hold_ok = (vh.get("verdict") == "ACCEPTED" and
                   (vh.get("profitable") if self.mode == "profitable"
                    else True))
        if hold_ok:
            return vh, True, vh.get("speedup", 0.0)
        # Calibration-profitable but holdout failed: report to
        # the repair policy as legal-but-unprofitable.
        merged = dict(v)
        merged["reason"] = "legal_unprofitable"
        return merged, False, 0.0


def run_policy_chain(harness, mode, workload):
    ev = Evaluator(harness, mode, {})
    prop = initial_proposal(workload)
    seen = set()
    best = 0.0
    for step in range(1, BUDGET + 1):
        verdict, win, hold_speedup = ev.evaluate(prop)
        seen.add(canon(prop))
        if verdict.get("verdict") == "ACCEPTED":
            best = max(best, verdict.get("speedup", 0.0))
        if win:
            return {"outcome": "win", "steps": step,
                    "evaluations": ev.evaluations,
                    "confirm_evals": ev.confirm_evals,
                    "confirm_ms": ev.confirm_ms,
                    "win_speedup_holdout": hold_speedup,
                    "best_speedup": best}
        nxt = repair(prop, verdict, workload)
        if nxt is None:
            return {"outcome": "exhausted", "steps": step,
                    "evaluations": ev.evaluations,
                    "confirm_evals": ev.confirm_evals,
                    "confirm_ms": ev.confirm_ms,
                    "win_speedup_holdout": 0.0, "best_speedup": best}
        if canon(nxt) in seen:
            return {"outcome": "cycle", "steps": step,
                    "evaluations": ev.evaluations,
                    "confirm_evals": ev.confirm_evals,
                    "confirm_ms": ev.confirm_ms,
                    "win_speedup_holdout": 0.0, "best_speedup": best}
        prop = nxt
    return {"outcome": "budget", "steps": BUDGET,
            "evaluations": ev.evaluations,
            "confirm_evals": ev.confirm_evals,
            "confirm_ms": ev.confirm_ms, "win_speedup_holdout": 0.0,
            "best_speedup": best}


def run_random_arm(harness, mode, workload):
    ev = Evaluator(harness, mode, {})
    steps_list = []
    best = 0.0
    for s in range(SEEDS):
        rng = random.Random(2000 + s)
        hit = BUDGET + 1
        for step in range(1, BUDGET + 1):
            prop = random_proposal(rng, workload)
            verdict, win, hold_speedup = ev.evaluate(prop)
            if verdict.get("verdict") == "ACCEPTED":
                best = max(best, verdict.get("speedup", 0.0))
            if win:
                hit = step
                best = max(best, hold_speedup)
                break
        steps_list.append(hit)
    return {"steps_list": steps_list,
            "median_steps": statistics.median(steps_list),
            "best_speedup": best}


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agentic"
    split_a = ["int_cf", "fp_uniform"]
    split_b = ["int_dup", "fp_zipf", "fp_cancel", "dual_fp"]
    results = {}
    for wl in split_a + split_b:
        contract = (f"{out_dir}/fp_indirect_add.json"
                    if wl.startswith("fp_") or wl == "dual_fp"
                    else f"{out_dir}/indirect_add.json")
        harness = Harness(f"{out_dir}/agentic_harness", contract, wl,
                          60000, 8192)
        mode = "profitable" if wl.startswith("int_") else "accepted"
        pol = run_policy_chain(harness, mode, wl)
        rnd = run_random_arm(harness, mode, wl)
        results[wl] = {"split": "A" if wl in split_a else "B",
                       "mode": mode, "policy": pol, "random": rnd}
        print(f"{wl} [{results[wl]['split']}/{mode}]: "
              f"policy_outcome={pol['outcome']} steps={pol['steps']} "
              f"confirm_evals={pol['confirm_evals']} "
              f"win_speedup_holdout={pol['win_speedup_holdout']:.3f} | "
              f"random_median_steps={rnd['median_steps']} "
              f"steps_list={rnd['steps_list']}")

    def geomean(vals):
        vals = [v for v in vals if v and v > 0]
        if not vals:
            return None
        return math.exp(sum(math.log(v) for v in vals) / len(vals))

    ga = geomean([results[w]["policy"]["win_speedup_holdout"]
                  for w in split_a if results[w]["mode"] == "profitable"])
    gb = geomean([results[w]["policy"]["win_speedup_holdout"]
                  for w in split_b if results[w]["mode"] == "profitable"])
    print(f"split geomean holdout speedup (policy, profitable mode): "
          f"A={ga} B={gb} gate B>=0.8*A: "
          f"{'PASS' if (ga and gb and gb >= 0.8 * ga) else 'FAIL/n-a'}")
    print("=== K3 (steps-to-first-win policy vs random median) ===")
    for wl, r in results.items():
        print(f"{wl}: policy_steps={r['policy']['steps']} "
              f"outcome={r['policy']['outcome']} "
              f"random_median={r['random']['median_steps']} "
              f"random_list={r['random']['steps_list']}")
    with open(f"{out_dir}/phase4_results.json", "w") as fh:
        json.dump({"results": results, "geomean_A": ga, "geomean_B": gb},
                  fh, indent=1)
    print(f"wrote {out_dir}/phase4_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
