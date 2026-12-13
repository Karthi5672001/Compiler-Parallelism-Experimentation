#!/usr/bin/env python3
"""Plan P K3 re-test in the enlarged (Phase 3b) proposal space.

Arms: deterministic repair policy vs random search (5 seeds),
same budget (20 samples), separate caches per arm, confirmation
on an unseen-seed holdout stream required for a win.

Win definitions (fixed upfront):
- int workloads: calibration ACCEPTED+profitable AND holdout
  ACCEPTED+profitable.
- dual_fp: calibration ACCEPTED with fuse=true AND holdout
  ACCEPTED with fuse=true (structural fusion win; vs-seq
  profitability is not claimed for FP at harness scale).

Metric: samples-to-first-win (censored at budget+1), median
over random seeds vs the policy's single deterministic chain.
K3 (plan section 5): policy beats random search.
"""

import json
import random
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import Harness, initial_proposal, random_proposal, repair, canon

CAL = 424242
HOLD = 777777
BUDGET = 20
SEEDS = 5


class Evaluator:
    def __init__(self, harness, mode):
        self.harness = harness
        self.mode = mode
        self.cache = {}
        self.evaluations = 0
        self.confirm_evals = 0

    def _run(self, prop, seed, confirm=False):
        key = (self.harness.workload, seed, canon(prop))
        if key in self.cache:
            return self.cache[key]
        v = self.harness.run(prop, seed=seed)
        self.cache[key] = v
        self.evaluations += 1
        if confirm:
            self.confirm_evals += 1
        return v

    def _is_win(self, v):
        if v.get("verdict") != "ACCEPTED":
            return False
        if self.mode == "profitable":
            return bool(v.get("profitable"))
        if self.mode == "dual":
            return bool(v.get("fuse"))
        return True

    def evaluate(self, prop):
        v = self._run(prop, CAL)
        if not self._is_win(v):
            return v, False
        vh = self._run(prop, HOLD, confirm=True)
        if not self._is_win(vh):
            # One cache-bypassed retry on the SAME holdout stream
            # (fresh timing measurement, same data): single-run
            # timings on a contended host spike often enough to
            # matter (diagnosed in the Phase 4 int_dup chain).
            v2 = self.harness.run(prop, seed=HOLD)
            self.cache[(self.harness.workload, HOLD, canon(prop))] = v2
            self.evaluations += 1
            self.confirm_evals += 1
            if self._is_win(v2):
                vh = v2
        if self._is_win(vh):
            return vh, True
        merged = dict(v)
        merged["reason"] = "legal_unprofitable"
        return merged, False


def policy_chain(harness, mode, workload):
    ev = Evaluator(harness, mode)
    prop = initial_proposal(workload)
    seen = set()
    for step in range(1, BUDGET + 1):
        verdict, win = ev.evaluate(prop)
        seen.add(canon(prop))
        if win:
            return {"outcome": "win", "steps": step,
                    "confirm_evals": ev.confirm_evals}
        nxt = repair(prop, verdict, workload)
        if nxt is None:
            return {"outcome": "exhausted", "steps": step,
                    "confirm_evals": ev.confirm_evals}
        if canon(nxt) in seen:
            return {"outcome": "cycle", "steps": step,
                    "confirm_evals": ev.confirm_evals}
        prop = nxt
    return {"outcome": "budget", "steps": BUDGET,
            "confirm_evals": ev.confirm_evals}


def random_arm(harness, mode, workload):
    ev = Evaluator(harness, mode)
    steps_list = []
    for s in range(SEEDS):
        rng = random.Random(3100 + s)
        hit = BUDGET + 1
        for step in range(1, BUDGET + 1):
            prop = random_proposal(rng, workload)
            _, win = ev.evaluate(prop)
            if win:
                hit = step
                break
        steps_list.append(hit)
    return {"steps_list": steps_list,
            "median_steps": statistics.median(steps_list)}


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agentic"
    workloads = ["int_dup", "int_cf", "dual_fp"]
    results = {}
    for wl in workloads:
        contract = (f"{out_dir}/fp_indirect_add.json" if wl == "dual_fp"
                    else f"{out_dir}/indirect_add.json")
        harness = Harness(f"{out_dir}/agentic_harness", contract, wl,
                          60000, 8192)
        mode = "dual" if wl == "dual_fp" else "profitable"
        pol = policy_chain(harness, mode, wl)
        rnd = random_arm(harness, mode, wl)
        results[wl] = {"policy": pol, "random": rnd}
        print(f"{wl}: policy outcome={pol['outcome']} steps={pol['steps']} "
              f"confirm_evals={pol['confirm_evals']} | random median="
              f"{rnd['median_steps']} list={rnd['steps_list']}")
    print("=== K3 verdicts (policy steps < random median?) ===")
    for wl, r in results.items():
        pol_steps = r["policy"]["steps"] if r["policy"]["outcome"] == "win" \
            else BUDGET + 1
        print(f"{wl}: policy={pol_steps} random_median="
              f"{r['random']['median_steps']} "
              f"K3={'PASS' if pol_steps < r['random']['median_steps'] else 'FAIL'}")
    with open(f"{out_dir}/k3_results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"wrote {out_dir}/k3_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
