#!/usr/bin/env python3
"""Plan P K3 at scale: policy vs random over many seeds.

20 random seeds per workload (vs 5 in run_k3), budget 20
samples, confirmation-holdout wins (same definitions as
run_k3.py). Reports median steps-to-first-win with a
bootstrap 95% CI (2000 resamples over seeds). Policy is a
single deterministic chain per workload.

Usage: run_k3scale.py OUT_DIR [workload ...]
"""

import json
import random
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import Harness, initial_proposal, random_proposal, repair, canon
from run_k3 import Evaluator

BUDGET = 20
SEEDS = 20


def policy_chain(harness, mode, workload):
    ev = Evaluator(harness, mode)
    prop = initial_proposal(workload)
    seen = set()
    for step in range(1, BUDGET + 1):
        verdict, win = ev.evaluate(prop)
        seen.add(canon(prop))
        if win:
            return {"outcome": "win", "steps": step}
        nxt = repair(prop, verdict, workload)
        if nxt is None:
            return {"outcome": "exhausted", "steps": step}
        if canon(nxt) in seen:
            return {"outcome": "cycle", "steps": step}
        prop = nxt
    return {"outcome": "budget", "steps": BUDGET}


def bootstrap_ci(values, reps=2000, seed=7):
    rng = random.Random(seed)
    meds = []
    for _ in range(reps):
        sample = [values[rng.randrange(len(values))]
                  for _ in range(len(values))]
        meds.append(statistics.median(sample))
    meds.sort()
    return meds[int(0.025 * reps)], meds[int(0.975 * reps)]


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agentic"
    workloads = sys.argv[2:] or ["int_dup", "int_cf", "fp_zipf",
                                 "fp_cancel", "dual_fp"]
    results = {}
    for wl in workloads:
        contract = (f"{out_dir}/fp_indirect_add.json"
                    if wl.startswith("fp_") or wl == "dual_fp"
                    else f"{out_dir}/indirect_add.json")
        # Larger n for int workloads: profitability confirmations
        # at n=60000 execute in ~0.1ms and flip on host noise.
        n_wl = 400000 if wl.startswith("int_") else 60000
        harness = Harness(f"{out_dir}/agentic_harness", contract, wl,
                          n_wl, 8192)
        mode = "dual" if wl == "dual_fp" else (
            "accepted" if wl.startswith("fp_") else "profitable")
        pol = policy_chain(harness, mode, wl)
        steps_list = []
        for s in range(SEEDS):
            ev = Evaluator(harness, mode)
            rng = random.Random(3100 + s)
            hit = BUDGET + 1
            for step in range(1, BUDGET + 1):
                prop = random_proposal(rng, wl)
                _, win = ev.evaluate(prop)
                if win:
                    hit = step
                    break
            steps_list.append(hit)
        med = statistics.median(steps_list)
        lo, hi = bootstrap_ci(steps_list)
        pol_steps = pol["steps"] if pol["outcome"] == "win" else BUDGET + 1
        verdict = ("PASS" if pol_steps < med else "FAIL")
        results[wl] = {"policy": pol, "policy_steps": pol_steps,
                       "random_steps_list": steps_list,
                       "random_median": med, "random_ci95": [lo, hi],
                       "k3": verdict}
        print(f"{wl}: policy={pol['outcome']}@{pol_steps} "
              f"random_median={med} CI95=[{lo},{hi}] K3={verdict}")
    with open(f"{out_dir}/k3scale_results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"wrote {out_dir}/k3scale_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
