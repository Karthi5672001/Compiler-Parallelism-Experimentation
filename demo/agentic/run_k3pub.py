#!/usr/bin/env python3
"""Plan P K3 at publication scale: policy vs random.

Extends run_k3scale.py (20 seeds, budget 20) to 50 seeds and
budget 30 per workload, with fresh seed offsets (9100+s, disjoint
from the earlier run's 3100+s). Same streams, evaluator, harness
and win definitions as run_k3.py / run_k3scale.py (fresh
Evaluator per random chain). Reports, per workload:

  - policy outcome and steps-to-first-win (deterministic chain);
  - random steps-to-first-win list, median, bootstrap 95% CI
    (5000 resamples over seeds);
  - random win-rate within budget with Wilson 95% CI;
  - K3 verdict (policy steps < random median, as before) and
    K3-strong (policy steps <= random median CI lower bound).

Usage: run_k3pub.py OUT_DIR [workload ...]
"""

import json
import math
import random
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import Harness, initial_proposal, random_proposal, repair, canon
from run_k3 import Evaluator

BUDGET = 30
SEEDS = 50
SEED_BASE = 9100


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


def bootstrap_ci(values, reps=5000, seed=7):
    rng = random.Random(seed)
    meds = []
    for _ in range(reps):
        sample = [values[rng.randrange(len(values))]
                  for _ in range(len(values))]
        meds.append(statistics.median(sample))
    meds.sort()
    return meds[int(0.025 * reps)], meds[int(0.975 * reps)]


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agentic"
    workloads = sys.argv[2:] or ["int_dup", "int_cf", "fp_zipf",
                                 "fp_cancel", "dual_fp"]
    results = {}
    for wl in workloads:
        contract = (f"{out_dir}/fp_indirect_add.json"
                    if wl.startswith("fp_") or wl == "dual_fp"
                    else f"{out_dir}/indirect_add.json")
        n_wl = 400000 if wl.startswith("int_") else 60000
        harness = Harness(f"{out_dir}/agentic_harness", contract, wl,
                          n_wl, 8192)
        mode = "dual" if wl == "dual_fp" else (
            "accepted" if wl.startswith("fp_") else "profitable")
        pol = policy_chain(harness, mode, wl)
        steps_list = []
        for s in range(SEEDS):
            ev = Evaluator(harness, mode)
            rng = random.Random(SEED_BASE + s)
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
        wins = sum(1 for x in steps_list if x <= BUDGET)
        wlo, whi = wilson_ci(wins, SEEDS)
        pol_steps = pol["steps"] if pol["outcome"] == "win" else BUDGET + 1
        k3 = "PASS" if pol_steps < med else "FAIL"
        k3s = "PASS" if pol_steps <= lo else "FAIL"
        results[wl] = {"policy": pol, "policy_steps": pol_steps,
                       "random_steps_list": steps_list,
                       "random_median": med, "random_ci95": [lo, hi],
                       "random_win_rate": wins / SEEDS,
                       "random_win_rate_ci95": [wlo, whi],
                       "k3": k3, "k3_strong": k3s,
                       "budget": BUDGET, "seeds": SEEDS,
                       "seed_base": SEED_BASE}
        print(f"{wl}: policy={pol['outcome']}@{pol_steps} "
              f"random_median={med} CI95=[{lo},{hi}] "
              f"win_rate={wins}/{SEEDS} Wilson=[{wlo:.2f},{whi:.2f}] "
              f"K3={k3} K3strong={k3s}", flush=True)
    with open(f"{out_dir}/k3pub_results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"wrote {out_dir}/k3pub_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
