#!/usr/bin/env python3
"""Plan P Phase 1 driver: policy chains vs random-search baseline.

Per workload: run the repair-policy chain from a deliberately
imperfect start, and R random-restart samples from the same
proposal space (seeded). Budget = unique harness evaluations.
Primary K3 metric: evaluations-to-first-profitable-accept
(censored at budget; FP workloads report evaluations-to-first-
accepted-certified instead, since no profitable FP proposal
exists at harness scale vs a bare-loop baseline).
Verdict memoisation cache is shared per workload across arms.
"""

import json
import random
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import Harness, initial_proposal, random_proposal, repair, canon


def run_chain(harness, cache, start, budget, stats):
    """Returns dict with outcome; stats counts cache hits."""
    prop = start
    seen = set()
    best = 0.0
    first_accept_eval = None
    for step in range(1, budget + 1):
        key = (harness.workload, canon(prop))
        if key in cache:
            verdict = cache[key]
            stats["cache_hits"] += 1
        else:
            verdict = harness.run(prop)
            cache[key] = verdict
            stats["evaluations"] += 1
        seen.add(key)
        if verdict.get("verdict") == "ACCEPTED":
            if first_accept_eval is None:
                first_accept_eval = stats["evaluations"]
            best = max(best, verdict.get("speedup", 0.0))
            if verdict.get("profitable"):
                return {"outcome": "profitable", "steps": step,
                        "evaluations": stats["evaluations"],
                        "first_accept_eval": first_accept_eval,
                        "best_speedup": best}
        nxt = repair(prop, verdict)
        if nxt is None:
            return {"outcome": "exhausted", "steps": step,
                    "evaluations": stats["evaluations"],
                    "first_accept_eval": first_accept_eval,
                    "best_speedup": best}
        if (harness.workload, canon(nxt)) in seen:
            return {"outcome": "cycle", "steps": step,
                    "evaluations": stats["evaluations"],
                    "first_accept_eval": first_accept_eval,
                    "best_speedup": best}
        prop = nxt
    return {"outcome": "budget", "steps": budget,
            "evaluations": stats["evaluations"],
            "first_accept_eval": first_accept_eval,
            "best_speedup": best}


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agentic"
    workloads = ["fp_zipf", "int_cf", "int_dup"]
    budget = 12
    seeds = 3
    n = 60000
    results = {}
    for wl in workloads:
        contract = (f"{out_dir}/fp_indirect_add.json" if wl.startswith("fp_")
                    else f"{out_dir}/indirect_add.json")
        harness = Harness(f"{out_dir}/agentic_harness", contract, wl, n, 8192)
        cache = {}

        stats = {"evaluations": 0, "cache_hits": 0}
        pol = run_chain(harness, cache, initial_proposal(wl), budget, stats)
        pol_res = {"outcome": pol["outcome"],
                   "steps_total": pol["steps"],
                   "evaluations_to_first_accept": pol["first_accept_eval"],
                   "evaluations_total": pol["evaluations"],
                   "best_speedup": round(pol["best_speedup"], 3)}

        rand_first_accept = []
        rand_profitable = []
        rand_best = 0.0
        # Random arm gets its OWN cache (no leakage from the
        # policy arm's evaluations).
        rand_cache = {}
        for s in range(seeds):
            rng = random.Random(1000 + s)
            rstats = {"evaluations": 0, "cache_hits": 0}
            # Random arm: independent samples, same budget; repair
            # disabled (pure random search).
            first_acc = None
            first_prof = None
            best = 0.0
            for step_i in range(1, budget + 1):
                prop = random_proposal(rng, wl)
                key = (wl, canon(prop))
                if key in rand_cache:
                    verdict = rand_cache[key]
                    rstats["cache_hits"] += 1
                else:
                    verdict = harness.run(prop)
                    rand_cache[key] = verdict
                    rstats["evaluations"] += 1
                if verdict.get("verdict") == "ACCEPTED":
                    if first_acc is None:
                        first_acc = step_i
                    best = max(best, verdict.get("speedup", 0.0))
                    if verdict.get("profitable") and first_prof is None:
                        first_prof = step_i
            # Censor at budget+1 for median computation.
            rand_first_accept.append(
                first_acc if first_acc is not None else budget + 1)
            rand_profitable.append(
                first_prof if first_prof is not None else budget + 1)
            rand_best = max(rand_best, best)
        results[wl] = {
            "policy": pol_res,
            "policy_outcome": pol["outcome"],
            "random_steps_first_accept": rand_first_accept,
            "random_steps_first_profitable": rand_profitable,
            "random_median_first_accept": statistics.median(
                rand_first_accept),
            "random_median_first_profitable": statistics.median(
                rand_profitable),
            "random_best_speedup": round(rand_best, 3),
            "cache_size": len(cache),
        }
        print(f"{wl}: policy={results[wl]['policy']} "
              f"outcome={pol['outcome']} "
              f"random_first_accept={rand_first_accept} "
              f"random_first_profitable={rand_profitable} "
              f"cache={len(cache)}")
    # K3 verdicts per workload (primary metric: samples/steps to
    # first profitable accept; FP has no profitable proposals at
    # harness scale, so first-accept is reported there).
    print("=== K3 (steps-to-first-win: policy vs random median) ===")
    for wl, r in results.items():
        pol = r["policy"]
        print(f"{wl}: policy_steps={pol['steps_total']} "
              f"policy_outcome={r['policy_outcome']} "
              f"random_steps_first_accept={r['random_steps_first_accept']} "
              f"random_steps_first_profitable="
              f"{r['random_steps_first_profitable']}")
    with open(f"{out_dir}/phase1_results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"wrote {out_dir}/phase1_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
