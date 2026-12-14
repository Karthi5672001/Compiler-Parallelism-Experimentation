#!/usr/bin/env python3
"""Plan P LLM arm, repeated chains (publication scale-up).

Wraps run_llm_arm.py: runs N independent chains per workload
(fresh archived session per chain, as before) and merges the
per-chain results into llm_arm_rep_results.json with summary
statistics (win rate, median rounds-to-win). The single-chain
driver and protocol are unchanged.

Usage: run_llm_arm_rep.py [--chains N] [--rounds R]
                           [--workloads a,b,c] [--model M]
                           [--out DIR]
"""

import json
import os
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_llm_arm


def main():
    chains = 3
    rounds = 4
    workloads = "int_dup,int_cf,dual_fp"
    model = run_llm_arm.DEFAULT_MODEL
    out_dir = "/tmp/agentic"
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--chains" and i + 1 < len(args):
            chains = int(args[i + 1]); i += 2
        elif args[i] == "--rounds" and i + 1 < len(args):
            rounds = int(args[i + 1]); i += 2
        elif args[i] == "--workloads" and i + 1 < len(args):
            workloads = args[i + 1]; i += 2
        elif args[i] == "--model" and i + 1 < len(args):
            model = args[i + 1]; i += 2
        elif args[i] == "--out" and i + 1 < len(args):
            out_dir = args[i + 1]; i += 2
        else:
            i += 1

    merged = {}
    for c in range(chains):
        sys.argv = ["run_llm_arm.py", "--model", model,
                    "--workloads", workloads, "--rounds", str(rounds),
                    "--out", out_dir]
        rc = run_llm_arm.main()
        if rc != 0:
            print(f"chain {c}: driver rc={rc}")
        with open(f"{out_dir}/llm_arm_results.json") as fh:
            part = json.load(fh)
        for wl, res in part.items():
            merged[f"{wl}#{c}"] = res
        print(f"chain {c} done", flush=True)

    summary = {}
    for wl in workloads.split(","):
        chain_results = [v for k, v in merged.items()
                         if k.startswith(wl + "#")]
        wins = [r for r in chain_results if r["outcome"] == "win"]
        win_rounds = sorted(r["rounds"] for r in wins)
        summary[wl] = {
            "chains": len(chain_results),
            "wins": len(wins),
            "win_rate": (len(wins) / len(chain_results)
                         if chain_results else 0.0),
            "median_rounds_to_win": (statistics.median(win_rounds)
                                     if win_rounds else None),
            "win_rounds": win_rounds,
        }
        print(f"{wl}: wins={len(wins)}/{len(chain_results)} "
              f"rounds_to_win={win_rounds}")

    out = {"model": model, "chains_requested": chains,
           "rounds_cap": rounds, "summary": summary,
           "chains": merged}
    with open(f"{out_dir}/llm_arm_rep_results.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {out_dir}/llm_arm_rep_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
