#!/usr/bin/env python3
"""Plan P Phase 2 smoke: first-proposer-LLM proposals.

Authored by the session agent (LLM proposer) from the Phase 0/1
verdict history, one shot per workload, no repair loop. The
protocol is agent-agnostic: any LLM emits the same JSON.
Rationale strings record the reasoning the verdicts imply.
"""

import json
import os
import sys


PROPOSALS = {
    # Phase 0: tol 1e-4/stream accepted certified; window 65536
    # no better than 4096. Phase 1: tol ladder repaired to an
    # accept in 2 evaluations. LLM pick: stream on, mid window.
    "fp_zipf": [{
        "kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0,
        "stream_budget": True,
    }, {"kind": "backend", "prefer": "cpu"},
        {"kind": "window", "size": 4096},
        {"kind": "parallelise", "mode": "auto"}],
    # fp_cancel is the stream-budget showcase pattern (benign
    # windows bank credit for cancelling ones): stream on.
    # NOTE (round 2): window must respect the contract evidence
    # budget (4096); round-1 picks of 8192/16384 were refuted
    # at the pipeline gate (region_rejected).
    "fp_cancel": [{
        "kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0,
        "stream_budget": True,
    }, {"kind": "backend", "prefer": "cpu"},
        {"kind": "window", "size": 4096},
        {"kind": "parallelise", "mode": "auto"}],
    # Phase 0/1: cf refuted on duplicates, atomic accepted 6.3x.
    "int_dup": [{
        "kind": "parallelise", "mode": "atomic",
    }, {"kind": "window", "size": 4096}],
    # Phase 0/1: cf accepted 1.5x on conflict-free data.
    "int_cf": [{
        "kind": "parallelise", "mode": "cf",
    }, {"kind": "window", "size": 4096}],
}


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agentic"
    os.makedirs(out_dir, exist_ok=True)
    for wl, transforms in PROPOSALS.items():
        prop = {"proposal_version": 1, "target": {"workload": wl},
                "transforms": transforms,
                "rationale": "LLM phase2 smoke (session agent), "
                             "one-shot from phase0/1 verdicts"}
        path = os.path.join(out_dir, f"llm_{wl}.json")
        with open(path, "w") as fh:
            json.dump([prop], fh, indent=1)
        print(f"{wl}: -> {path}")


if __name__ == "__main__":
    main()
