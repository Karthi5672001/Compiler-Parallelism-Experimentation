#!/usr/bin/env python3
"""Plan P Phase 1: reason-directed repair policy + random baseline.

The policy consumes harness verdicts (reason codes from
agentic_harness) and repairs the proposal deterministically:
  backend unavailable      -> fall back to cpu
  legacy/caller-deltas     -> add an fp_plan transform
  region rejected          -> relax tolerance x1000 (fp) / shrink window
  plan:<planner why>       -> enable stream budget, else relax tolerance
  executor not started     -> cycle mode cf -> atomic -> auto
  INVALID:*                -> clamp/drop the offending field
  legal-but-unprofitable   -> escalate window, then backend
Termination: profitable accept, repair exhaustion, a repeated
proposal (cycle), or budget. A verdict memoisation cache is
shared per workload across arms; cache hits do not consume
evaluation budget (that is the memoisation benefit, measured
separately as cache_hits).
"""

import copy
import json
import subprocess
import sys

ALLOWED_KINDS = {"fp_plan", "parallelise", "backend", "window"}


def canon(prop):
    return json.dumps(prop.get("transforms", []), sort_keys=True)


def find(prop, kind):
    for t in prop["transforms"]:
        if t.get("kind") == kind:
            return t
    return None


def repair(prop, verdict, workload=None):
    p = copy.deepcopy(prop)
    reason = verdict.get("reason", "") or ""
    v = verdict.get("verdict", "")
    fp = find(p, "fp_plan")

    if "backend_unavailable" in reason:
        be = find(p, "backend")
        if be is not None and be.get("prefer") != "cpu":
            be["prefer"] = "cpu"
            return p
        return None

    if "legacy_tree_ignores_caller_deltas" in reason:
        p["transforms"].append(
            {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0})
        return p

    if reason == "region_rejected":
        if fp is not None:
            rel = fp.get("rel_tol", 0.0)
            fp["rel_tol"] = min(max(rel * 1000.0, 1e-6) if rel > 0 else 1e-4,
                                1e-3)
            return p
        win = find(p, "window")
        if win is not None and win.get("size", 4096) > 256:
            win["size"] = max(256, win["size"] // 4)
            return p
        return None

    if reason.startswith("plan:"):
        if fp is not None and not fp.get("stream_budget", False):
            fp["stream_budget"] = True
            return p
        if fp is not None and fp.get("rel_tol", 0.0) < 1e-3:
            fp["rel_tol"] = min(fp.get("rel_tol", 1e-5) * 10.0, 1e-3)
            return p
        return None

    if reason == "executor_not_started":
        par = find(p, "parallelise")
        mode = par.get("mode", "auto") if par else "auto"
        nxt = {"cf": "atomic", "atomic": "auto", "staged": "auto"}.get(mode)
        if nxt is None:
            return None
        if par is None:
            p["transforms"].append({"kind": "parallelise", "mode": nxt})
        else:
            par["mode"] = nxt
        return p

    if v == "INVALID":
        if "fp_plan_bad_value" in reason:
            if fp is not None:
                fp["rel_tol"] = 1e-4
                fp["abs_ulps"] = 4.0
            return p
        if "unknown_transform_kind" in reason:
            p["transforms"] = [t for t in p["transforms"]
                               if t.get("kind") in ALLOWED_KINDS]
            if not p["transforms"]:
                p["transforms"] = [{"kind": "parallelise", "mode": "auto"}]
            return p
        if "window_bad_value" in reason:
            win = find(p, "window")
            if win is not None:
                win["size"] = 4096
            return p
        if "unknown_top_level_key" in reason:
            return {k: p[k] for k in
                    ("proposal_version", "target", "transforms", "rationale")
                    if k in p}
        return None

    if v == "ACCEPTED" and reason == "legal_unprofitable":
        # Phase 4: on dual-output workloads, structural fusion is
        # tried before knob escalation (one shared pipeline).
        if workload == "dual_fp" and find(p, "fuse") is None:
            p["transforms"].append({"kind": "fuse"})
            return p
        win = find(p, "window")
        size = win.get("size", 4096) if win else 4096
        # Cap at the harness contracts' evidence budget (4096);
        # escalating past it only earns region_rejected.
        if size < 4096:
            if win is None:
                p["transforms"].append({"kind": "window", "size": size * 4})
            else:
                win["size"] = size * 4
            return p
        be = find(p, "backend")
        if be is not None and be.get("prefer") == "cpu":
            be["prefer"] = "nvptx"
            return p
        return None

    return None


def initial_proposal(workload):
    if workload == "dual_fp":
        return {"proposal_version": 1, "target": {},
                "transforms": [
                    {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0},
                    {"kind": "parallelise", "mode": "auto"}],
                "rationale": "policy start: unfused certified"}
    if workload.startswith("fp_"):
        return {"proposal_version": 1, "target": {},
                "transforms": [
                    {"kind": "fp_plan", "rel_tol": 1e-12, "abs_ulps": 4.0,
                     "stream_budget": False},
                    {"kind": "backend", "prefer": "metal"},
                    {"kind": "parallelise", "mode": "auto"}],
                "rationale": "policy start: tight tol + unavailable backend"}
    if workload == "int_dup":
        return {"proposal_version": 1, "target": {},
                "transforms": [{"kind": "parallelise", "mode": "cf"}],
                "rationale": "policy start: cf on duplicate-heavy data"}
    return {"proposal_version": 1, "target": {},
            "transforms": [{"kind": "parallelise", "mode": "atomic"}],
            "rationale": "policy start: atomic on conflict-free data"}


def random_proposal(rng, workload):
    transforms = []
    if workload == "dual_fp":
        transforms.append({
            "kind": "fp_plan",
            "rel_tol": rng.choice([0.0, 1e-3, 1e-4, 1e-5, 1e-12]),
            "abs_ulps": 4.0,
            "stream_budget": rng.choice([False, True]),
        })
        if rng.random() < 0.5:
            transforms.append({"kind": "fuse"})
        transforms.append({"kind": "backend",
                           "prefer": rng.choice(["cpu", "nvptx", "metal"])})
        transforms.append({"kind": "window",
                           "size": rng.choice([1024, 4096, 65536])})
        return {"proposal_version": 1, "target": {}, "transforms": transforms,
                "rationale": "random baseline (k3 enlarged space)"}
    if workload.startswith("fp_"):
        transforms.append({
            "kind": "fp_plan",
            "rel_tol": rng.choice([0.0, 1e-3, 1e-4, 1e-5, 1e-6]),
            "abs_ulps": 4.0,
            "stream_budget": rng.choice([False, True]),
        })
        transforms.append({"kind": "backend",
                           "prefer": rng.choice(["cpu", "cpu", "nvptx"])})
        transforms.append({"kind": "window",
                           "size": rng.choice([1024, 4096, 65536])})
    else:
        transforms.append({"kind": "parallelise",
                           "mode": rng.choice(
                               ["auto", "cf", "atomic", "sequential"])})
        transforms.append({"kind": "window",
                           "size": rng.choice([256, 1024, 4096, 65536])})
        r = rng.random()
        if r < 0.2:
            transforms.append({"kind": "backend", "prefer": "nvptx"})
        elif r < 0.3:
            transforms.append({"kind": "backend", "prefer": "metal"})
    return {"proposal_version": 1, "target": {}, "transforms": transforms,
            "rationale": "random baseline"}


class Harness:
    def __init__(self, harness_bin, contract, workload, n, span):
        self.bin = harness_bin
        self.contract = contract
        self.workload = workload
        self.n = n
        self.span = span
        self.evaluations = 0

    def run(self, prop, seed=424242):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            ppath = os.path.join(td, "p.json")
            opath = os.path.join(td, "v.jsonl")
            with open(ppath, "w") as fh:
                json.dump([prop], fh)
            cmd = [self.bin, "--contract", self.contract,
                   "--proposals", ppath, "--out", opath,
                   "--workload", self.workload, "--n", str(self.n),
                   "--span", str(self.span), "--seed", str(seed)]
            subprocess.run(cmd, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)
            self.evaluations += 1
            with open(opath) as fh:
                return json.loads(fh.readline())
