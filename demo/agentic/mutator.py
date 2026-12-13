#!/usr/bin/env python3
"""Plan P Phase 0 scripted mutator: proposal grids per workload.

Deterministic (no LLM): enumerates transform parameter grids
plus adversarial proposals (impossible tolerances, unknown
kinds/keys, unavailable backends) whose expected verdicts are
refutation/invalid. Output: one JSON array of proposals per
workload, consumed by agentic_harness.
"""

import json
import sys


def base(transforms, rationale=""):
    return {
        "proposal_version": 1,
        "target": {},
        "transforms": transforms,
        "rationale": rationale,
    }


def fp_proposals():
    out = []
    out.append(base([{"kind": "parallelise", "mode": "auto"}], "legacy baseline"))
    for rel in (1e-3, 1e-4, 1e-5):
        for stream in (False, True):
            out.append(base([
                {"kind": "fp_plan", "rel_tol": rel, "abs_ulps": 4.0,
                 "stream_budget": stream},
                {"kind": "parallelise", "mode": "auto"},
            ], f"tol={rel} stream={stream}"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0},
        {"kind": "backend", "prefer": "nvptx"},
        {"kind": "parallelise", "mode": "auto"},
    ], "nvptx backend"))
    for w in (1024, 65536):
        out.append(base([
            {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0},
            {"kind": "window", "size": w},
        ], f"window={w}"))
    # Adversarial / edge proposals.
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-12, "abs_ulps": 4.0},
    ], "adversarial: unmeetable tolerance"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": -1.0, "abs_ulps": 4.0},
    ], "adversarial: negative tolerance (INVALID)"))
    out.append(base([
        {"kind": "tile_order", "x": 2},
    ], "adversarial: unknown kind (INVALID)"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0},
        {"kind": "backend", "prefer": "metal"},
    ], "metal backend (unavailable off-macOS)"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-5, "abs_ulps": 4.0,
         "stream_budget": True},
        {"kind": "backend", "prefer": "nvptx"},
        {"kind": "window", "size": 65536},
    ], "tight tol + stream + nvptx + large window"))
    return out


def int_proposals():
    out = []
    out.append(base([{"kind": "parallelise", "mode": "auto"}], "auto baseline"))
    for w in (256, 4096, 65536):
        out.append(base([
            {"kind": "parallelise", "mode": "auto"},
            {"kind": "window", "size": w},
        ], f"window={w}"))
    for mode in ("cf", "atomic", "sequential"):
        out.append(base([
            {"kind": "parallelise", "mode": mode},
        ], f"explicit mode={mode}"))
    out.append(base([
        {"kind": "parallelise", "mode": "auto"},
        {"kind": "backend", "prefer": "nvptx"},
    ], "nvptx backend"))
    # Adversarial: unknown top-level key (INVALID).
    bad = base([{"kind": "parallelise", "mode": "auto"}], "adversarial key")
    bad["bogus"] = 1
    out.append(bad)
    out.append(base([
        {"kind": "window", "size": 0},
    ], "adversarial: zero window (INVALID)"))
    return out


def dual_proposals():
    out = []
    out.append(base([{"kind": "parallelise", "mode": "auto"}], "legacy (refuted)"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0},
    ], "unfused cpu"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0},
        {"kind": "fuse"},
    ], "fused cpu (one pipeline)"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0,
         "stream_budget": True},
        {"kind": "fuse"},
    ], "fused cpu + stream"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0},
        {"kind": "backend", "prefer": "nvptx"},
    ], "unfused nvptx"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-4, "abs_ulps": 4.0},
        {"kind": "fuse"},
        {"kind": "backend", "prefer": "nvptx"},
    ], "fused nvptx"))
    out.append(base([
        {"kind": "fp_plan", "rel_tol": 1e-12, "abs_ulps": 4.0},
        {"kind": "fuse"},
    ], "adversarial: fused unmeetable tolerance"))
    return out


def main():
    workloads = ["fp_uniform", "fp_zipf", "fp_cancel", "int_cf", "int_dup",
                 "dual_fp"]
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agentic"
    import os
    os.makedirs(out_dir, exist_ok=True)
    for wl in workloads:
        if wl == "dual_fp":
            props = dual_proposals()
        elif wl.startswith("fp_"):
            props = fp_proposals()
        else:
            props = int_proposals()
        path = os.path.join(out_dir, f"{wl}.json")
        with open(path, "w") as fh:
            json.dump(props, fh, indent=1)
        print(f"{wl}: {len(props)} proposals -> {path}")


if __name__ == "__main__":
    main()
