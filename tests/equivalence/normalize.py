#!/usr/bin/env python3
"""Normalize LLVM- and MLIR-frontend contract JSON to a comparable form.

Frontends necessarily spell IR values differently (`%arg0` vs a source
identifier) and may attach producer-specific top-level metadata. For
equivalence we compare the semantic content: region kind, trip count,
index expression, obligations, evidence budgets and scheduling policy.
Input/output *names* are reduced to counts; everything else must match
exactly.
"""

import glob
import json
import sys


def load_regions(patterns):
    regions = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            try:
                with open(path) as handle:
                    document = json.load(handle)
            except FileNotFoundError:
                continue
            except json.JSONDecodeError as error:
                raise SystemExit(f"invalid JSON in {path}: {error}")
            if document.get("schemaVersion") == 2 and isinstance(
                document.get("regions"), list
            ):
                regions.extend(document["regions"])
            elif "region" in document:
                regions.append(document)
    return regions


def canonical_index_expression(body):
    expr = dict(body.get("index_expression") or {"kind": "unknown"})
    if expr.get("kind") != "unknown":
        # Producers necessarily spell the induction variable
        # differently; the canonical contract calls it "iv".
        expr["iv"] = "iv"
    return expr


def canonical_memory(memory, objects):
    # memory_classes entries name objects in frontend-specific
    # spelling (LLVM source names vs MLIR %argN). Both frontends emit
    # classes in argument order, so canonicalize by slot: the pairing
    # of class to position is compared, the spelling is not. Entries
    # for non-buffer scalar arguments (not in inputs/outputs) carry
    # no memory semantics and are dropped: the frontends differ on
    # whether an unused scalar parameter gets a class at all.
    if not isinstance(memory, dict):
        return memory
    out = dict(memory)
    classes = out.get("memory_classes")
    if isinstance(classes, list):
        kept = [
            entry
            for entry in classes
            if isinstance(entry, dict) and entry.get("object") in objects
        ]
        out["memory_classes"] = [
            {"slot": i, "class": entry.get("class")}
            for i, entry in enumerate(kept)
        ]
    return out


def canonical(region):
    body = region.get("region", {})
    requirements = region.get("requirements", {})
    dependence = requirements.get("dependence", {})
    return {
        "kind": body.get("kind"),
        "trip_count": body.get("trip_count"),
        "num_inputs": len(body.get("inputs") or []),
        "num_outputs": len(body.get("outputs") or []),
        "index_expression": canonical_index_expression(body),
        "semantic_requirements": sorted(
            region.get("semantic_requirements") or []
        ),
        "plan_requirements": sorted(region.get("plan_requirements") or []),
        "memory": canonical_memory(
            requirements.get("memory"),
            set(body.get("inputs") or []) | set(body.get("outputs") or []),
        ),
        "dependence": {
            "conflict_free": dependence.get("conflict_free"),
            "reduction": dependence.get("reduction"),
            "semantics": dependence.get("semantics"),
            "overflow": dependence.get(
                "overflow",
                {"no_signed_wrap": False, "no_unsigned_wrap": False},
            ),
        },
        "numerical": requirements.get("numerical"),
        "effects": requirements.get("effects"),
        "evidence": region.get("evidence"),
        "scheduling_policy": region.get("scheduling_policy"),
    }


def main():
    regions = [canonical(region) for region in load_regions(sys.argv[1:])]
    for index, region in enumerate(regions, start=1):
        region["region_id"] = index
    json.dump(regions, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
