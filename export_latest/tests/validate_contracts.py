#!/usr/bin/env python3
"""Structural validator for the canonical semantic-leases contract.

This deliberately mirrors schema/semantic_requirements.schema.json
without requiring the optional `jsonschema` package. It rejects unknown
keys, so a frontend cannot silently add an unversioned field.
"""

import json
import re
import sys

HASH_RE = re.compile(r"^[0-9a-f]{16}$")

TOP_KEYS = {
    "schemaVersion",
    "producer",
    "regions",
    "region_id",
    "requirements_hash",
    "region",
    "requirements",
    "semantic_requirements",
    "plan_requirements",
    "evidence",
    "scheduling_policy",
}

ENTRY_KEYS = {
    "region_id",
    "requirements_hash",
    "region",
    "requirements",
    "semantic_requirements",
    "plan_requirements",
    "evidence",
    "scheduling_policy",
}

REGION_KEYS = {
    "kind",
    "function",
    "inputs",
    "outputs",
    "trip_count",
    "index_expression",
}

INDEX_KEYS = {"kind", "iv", "form", "scale", "offset"}

REQUIREMENT_KEYS = {"memory", "dependence", "numerical", "effects"}
MEMORY_KEYS = {"bounds", "access_mode", "index_output_alias", "memory_classes"}
DEPENDENCE_KEYS = {"conflict_free", "reduction", "semantics", "overflow",
                   "delta", "value_width_bits", "saturating", "masked",
                   "density", "wavefront",
                   "row_stride_elems", "index_base_offset_elems",
                   "output_base_offset_elems"}
NUMERICAL_KEYS = {"mode", "error_tolerance_rel", "error_tolerance_abs_ulps",
                  "deterministic_cross_device", "fp_error_stream_budget"}
OVERFLOW_KEYS = {"no_signed_wrap", "no_unsigned_wrap"}
EVIDENCE_KEYS = {"window_size", "max_inspected_elements", "max_certificate_bytes"}
POLICY_KEYS = {"minimum_parallel_iterations", "fallback"}

SEMANTIC_TOKENS = {
    "preserve_integer_modular_addition",
    "preserve_observable_memory_behaviour",
}
PLAN_TOKENS = {
    "indices_in_bounds",
    "distinct_write_indices",
    "index_output_disjoint",
}


class ValidationError(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise ValidationError(message)


def check_keys(obj, allowed, where):
    expect(isinstance(obj, dict), f"{where}: expected object")
    extra = set(obj) - allowed
    expect(not extra, f"{where}: unknown keys {sorted(extra)}")


def check_int(value, where):
    expect(isinstance(value, int) and not isinstance(value, bool),
           f"{where}: expected integer")


def check_string(value, where):
    expect(isinstance(value, str), f"{where}: expected string")


def check_region(region, where):
    check_keys(region, REGION_KEYS, where)
    expect(region.get("kind") == "indirect_update", f"{where}.kind")
    check_string(region["function"], f"{where}.function")
    for field in ("inputs", "outputs"):
        expect(isinstance(region[field], list), f"{where}.{field}: expected list")
        for i, item in enumerate(region[field]):
            expect(isinstance(item, str), f"{where}.{field}[{i}]: expected string")
    check_int(region["trip_count"], f"{where}.trip_count")
    expect(region["trip_count"] >= -1, f"{where}.trip_count: must be >= -1")

    expr = region["index_expression"]
    check_keys(expr, INDEX_KEYS, f"{where}.index_expression")
    expect(expr.get("kind") in {"offset", "scaled", "affine", "unknown"},
           f"{where}.index_expression.kind")
    for field in ("scale", "offset"):
        if field in expr:
            check_int(expr[field], f"{where}.index_expression.{field}")
    if expr["kind"] != "unknown":
        check_string(expr.get("iv"), f"{where}.index_expression.iv")
        check_string(expr.get("form"), f"{where}.index_expression.form")


def check_requirements(req, where):
    check_keys(req, REQUIREMENT_KEYS, where)
    memory = req["memory"]
    check_keys(memory, MEMORY_KEYS, f"{where}.memory")
    expect(memory.get("bounds") == "required", f"{where}.memory.bounds")
    expect(memory.get("access_mode") == "read_write", f"{where}.memory.access_mode")
    expect(memory.get("index_output_alias") in {"proved_disjoint", "required"},
           f"{where}.memory.index_output_alias")
    if "memory_classes" in memory:
        classes = memory["memory_classes"]
        expect(isinstance(classes, list), f"{where}.memory.memory_classes")
        for entry in classes:
            check_keys(entry, {"object", "class"},
                       f"{where}.memory.memory_classes[]")
            check_string(entry.get("object"),
                         f"{where}.memory.memory_classes[].object")
            check_string(entry.get("class"),
                         f"{where}.memory.memory_classes[].class")

    dep = req["dependence"]
    check_keys(dep, DEPENDENCE_KEYS, f"{where}.dependence")
    expect(dep.get("conflict_free") in {"preferred", "required"},
           f"{where}.dependence.conflict_free")
    expect(dep.get("reduction") == "addition", f"{where}.dependence.reduction")
    expect(dep.get("semantics") == "integer_modular", f"{where}.dependence.semantics")
    for field in ("row_stride_elems", "index_base_offset_elems",
                  "output_base_offset_elems"):
        if field in dep:
            check_int(dep[field], f"{where}.dependence.{field}")
            expect(dep[field] >= 0,
                   f"{where}.dependence.{field}: must be >= 0")
    overflow = dep["overflow"]
    check_keys(overflow, OVERFLOW_KEYS, f"{where}.dependence.overflow")
    for field in OVERFLOW_KEYS:
        expect(isinstance(overflow[field], bool),
               f"{where}.dependence.overflow.{field}: expected bool")
    if "delta" in dep:
        delta = dep["delta"]
        check_keys(delta, {"kind", "constant"}, f"{where}.dependence.delta")
        check_string(delta.get("kind"), f"{where}.dependence.delta.kind")
        if "constant" in delta:
            check_int(delta["constant"], f"{where}.dependence.delta.constant")
    if "value_width_bits" in dep:
        check_int(dep["value_width_bits"], f"{where}.dependence.value_width_bits")
        expect(dep["value_width_bits"] > 0,
               f"{where}.dependence.value_width_bits: must be > 0")
    for field in ("saturating", "masked"):
        if field in dep:
            expect(isinstance(dep[field], bool),
                   f"{where}.dependence.{field}: expected bool")
    if "density" in dep:
        density = dep["density"]
        check_keys(density, {"requested", "theta"}, f"{where}.dependence.density")
        expect(isinstance(density.get("requested"), bool),
               f"{where}.dependence.density.requested: expected bool")
    if "wavefront" in dep:
        wave = dep["wavefront"]
        check_keys(wave, {"requested", "width", "min_distance"},
                   f"{where}.dependence.wavefront")
        expect(isinstance(wave.get("requested"), bool),
               f"{where}.dependence.wavefront.requested: expected bool")

    numerical = req["numerical"]
    check_keys(numerical, NUMERICAL_KEYS, f"{where}.numerical")
    for field in ("error_tolerance_rel", "error_tolerance_abs_ulps"):
        if field in numerical:
            val = numerical[field]
            expect(isinstance(val, (int, float)) and not isinstance(val, bool),
                   f"{where}.numerical.{field}: expected number")
            expect(val >= 0, f"{where}.numerical.{field}: must be >= 0")
    for field in ("deterministic_cross_device", "fp_error_stream_budget"):
        if field in numerical:
            expect(isinstance(numerical[field], bool),
                   f"{where}.numerical.{field}: expected bool")
    expect(numerical.get("mode") == "strict", f"{where}.numerical.mode")

    effects = req["effects"]
    check_keys(effects, {"unknown_calls"}, f"{where}.effects")
    expect(isinstance(effects["unknown_calls"], bool),
           f"{where}.effects.unknown_calls: expected bool")


def check_token_list(value, allowed, where):
    expect(isinstance(value, list), f"{where}: expected list")
    for token in value:
        expect(token in allowed, f"{where}: unknown token {token!r}")


def check_entry(entry, where):
    check_keys(entry, ENTRY_KEYS, where)
    check_int(entry["region_id"], f"{where}.region_id")
    expect(entry["region_id"] >= 1, f"{where}.region_id: must be >= 1")
    expect(HASH_RE.match(entry["requirements_hash"]) is not None,
           f"{where}.requirements_hash: expected 16 lowercase hex chars")
    check_region(entry["region"], f"{where}.region")
    check_requirements(entry["requirements"], f"{where}.requirements")
    if "semantic_requirements" in entry:
        check_token_list(entry["semantic_requirements"], SEMANTIC_TOKENS,
                         f"{where}.semantic_requirements")
    if "plan_requirements" in entry:
        check_token_list(entry["plan_requirements"], PLAN_TOKENS,
                         f"{where}.plan_requirements")

    evidence = entry["evidence"]
    check_keys(evidence, EVIDENCE_KEYS, f"{where}.evidence")
    for field in EVIDENCE_KEYS:
        check_int(evidence[field], f"{where}.evidence.{field}")
        expect(evidence[field] >= 1, f"{where}.evidence.{field}: must be positive")

    policy = entry["scheduling_policy"]
    check_keys(policy, POLICY_KEYS, f"{where}.scheduling_policy")
    check_int(policy["minimum_parallel_iterations"],
              f"{where}.scheduling_policy.minimum_parallel_iterations")
    expect(policy.get("fallback") == "sequential",
           f"{where}.scheduling_policy.fallback")


def validate(document, where="contract"):
    check_keys(document, TOP_KEYS, where)
    expect(document.get("schemaVersion") == 2, f"{where}.schemaVersion")
    expect(document.get("producer") in {"llvm", "mlir"}, f"{where}.producer")
    regions = document.get("regions")
    expect(isinstance(regions, list), f"{where}.regions: expected list")

    ids = []
    for i, entry in enumerate(regions):
        check_entry(entry, f"{where}.regions[{i}]")
        ids.append(entry["region_id"])
    expect(len(ids) == len(set(ids)), f"{where}.regions: duplicate region_id")
    # requirements_hash is a fingerprint of the semantic fields, not a
    # unique key: two identical regions in one module may share it.

    # The legacy top-level view must describe the first region.
    if regions:
        first = regions[0]
        for field in ("region_id", "requirements_hash", "region",
                      "requirements", "evidence", "scheduling_policy"):
            if field in document:
                expect(document[field] == first[field],
                       f"{where}: top-level {field} does not match regions[0]")
    else:
        for field in ("region_id", "requirements_hash", "region", "requirements",
                      "evidence", "scheduling_policy"):
            expect(field not in document,
                   f"{where}: empty contract has top-level {field}")


def main(paths):
    if not paths:
        raise SystemExit("usage: validate_contracts.py FILE...")
    for path in paths:
        try:
            with open(path) as handle:
                document = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"{path}: {error}")
        try:
            validate(document, path)
        except ValidationError as error:
            raise SystemExit(f"FAIL: {error}")
        print(f"VALID: {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
