#!/usr/bin/env python3
"""Differential fuzz for the LLVM and MLIR semantic-lease frontends.

Generates matching C++/MLIR inputs with randomized affine index
subscripts (`scale * i + offset`) and random constant or dynamic trip
counts, runs both frontends, and requires the normalized contracts to
be identical. This extends the fixed equivalence pairs in this
directory (FIX_PLAN stage 3.3).
"""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

from normalize import canonical


CPP_TEMPLATE = """\
#include <cstddef>
#include <cstdint>

extern "C" void fuzz_case(const int *index, std::uint64_t *A,
                          long long {bound}) {{
  for (long long i = 0; i < {limit}; ++i) {{
    A[static_cast<std::size_t>(index[{subscript}])] += 1;
  }}
}}
"""

MLIR_TEMPLATE = """\
func.func @fuzz_case(%index: memref<65536xi32>, %A: memref<65536xi64>{extra_arg}) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %limit_c = arith.constant {limit} : index
  %scale_c = arith.constant {scale} : index
  %offset_c = arith.constant {offset} : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %{upper} step %c1 {{
    %t = arith.muli %i, %scale_c : index
    %subscript = arith.addi %t, %offset_c : index
    %idx = memref.load %index[%subscript] : memref<65536xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<65536xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<65536xi64>
  }}
  return
}}
"""


def run(command, env=None):
    result = subprocess.run(
        command, capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stderr}"
        )
    return result


def load_contract(paths):
    regions = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as handle:
            document = json.load(handle)
        if document.get("schemaVersion") == 2 and isinstance(
            document.get("regions"), list
        ):
            regions.extend(document["regions"])
        elif "region" in document:
            regions.append(document)
    return regions


def canonical_regions(regions):
    normalized = [canonical(region) for region in regions]
    for index, region in enumerate(normalized, start=1):
        region["region_id"] = index
    return normalized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llvm-bin", required=True)
    parser.add_argument("--clangxx", default="",
                        help="clang++ path (default: LLVM_BIN/clang++)")
    parser.add_argument("--opt", default="",
                        help="opt path (default: LLVM_BIN/opt)")
    parser.add_argument("--plugin", required=True)
    parser.add_argument("--mlir-opt", required=True)
    parser.add_argument("--cases", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if not args.clangxx:
        args.clangxx = os.path.join(args.llvm_bin, "clang++")
    if not args.opt:
        args.opt = os.path.join(args.llvm_bin, "opt")

    rng = random.Random(args.seed)
    failures = 0
    work = tempfile.mkdtemp(prefix="semantic-leases-fuzz-")

    for case in range(1, args.cases + 1):
        scale = rng.randint(1, 4)
        offset = rng.randint(0, 3)
        dynamic = rng.random() < 0.35
        limit = rng.choice([1, 7, 64, 1024, 2048, 4096, 5000])

        if dynamic:
            cpp = CPP_TEMPLATE.format(
                bound="n",
                limit="n",
                subscript=f"{scale} * i + {offset}",
            )
            mlir = MLIR_TEMPLATE.format(
                extra_arg=", %n: index",
                upper="n",
                limit=limit,
                scale=scale,
                offset=offset,
            )
        else:
            cpp = CPP_TEMPLATE.format(
                bound="n",
                limit=str(limit),
                subscript=f"{scale} * i + {offset}",
            )
            mlir = MLIR_TEMPLATE.format(
                extra_arg="",
                upper="limit_c",
                limit=limit,
                scale=scale,
                offset=offset,
            )

        cpp_path = os.path.join(work, f"case{case}.cpp")
        mlir_path = os.path.join(work, f"case{case}.mlir")
        ll_path = os.path.join(work, f"case{case}.ll")
        llvm_json = os.path.join(work, f"case{case}.llvm.json")
        mlir_json = os.path.join(work, f"case{case}.mlir.json")

        with open(cpp_path, "w") as handle:
            handle.write(cpp)
        with open(mlir_path, "w") as handle:
            handle.write(mlir)

        try:
            run([
                args.clangxx,
                "-O0",
                "-fno-discard-value-names",
                "-Xclang",
                "-disable-O0-optnone",
                "-emit-llvm",
                "-S",
                cpp_path,
                "-o",
                ll_path,
            ])
            env = dict(os.environ)
            env["INDIRECT_UPDATE_REQUIREMENTS_OUT"] = llvm_json
            run(
                [
                    args.opt,
                    f"-load-pass-plugin={args.plugin}",
                    "-passes=indirect-update",
                    ll_path,
                    "-disable-output",
                ],
                env=env,
            )
            env = dict(os.environ)
            env["SEMANTIC_LEASES_MLIR_OUT"] = mlir_json
            run(
                [
                    args.mlir_opt,
                    mlir_path,
                    "-pass-pipeline="
                    "builtin.module(semantic-leases)",
                    "-o",
                    "/dev/null",
                ],
                env=env,
            )
        except RuntimeError as error:
            print(f"FAIL: case {case} (tool failure)\n{error}")
            failures += 1
            continue

        sidecars = sorted(
            os.path.join(work, name)
            for name in os.listdir(work)
            if name.startswith(f"case{case}.llvm.json_region")
        )
        llvm_regions = canonical_regions(
            load_contract([llvm_json] + sidecars)
        )
        mlir_regions = canonical_regions(load_contract([mlir_json]))

        if llvm_regions == mlir_regions:
            continue

        failures += 1
        print(
            f"FAIL: case {case} (scale={scale} offset={offset} "
            f"dynamic={dynamic} limit={limit})"
        )
        print("--- LLVM")
        print(json.dumps(llvm_regions, indent=2, sort_keys=True))
        print("--- MLIR")
        print(json.dumps(mlir_regions, indent=2, sort_keys=True))

    if failures == 0:
        print(
            f"ALL EQUIVALENCE FUZZ CASES PASSED "
            f"({args.cases} cases, seed {args.seed})"
        )
        return 0
    print(f"{failures} EQUIVALENCE FUZZ CASE(S) FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
