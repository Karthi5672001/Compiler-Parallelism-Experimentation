#!/usr/bin/env python3
"""Semantic Leases Python demo (Stage-15 C ABI).

Loads libsemantic_leases via ctypes, drives one indirect-update
workload through the full runtime pipeline (evidence -> leases ->
executor) without the CLI, and verifies the result against a
Python implementation of the sequential oracle.

Usage:
    python3 demo/python/demo.py [path/to/libsementic_leases] [N]

Defaults: library at semantic-leases-v5_16/libsementic_leases.{dylib,so}
relative to the repo root (parent of demo/), N=50000, CPU path.
Set SL_USE_METAL=1 to force the Metal backend where available.

Note: SL_USE_METAL=1 under Homebrew Python can fail shader
compilation (Metal's GPUCompiler resolves differently inside the
Python process: "pointer type must have explicit address space
qualifier" / undeclared atomics). The same library works from a
native C++ dlopen host and from contract_test directly. The CPU
path above is unaffected.
"""

import ctypes
import os
import sys

MASK64 = (1 << 64) - 1


def work(i):
    x = (i + 1) & MASK64
    for _ in range(20):
        x = (x * 1664525 + 1013904223) & MASK64
        x ^= x >> 13
    return x & 1023


def find_library():
    if os.environ.get("SL_LIB"):
        return os.environ["SL_LIB"]
    if len(sys.argv) > 1 and sys.argv[1].endswith((".dylib", ".so")):
        return sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "..", "..", "semantic-leases-v5_16",
                     "libsemantic_leases.dylib"),
        os.path.join(here, "..", "..", "semantic-leases-v5_16",
                     "libsemantic_leases.so"),
    ):
        if os.path.exists(cand):
            return cand
    return None


def main():
    lib_path = find_library()
    if not lib_path:
        print("libsemantic_leases not found; build it with "
              "`make -C semantic-leases-v5_16 shared` or set SL_LIB")
        return 2
    contract = os.environ.get("SEMANTIC_LEASES_CONTRACT")
    if not contract:
        here = os.path.dirname(os.path.abspath(__file__))
        contract = os.path.normpath(
            os.path.join(here, "..", "..", "contract_from_llvm.json"))
    n = 50000
    args = [a for a in sys.argv[1:] if not a.endswith((".dylib", ".so"))]
    if args:
        n = int(args[0])
    use_metal = 1 if os.environ.get("SL_USE_METAL") == "1" else 0

    lib = ctypes.CDLL(lib_path)
    lib.sl_create_context.restype = ctypes.c_void_p
    lib.sl_create_context.argtypes = [ctypes.c_char_p]
    lib.sl_run_workload.restype = ctypes.c_int
    lib.sl_run_workload.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_int,
    ]
    lib.sl_last_error.restype = ctypes.c_char_p
    lib.sl_destroy_context.argtypes = [ctypes.c_void_p]

    ctx = lib.sl_create_context(contract.encode())
    if not ctx:
        print("sl_create_context failed:", lib.sl_last_error().decode())
        return 1

    index = [(i * 17) % n for i in range(n)] if n else []
    idx = (ctypes.c_int * n)(*index)
    out = (ctypes.c_uint64 * n)()
    rc = lib.sl_run_workload(ctx, idx, n, out, n, use_metal)
    if rc != 0:
        print(f"sl_run_workload failed rc={rc}:",
              lib.sl_last_error().decode())
        lib.sl_destroy_context(ctx)
        return 1

    expected = [0] * n
    for i, dest in enumerate(index):
        expected[dest] = (expected[dest] + work(i)) & MASK64
    ok = list(out) == expected
    print(f"python demo: n={n} use_metal={use_metal} "
          f"result={'OK' if ok else 'MISMATCH'}")
    lib.sl_destroy_context(ctx)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
