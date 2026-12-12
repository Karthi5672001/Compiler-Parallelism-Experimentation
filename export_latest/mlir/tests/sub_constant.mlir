// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Stage-15 broadening: subtraction with constant delta.

// CHECK: semantic-leases: regions=1
// CHECK: "reduction": "subtraction",
// CHECK: "delta": {"kind": "constant", "constant": 1}

func.func @sub_constant(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<1024xi64>
    %new = arith.subi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<1024xi64>
  }
  return
}
