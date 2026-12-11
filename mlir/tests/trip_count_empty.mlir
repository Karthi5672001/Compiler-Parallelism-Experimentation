// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for BUGS.md #16: an empty loop has trip count 0,
// distinct from an unknown/dynamic bound (-1).

// CHECK: semantic-leases: regions=1
// CHECK: "trip_count": 0

func.func @empty_loop(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %one = arith.constant 1 : i64
  affine.for %i = 0 to 0 {
    %idx = memref.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<1024xi64>
  }
  return
}
