// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for BUGS.md #4: the reload addresses the same element
// through a memref.cast and an index-width round trip, so exact SSA
// identity would miss the read-modify-write.

// CHECK: semantic-leases: regions=1
// CHECK: "index_expression": {
// CHECK: "kind": "offset"

func.func @rmw_cast(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %view = memref.cast %A : memref<1024xi64> to memref<?xi64>
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %idx64 = arith.extui %idx : i32 to i64
    %reloadIndex = arith.index_cast %idx64 : i64 to index
    %old = memref.load %view[%reloadIndex] : memref<?xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<1024xi64>
  }
  return
}
