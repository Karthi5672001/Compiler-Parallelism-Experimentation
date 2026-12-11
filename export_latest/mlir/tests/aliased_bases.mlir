// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for BUGS.md #2/#4: the index and output are views of
// the same underlying buffer, so the region must be refused.

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

func.func @aliased_bases(%A: memref<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %view = memref.cast %A : memref<1024xi64> to memref<?xi64>
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %view[%i] : memref<?xi64>
    %idxIndex = arith.index_cast %idx : i64 to index
    %old = memref.load %A[%idxIndex] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<1024xi64>
  }
  return
}
