// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for BUGS.md #3: the indirect update is nested inside
// an scf.if region rather than at the loop body's top level.

// CHECK: semantic-leases: regions=1
// CHECK: "region_id": 1,
// CHECK: "kind": "indirect_update",
// CHECK: "trip_count": 1024

func.func @nested_if_update(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %true = arith.constant true
  scf.for %i = %c0 to %c1024 step %c1 {
    scf.if %true {
      %idx = memref.load %index[%i] : memref<1024xi32>
      %idxIndex = arith.index_cast %idx : i32 to index
      %old = memref.load %A[%idxIndex] : memref<1024xi64>
      %new = arith.addi %old, %one : i64
      memref.store %new, %A[%idxIndex] : memref<1024xi64>
    }
  }
  return
}
