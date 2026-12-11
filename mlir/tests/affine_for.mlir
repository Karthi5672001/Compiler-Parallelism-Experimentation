// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for BUGS.md #1: the driver must parse affine.for
// (AffineDialect registered) and the pass must recognise the indirect
// update inside an affine loop, deriving budgets from the trip count.

// CHECK: semantic-leases: regions=1
// CHECK: "region_id": 1,
// CHECK: "kind": "indirect_update",
// CHECK: "trip_count": 1024
// CHECK: "bounds": "required",
// CHECK: "reduction": "addition",
// CHECK: "semantics": "integer_modular"
// CHECK: "window_size": 1024,
// CHECK: "max_inspected_elements": 1024,
// CHECK: "minimum_parallel_iterations": 1024,

func.func @affine_indirect_update(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %one = arith.constant 1 : i64
  affine.for %i = 0 to 1024 {
    %idx = memref.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<1024xi64>
  }
  return
}