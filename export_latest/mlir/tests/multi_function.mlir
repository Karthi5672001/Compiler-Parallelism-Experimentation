// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for multi-function scoping (BUGS #7/#10): both
// functions contain a recognized region. The module-level pass must
// emit one document with both regions and their owning functions,
// rather than the last function overwriting the first.

// CHECK: semantic-leases: regions=2
// CHECK: "region_id": 1
// CHECK: "function": "fn_a"
// CHECK: "region_id": 2
// CHECK: "function": "fn_b"

func.func @fn_a(%index: memref<?xi32>, %A: memref<?xi64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %n step %c1 {
    %idx = memref.load %index[%i] : memref<?xi32>
    %ix = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%ix] : memref<?xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%ix] : memref<?xi64>
  }
  return
}

func.func @fn_b(%index: memref<?xi32>, %B: memref<?xi64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 2 : i64
  scf.for %i = %c0 to %n step %c1 {
    %idx = memref.load %index[%i] : memref<?xi32>
    %ix = arith.index_cast %idx : i32 to index
    %old = memref.load %B[%ix] : memref<?xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %B[%ix] : memref<?xi64>
  }
  return
}
