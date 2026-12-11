// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for BUGS.md #15 (MLIR side): the index-array
// subscript is a genuine affine function of the loop induction
// variable, so the contract must record scale/offset instead of
// discarding the expression.

// CHECK: semantic-leases: regions=1
// CHECK: "index_expression": {
// CHECK: "kind": "affine"
// CHECK: "scale": 2
// CHECK: "offset": 1

func.func @affine_index_expr(%index: memref<2048xi32>, %A: memref<2048xi64>) {
  %c0 = arith.constant 0 : index
  %c2048 = arith.constant 2048 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c2048 step %c1 {
    %t = arith.muli %i, %c2 : index
    %subscript = arith.addi %t, %c1 : index
    %idx = memref.load %index[%subscript] : memref<2048xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<2048xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<2048xi64>
  }
  return
}
