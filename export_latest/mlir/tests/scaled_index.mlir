// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
// CHECK: "region_id": 1,

// The index expression is (index[i] * 2 + 1); the pass must trace
// through the arithmetic to the index-array load.

func.func @scaled_index(%index: memref<2048xi32>, %A: memref<2048xi64>) {
  %c0 = arith.constant 0 : index
  %c2048 = arith.constant 2048 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %one_i = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c2048 step %c1 {
    %idx = memref.load %index[%i] : memref<2048xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %scaled = arith.muli %idxIndex, %c2 : index
    %shifted = arith.addi %scaled, %one_i : index
    %old = memref.load %A[%shifted] : memref<2048xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%shifted] : memref<2048xi64>
  }
  return
}
