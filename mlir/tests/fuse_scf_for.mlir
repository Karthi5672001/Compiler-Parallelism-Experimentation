// RUN: env SEMANTIC_LEASES_MLIR_FUSE=1 SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// MLIR-side fusion (SEMANTIC_LEASES_MLIR_FUSE=1): two adjacent
// scf.for indirect-update loops over distinct noalias outputs with
// identical bounds/step and structurally equal index expressions
// fuse into one loop; detection then emits one region per store.

// CHECK: semantic-leases-fuse: fused adjacent scf.for pair in @dual_scatter_mlir
// CHECK: semantic-leases: regions=2
// CHECK: "outputs": ["%arg1"],
// CHECK: "outputs": ["%arg2"],
// CHECK: "trip_count": 1024

func.func @dual_scatter_mlir(%index: memref<1024xi32> {llvm.noalias},
    %A: memref<1024xi64> {llvm.noalias}, %B: memref<1024xi64> {llvm.noalias}) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<1024xi64>
  }
  scf.for %j = %c0 to %c1024 step %c1 {
    %idx = memref.load %index[%j] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %B[%idxIndex] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %B[%idxIndex] : memref<1024xi64>
  }
  return
}
