// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Negative companion to disjoint_views.mlir: the static view ranges
// overlap ([0,1024) vs [512,1536)), so the region must be refused
// exactly as before the disjoint-view analysis existed.

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

func.func @overlapping_views(%base: memref<4096xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %idxView = memref.subview %base[0][1024][1] :
      memref<4096xi64> to memref<1024xi64, strided<[1], offset: 0>>
  %outView = memref.subview %base[512][1024][1] :
      memref<4096xi64> to memref<1024xi64, strided<[1], offset: 512>>
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %idxView[%i] : memref<1024xi64, strided<[1], offset: 0>>
    %idxIndex = arith.index_cast %idx : i64 to index
    %old = memref.load %outView[%idxIndex] : memref<1024xi64, strided<[1], offset: 512>>
    %new = arith.addi %old, %one : i64
    memref.store %new, %outView[%idxIndex] : memref<1024xi64, strided<[1], offset: 512>>
  }
  return
}
