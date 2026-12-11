// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Negative companion: the output offset is an unrelated argument,
// so no affine relation to the index range exists -- refuse.

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

func.func @dynamic_unknown_views(%base: memref<4096xi64>, %sz: index,
                                 %off: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %idxView = memref.subview %base[%c0][%sz][1] :
      memref<4096xi64> to memref<?xi64, strided<[1], offset: ?>>
  %outView = memref.subview %base[%off][%sz][1] :
      memref<4096xi64> to memref<?xi64, strided<[1], offset: ?>>
  scf.for %i = %c0 to %sz step %c1 {
    %idx = memref.load %idxView[%i] : memref<?xi64, strided<[1], offset: ?>>
    %idxIndex = arith.index_cast %idx : i64 to index
    %old = memref.load %outView[%idxIndex] : memref<?xi64, strided<[1], offset: ?>>
    %new = arith.addi %old, %one : i64
    memref.store %new, %outView[%idxIndex] : memref<?xi64, strided<[1], offset: ?>>
  }
  return
}
