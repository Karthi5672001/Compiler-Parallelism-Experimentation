// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Dynamic disjoint views: both views share %sz -- the index view
// covers [0, %sz), the output view starts exactly at %sz. The
// affine gap is identically zero, hence proved_disjoint.

// CHECK: semantic-leases: regions=1
// CHECK: "index_output_alias": "proved_disjoint"

func.func @dynamic_disjoint_views(%base: memref<4096xi64>, %sz: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %idxView = memref.subview %base[%c0][%sz][1] :
      memref<4096xi64> to memref<?xi64, strided<[1], offset: ?>>
  %outView = memref.subview %base[%sz][%sz][1] :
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
