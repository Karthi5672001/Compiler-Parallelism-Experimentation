// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Dynamic gap views: the index view covers [0, %sz), the output
// view [2*%sz, 3*%sz). The gap is %sz itself -- symbolic, but %sz
// is used directly as a subview size, hence non-negative in valid
// executions, so the ranges are proved disjoint.

// CHECK: semantic-leases: regions=1
// CHECK: "index_output_alias": "proved_disjoint"

func.func @dynamic_gap_views(%base: memref<8192xi64>, %sz: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %one = arith.constant 1 : i64
  %dbl = arith.muli %sz, %c2 : index
  %idxView = memref.subview %base[%c0][%sz][1] :
      memref<8192xi64> to memref<?xi64, strided<[1], offset: ?>>
  %outView = memref.subview %base[%dbl][%sz][1] :
      memref<8192xi64> to memref<?xi64, strided<[1], offset: ?>>
  scf.for %i = %c0 to %sz step %c1 {
    %idx = memref.load %idxView[%i] : memref<?xi64, strided<[1], offset: ?>>
    %idxIndex = arith.index_cast %idx : i64 to index
    %old = memref.load %outView[%idxIndex] : memref<?xi64, strided<[1], offset: ?>>
    %new = arith.addi %old, %one : i64
    memref.store %new, %outView[%idxIndex] : memref<?xi64, strided<[1], offset: ?>>
  }
  return
}
