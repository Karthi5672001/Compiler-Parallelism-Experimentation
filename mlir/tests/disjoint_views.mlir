// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// V7.0 Tier-2 disjoint-view analysis: index and output are views of
// the same buffer, but their static ranges ([0,1024) and
// [2048,3072) elements) are disjoint, so the region is emitted with
// a proved alias fact instead of being refused.

// CHECK: semantic-leases: regions=1
// CHECK: "kind": "indirect_update",
// CHECK: "index_output_alias": "proved_disjoint"

func.func @disjoint_views(%base: memref<4096xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %idxView = memref.subview %base[0][1024][1] :
      memref<4096xi64> to memref<1024xi64, strided<[1], offset: 0>>
  %outView = memref.subview %base[2048][1024][1] :
      memref<4096xi64> to memref<1024xi64, strided<[1], offset: 2048>>
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %idxView[%i] : memref<1024xi64, strided<[1], offset: 0>>
    %idxIndex = arith.index_cast %idx : i64 to index
    %old = memref.load %outView[%idxIndex] : memref<1024xi64, strided<[1], offset: 2048>>
    %new = arith.addi %old, %one : i64
    memref.store %new, %outView[%idxIndex] : memref<1024xi64, strided<[1], offset: 2048>>
  }
  return
}
