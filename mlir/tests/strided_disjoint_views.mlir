// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// V7.0 strided disjoint views: the index view has stride 2, so its
// hull is elements [0, 1023]; the output view starts at element
// 1024. The hulls are disjoint, hence proved_disjoint.

// CHECK: semantic-leases: regions=1
// CHECK: "index_output_alias": "proved_disjoint"

func.func @strided_disjoint_views(%base: memref<4096xi64>) {
  %c0 = arith.constant 0 : index
  %c512 = arith.constant 512 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %idxView = memref.subview %base[0][512][2] :
      memref<4096xi64> to memref<512xi64, strided<[2], offset: 0>>
  %outView = memref.subview %base[1024][1024][1] :
      memref<4096xi64> to memref<1024xi64, strided<[1], offset: 1024>>
  scf.for %i = %c0 to %c512 step %c1 {
    %idx = memref.load %idxView[%i] : memref<512xi64, strided<[2], offset: 0>>
    %idxIndex = arith.index_cast %idx : i64 to index
    %old = memref.load %outView[%idxIndex] : memref<1024xi64, strided<[1], offset: 1024>>
    %new = arith.addi %old, %one : i64
    memref.store %new, %outView[%idxIndex] : memref<1024xi64, strided<[1], offset: 1024>>
  }
  return
}
