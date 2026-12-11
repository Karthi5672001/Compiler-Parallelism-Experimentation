// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Negative companion: strided index hull is elements [0, 1023],
// output starts at element 512 -- hulls overlap, so the region is
// refused (conservative: parity-exact disjointness is not claimed).

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

func.func @strided_overlapping_views(%base: memref<4096xi64>) {
  %c0 = arith.constant 0 : index
  %c512 = arith.constant 512 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %idxView = memref.subview %base[0][512][2] :
      memref<4096xi64> to memref<512xi64, strided<[2], offset: 0>>
  %outView = memref.subview %base[512][512][1] :
      memref<4096xi64> to memref<512xi64, strided<[1], offset: 512>>
  scf.for %i = %c0 to %c512 step %c1 {
    %idx = memref.load %idxView[%i] : memref<512xi64, strided<[2], offset: 0>>
    %idxIndex = arith.index_cast %idx : i64 to index
    %old = memref.load %outView[%idxIndex] : memref<512xi64, strided<[1], offset: 512>>
    %new = arith.addi %old, %one : i64
    memref.store %new, %outView[%idxIndex] : memref<512xi64, strided<[1], offset: 512>>
  }
  return
}
