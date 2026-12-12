// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s
// Plan B: MLIR wavefront nest (constant inner width 64).
// CHECK: "kind": "wavefront_direct"
// CHECK: "width": 62
module {
  func.func @gs_wave(%a: memref<64x64xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c63 = arith.constant 63 : index
    scf.for %i = %c1 to %c63 step %c1 {
      scf.for %j = %c1 to %c63 step %c1 {
        %im1 = arith.subi %i, %c1 : index
        %jm1 = arith.subi %j, %c1 : index
        %old = memref.load %a[%i, %j] : memref<64x64xi32>
        %n = memref.load %a[%im1, %j] : memref<64x64xi32>
        %w = memref.load %a[%i, %jm1] : memref<64x64xi32>
        %s1 = arith.addi %n, %w : i32
        %s2 = arith.addi %old, %s1 : i32
        memref.store %s2, %a[%i, %j] : memref<64x64xi32>
      }
    }
    return
  }
}
