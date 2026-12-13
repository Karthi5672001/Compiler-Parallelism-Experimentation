// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
// CHECK: "semantics": "floating_point_relaxed",
// CHECK: "value_width_bits": 32,
// CHECK: "mode": "relaxed"

func.func @fp_gather_f32(%index: memref<1024xi32>, %delta: memref<1024xf32>,
                         %A: memref<1024xf32>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c1024 step %c1 {
    %v = memref.load %index[%i] : memref<1024xi32>
    %vi = arith.index_cast %v : i32 to index
    %old = memref.load %A[%vi] : memref<1024xf32>
    %d = memref.load %delta[%i] : memref<1024xf32>
    %new = arith.addf %old, %d : f32
    memref.store %new, %A[%vi] : memref<1024xf32>
  }
  return
}
