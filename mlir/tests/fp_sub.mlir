// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

// FP subtraction RMW: no certified subtraction segment
// semantics in the runtime (addition ladder only). Refusal.

func.func @fp_sub(%index: memref<1024xi32>, %delta: memref<1024xf64>,
                  %A: memref<1024xf64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c1024 step %c1 {
    %v = memref.load %index[%i] : memref<1024xi32>
    %vi = arith.index_cast %v : i32 to index
    %old = memref.load %A[%vi] : memref<1024xf64>
    %d = memref.load %delta[%i] : memref<1024xf64>
    %new = arith.subf %old, %d : f64
    memref.store %new, %A[%vi] : memref<1024xf64>
  }
  return
}
