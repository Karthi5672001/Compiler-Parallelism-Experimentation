// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
// CHECK: "kind": "indirect_update",
// CHECK: "reduction": "addition",
// CHECK: "semantics": "floating_point_relaxed",
// CHECK: "delta": {"kind": "constant", "constant": 4609434218613702656},
// CHECK: "value_width_bits": 64,
// CHECK: "mode": "relaxed"

func.func @fp_const(%index: memref<1024xi32>, %A: memref<1024xf64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 1.500000e+00 : f64
  scf.for %i = %c0 to %c1024 step %c1 {
    %v = memref.load %index[%i] : memref<1024xi32>
    %vi = arith.index_cast %v : i32 to index
    %old = memref.load %A[%vi] : memref<1024xf64>
    %new = arith.addf %old, %cst : f64
    memref.store %new, %A[%vi] : memref<1024xf64>
  }
  return
}
