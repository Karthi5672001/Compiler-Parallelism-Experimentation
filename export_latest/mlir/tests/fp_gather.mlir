// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
// CHECK: "kind": "indirect_update",
// CHECK: "inputs": ["%arg0", "%arg2", "%arg1"],
// CHECK: "outputs": ["%arg2"],
// CHECK: "trip_count": 1024
// CHECK: "bounds": "required",
// CHECK: "reduction": "addition",
// CHECK: "semantics": "floating_point_relaxed",
// CHECK: "delta": {"kind": "array"},
// CHECK: "value_width_bits": 64,
// CHECK: "mode": "relaxed"
// CHECK: "window_size": 1024,
// CHECK: "max_inspected_elements": 1024,
// CHECK: "minimum_parallel_iterations": 1024,

func.func @fp_gather(%index: memref<1024xi32>, %delta: memref<1024xf64>,
                     %A: memref<1024xf64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c1024 step %c1 {
    %v = memref.load %index[%i] : memref<1024xi32>
    %vi = arith.index_cast %v : i32 to index
    %old = memref.load %A[%vi] : memref<1024xf64>
    %d = memref.load %delta[%i] : memref<1024xf64>
    %new = arith.addf %old, %d : f64
    memref.store %new, %A[%vi] : memref<1024xf64>
  }
  return
}
