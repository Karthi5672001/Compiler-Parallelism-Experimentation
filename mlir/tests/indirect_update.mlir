// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
// CHECK: "region_id": 1,
// CHECK: "kind": "indirect_update",
// CHECK: "inputs": ["%arg0", "%arg1"],
// CHECK: "outputs": ["%arg1"],
// CHECK: "trip_count": 1024
// CHECK: "bounds": "required",
// CHECK: "reduction": "addition",
// CHECK: "semantics": "integer_modular"
// CHECK: "window_size": 1024,
// CHECK: "max_inspected_elements": 1024,
// CHECK: "minimum_parallel_iterations": 1024,

func.func @indirect_update(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<1024xi64>
  }
  return
}
