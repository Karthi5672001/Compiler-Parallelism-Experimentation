// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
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

func.func @linalg_indirect(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %one = arith.constant 1 : i64
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>,
                                    affine_map<(d0) -> (d0)>],
                  iterator_types = ["parallel"]}
      ins(%index : memref<1024xi32>) outs(%A : memref<1024xi64>) {
    ^bb0(%idx: i32, %a: i64):
      %i = linalg.index 0 : index
      %v = memref.load %index[%i] : memref<1024xi32>
      %vi = arith.index_cast %v : i32 to index
      %old = memref.load %A[%vi] : memref<1024xi64>
      %new = arith.addi %old, %one : i64
      memref.store %new, %A[%vi] : memref<1024xi64>
      linalg.yield %a : i64
  }
  return
}
