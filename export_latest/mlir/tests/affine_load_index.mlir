// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for BUGS.md #6: the pass must recognise indirect
// updates whose index load is an affine.load (not just memref.load),
// and must not mistake affine.load's memref for the target store.

// CHECK: semantic-leases: regions=1
// CHECK: "region_id": 1,
// CHECK: "kind": "indirect_update",
// CHECK: "inputs": ["%arg0", "%arg1"],
// CHECK: "outputs": ["%arg1"]
// CHECK: "bounds": "required",
// CHECK: "reduction": "addition",
// CHECK: "semantics": "integer_modular"

func.func @affine_load_indexed_update(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %one = arith.constant 1 : i64
  affine.for %i = 0 to 1024 {
    %idx = affine.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<1024xi64>
  }
  return
}