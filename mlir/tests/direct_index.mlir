// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

// A direct-index update is not an indirect update: no region.

func.func @direct_index(%A: memref<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c1024 step %c1 {
    %old = memref.load %A[%i] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%i] : memref<1024xi64>
  }
  return
}
