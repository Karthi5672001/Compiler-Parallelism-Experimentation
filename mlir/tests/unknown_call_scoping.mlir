// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Regression test for BUGS.md #10: unknown calls are region-scoped.
// The first loop has no call and must stay false; only the second is
// poisoned by the call in its body.

// CHECK: semantic-leases: regions=2
// CHECK: "region_id": 1,
// CHECK: "trip_count": 1024
// CHECK: "unknown_calls": false
// CHECK: "region_id": 2,
// CHECK: "unknown_calls": true

func.func private @sink()

func.func @call_scoping(%index: memref<1024xi32>, %A: memref<1024xi64>,
                        %B: memref<1024xi64>) {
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
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %B[%idxIndex] : memref<1024xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %B[%idxIndex] : memref<1024xi64>
    func.call @sink() : () -> ()
  }
  return
}
