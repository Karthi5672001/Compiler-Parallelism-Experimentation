// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// Stage-15 broadening: overwrite scatter from a gather load.

// CHECK: semantic-leases: regions=1
// CHECK: "reduction": "overwrite",
// CHECK: "access_mode": "write_only",
// CHECK: "delta": {"kind": "array"}

func.func @overwrite_gather(%index: memref<1024xi32>, %B: memref<1024xi64>,
                            %A: memref<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c1024 step %c1 {
    %idx = memref.load %index[%i] : memref<1024xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %delta = memref.load %B[%i] : memref<1024xi64>
    memref.store %delta, %A[%idxIndex] : memref<1024xi64>
  }
  return
}
