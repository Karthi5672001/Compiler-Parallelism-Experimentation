// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

// FP work-shaped delta (sitofp of the IV): the runtime work
// delta is integer bits; FP would reinterpret as garbage.
// Not representable -> refusal (mirrors LLVM pass).

func.func @fp_work(%index: memref<1024xi32>, %A: memref<1024xf64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c1024 step %c1 {
    %v = memref.load %index[%i] : memref<1024xi32>
    %vi = arith.index_cast %v : i32 to index
    %old = memref.load %A[%vi] : memref<1024xf64>
    %iv64 = arith.index_cast %i : index to i64
    %wd = arith.sitofp %iv64 : i64 to f64
    %new = arith.addf %old, %wd : f64
    memref.store %new, %A[%vi] : memref<1024xf64>
  }
  return
}
