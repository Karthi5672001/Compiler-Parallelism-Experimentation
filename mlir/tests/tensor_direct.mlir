// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

// Direct-index tensor update (no indirect stream): not an
// indirect update, no region.

func.func @tensor_direct(%A: tensor<1024xi64>) -> tensor<1024xi64> {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %r = scf.for %i = %c0 to %c1024 step %c1 iter_args(%acc = %A) -> tensor<1024xi64> {
    %old = tensor.extract %acc[%i] : tensor<1024xi64>
    %new = arith.addi %old, %one : i64
    %ins = tensor.insert %new into %acc[%i] : tensor<1024xi64>
    scf.yield %ins : tensor<1024xi64>
  }
  return %r : tensor<1024xi64>
}
