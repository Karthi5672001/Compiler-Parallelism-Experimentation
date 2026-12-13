// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
// CHECK: "kind": "indirect_update",
// CHECK: "trip_count": 1024
// CHECK: "reduction": "addition",
// CHECK: "semantics": "integer_modular"
// CHECK: "delta": {"kind": "constant", "constant": 1},

func.func @tensor_mixed(%index: memref<1024xi32>, %A: tensor<1024xi64>) -> tensor<1024xi64> {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %r = scf.for %i = %c0 to %c1024 step %c1 iter_args(%acc = %A) -> tensor<1024xi64> {
    %v = memref.load %index[%i] : memref<1024xi32>
    %vi = arith.index_cast %v : i32 to index
    %old = tensor.extract %acc[%vi] : tensor<1024xi64>
    %new = arith.addi %old, %one : i64
    %ins = tensor.insert %new into %acc[%vi] : tensor<1024xi64>
    scf.yield %ins : tensor<1024xi64>
  }
  return %r : tensor<1024xi64>
}
