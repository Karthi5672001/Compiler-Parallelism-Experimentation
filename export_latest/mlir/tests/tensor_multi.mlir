// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=2
// CHECK: "kind": "indirect_update",
// CHECK: "outputs": ["%arg4"],
// CHECK: "trip_count": 1024
// CHECK: "kind": "indirect_update",
// CHECK: "outputs": ["%arg5"],
// CHECK: "trip_count": 1024

// Two accumulator tensors scattered through one induction
// stream in a single loop: distinct containers are independent
// regions, both emitted.

func.func @tensor_multi(%index: tensor<1024xi32>, %A: tensor<1024xi64>,
                        %B: tensor<1024xi64>) -> (tensor<1024xi64>, tensor<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %r1, %r2 = scf.for %i = %c0 to %c1024 step %c1
      iter_args(%accA = %A, %accB = %B) -> (tensor<1024xi64>, tensor<1024xi64>) {
    %v = tensor.extract %index[%i] : tensor<1024xi32>
    %vi = arith.index_cast %v : i32 to index
    %oldA = tensor.extract %accA[%vi] : tensor<1024xi64>
    %newA = arith.addi %oldA, %one : i64
    %insA = tensor.insert %newA into %accA[%vi] : tensor<1024xi64>
    %oldB = tensor.extract %accB[%vi] : tensor<1024xi64>
    %newB = arith.addi %oldB, %one : i64
    %insB = tensor.insert %newB into %accB[%vi] : tensor<1024xi64>
    scf.yield %insA, %insB : tensor<1024xi64>, tensor<1024xi64>
  }
  return %r1, %r2 : tensor<1024xi64>, tensor<1024xi64>
}
