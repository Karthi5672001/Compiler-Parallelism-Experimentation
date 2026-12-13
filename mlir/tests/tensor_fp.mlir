// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
// CHECK: "semantics": "floating_point_relaxed",
// CHECK: "delta": {"kind": "array"},
// CHECK: "value_width_bits": 32,
// CHECK: "mode": "relaxed"

func.func @tensor_fp(%index: tensor<1024xi32>, %delta: tensor<1024xf32>,
                     %A: tensor<1024xf32>) -> tensor<1024xf32> {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c0 to %c1024 step %c1 iter_args(%acc = %A) -> tensor<1024xf32> {
    %v = tensor.extract %index[%i] : tensor<1024xi32>
    %vi = arith.index_cast %v : i32 to index
    %old = tensor.extract %acc[%vi] : tensor<1024xf32>
    %d = tensor.extract %delta[%i] : tensor<1024xf32>
    %new = arith.addf %old, %d : f32
    %ins = tensor.insert %new into %acc[%vi] : tensor<1024xf32>
    scf.yield %ins : tensor<1024xf32>
  }
  return %r : tensor<1024xf32>
}
