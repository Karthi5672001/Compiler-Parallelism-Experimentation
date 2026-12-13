// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=1
// CHECK: "kind": "indirect_update",
// CHECK: "trip_count": 64,
// CHECK: "row_stride_elems": 64

// Ranked (2-D) tensor destination with indirect second index
// (schema v2): flat dest = row*64 + idx, row = iter/64 from the
// inner trip count. Static dim-1 required.

func.func @tensor_2d(%index: tensor<4096xi32>, %A: tensor<64x64xi64>) -> tensor<64x64xi64> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %r = scf.for %i = %c0 to %c64 step %c1 iter_args(%acc = %A) -> tensor<64x64xi64> {
    %r2 = scf.for %j = %c0 to %c64 step %c1 iter_args(%acc2 = %acc) -> tensor<64x64xi64> {
      %v = tensor.extract %index[%j] : tensor<4096xi32>
      %vi = arith.index_cast %v : i32 to index
      %old = tensor.extract %acc2[%i, %vi] : tensor<64x64xi64>
      %new = arith.addi %old, %one : i64
      %ins = tensor.insert %new into %acc2[%i, %vi] : tensor<64x64xi64>
      scf.yield %ins : tensor<64x64xi64>
    }
    scf.yield %r2 : tensor<64x64xi64>
  }
  return %r : tensor<64x64xi64>
}
