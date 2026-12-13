// RUN: env SEMANTIC_LEASES_MLIR_OUT=- semantic-leases-opt %s -pass-pipeline='builtin.module(semantic-leases)' -o /dev/null | FileCheck %s

// CHECK: semantic-leases: regions=0
// CHECK-NOT: "region_id"

// Linalg tensor-body RMW: refused by semantics, not by matcher
// reach. A parallel linalg.generic body that extracts/inserts a
// captured tensor is a shared-memory race under the op's own
// semantics, and its yield discards the insert result -- the
// scatter form is not expressible as a generic body (the
// certifiable form is scf.for iter_args; see tensor_indirect).

func.func @linalg_tensor(%index: tensor<1024xi32>, %A: tensor<1024xi64>) -> tensor<1024xi64> {
  %one = arith.constant 1 : i64
  %r = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%index, %A : tensor<1024xi32>, tensor<1024xi64>)
      outs(%A : tensor<1024xi64>) {
    ^bb0(%iv: i32, %a_in: i64, %a_out: i64):
      %vi = arith.index_cast %iv : i32 to index
      %old = tensor.extract %A[%vi] : tensor<1024xi64>
      %new = arith.addi %old, %one : i64
      %ins = tensor.insert %new into %A[%vi] : tensor<1024xi64>
      linalg.yield %a_out : i64
  } -> tensor<1024xi64>
  return %r : tensor<1024xi64>
}
