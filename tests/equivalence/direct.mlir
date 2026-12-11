// Paired with direct.cpp. Dynamic trip count: trip_count -1, default
// evidence budgets.
func.func @direct(%index: memref<?xi32>, %A: memref<?xi64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %n step %c1 {
    %idx = memref.load %index[%i] : memref<?xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<?xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<?xi64>
  }
  return
}
