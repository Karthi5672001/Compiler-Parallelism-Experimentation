// Paired with scaled.cpp: subscript 2*i -> index_expression scaled 2.
func.func @scaled(%index: memref<2048xi32>, %A: memref<2048xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c1024 step %c1 {
    %subscript = arith.muli %i, %c2 : index
    %idx = memref.load %index[%subscript] : memref<2048xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<2048xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<2048xi64>
  }
  return
}
