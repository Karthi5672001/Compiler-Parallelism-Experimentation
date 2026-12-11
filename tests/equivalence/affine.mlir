// Paired with affine.cpp: subscript 2*i + 1 -> affine scale 2, offset 1.
func.func @affine(%index: memref<2048xi32>, %A: memref<2048xi64>) {
  %c0 = arith.constant 0 : index
  %c1024 = arith.constant 1024 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c1024 step %c1 {
    %t = arith.muli %i, %c2 : index
    %subscript = arith.addi %t, %c1 : index
    %idx = memref.load %index[%subscript] : memref<2048xi32>
    %idxIndex = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%idxIndex] : memref<2048xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%idxIndex] : memref<2048xi64>
  }
  return
}
