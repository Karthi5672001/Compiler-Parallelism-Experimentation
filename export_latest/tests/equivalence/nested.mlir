// Paired with nested.cpp: only the innermost loop owns the region.
func.func @nested(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %c8 step %c1 {
    scf.for %j = %c0 to %c8 step %c1 {
      %idx = memref.load %index[%j] : memref<1024xi32>
      %idxIndex = arith.index_cast %idx : i32 to index
      %old = memref.load %A[%idxIndex] : memref<1024xi64>
      %new = arith.addi %old, %one : i64
      memref.store %new, %A[%idxIndex] : memref<1024xi64>
    }
  }
  return
}
