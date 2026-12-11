// Paired with multi_function.cpp. Both functions contain one region;
// the module-level pass must emit both in one document.
func.func @fn_a(%index: memref<?xi32>, %A: memref<?xi64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  scf.for %i = %c0 to %n step %c1 {
    %idx = memref.load %index[%i] : memref<?xi32>
    %ix = arith.index_cast %idx : i32 to index
    %old = memref.load %A[%ix] : memref<?xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %A[%ix] : memref<?xi64>
  }
  return
}

func.func @fn_b(%index: memref<?xi32>, %B: memref<?xi64>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 2 : i64
  scf.for %i = %c0 to %n step %c1 {
    %idx = memref.load %index[%i] : memref<?xi32>
    %ix = arith.index_cast %idx : i32 to index
    %old = memref.load %B[%ix] : memref<?xi64>
    %new = arith.addi %old, %one : i64
    memref.store %new, %B[%ix] : memref<?xi64>
  }
  return
}
