// Host-launch form of the indirect-update loop used by the
// kernel-only outlined-lowering section of gpu_lowering_check.sh:
// gpu-kernel-outlining extracts the launch body into
// @launch_indirect_update_kernel (gpu.func kernel in a gpu.module),
// which then lowers to a PTX .entry via the NVVM dialect.
func.func @launch_indirect_update(%index: memref<1024xi32>, %A: memref<1024xi64>) {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c256 = arith.constant 256 : index
  %c1024 = arith.constant 1024 : index
  gpu.launch blocks(%bx, %by, %bz) in (%sx = %c4, %sy = %c1, %sz = %c1)
      threads(%tx, %ty, %tz) in (%tsx = %c256, %tsy = %c1, %tsz = %c1) {
    %tid = gpu.thread_id x
    %bid = gpu.block_id x
    %bdx = gpu.block_dim x
    %off = arith.muli %bid, %bdx : index
    %i = arith.addi %off, %tid : index
    %in = arith.cmpi ult, %i, %c1024 : index
    scf.if %in {
      %idx = memref.load %index[%i] : memref<1024xi32>
      %idxIndex = arith.index_cast %idx : i32 to index
      %old = memref.load %A[%idxIndex] : memref<1024xi64>
      %one = arith.constant 1 : i64
      %new = arith.addi %old, %one : i64
      memref.store %new, %A[%idxIndex] : memref<1024xi64>
    }
    gpu.terminator
  }
  return
}
