add_mlir_tool(semantic-leases-opt
  semantic-leases-opt.cpp
)

# Our own library is not part of the MLIR dylib.
target_link_libraries(semantic-leases-opt PRIVATE SemanticLeasesPass)

# MLIR is built as a dylib on this toolchain: link through
# mlir_target_link_libraries so components resolve to libMLIR instead
# of static archives (mixing both would register dialects twice).
# Distro MLIR packages (e.g. Ubuntu 24.04 libmlir-18-dev) do not ship
# that macro; there the component targets are plain shared libraries,
# so fall back to target_link_libraries with the same list.
if(COMMAND mlir_target_link_libraries)
  mlir_target_link_libraries(semantic-leases-opt PRIVATE
    MLIRMlirOptMain
    MLIRAffineDialect
    MLIRArithDialect
    MLIRFuncDialect
    MLIRLLVMDialect
    MLIRLinalgDialect
    MLIRTensorDialect
    MLIRMemRefDialect
    MLIRSCFDialect
    MLIRGPUDialect
    MLIRParser
    MLIRIR
    MLIRPass
    MLIRSupport
  )
else()
  target_link_libraries(semantic-leases-opt PRIVATE
    MLIRMlirOptMain
    MLIRAffineDialect
    MLIRArithDialect
    MLIRFuncDialect
    MLIRLLVMDialect
    MLIRLinalgDialect
    MLIRTensorDialect
    MLIRMemRefDialect
    MLIRSCFDialect
    MLIRGPUDialect
    MLIRParser
    MLIRIR
    MLIRPass
    MLIRSupport
  )
endif()
