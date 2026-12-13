add_mlir_library(SemanticLeasesPass
  SemanticLeasesPass.cpp

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRGPUDialect
  MLIRIR
  MLIRPass
  MLIRSupport
)
