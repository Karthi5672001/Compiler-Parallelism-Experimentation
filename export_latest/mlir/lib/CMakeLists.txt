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
  MLIRIR
  MLIRPass
  MLIRSupport
)
