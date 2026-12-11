// Semantic Leases MLIR pass interface.

#ifndef SEMANTIC_LEASES_PASS_H
#define SEMANTIC_LEASES_PASS_H

#include <memory>

namespace mlir {
class Pass;
}  // namespace mlir

std::unique_ptr<mlir::Pass> createSemanticLeasesPass();

// Registers the pass with MLIR's global registry so that
// semantic-leases-opt can parse it from a pass pipeline.
void registerSemanticLeasesPasses();

#endif  // SEMANTIC_LEASES_PASS_H
