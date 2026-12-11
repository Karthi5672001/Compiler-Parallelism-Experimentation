#include <cstddef>
#include <cstdint>

// Paired with aliased.mlir. The index is read from the same buffer that
// is updated, so index and output bases may alias; both frontends must
// refuse the region.
extern "C" void aliased(std::uint64_t *A) {
  for (long long i = 0; i < 1024; ++i) {
    A[static_cast<std::size_t>(A[i])] += 1;
  }
}
