#include <cstddef>
#include <cstdint>

// Paired with affine.mlir. The index-array subscript is the affine
// function 2*i + 1; constant trip count 1024.
extern "C" void affine(const int *index, std::uint64_t *A) {
  for (long long i = 0; i < 1024; ++i) {
    A[static_cast<std::size_t>(index[2 * i + 1])] += 1;
  }
}
