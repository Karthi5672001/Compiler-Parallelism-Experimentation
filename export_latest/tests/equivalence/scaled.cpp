#include <cstddef>
#include <cstdint>

// Paired with scaled.mlir. The index-array subscript is 2*i, a pure
// scaling of the induction variable; constant trip count 1024.
extern "C" void scaled(const int *index, std::uint64_t *A) {
  for (long long i = 0; i < 1024; ++i) {
    A[static_cast<std::size_t>(index[2 * i])] += 1;
  }
}
