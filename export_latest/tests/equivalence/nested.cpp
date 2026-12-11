#include <cstddef>
#include <cstdint>

// Paired with nested.mlir. The update belongs to the inner loop; the
// contract's trip count is the inner trip count (8), not the outer's.
extern "C" void nested(const int *index, std::uint64_t *A) {
  for (long long i = 0; i < 8; ++i) {
    for (long long j = 0; j < 8; ++j) {
      A[static_cast<std::size_t>(index[j])] += 1;
    }
  }
}
