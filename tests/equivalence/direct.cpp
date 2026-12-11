#include <cstddef>
#include <cstdint>

// Paired with direct.mlir. Dynamic trip count: both frontends must emit
// trip_count -1 and default evidence budgets.
extern "C" void direct(const int *index, std::uint64_t *A, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] += 1;
  }
}
