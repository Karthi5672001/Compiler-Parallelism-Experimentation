#include <cstddef>
#include <cstdint>

// Paired with multi_function.mlir. Two functions each contain one
// indirect-update region; both frontends must emit both regions in one
// document (region order is module order).
extern "C" void fn_a(const int *index, std::uint64_t *A, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] += 1;
  }
}

extern "C" void fn_b(const int *index, std::uint64_t *B, long long n) {
  for (long long i = 0; i < n; ++i) {
    B[static_cast<std::size_t>(index[i])] += 2;
  }
}
