#include <cstddef>
#include <cstdint>

// Regression test for multi-function scoping (BUGS #12/#10): each
// function contains its own indirect-update loop. The module-level
// pass must emit one document containing both regions with their
// owning function recorded, instead of the last function overwriting
// the first function's contract.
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
