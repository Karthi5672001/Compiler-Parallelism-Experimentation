#include <cstddef>
#include <cstdint>

// The index-array subscript is a genuine affine function of the loop
// induction variable: 2*i + 1. The contract must record scale/offset
// instead of discarding the expression (BUGS #15).
extern "C" void indirect_add_affine_index(const int *index,
                                          std::uint64_t *A, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[2 * i + 1])] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
