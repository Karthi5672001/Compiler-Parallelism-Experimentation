#include <cstddef>
#include <cstdint>

// Adjacent dual-scatter loops with different trip counts: fusion
// must refuse (iteration spaces differ).
extern "C" void dual_diff_trip(const int *__restrict__ idx,
                               const std::uint64_t *__restrict__ w1,
                               const std::uint64_t *__restrict__ w2,
                               std::uint64_t *__restrict__ A,
                               std::uint64_t *__restrict__ B, long long n,
                               long long m) {
  for (long long i = 0; i < n; ++i) {
    A[idx[i]] += w1[i];
  }
  for (long long i = 0; i < m; ++i) {
    B[idx[i]] += w2[i];
  }
}
