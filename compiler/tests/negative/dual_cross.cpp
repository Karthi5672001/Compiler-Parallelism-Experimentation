#include <cstddef>
#include <cstdint>

// Second loop reads the first loop's output: fusing would move
// reads before later iterations' writes. Fusion must refuse.
extern "C" void dual_cross(const int *__restrict__ idx,
                           const std::uint64_t *__restrict__ w2,
                           std::uint64_t *__restrict__ A,
                           std::uint64_t *__restrict__ B, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[idx[i]] += 1;
  }
  for (long long i = 0; i < n; ++i) {
    B[idx[i]] += w2[i] + A[idx[i]];
  }
}
