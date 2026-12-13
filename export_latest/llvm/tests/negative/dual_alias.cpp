#include <cstddef>
#include <cstdint>

// Dual-scatter shape without restrict: outputs may alias, so
// fusion must refuse (fused partial order could change results
// when A and B overlap).
extern "C" void dual_alias(const int *idx, const std::uint64_t *w1,
                           const std::uint64_t *w2, std::uint64_t *A,
                           std::uint64_t *B, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[idx[i]] += w1[i];
  }
  for (long long i = 0; i < n; ++i) {
    B[idx[i]] += w2[i];
  }
}
