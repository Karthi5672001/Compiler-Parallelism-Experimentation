#include <cstddef>
#include <cstdint>

// Plan P Phase 3b: adjacent dual-scatter loops sharing one index
// stream. The fusion pass (indirect-update-fuse) may fuse these
// into one loop (disjoint __restrict__ outputs, identical trip and
// index expressions); the indirect-update pass then emits two
// regions from the fused loop.
extern "C" void dual_scatter(const int *__restrict__ idx,
                             const std::uint64_t *__restrict__ w1,
                             const std::uint64_t *__restrict__ w2,
                             std::uint64_t *__restrict__ A,
                             std::uint64_t *__restrict__ B, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[idx[i]] += w1[i];
  }
  for (long long i = 0; i < n; ++i) {
    B[idx[i]] += w2[i];
  }
}
