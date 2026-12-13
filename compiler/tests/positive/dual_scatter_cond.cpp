#include <cstddef>
#include <cstdint>

// Plan P Phase 3b extension: second loop body is multi-block
// (conditional store). Fusion must clone the whole block chain
// (cond/then/join) into the first loop's latch.
extern "C" void dual_scatter_cond(const int *__restrict__ idx,
                                  const std::uint64_t *__restrict__ w1,
                                  const std::uint64_t *__restrict__ w2,
                                  std::uint64_t *__restrict__ A,
                                  std::uint64_t *__restrict__ B,
                                  long long n) {
  for (long long i = 0; i < n; ++i) {
    A[idx[i]] += w1[i];
  }
  for (long long i = 0; i < n; ++i) {
    if (w2[i] & 1) {
      B[idx[i]] += w2[i];
    }
  }
}
