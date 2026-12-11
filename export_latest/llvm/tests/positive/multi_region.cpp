#include <cstddef>
#include <cstdint>

// Two independent indirect-update loops in one function. Both regions
// must be emitted (BUGS #12 / issue E), with deterministic ids.
extern "C" void multi_region(const int *index, std::uint64_t *A,
                             std::uint64_t *B, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] += 1;
  }
  for (long long i = 0; i < n; ++i) {
    B[static_cast<std::size_t>(index[i])] += 2;
  }
}
