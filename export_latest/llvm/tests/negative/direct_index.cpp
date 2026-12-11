#include <cstdint>

// Direct-index loop: no indirect pattern, must emit nothing.
extern "C" void direct_index(std::uint64_t *A, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[i] += 1;
  }
}
