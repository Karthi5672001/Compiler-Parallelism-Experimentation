#include <cstdint>
extern "C" void f(const int *index, const std::uint64_t *B, std::uint64_t *A, long long n) {
  for (long long i = 0; i < n; ++i) A[index[i]] += B[i];
}
