#include <cstdint>
#include <algorithm>
extern "C" void f(const int *index, std::uint64_t *A, long long n) {
  for (long long i = 0; i < n; ++i) A[index[i]] = std::min(A[index[i]], static_cast<std::uint64_t>(i + 1));
}
