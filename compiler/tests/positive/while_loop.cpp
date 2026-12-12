#include <cstdint>
extern "C" void f(const int *index, std::uint64_t *A, long long n) {
  long long i = 0;
  while (i < n) {
    A[index[i]] += static_cast<std::uint64_t>(i + 1);
    ++i;
  }
}
