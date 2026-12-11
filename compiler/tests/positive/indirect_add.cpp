#include <cstddef>
#include <cstdint>

extern "C" void indirect_add(const int *index, std::uint64_t *A,
                             long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
