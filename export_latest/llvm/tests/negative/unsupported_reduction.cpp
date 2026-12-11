#include <cstddef>
#include <cstdint>

// Multiplication is not the supported addition reduction.
extern "C" void unsupported_reduction(const int *index,
                                      std::uint64_t *A, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] *=
        static_cast<std::uint64_t>(i + 1);
  }
}
