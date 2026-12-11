#include <cstddef>
#include <cstdint>

// 64-bit index loads (different integer width) and explicit casts.
extern "C" void indirect_add_cast(const long long *index,
                                  std::uint64_t *A, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(
          static_cast<unsigned long long>(index[i]))] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
