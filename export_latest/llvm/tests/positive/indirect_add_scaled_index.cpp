#include <cstddef>
#include <cstdint>

// Index expression, not a bare load: the pass must trace
// (index[i] * 2) & 1023 back to the index-array load.
extern "C" void indirect_add_scaled_index(const int *index,
                                          std::uint64_t *A,
                                          long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>((index[i] * 2) & 1023)] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
