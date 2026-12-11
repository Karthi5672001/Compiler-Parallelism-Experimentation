#include <cstddef>
#include <cstdint>

// Index and output bases reduce to the same underlying buffer:
// the pass must conservatively emit nothing.
extern "C" void potentially_aliased(std::uint64_t *buf, long long n) {
  const int *index = reinterpret_cast<const int *>(buf);
  for (long long i = 0; i < n; ++i) {
    buf[static_cast<std::size_t>(index[i])] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
