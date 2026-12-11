#include <cstddef>
#include <cstdint>

// Two distinct GEP SSA values derived from the same buffer. They must
// still be recognized as potentially aliasing bases (BUGS #14a).
extern "C" void gep_aliased(std::uint64_t *buf, long long n, long long k) {
  const int *index = reinterpret_cast<const int *>(buf + k);
  std::uint64_t *A = buf + k;
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
