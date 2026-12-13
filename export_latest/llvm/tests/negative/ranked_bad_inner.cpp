#include <cstddef>
#include <cstdint>

// Ranked shape but the index subscript is scaled (index[j*2]),
// not the plain inner IV: refused rather than emitted as a
// wrong-model flat region.
extern "C" void ranked_bad_inner(const int *index, std::uint64_t *A) {
  for (long long i = 0; i < 64; ++i) {
    for (long long j = 0; j < 64; ++j) {
      A[static_cast<std::size_t>(i * 64 + index[j * 2])] +=
          static_cast<std::uint64_t>(1);
    }
  }
}
