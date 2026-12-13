#include <cstddef>
#include <cstdint>

// Ranked shape but the inner trip count is dynamic: the
// runtime materialisation needs a static trip_count, so the
// pass must refuse (and must NOT fall through to a flat
// contract, which would misdescribe the destination).
extern "C" void ranked_dynamic_trip(const int *index,
                                    std::uint64_t *A, long long n) {
  for (long long i = 0; i < 64; ++i) {
    for (long long j = 0; j < n; ++j) {
      A[static_cast<std::size_t>(i * 64 + index[j])] +=
          static_cast<std::uint64_t>(1);
    }
  }
}
