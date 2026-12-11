#include <cstddef>
#include <cstdint>

// Signed reduction: clang emits `add nsw i64`, so overflow is poison.
// The pass must not emit an "integer_modular" contract for this add.
extern "C" void overflow_nsw(const int *index, std::int64_t *A,
                             long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] += 1;
  }
}
