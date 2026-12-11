#include <cstddef>
#include <cstdint>

extern "C" void sink_value(long long n);

// Pattern intact, but an unrelated call exists in the function:
// emission is allowed only with unknown_calls=true.
extern "C" void unknown_call_elsewhere(const int *index,
                                       std::uint64_t *A, long long n) {
  if (n > 0) {
    sink_value(n);
  }
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
