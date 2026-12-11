#include <cstddef>
#include <cstdint>

extern "C" std::uint64_t helper_value(long long i);

// In-loop unknown call: if a contract is emitted at all, it must
// carry unknown_calls=true (the runtime loader rejects that).
extern "C" void unknown_call(const int *index, std::uint64_t *A,
                             long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] += helper_value(i);
  }
}
