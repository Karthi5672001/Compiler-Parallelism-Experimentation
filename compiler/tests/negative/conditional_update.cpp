#include <cstddef>
#include <cstdint>

// Conditional indirect update. Acceptable outcomes: no contract,
// or a contract with exactly the same obligations (bounds required,
// addition/integer_modular, conflict-free preferred). It must never
// emit stronger claims.
extern "C" void conditional_update(const int *index, std::uint64_t *A,
                                   long long n) {
  for (long long i = 0; i < n; ++i) {
    if ((i & 1LL) == 0) {
      A[static_cast<std::size_t>(index[i])] +=
          static_cast<std::uint64_t>(i + 1);
    }
  }
}
