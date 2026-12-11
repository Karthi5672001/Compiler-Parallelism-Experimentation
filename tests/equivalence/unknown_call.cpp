#include <cstddef>
#include <cstdint>

extern "C" void sink();

// Paired with unknown_call.mlir. Both frontends emit the region but
// must record effects.unknown_calls = true.
extern "C" void unknown_call(const int *index, std::uint64_t *A) {
  for (long long i = 0; i < 1024; ++i) {
    A[static_cast<std::size_t>(index[i])] += 1;
    sink();
  }
}
