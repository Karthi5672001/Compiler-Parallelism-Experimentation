#include <cstddef>
#include <cstdint>

// Constant trip count: the pass must derive evidence budgets from the
// loop bound rather than emitting the generic 4096 window (BUGS #13).
extern "C" void indirect_add_constant_trip(const int *index,
                                           std::uint64_t *A) {
  for (int i = 0; i < 1024; ++i) {
    A[static_cast<std::size_t>(index[i])] += 1;
  }
}
