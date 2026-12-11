#include <cstddef>
#include <cstdint>

// Regression test for BUGS.md #13: the update sits in straight-line
// code, not inside a loop, so there is no trip count or parallel
// region to certify. The pass must refuse it.
extern "C" void straight_line_update(const int *index, std::uint64_t *A) {
  A[static_cast<std::size_t>(index[0])] += 1;
}
