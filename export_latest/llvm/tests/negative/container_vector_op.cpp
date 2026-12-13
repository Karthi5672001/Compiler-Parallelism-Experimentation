#include <cstddef>
#include <cstdint>
#include <vector>

// Container-indirect form: std::vector operator[] on both streams.
// At -O0 these are calls (no recognisable loop shape; unknown-call
// policy refuses). After inlining at higher optimisation they become
// field-loaded data pointers, which resolve to (root, offset 0)
// container bases under schema v2 (see container_two_fields).
// Refusal stays in standalone -O0 mode.
extern "C" void container_vector_op(std::vector<std::uint64_t> &A,
                                    const std::vector<int> &idx,
                                    long long n) {
  for (long long i = 0; i < n; ++i)
    A[static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])] +=
        static_cast<std::uint64_t>(i + 1);
}
