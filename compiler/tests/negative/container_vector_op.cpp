#include <cstddef>
#include <cstdint>
#include <vector>

// Container-indirect form: std::vector operator[] on both streams.
// At -O0 these are calls (no recognisable loop shape; unknown-call
// policy refuses). After inlining at higher optimisation they become
// field-loaded data pointers, which are memory-derived bases and
// likewise not exactly nameable (see container_field_ptr). Refusal
// stays in standalone mode.
extern "C" void container_vector_op(std::vector<std::uint64_t> &A,
                                    const std::vector<int> &idx,
                                    long long n) {
  for (long long i = 0; i < n; ++i)
    A[static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])] +=
        static_cast<std::uint64_t>(i + 1);
}
