#include <cstddef>
#include <cstdint>

// Mixed cast gather: int64 delta widened to double per iteration.
// The delta base would name an i64 buffer under a 64-bit FP
// contract, and the schema has no delta-cast field -> the delta
// element type cannot be made exact. Refusal.
extern "C" void fp_mixed_in(const int *idx, const std::int64_t *w,
                            double *out, long long n) {
  for (long long i = 0; i < n; ++i)
    out[idx[i]] += static_cast<double>(w[i]);
}
