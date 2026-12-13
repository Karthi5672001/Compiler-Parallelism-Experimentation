#include <cstddef>
#include <cstdint>

// Mixed cast gather: double delta truncated to uint64 per
// iteration. Same exactness barrier as fp_mixed_in (delta
// element type differs from the contract value width; no
// delta-cast field in the schema). Refusal.
extern "C" void fp_mixed_out(const int *idx, const double *d,
                             std::uint64_t *out, long long n) {
  for (long long i = 0; i < n; ++i)
    out[idx[i]] += static_cast<std::uint64_t>(d[i]);
}
