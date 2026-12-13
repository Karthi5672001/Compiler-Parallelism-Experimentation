// PIC cloud-in-cell deposition probe: four stores per particle.
#include <cstdint>
#include <cstddef>

extern "C" void deposit_cic4(const int *idx, const std::uint64_t *w0,
                             const std::uint64_t *w1,
                             const std::uint64_t *w2,
                             const std::uint64_t *w3, std::uint64_t *rho,
                             long long G, long long n) {
  for (long long p = 0; p < n; ++p) {
    const long long c = idx[p];
    rho[c] += w0[p];
    rho[c + 1] += w1[p];
    rho[c + G] += w2[p];
    rho[c + G + 1] += w3[p];
  }
}
