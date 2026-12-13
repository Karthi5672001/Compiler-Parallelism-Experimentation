// Plan D: FP indirect RMW with constant delta. The contract
// encodes the IEEE double bit pattern of 1.5 as the integer
// delta constant (4609434218613702656); the runtime parser
// recovers the bits via int64 -> uint64.
#include <cstddef>
extern "C" void fp_const(const int *idx, double *out, long long n) {
  for (long long i = 0; i < n; ++i) out[idx[i]] += 1.5;
}
