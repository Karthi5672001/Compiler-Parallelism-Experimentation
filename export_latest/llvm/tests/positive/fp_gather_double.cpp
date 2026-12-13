// Plan D: FP indirect RMW at double width (gather delta).
#include <cstddef>
extern "C" void fp_gather_double(const int *idx, const double *delta,
                                 double *out, long long n) {
  for (long long i = 0; i < n; ++i) out[idx[i]] += delta[i];
}
