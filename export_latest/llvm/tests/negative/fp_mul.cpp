#include <cstddef>

// FP multiplication RMW. No multiplication reduction exists in
// the schema enum and no certified product-segment semantics
// exist in the runtime. Refusal.
extern "C" void fp_mul(const int *idx, const double *delta, double *out,
                       long long n) {
  for (long long i = 0; i < n; ++i) out[idx[i]] *= delta[i];
}
