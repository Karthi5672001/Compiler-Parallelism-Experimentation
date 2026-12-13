#include <cstddef>

// FP subtraction RMW. The certified FP segment ladder covers
// addition only (error bounds for segment sums); there is no
// certified subtraction segment semantics. Refusal.
extern "C" void fp_sub(const int *idx, const double *delta, double *out,
                       long long n) {
  for (long long i = 0; i < n; ++i) out[idx[i]] -= delta[i];
}
