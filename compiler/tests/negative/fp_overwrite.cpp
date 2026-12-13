#include <cstddef>

// FP overwrite gather. The gather/overwrite branch is integer
// i64 only; FP overwrite has no executor FP path. Refusal.
extern "C" void fp_overwrite(const int *idx, const double *src,
                             double *out, long long n) {
  for (long long i = 0; i < n; ++i) out[idx[i]] = src[i];
}
