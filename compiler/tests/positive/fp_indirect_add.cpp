// Plan D completion: FP indirect RMW (fadd) -> relaxed FP contract.
#include <cstddef>
extern "C" void fp_indirect_add(const int *idx, const float *delta,
                                float *out, long long n) {
  for (long long i = 0; i < n; ++i) out[idx[i]] += delta[i];
}
