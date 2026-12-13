#include <cstddef>

// FP IV-work delta: (double)(i+1). The runtime work delta is
// integer (i+1)*scale bits; reinterpreted as double that is
// denormal garbage, not (double)(i+1). Not representable in the
// contract -> refusal (previously emitted as kind=work).
extern "C" void fp_work(const int *idx, double *out, long long n) {
  for (long long i = 0; i < n; ++i)
    out[idx[i]] += static_cast<double>(i + 1);
}
