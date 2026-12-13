#include <cstddef>
#include <cstdint>

// Plan P Phase 3b extension: FP dual-scatter loops (fadd RMW on
// float outputs) share the fusion criteria with the integer
// form: identical trip/index, disjoint restrict outputs. The
// fused loop preserves per-output iteration order, so results
// are bitwise identical to the unfused pair.
extern "C" void dual_scatter_fp(const int *__restrict__ idx,
                                const float *__restrict__ w1,
                                const float *__restrict__ w2,
                                float *__restrict__ A,
                                float *__restrict__ B, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[idx[i]] += w1[i];
  }
  for (long long i = 0; i < n; ++i) {
    B[idx[i]] += w2[i];
  }
}
