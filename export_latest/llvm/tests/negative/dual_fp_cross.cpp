#include <cstddef>
#include <cstdint>

// FP dual-scatter where the second loop reads the first loop's
// output: fusion must refuse (cross-load aliasing).
extern "C" void dual_fp_cross(const int *__restrict__ idx,
                              const float *__restrict__ w2,
                              float *__restrict__ A,
                              float *__restrict__ B, long long n) {
  for (long long i = 0; i < n; ++i) {
    A[idx[i]] += 1.0f;
  }
  for (long long i = 0; i < n; ++i) {
    B[idx[i]] += w2[i] + A[idx[i]];
  }
}
