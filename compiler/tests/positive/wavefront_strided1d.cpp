// Plan B: 1-D blocked recurrence with stride 2 and constant
// iteration distance 2 (element offsets 0 and -4 at coeff 2).
void rec2(int *a, int n) {
  for (int i = 4; i < n; ++i) a[2 * i] += a[2 * i - 4];
}
