// Plan B: dynamic-width flattened stencil with beyond-8 POSITIVE
// column offset (j+12) read from 13 rows above. Provable: the
// read cell (i-13, j+12) is on an earlier anti-diagonal than the
// write (i, j), multiplier SSA == loop-bound SSA (same n), and
// the bound carries slack C=13 >= 12 (j < n-13, so j+12 < n=W).
void gsdf_wp(int *a, int n) {
  for (int i = 13; i < n - 1; ++i)
    for (int j = 0; j < n - 13; ++j)
      a[i * n + j] += a[(i - 13) * n + j + 12] + a[i * n + j - 1];
}
