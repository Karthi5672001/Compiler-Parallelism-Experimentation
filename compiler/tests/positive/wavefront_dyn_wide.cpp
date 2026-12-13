// Plan B: dynamic-width flattened stencil with beyond-8 negative
// column offset (j-12). Provable: multiplier SSA == loop bound
// SSA (same n) and constant start 16 >= 12, so columns never wrap.
void gsdf_wide(int *a, int n) {
  for (int i = 1; i < n - 1; ++i)
    for (int j = 16; j < n - 1; ++j)
      a[i * n + j] += a[(i - 1) * n + j - 12] + a[i * n + j - 1];
}
