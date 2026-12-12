// Plan B: dynamic-width 2-D stencil via nested GEPs (VLA form).
void gsd(int n, int a[n][n]) {
  for (int i = 1; i < n - 1; ++i)
    for (int j = 1; j < n - 1; ++j)
      a[i][j] += a[i - 1][j] + a[i][j - 1];
}
