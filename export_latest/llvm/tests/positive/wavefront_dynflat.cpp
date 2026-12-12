// Plan B: dynamic-width flattened stencil a[i*n+j].
void gsdf(int *a, int n) {
  for (int i = 1; i < n - 1; ++i)
    for (int j = 1; j < n - 1; ++j)
      a[i * n + j] += a[(i - 1) * n + j] + a[i * n + j - 1];
}
