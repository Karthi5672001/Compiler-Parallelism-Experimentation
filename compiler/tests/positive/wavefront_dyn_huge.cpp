// Plan B: dynamic-width flattened stencil with beyond-8 ROW
// offsets (-20/-24). Row offsets never wrap, so they widen to
// +-32 unconditionally; column offsets stay in the +-8 band.
void gsdf_huge(int *a, int n) {
  for (int i = 20; i < n; ++i)
    for (int j = 2; j < n - 1; ++j)
      a[i * n + j] += a[(i - 20) * n + j - 2] + a[(i - 24) * n + j];
}
