// Plan B negative: same beyond-8 negative column offset but
// j starts at 0, so j-12 wraps below the row edge. The margin
// proof must refuse (no wavefront region).
void gsdf_nm(int *a, int n) {
  for (int i = 1; i < n - 1; ++i)
    for (int j = 0; j < n - 1; ++j)
      a[i * n + j] += a[(i - 1) * n + j - 12] + a[i * n + j - 1];
}
