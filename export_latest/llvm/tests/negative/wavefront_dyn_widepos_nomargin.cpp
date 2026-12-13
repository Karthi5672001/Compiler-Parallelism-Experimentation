// Plan B negative: same dependence-safe shape ((i-13, j+12),
// earlier anti-diagonal) but bound slack only C=1 (j < n-1), so
// j+12 can reach n+10 >= W and wrap past the row edge. The
// margin proof must refuse (no wavefront region).
void gsdf_wpnm(int *a, int n) {
  for (int i = 13; i < n - 1; ++i)
    for (int j = 0; j < n - 1; ++j)
      a[i * n + j] += a[(i - 13) * n + j + 12] + a[i * n + j - 1];
}
