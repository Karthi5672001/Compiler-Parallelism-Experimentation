// Plan B negative (dependence): beyond-8 positive column offset
// read from just one row above ((i-1, j+12)) sits on a LATER
// anti-diagonal than the write (i, j) -- wavefront-unsafe even
// though the bound slack (C=13) proves no wrap. Must refuse.
void gsdf_wpd(int *a, int n) {
  for (int i = 1; i < n - 1; ++i)
    for (int j = 0; j < n - 13; ++j)
      a[i * n + j] += a[(i - 1) * n + j + 12] + a[i * n + j - 1];
}
