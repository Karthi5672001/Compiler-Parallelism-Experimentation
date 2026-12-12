// Plan B negative: dependence (1,-1) has level sum 0 under (1,1) -
// must NOT emit a wavefront region.
void bad(int *a) {
  for (int i = 1; i < 63; ++i)
    for (int j = 1; j < 63; ++j)
      a[i * 64 + j] += a[(i + 1) * 64 + j - 1];
}
