// Plan B S4 negative: same beyond-8 column offsets as
// wavefront_huge2d but j starts at 0, so j-12 wraps below the
// row edge (and j+14 can wrap past it). The margin proof must
// refuse: a wrapped column changes the true cell coordinates
// and could mask an unsafe level schedule.
void gs_huge_nm(int *a) {
  for (int i = 24; i < 48; ++i)
    for (int j = 0; j < 48; ++j)
      a[i * 64 + j] += a[(i - 20) * 64 + j - 12] +
                       a[(i - 24) * 64 + j + 14] +
                       a[(i + 12) * 64 + j - 3];
}
