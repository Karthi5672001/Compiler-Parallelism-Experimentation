// Plan B S4: beyond-8 affine residuals (rows -20/-24/+12,
// columns -12/+14/-3) at constant width 64. Wide column offsets
// require the margin proof: j in [16,48) keeps every access
// column inside [0,64) (16-12 >= 0, 47+14 < 64), so the cell
// decomposition is exact with no row-edge wrap.
void gs_huge(int *a) {
  for (int i = 24; i < 48; ++i)
    for (int j = 16; j < 48; ++j)
      a[i * 64 + j] += a[(i - 20) * 64 + j - 12] +
                       a[(i - 24) * 64 + j + 14] +
                       a[(i + 12) * 64 + j - 3];
}
