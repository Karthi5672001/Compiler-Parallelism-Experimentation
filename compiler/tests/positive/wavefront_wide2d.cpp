// Plan B S4: wider stencil (offsets (-3,-5) and (-5,0), constant
// width 64) -- beyond the old +-4 residual emission bound.
void gs_wide(int *a) {
  for (int i = 5; i < 59; ++i)
    for (int j = 5; j < 59; ++j)
      a[i * 64 + j] += a[(i - 3) * 64 + j - 5] + a[(i - 5) * 64 + j];
}
