// Plan B S4: wider stencil (offsets -2), constant width 64.
void gs2(int *a) {
  for (int i = 2; i < 62; ++i)
    for (int j = 2; j < 62; ++j)
      a[i * 64 + j] += a[(i - 2) * 64 + j] + a[i * 64 + j - 2];
}
