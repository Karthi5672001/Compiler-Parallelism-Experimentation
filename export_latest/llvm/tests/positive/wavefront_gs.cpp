// Plan B: integer Gauss-Seidel-like stencil, constant width 64.
void gs(int *a) {
  for (int i = 1; i < 63; ++i)
    for (int j = 1; j < 63; ++j)
      a[i * 64 + j] += a[(i - 1) * 64 + j] + a[i * 64 + j - 1];
}
