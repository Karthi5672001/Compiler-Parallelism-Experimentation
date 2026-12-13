// Plan B S4: strided-column stencil (column coefficient 2):
// row stride 64 elements, inner trip 32 iterations, so the
// claimed wavefront width is the trip count (32), not 64.
void gs_stride2(int *a) {
  for (int i = 1; i < 63; ++i)
    for (int j = 0; j < 32; ++j)
      a[i * 64 + 2 * j] += a[(i - 1) * 64 + 2 * j] + a[i * 64 + 2 * j - 2];
}
