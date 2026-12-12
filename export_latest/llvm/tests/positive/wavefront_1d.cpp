// Plan B: 1-D blocked recurrence with constant distance 4.
void rec(int *a, int n) {
  for (int i = 4; i < n; ++i) a[i] += a[i - 4];
}
