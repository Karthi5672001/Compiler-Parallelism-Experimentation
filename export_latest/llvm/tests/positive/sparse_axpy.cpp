#include <cstddef>
#include <cstdint>

// Second workload family: sparse y[col[j]] += x[j]. The added value
// comes from another array (not a reload of y), which the pass must
// still recognise as the supported addition reduction.
extern "C" void sparse_axpy(const int *col, const std::uint64_t *x,
                            std::uint64_t *y, long long n) {
  for (long long j = 0; j < n; ++j) {
    y[static_cast<std::size_t>(col[j])] += x[j];
  }
}
