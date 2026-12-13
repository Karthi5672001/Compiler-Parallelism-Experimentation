#include <cstddef>
#include <cstdint>

// Schema v2 ranked destination (LLVM side): nested loops with
// flat destination i*64 + index[j]. Emits row_stride_elems=64
// with trip_count=64 (inner trip); the runtime materialises
// flat[k] = (k/64)*64 + idx[k]. Constant delta only (a
// work-shaped delta on the inner IV would not reproduce under
// the flattened stream).
extern "C" void ranked_indirect(const int *index, std::uint64_t *A) {
  for (long long i = 0; i < 64; ++i) {
    for (long long j = 0; j < 64; ++j) {
      A[static_cast<std::size_t>(i * 64 + index[j])] +=
          static_cast<std::uint64_t>(1);
    }
  }
}
