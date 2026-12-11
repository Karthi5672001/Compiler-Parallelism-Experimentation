#include <cstddef>
#include <cstdint>

// V7.0 Tier-2: restrict parameters give LLVM AA a NoAlias proof for
// the index/output bases, so the pass must emit the region with
// index_output_alias=proved_disjoint (instead of a runtime
// obligation). The loop shape is identical to indirect_add.cpp.
extern "C" void indirect_add_noalias(const int *__restrict__ index,
                                     std::uint64_t *__restrict__ A,
                                     long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
