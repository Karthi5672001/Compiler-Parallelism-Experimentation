// Demo workload for LLVM IR generation:
//
//   clang++ -O0 -Xclang -disable-O0-optnone -emit-llvm -S \
//     indirect_update_demo.cpp -o indirect_update_demo.ll
//
// The indirect-update pass should recognise
//   A[index[i]] += (i + 1)
// and emit contract_from_llvm.json.

#include <cstddef>
#include <cstdint>

extern "C" void indirect_update_demo(const int *index,
                                     std::uint64_t *A,
                                     long long n) {
  for (long long i = 0; i < n; ++i) {
    A[static_cast<std::size_t>(index[i])] +=
        static_cast<std::uint64_t>(i + 1);
  }
}
