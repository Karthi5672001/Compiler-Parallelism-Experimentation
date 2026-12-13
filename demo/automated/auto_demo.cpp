// A1 acceptance demo: ordinary kernel, ordinary call site, no
// runtime API anywhere in this file. Built WITHOUT
// --semantic-leases-automate it runs the plain loop; built WITH
// it, the pass inserts a preheader dispatch and the loop body
// executes (or not) through the leased pipeline automatically.
//
//   bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
//       --semantic-leases-automate --semantic-leases-out=auto_contract.json \
//       -I semantic-leases-v5_16/include -O2 -o auto_demo \
//       demo/automated/auto_demo.cpp
//   ./auto_demo
//   SL_PROFILE=1 ./auto_demo    # shows leased modes taken

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

// Same arithmetic as the runtime's work(i, 1) delta (mirrors
// demo/benefit): the recognised work-delta region replays exactly
// this function inside the executor.
__attribute__((always_inline)) static inline std::uint64_t demo_work(
    long long i) {
    std::uint64_t x = static_cast<std::uint64_t>(i + 1);
    for (int k = 0; k < 20; ++k) {
        x = x * 1664525 + 1013904223;
        x ^= (x >> 13);
    }
    return x & 1023;
}

extern "C" void scatter_kernel(const int *index, std::uint64_t *A,
                               long long n) {
    for (long long i = 0; i < n; ++i) {
        A[static_cast<std::size_t>(index[i])] += demo_work(i);
    }
}

int main() {
    const long long n = 2048000;
    const long long block = 4096;
    std::vector<int> index(static_cast<std::size_t>(n));
    std::mt19937 rng(20261212);
    std::vector<int> perm(static_cast<std::size_t>(block));
    std::iota(perm.begin(), perm.end(), 0);
    for (long long base = 0; base < n; base += block) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (long long j = 0; j < block; ++j) {
            index[static_cast<std::size_t>(base + j)] =
                static_cast<int>(base + perm[static_cast<std::size_t>(j)]);
        }
    }
    std::vector<std::uint64_t> got(static_cast<std::size_t>(n), 0);
    std::vector<std::uint64_t> oracle(static_cast<std::size_t>(n), 0);
    scatter_kernel(index.data(), got.data(), n);
    for (long long i = 0; i < n; ++i) {
        oracle[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            demo_work(i);
    }
    const bool same = (got == oracle);
    std::printf("results identical: %s\n", same ? "yes" : "NO");
    return same ? 0 : 1;
}
