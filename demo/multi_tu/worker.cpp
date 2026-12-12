#include "kernel.hpp"

void gather_add2(const int *table, std::uint64_t *B, long long n) {
    for (long long i = 0; i < n; ++i) {
        B[static_cast<std::size_t>(table[i])] += 2;
    }
}
