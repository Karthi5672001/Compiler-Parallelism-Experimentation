#include <cstdint>
#include <cstdio>
#include <vector>

#include "kernel.hpp"

int main() {
    const long long n = 100000;
    std::vector<int> index(static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>((i * 2654435761u) % 1024);
    }
    std::vector<std::uint64_t> A(1024, 0), B(1024, 0);
    std::vector<std::uint64_t> expectedA(1024, 0), expectedB(1024, 0);

    scatter_add(index.data(), A.data(), n);
    gather_add2(index.data(), B.data(), n);
    for (long long i = 0; i < n; ++i) {
        expectedA[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] += 1;
        expectedB[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] += 2;
    }

    const bool ok = (A == expectedA) && (B == expectedB);
    std::printf("multi_tu demo: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
