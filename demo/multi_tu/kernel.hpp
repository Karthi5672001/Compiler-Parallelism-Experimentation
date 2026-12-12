#pragma once

#include <cstddef>
#include <cstdint>

// Scatter-add kernels defined in kernel.cpp / worker.cpp. The
// Semantic Leases pass recognises their indirect-update loops in
// the linked module and emits contract regions for them.

// A[index[i]] += 1 for i in [0, n)
void scatter_add(const int *index, std::uint64_t *A, long long n);

// B[table[i]] += 2 for i in [0, n)
void gather_add2(const int *table, std::uint64_t *B, long long n);
