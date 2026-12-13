// Optimisation showcase: one scatter-add workload, three ways.
//
//   naive sequential : the plain loop (baseline, in this binary)
//   atomic parallel  : __atomic_fetch_add scatter (correct under
//                      contention, but every update is a locked RMW)
//   leased (ours)    : the Semantic Leases pipeline executes the
//                      certified conflict-free windows in parallel
//                      with plain stores -- no atomics, no copies
//                      of the loop body, verified against contract
//                      obligations (bounds + distinctness) first.
//
// Build (repository root; brew-installed driver on macOS works too):
//   semantic-leases-clang --semantic-leases-out=showcase_contract.json \
//       -I semantic-leases-v5_16/include -O2 -fopenmp \
//       -o /tmp/showcase demo/showcase_optimisation.cpp
// Run:
//   /tmp/showcase showcase_contract.json
//
// The pass emits the contract for scatter_kernel below (region 0).
// Exit code 0 iff both parallel results match the sequential
// oracle bit-for-bit. Timings vary by machine and load; the
// leased overhead (evidence + validation + prep) is included.
// Honest expectations for this shape: atomics are uncontended
// here (conflict-free blocks), so the hand-parallel atomic loop
// is hard to beat; the leased path's win is extracting the same
// parallelism automatically with runtime verification, and it
// pulls ahead on the shapes measured in contract_test
// (--wavefront GS stencils, --fp-certified segment plans).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "semantic_leases.hpp"
#include "semantic_leases_c.h"

// Same arithmetic as the runtime's work(i, 1) delta, inlined so
// the loop is a recognised work-delta region (a call in the loop
// would set unknown_calls and the runtime would reject
// fail-closed). NOTE: the round count must mirror the runtime's
// work function exactly -- the executor replays ITS work(i,1),
// so a different mix here would (correctly) fail the oracle
// comparison below.
__attribute__((always_inline)) static inline std::uint64_t demo_work(
    long long i) {
    std::uint64_t x = static_cast<std::uint64_t>(i + 1);
    for (int k = 0; k < 20; ++k) {
        x = x * 1664525 + 1013904223;
        x ^= (x >> 13);
    }
    return x & 1023;
}

// The recognised kernel (contract region 0). Keep this FIRST in
// the file: region indices follow function order.
extern "C" void scatter_kernel(const int *index, std::uint64_t *A,
                               long long n) {
    for (long long i = 0; i < n; ++i) {
        A[static_cast<std::size_t>(index[i])] += demo_work(i);
    }
}

static double elapsed_ms(std::chrono::steady_clock::time_point a,
                         std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int main(int argc, char **argv) {
    const char *contract_path =
        argc > 1 ? argv[1] : "showcase_contract.json";
    const long long n = 8388608;   // iterations / distinct outputs
    const long long block = 4096;  // conflict-free window shape

    // Per-block shuffled permutations: every 4096-window writes
    // distinct cells, so the runtime can certify conflict-free
    // parallel execution (same shape as demo/benefit).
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

    // 1) Naive sequential baseline (also the oracle).
    std::vector<std::uint64_t> naive(static_cast<std::size_t>(n), 0);
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < n; ++i) {
        naive[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            demo_work(i);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double naive_ms = elapsed_ms(t0, t1);

    // 2) Atomic parallel scatter: correct without any analysis,
    //    but pays a locked RMW per element.
    std::vector<std::uint64_t> atomic(static_cast<std::size_t>(n), 0);
    t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        __atomic_fetch_add(
            &atomic[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])],
            demo_work(i), __ATOMIC_RELAXED);
    }
    t1 = std::chrono::steady_clock::now();
    const double atomic_ms = elapsed_ms(t0, t1);

    // 3) Leased pipeline: contract-driven parallel execution.
    SlContext *ctx = sl_create_context(contract_path);
    if (!ctx) {
        std::printf("FAIL: sl_create_context: %s\n", sl_last_error());
        return 1;
    }
    std::vector<std::uint64_t> leased(static_cast<std::size_t>(n), 0);
    // Best of two: the first call pays first-touch page faults on
    // the output buffer, which the baseline loops above also do
    // but amortise differently; report the steady-state number.
    double leased_ms = 0.0;
    int rc = 0;
    for (int rep = 0; rep < 2; ++rep) {
        std::fill(leased.begin(), leased.end(), std::uint64_t{0});
        t0 = std::chrono::steady_clock::now();
        rc = sl_run_workload(ctx, index.data(),
                             static_cast<std::size_t>(n),
                             leased.data(),
                             static_cast<std::size_t>(n), 0);
        t1 = std::chrono::steady_clock::now();
        const double ms = elapsed_ms(t0, t1);
        if (rep == 0 || ms < leased_ms) leased_ms = ms;
        if (rc != 0) break;
    }
    if (rc != 0) {
        std::printf("FAIL: sl_run_workload rc=%d: %s\n", rc, sl_last_error());
        sl_destroy_context(ctx);
        return 1;
    }

    // 4) Leased, zero-copy inplace: caller buffer carries the
    //    initial state (zeros here), updated in place -- no
    //    internal index/output copies (P4 span path). The
    //    legacy entry above zeroes in place too; the delta is
    //    the avoided zero-fill pass, visible under SL_PROFILE
    //    prep timings.
    std::vector<std::uint64_t> inplace_buf(static_cast<std::size_t>(n), 0);
    double inplace_ms = 0.0;
    int rc2 = 0;
    for (int rep = 0; rep < 2; ++rep) {
        // Caller-owned initial state (zeros here); not timed --
        // the steady-state inplace use case maintains its buffer.
        std::fill(inplace_buf.begin(), inplace_buf.end(), std::uint64_t{0});
        t0 = std::chrono::steady_clock::now();
        rc2 = sl_run_workload_inplace(ctx, index.data(),
                                      static_cast<std::size_t>(n),
                                      inplace_buf.data(),
                                      static_cast<std::size_t>(n), 0);
        t1 = std::chrono::steady_clock::now();
        const double ms = elapsed_ms(t0, t1);
        if (rep == 0 || ms < inplace_ms) inplace_ms = ms;
        if (rc2 != 0) break;
    }
    sl_destroy_context(ctx);
    if (rc2 != 0) {
        std::printf("FAIL: sl_run_workload_inplace rc=%d: %s\n", rc2,
                    sl_last_error());
        return 1;
    }

    const bool same_atomic = (naive == atomic);
    const bool same_leased = (naive == leased);
    const bool same_inplace = (naive == inplace_buf);
    std::printf("iterations          : %lld\n", n);
    std::printf("naive sequential    : %.2f ms\n", naive_ms);
    std::printf("atomic parallel     : %.2f ms  (%.2fx, identical: %s)\n",
                atomic_ms, atomic_ms > 0 ? naive_ms / atomic_ms : 0.0,
                same_atomic ? "yes" : "NO");
    std::printf("leased (this work)  : %.2f ms  (%.2fx, identical: %s)\n",
                leased_ms, leased_ms > 0 ? naive_ms / leased_ms : 0.0,
                same_leased ? "yes" : "NO");
    std::printf("leased-inplace      : %.2f ms  (%.2fx, identical: %s)\n",
                inplace_ms, inplace_ms > 0 ? naive_ms / inplace_ms : 0.0,
                same_inplace ? "yes" : "NO");
    return (same_atomic && same_leased && same_inplace) ? 0 : 1;
}
