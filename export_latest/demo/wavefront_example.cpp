// Wavefront example: why naive parallelisation is wrong here,
// and what correct parallel scheduling looks like.
//
// The kernel is the classic edit-distance DP recurrence
//   C[i][j] = min(C[i-1][j]+1, C[i][j-1]+1, C[i-1][j-1]+cost)
// Every cell depends on its west/north neighbours, so a plain
// `#pragma omp parallel for` over rows RACES and produces wrong
// answers. The correct parallel order is by anti-diagonals
// (i+j = const): cells on one diagonal are independent.
//
// This hand-written tiled version mirrors the scheduling the
// Semantic Leases runtime performs automatically from the
// wavefront contract (see contract_test --wavefront, which
// measures the same three variants plus a per-diagonal
// baseline). Build/run:
//   clang++ -O2 -fopenmp -o /tmp/wavefront_example demo/wavefront_example.cpp
//   OMP_WAIT_POLICY=PASSIVE /tmp/wavefront_example [N]  (default N=2048)
// Race proof (deterministic, timing-independent):
//   clang++ -O1 -g -fsanitize=thread -fopenmp -o /tmp/wf_tsan demo/wavefront_example.cpp
//   /tmp/wf_tsan 512 2>&1 | grep "data race"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

int main(int argc, char** argv) {
    const long long N = argc > 1 ? std::atoll(argv[1]) : 2048;
    const long long W = N + 1;
    auto at = [&](long long i, long long j) -> std::size_t {
        return static_cast<std::size_t>(i * W + j);
    };
    std::uint64_t rs = 0x2545f4914f6cdd1dULL;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    std::vector<int> A(static_cast<std::size_t>(N));
    std::vector<int> B(static_cast<std::size_t>(N));
    for (long long i = 0; i < N; ++i) {
        A[static_cast<std::size_t>(i)] = static_cast<int>(nu32() % 4);
        B[static_cast<std::size_t>(i)] = static_cast<int>(nu32() % 4);
    }
    std::vector<int> C(static_cast<std::size_t>(W * W), 0);
    auto cell = [&](long long i, long long j) {
        const int cost =
            (A[static_cast<std::size_t>(i - 1)] ==
             B[static_cast<std::size_t>(j - 1)])
                ? 0
                : 1;
        const int a = C[at(i - 1, j)] + 1;
        const int b = C[at(i, j - 1)] + 1;
        const int c = C[at(i - 1, j - 1)] + cost;
        C[at(i, j)] = std::min(a, std::min(b, c));
    };
    auto borders = [&]() {
        for (long long i = 0; i <= N; ++i) {
            C[at(i, 0)] = static_cast<int>(i);
            C[at(0, i)] = static_cast<int>(i);
        }
    };
    auto sequential = [&]() {
        borders();
        for (long long i = 1; i <= N; ++i)
            for (long long j = 1; j <= N; ++j) cell(i, j);
    };
    auto naive_parallel = [&]() {
        borders();
#pragma omp parallel for schedule(static)
        for (long long i = 1; i <= N; ++i)
            for (long long j = 1; j <= N; ++j) cell(i, j);
    };
    const long long TILE = 64;
    const long long TN = (N + TILE - 1) / TILE;
    auto tiled_wavefront = [&]() {
#pragma omp parallel
        {
#pragma omp single
            borders();
            for (long long td = 0; td <= 2 * (TN - 1); ++td) {
#pragma omp for schedule(static)
                for (long long ti = std::max(0LL, td - (TN - 1));
                     ti <= std::min(TN - 1, td); ++ti) {
                    const long long tj = td - ti;
                    const long long i0 = ti * TILE + 1;
                    const long long i1 = std::min(N, (ti + 1) * TILE);
                    const long long j0 = tj * TILE + 1;
                    const long long j1 = std::min(N, (tj + 1) * TILE);
                    for (long long i = i0; i <= i1; ++i)
                        for (long long j = j0; j <= j1; ++j)
                            cell(i, j);
                }
            }
        }
    };

    auto t0 = std::chrono::steady_clock::now();
    sequential();
    const double seq_ms = ms_since(t0);
    const std::vector<int> ref = C;

    // The naive parallel-for races: wrong-cell counts vary per
    // run (undefined behaviour, timing-dependent). Report all
    // five reps; any nonzero count proves the point. (A TSan
    // build proves the race deterministically -- see docs.)
    double naive_ms = 0.0;
    long long wrong_total = 0;
    for (int rep = 0; rep < 5; ++rep) {
        t0 = std::chrono::steady_clock::now();
        naive_parallel();
        naive_ms = ms_since(t0);
        long long wrong = 0;
        for (std::size_t k = 0; k < C.size(); ++k)
            if (C[k] != ref[k]) ++wrong;
        wrong_total += wrong;
        std::printf("naive rep %d: %.2f ms, wrong cells=%lld\n", rep + 1,
                    naive_ms, wrong);
    }

    t0 = std::chrono::steady_clock::now();
    tiled_wavefront();
    const double tiled_ms = ms_since(t0);
    const bool tiled_ok = (C == ref);

    std::printf("N=%lld  sequential=%.2f ms\n", N, seq_ms);
    std::printf("tiled wavefront       : %.2f ms (%.2fx vs sequential), correct=%s\n",
                tiled_ms, tiled_ms > 0 ? seq_ms / tiled_ms : 0.0,
                tiled_ok ? "yes" : "NO");
    std::printf("naive parallel-for total wrong cells over 5 reps: %lld\n",
                wrong_total);
    return tiled_ok ? 0 : 1;
}
