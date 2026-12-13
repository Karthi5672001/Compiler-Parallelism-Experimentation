// Benefit demo: a scatter-add workload that the Semantic Leases
// compiler recognises and the runtime executes in parallel.
//
// Build (from the repository root, Linux/WSL2/Docker):
//   bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
//       --semantic-leases-out=benefit_contract.json \
//       -O2 -o benefit_demo demo/benefit/benefit_demo.cpp
// Run:
//   ./benefit_demo benefit_contract.json
//
// The pass emits a contract region for scatter_kernel below; at
// runtime sl_run_workload executes the same workload through the
// leased pipeline (evidence -> certificates -> executor), which
// parallelises certified conflict-free windows. The naive loop in
// main() is the sequential baseline in the same binary.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "semantic_leases.hpp"
#include "semantic_leases_c.h"

// Same arithmetic as the runtime's work(i, 1) delta, written inline
// so the loop is a recognised work-delta region with no unknown
// calls (a call in the loop would set unknown_calls=true and the
// runtime would reject the contract fail-closed).
__attribute__((always_inline)) static inline std::uint64_t demo_work(
    long long i) {
    std::uint64_t x = static_cast<std::uint64_t>(i + 1);
    for (int k = 0; k < 20; ++k) {
        x = x * 1664525 + 1013904223;
        x ^= (x >> 13);
    }
    return x & 1023;
}

// Recognised by the pass (work-delta indirect update). This
// function is the contract-generating kernel; the runtime path
// below executes the workload from the contract semantics.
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
        argc > 1 ? argv[1] : "benefit_contract.json";
    const long long n = 2048000;   // iterations (multiple of block)
    const long long m = n;         // distinct outputs (one hit each)

    // Index stream: per-block shuffled permutations over 4096-wide
    // output blocks. Windows stay conflict-free with a small
    // authorised span (the profitable shape for the pipeline:
    // slice copies are 4096*8 bytes, not the whole output).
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

    // Baseline: plain sequential loop.
    std::vector<std::uint64_t> naive(static_cast<std::size_t>(m), 0);
    const auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < n; ++i) {
        naive[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            demo_work(i);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double naive_ms = elapsed_ms(t0, t1);

    // Runtime path: leased pipeline execution from the contract.
    // With --nvptx as argv[2], drive the C++ pipeline API with the
    // NVPTX backend forced (GPU); otherwise the portable C ABI on
    // the CPU backends.
    const bool use_nvptx = argc > 2 && std::string(argv[2]) == "--nvptx";
    if (use_nvptx) {
        std::vector<std::uint64_t> via_gpu(static_cast<std::size_t>(m), 0);
        double gpu_ms = 0.0;
        try {
            SemanticRequirements req = load_requirements(contract_path, 0);
            const ObjectGenerations generations{1, 1};
            const CostModel model;
            const auto g0 = std::chrono::steady_clock::now();
            V5RunResult pipe =
                run_v5_pipeline(req, index, via_gpu, generations, model);
            std::printf("pipeline stages: evidence %.2f ms, "
                        "validation %.2f ms, scheduling %.2f ms\n",
                        pipe.evidence_ms, pipe.certificate_validation_ms,
                        pipe.permission_and_scheduling_ms);
            std::string why;
            auto nvptx = make_nvptx_backend(why);
            auto nvptx_staged = make_nvptx_staged_backend(why);
            if (!nvptx || !nvptx_staged) {
                std::printf("FAIL: NVPTX backend unavailable (%s)\n",
                            why.c_str());
                return 1;
            }
            ExecutionBackendSet backends;
            backends.conflict_free = nvptx.get();
            backends.atomic = nvptx.get();
            backends.staged = nvptx_staged.get();
            backends.pipeline_depth = 2;
            backends.accelerator_kind = AcceleratorKind::Nvptx;
            AcceleratorStats stats;
            bool started = false;
            execute_region_v5(req, index, via_gpu, pipe.certs,
                              pipe.schedules, pipe.leases, generations,
                              started, nullptr, nullptr, true, &backends,
                              nullptr, &stats);
            const auto g1 = std::chrono::steady_clock::now();
            gpu_ms = elapsed_ms(g0, g1);
            std::printf("accelerator windows (NVPTX): %lld (%lld iters)\n",
                        stats.windows, stats.iterations);
        } catch (const std::exception &e) {
            std::printf("FAIL: NVPTX path exception: %s\n", e.what());
            return 1;
        }
        const bool same_gpu = (naive == via_gpu);
        std::printf("naive sequential : %.2f ms\n", naive_ms);
        std::printf("runtime (NVPTX)  : %.2f ms\n", gpu_ms);
        std::printf("speedup          : %.2fx\n",
                    gpu_ms > 0 ? naive_ms / gpu_ms : 0.0);
        std::printf("results identical: %s\n", same_gpu ? "yes" : "NO");
        return same_gpu ? 0 : 1;
    }
    SlContext *ctx = sl_create_context(contract_path);
    if (!ctx) {
        std::printf("FAIL: sl_create_context: %s\n", sl_last_error());
        return 1;
    }
    std::vector<std::uint64_t> via_runtime(static_cast<std::size_t>(m), 0);
    const auto t2 = std::chrono::steady_clock::now();
    const int rc = sl_run_workload(ctx, index.data(),
                                   static_cast<std::size_t>(n),
                                   via_runtime.data(),
                                   static_cast<std::size_t>(m), 0);
    const auto t3 = std::chrono::steady_clock::now();
    const double runtime_ms = elapsed_ms(t2, t3);
    sl_destroy_context(ctx);
    if (rc != 0) {
        std::printf("FAIL: sl_run_workload rc=%d: %s\n", rc, sl_last_error());
        return 1;
    }

    const bool same = (naive == via_runtime);
    std::printf("naive sequential : %.2f ms\n", naive_ms);
    std::printf("runtime (leased) : %.2f ms\n", runtime_ms);
    std::printf("speedup          : %.2fx\n",
                runtime_ms > 0 ? naive_ms / runtime_ms : 0.0);
    std::printf("results identical: %s\n", same ? "yes" : "NO");
    return same ? 0 : 1;
}
