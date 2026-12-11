// Differential fuzzing (V5.16).
//
// For deterministic pseudo-random small regions, compare:
//   - evaluate_window's certificate against a brute-force oracle
//     (bounds, distinctness, destination min/span, footprint),
//   - validate_certificate acceptance of genuine certificates and
//     rejection of specific mutations,
//   - the staging backends (dense and hash) and the leased pipeline
//     against a sequential reference,
//   - whole-region rejection against brute-force bounds.
//
// Run under ASan/UBSan with `make sanitize` for memory/UB checking.

#include "semantic_leases.hpp"

#include <random>

namespace {

struct FuzzReport {
    long long cases = 0;
    long long windows = 0;
    long long failures = 0;
};

bool check(bool condition, FuzzReport& report, const char* what,
           long long case_id) {
    if (!condition) {
        ++report.failures;
        std::cerr << "FUZZ FAIL case=" << case_id << " check=" << what
                  << "\n";
    }
    return condition;
}

}  // namespace

int run_fuzz(const std::string& contract_filename, int cases,
             std::uint64_t seed) {
    const SemanticRequirements base = load_requirements(contract_filename);
    const ObjectGenerations generations{1, 1};

    std::uint64_t state = seed != 0 ? seed : 0x9e3779b97f4a7c15ULL;
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };

    FuzzReport report;

    omp_set_dynamic(0);
    omp_set_num_threads(4);

    for (int c = 0; c < cases; ++c) {
        ++report.cases;

        const long long N = 1 + static_cast<long long>(next() % 300);
        const int window_size = 1 + static_cast<int>(next() % 64);

        SemanticRequirements req = base;
        req.window_size = window_size;
        req.max_inspected_elements = 4096;
        req.max_certificate_bytes = 4096;

        std::vector<int> index(static_cast<std::size_t>(N));
        for (long long i = 0; i < N; ++i) {
            // -1 .. N inclusive: duplicates and occasional out-of-bounds.
            index[static_cast<std::size_t>(i)] =
                static_cast<int>(next() % (static_cast<std::uint64_t>(N) + 2)) -
                1;
        }
        if (next() % 5 == 0) {
            index[static_cast<std::size_t>(next() % static_cast<std::uint64_t>(N))] =
                static_cast<int>(N) + 1;
        }

        Data sequential(static_cast<std::size_t>(N), 0);
        bool region_bounded = true;
        for (long long i = 0; i < N; ++i) {
            const int target = index[static_cast<std::size_t>(i)];
            if (target < 0 || target >= N) {
                region_bounded = false;
                break;
            }
            sequential[static_cast<std::size_t>(target)] += work(i, 1);
        }

        // Per-window oracle comparison.
        int window_id = 0;
        for (long long s = 0; s < N;
             s += window_size, ++window_id) {
            const long long e =
                std::min(s + static_cast<long long>(window_size), N);
            ++report.windows;

            const Certificate cert = evaluate_window(
                req, index, static_cast<std::size_t>(N), window_id, s, e,
                generations);

            bool oracle_bounded = true;
            long long oracle_min = 0;
            long long oracle_max = 0;
            bool first = true;
            for (long long i = s; i < e; ++i) {
                const long long target =
                    static_cast<long long>(index[static_cast<std::size_t>(i)]);
                if (first) {
                    oracle_min = oracle_max = target;
                    first = false;
                }
                else {
                    oracle_min = std::min(oracle_min, target);
                    oracle_max = std::max(oracle_max, target);
                }
                if (target < 0 || target >= N) oracle_bounded = false;
            }

            std::vector<int> sorted(
                index.begin() + static_cast<std::ptrdiff_t>(s),
                index.begin() + static_cast<std::ptrdiff_t>(e));
            std::sort(sorted.begin(), sorted.end());
            const long long oracle_distinct =
                static_cast<long long>(std::unique(sorted.begin(),
                                                   sorted.end()) -
                                       sorted.begin());

            check(cert.bounds_status ==
                      (oracle_bounded ? EvidenceStatus::Proved
                                      : EvidenceStatus::Disproved),
                  report, "bounds_status", c);

            if (oracle_bounded) {
                check(cert.distinct_status ==
                          (oracle_distinct == e - s
                               ? EvidenceStatus::Proved
                               : EvidenceStatus::Disproved),
                      report, "distinct_status", c);
                check(cert.distinct_destinations == oracle_distinct,
                      report, "distinct_destinations", c);
                check(cert.destination_min == oracle_min &&
                          cert.destination_span == oracle_max - oracle_min + 1,
                      report, "destination span", c);
            }

            std::string why;
            check(validate_certificate(cert, req, index,
                                       static_cast<std::size_t>(N),
                                       generations, why),
                  report, "genuine certificate accepted", c);

            // Mutations must be rejected.
            {
                Certificate forged = cert;
                forged.object_generations[0] += 1;
                check(!validate_certificate(forged, req, index,
                                            static_cast<std::size_t>(N),
                                            generations, why),
                      report, "stale generation rejected", c);
            }
            // The footprint is only a validated claim when distinctness
            // was established or disproved (bounds proved). Otherwise
            // the certificate already grants no permission.
            if (cert.distinct_status == EvidenceStatus::Proved ||
                cert.distinct_status == EvidenceStatus::Disproved) {
                Certificate forged = cert;
                forged.distinct_destinations += 1;
                forged.certificate_bytes =
                    measure_certificate_bytes(forged);
                check(!validate_certificate(forged, req, index,
                                            static_cast<std::size_t>(N),
                                            generations, why),
                      report, "forged footprint rejected", c);
            }
            if (cert.destination_span > 0) {
                Certificate forged = cert;
                forged.destination_span += 1;
                forged.certificate_bytes =
                    measure_certificate_bytes(forged);
                check(!validate_certificate(forged, req, index,
                                            static_cast<std::size_t>(N),
                                            generations, why),
                      report, "forged span rejected", c);
            }
        }

        // Backend cross-check: dense staging, hash staging, CPU atomics
        // and the leased pipeline must match the sequential reference
        // whenever the region is bounded.
        if (region_bounded) {
            const std::size_t w0 = 0;
            const std::size_t w1 = static_cast<std::size_t>(
                std::min<long long>(window_size, N));
            long long dest_min = index[0];
            long long dest_max = index[0];
            for (std::size_t i = w0; i < w1; ++i) {
                dest_min = std::min<long long>(dest_min, index[i]);
                dest_max = std::max<long long>(dest_max, index[i]);
            }
            const long long span = dest_max - dest_min + 1;

            Data dense(static_cast<std::size_t>(N), 0);
            Data hash(static_cast<std::size_t>(N), 0);
            Data leased(static_cast<std::size_t>(N), 0);

            for (long long s = 0; s < N;
                 s += window_size) {
                const long long e =
                    std::min(s + static_cast<long long>(window_size), N);
                execute_near_memory_window(index, s, e, dense, nullptr,
                                           dest_min, span, 1);
                execute_near_memory_window(index, s, e, hash, nullptr,
                                           -1, 0, 1);
            }

            V5RunResult pipeline = run_v5_pipeline(
                req, index, leased, generations, CostModel{});

            check(!pipeline.rejected_region, report,
                  "bounded region accepted", c);

            bool started = false;
            execute_region_v5(req, index, leased, pipeline.certs,
                              pipeline.schedules, pipeline.leases,
                              generations, started);

            check(dense == sequential, report, "dense staging matches", c);
            check(hash == sequential, report, "hash staging matches", c);
            check(leased == sequential, report, "leased execution matches", c);
        }
        else {
            Data result(static_cast<std::size_t>(N), 0);
            V5RunResult pipeline = run_v5_pipeline(
                req, index, result, generations, CostModel{});
            check(pipeline.rejected_region, report,
                  "unbounded region rejected", c);
        }
    }

    std::cout << "fuzz,seed=" << seed << ",cases=" << report.cases
              << ",windows=" << report.windows
              << ",failures=" << report.failures << "\n";

    return report.failures == 0 ? 0 : 1;
}
