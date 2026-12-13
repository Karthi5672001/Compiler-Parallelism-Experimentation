// Numerical semantics experiment (V5.13).
//
// The index-based evidence machinery is unchanged; this experiment
// swaps the data type to double so that non-associative floating-point
// addition exposes Q_N (precision / reassociation) requirements:
//
//   strict  : result must be bitwise identical to the sequential
//             fallback's order. Conflict-free parallel execution is
//             still exact (each address updated at most once per
//             window, windows sequential), but atomic or staged
//             reductions reorder updates to the same address and are
//             therefore NOT permitted when destinations collide.
//   relaxed : reassociation is permitted, so atomic / staged
//             reductions remain legal on collisions.
//
// The experiment measures bitwise equality against the sequential
// reference and reports the maximum relative error.

#include "semantic_leases.hpp"

#include <cstring>

namespace {

double fp_value(long long i) {
    // Wide dynamic range: adding 1.0 to 1e16 is rounded away (beyond
    // 2^53), so the order of updates to one address changes the result.
    // Alternating huge and tiny values: adding 1.0 to 1e16 is
    // rounded away, so the order in which updates are combined
    // changes the result.
    return (i % 2 == 0) ? 1e16 : 1.0;
}

std::vector<double> sequential_fp(const std::vector<int>& index) {
    std::vector<double> A(index.size(), 0.0);
    for (std::size_t i = 0; i < index.size(); ++i) {
        A[static_cast<std::size_t>(index[i])] += fp_value(i);
    }
    return A;
}

std::vector<double> parallel_conflict_free_fp(
    const std::vector<int>& index) {
    std::vector<double> A(index.size(), 0.0);
    const long long n = static_cast<long long>(index.size());
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        A[static_cast<std::size_t>(index[i])] += fp_value(i);
    }
    return A;
}

std::vector<double> atomic_fp(const std::vector<int>& index) {
    std::vector<double> A(index.size(), 0.0);
    const long long n = static_cast<long long>(index.size());
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        const double value = fp_value(i);
        const std::size_t target = static_cast<std::size_t>(index[i]);
        #pragma omp atomic update
        A[target] += value;
    }
    return A;
}

std::vector<double> staged_fp(const std::vector<int>& index,
                              int window_size) {
    std::vector<double> A(index.size(), 0.0);
    const long long n = static_cast<long long>(index.size());
    for (long long s = 0; s < n; s += window_size) {
        const long long e = std::min(s + static_cast<long long>(window_size), n);
        // Reverse association within the window: a legitimate order
        // for an unordered reduction, but not the sequential one.
        std::unordered_map<int, double> staging;
        for (long long i = e - 1; i >= s; --i) {
            staging[index[static_cast<std::size_t>(i)]] += fp_value(i);
        }
        for (const auto& entry : staging) {
            A[static_cast<std::size_t>(entry.first)] += entry.second;
        }
    }
    return A;
}

// Reproducible reduction (V5.15): per window, contributions to each
// destination are collected in iteration order and combined with a
// fixed pairwise tree, then committed in ascending destination order.
// The association order depends only on the data, never on thread
// count or scheduling, so the result is reproducible. It is not
// necessarily identical to the strict sequential order.
std::vector<double> reproducible_fp(const std::vector<int>& index,
                                    int window_size) {
    std::vector<double> A(index.size(), 0.0);
    const long long n = static_cast<long long>(index.size());

    for (long long s = 0; s < n; s += window_size) {
        const long long e = std::min(s + static_cast<long long>(window_size), n);

        std::unordered_map<int, std::vector<double>> contributions;
        for (long long i = s; i < e; ++i) {
            contributions[index[static_cast<std::size_t>(i)]].push_back(
                fp_value(i));
        }

        std::vector<int> destinations;
        destinations.reserve(contributions.size());
        for (const auto& entry : contributions) {
            destinations.push_back(entry.first);
        }
        std::sort(destinations.begin(), destinations.end());

        for (int destination : destinations) {
            std::vector<double>& values = contributions[destination];
            // Fixed pairwise tree.
            std::size_t width = values.size();
            while (width > 1) {
                std::size_t out = 0;
                for (std::size_t k = 0; k + 1 < width; k += 2) {
                    values[out++] = values[k] + values[k + 1];
                }
                if (width % 2 == 1) {
                    values[out++] = values[width - 1];
                }
                width = out;
            }
            const double sum = values.empty() ? 0.0 : values[0];
            A[static_cast<std::size_t>(destination)] += sum;
        }
    }
    return A;
}

bool bitwise_equal(const std::vector<double>& a,
                   const std::vector<double>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

double max_relative_error(const std::vector<double>& a,
                          const std::vector<double>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double denom = std::max(std::fabs(a[i]), 1e-300);
        worst = std::max(worst, std::fabs(a[i] - b[i]) / denom);
    }
    return worst;
}

}  // namespace

int run_numerical_modes(const std::string& contract_filename,
                        long long N) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        std::cerr << "N must be positive and fit in a 32-bit int.\n";
        return 1;
    }

    const SemanticRequirements base =
        load_requirements(contract_filename);
    const int window_size = base.window_size;

    omp_set_dynamic(0);
    omp_set_num_threads(4);

    const std::vector<int> unique_index =
        generate_workload(N, window_size, "unique");
    // Four iterations per destination: with only two, FP addition is
    // still order-insensitive (it is commutative); four exposes the
    // non-associativity that strict mode must protect.
    std::vector<int> colliding_index(static_cast<std::size_t>(N));
    for (long long i = 0; i < N; ++i) {
        const long long window = i / window_size;
        const long long local = i % window_size;
        // Spread the four updates to one destination across the
        // window (different OpenMP chunks), so thread interleaving
        // can genuinely reorder them.
        // The same destinations recur across windows, so staged
        // per-window sums are combined with earlier results in a
        // different grouping than the sequential order.
        (void)window;
        // Odd stride: successive updates to one destination
        // alternate between the huge and tiny values.
        colliding_index[static_cast<std::size_t>(i)] =
            static_cast<int>(local % (window_size / 4 + 1));
    }

    const auto unique_reference = sequential_fp(unique_index);
    const auto colliding_reference = sequential_fp(colliding_index);

    const auto unique_parallel =
        parallel_conflict_free_fp(unique_index);
    const auto colliding_atomic = atomic_fp(colliding_index);
    const auto colliding_staged = staged_fp(colliding_index, window_size);
    const auto colliding_reproducible =
        reproducible_fp(colliding_index, window_size);

    std::cout << "numerical_modes N=" << N
              << " window_size=" << window_size << "\n";
    std::cout << "input,implementation,bitwise_equal_to_sequential,"
                 "max_relative_error\n";

    auto report = [](const char* input, const char* impl,
                     const std::vector<double>& reference,
                     const std::vector<double>& actual) {
        std::cout << input << "," << impl << ","
                  << (bitwise_equal(reference, actual) ? "YES" : "NO") << ","
                  << max_relative_error(reference, actual) << "\n";
    };

    report("unique", "parallel_conflict_free", unique_reference,
           unique_parallel);
    report("collide", "atomic_reduction", colliding_reference,
           colliding_atomic);
    report("collide", "staged_reduction", colliding_reference,
           colliding_staged);
    report("collide", "reproducible_reduction", colliding_reference,
           colliding_reproducible);

    // Determinism across repeated runs (the property the reproducible
    // tier guarantees and the others do not).
    auto differing_repeats = [](auto reduction) {
        const auto first = reduction();
        int differing = 0;
        for (int r = 0; r < 4; ++r) {
            if (!bitwise_equal(first, reduction())) ++differing;
        }
        return differing;
    };
    const int atomic_differing = differing_repeats(
        [&]() { return atomic_fp(colliding_index); });
    const int reproducible_differing = differing_repeats(
        [&]() { return reproducible_fp(colliding_index, window_size); });

    std::cout << "\ndeterminism_across_5_repeats\n";
    std::cout << "atomic_reduction,differing_repeats=" << atomic_differing
              << "\n";
    std::cout << "reproducible_reduction,differing_repeats="
              << reproducible_differing << "\n";

    // Permission consequences under each numerical mode.
    Certificate distinct_cert;
    distinct_cert.bounds_status = EvidenceStatus::Proved;
    distinct_cert.distinct_status = EvidenceStatus::Proved;

    Certificate colliding_cert;
    colliding_cert.bounds_status = EvidenceStatus::Proved;
    colliding_cert.distinct_status = EvidenceStatus::Disproved;

    SemanticRequirements strict = base;
    strict.numerical_mode = "strict";
    strict.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointStrict;

    SemanticRequirements relaxed = strict;
    relaxed.numerical_mode = "relaxed";

    auto permission_name = [](Permission permission) {
        switch (permission) {
            case Permission::None: return "None";
            case Permission::SequentialConventional: return "SequentialConventional";
            case Permission::AtomicReduction: return "AtomicReduction";
            case Permission::ReproducibleReduction: return "ReproducibleReduction";
            case Permission::ConflictFreeParallel: return "ConflictFreeParallel";
            case Permission::WavefrontParallel: return "WavefrontParallel";
        }
        return "None";
    };

    std::cout << "\nnumerical_mode,distinct_evidence,permission\n";
    std::cout << "strict,proved,"
              << permission_name(determine_permission(distinct_cert, strict))
              << "\n";
    std::cout << "strict,disproved,"
              << permission_name(determine_permission(colliding_cert, strict))
              << "\n";
    std::cout << "relaxed,proved,"
              << permission_name(determine_permission(distinct_cert, relaxed))
              << "\n";
    std::cout << "relaxed,disproved,"
              << permission_name(determine_permission(colliding_cert, relaxed))
              << "\n";

    // Strict mode must not reorder colliding floating-point updates.
    const bool strict_ok =
        determine_permission(colliding_cert, strict) ==
        Permission::SequentialConventional;
    const bool relaxed_ok =
        determine_permission(colliding_cert, relaxed) ==
        Permission::AtomicReduction;
    const bool cf_exact = bitwise_equal(unique_reference, unique_parallel);

    std::cout << (strict_ok
                      ? "PASS: strict FP collisions are sequential-only\n"
                      : "FAIL: strict FP collisions allowed a reordering backend\n");
    std::cout << (relaxed_ok
                      ? "PASS: relaxed FP collisions permit atomic reduction\n"
                      : "FAIL: relaxed FP collisions were over-restricted\n");
    std::cout << (cf_exact
                      ? "PASS: conflict-free FP parallel matches sequential bitwise\n"
                      : "FAIL: conflict-free FP parallel differs from sequential\n");

    const bool reproducible_deterministic = reproducible_differing == 0;
    std::cout << (reproducible_deterministic
                      ? "PASS: reproducible reduction is deterministic across repeats\n"
                      : "FAIL: reproducible reduction varied across repeats\n");

    return (strict_ok && relaxed_ok && cf_exact &&
            reproducible_deterministic) ? 0 : 1;
}
