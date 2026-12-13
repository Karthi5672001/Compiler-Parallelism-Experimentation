#include "semantic_leases.hpp"

#include "test_contract.hpp"

#include <array>
#if defined(__linux__)
#include <dlfcn.h>
#endif

// V7.0 Tier-2 P/E-core experiment (Apple only at runtime; headers
// and buffers below are guarded so non-Apple builds compile the
// SKIP path).
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

BenchmarkSample run_v5_trial_index(
    const std::vector<int>& index,
    const std::string& pattern,
    const SemanticRequirements& req,
    int threads,
    const CostModel& model
) {
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    const long long N = static_cast<long long>(index.size());

    BenchmarkSample sample;
    sample.total_iterations = N;
    const ObjectGenerations generations{1, 1};

    Data contract_result(static_cast<std::size_t>(N), 0);
    Data sequential_result(static_cast<std::size_t>(N), 0);
    Data parallel_result(static_cast<std::size_t>(N), 0);

    const bool malformed_input = (pattern == "out_of_bounds");

    const auto validation_start = Clock::now();
    V5RunResult pipeline = run_v5_pipeline(req, index, contract_result, generations, model);
    const auto validation_end = Clock::now();
    sample.validation_ms = milliseconds(validation_start, validation_end);

    sample.total_windows = static_cast<long long>(pipeline.certs.size());
    if (!pipeline.certs.empty()) {
        double cert_bytes_total = 0.0;
        for (const auto& c : pipeline.certs) cert_bytes_total += static_cast<double>(c.certificate_bytes);
        sample.avg_certificate_bytes =
            cert_bytes_total / static_cast<double>(pipeline.certs.size());
    }
    sample.rejected_region = pipeline.rejected_region;
    sample.near_memory_eligible_windows = pipeline.near_memory_eligible_windows;
    sample.leases_issued = pipeline.leases.issued;

    if (!sample.rejected_region) {
        const DecisionAccounting acc = account_decisions(
            pipeline.certs, pipeline.schedules, false);
        sample.conflict_free_windows = acc.conflict_free_windows;
        sample.conflict_free_iterations = acc.conflict_free_iterations;
        sample.atomic_windows = acc.atomic_windows;
        sample.atomic_iterations = acc.atomic_iterations;
        sample.near_memory_windows = acc.near_memory_windows;
        sample.near_memory_iterations = acc.near_memory_iterations;
        sample.sequential_windows = acc.sequential_windows;
        sample.sequential_iterations = acc.sequential_iterations;

        const auto sequential_start = Clock::now();
        run_sequential(index, sequential_result, req.work_scale);
        const auto sequential_end = Clock::now();
        sample.sequential_ms = milliseconds(sequential_start, sequential_end);

        if (pattern == "unique") {
            const auto parallel_start = Clock::now();
            run_parallel_conflictfree_baseline(index, parallel_result,
                                                 req.work_scale);
            const auto parallel_end = Clock::now();
            sample.openmp_ms = milliseconds(parallel_start, parallel_end);
            sample.openmp_applicable = true;
            sample.openmp_correct = (parallel_result == sequential_result);
        }

        if (!malformed_input) {
            Data inspector_result(static_cast<std::size_t>(N), 0);
            const auto inspector_start = Clock::now();
            const bool inspector_completed =
                run_inspector_executor(req, index, inspector_result);
            const auto inspector_end = Clock::now();
            sample.inspector_ms =
                milliseconds(inspector_start, inspector_end);
            sample.inspector_applicable = true;
            sample.inspector_correct =
                inspector_completed && (inspector_result == sequential_result);
        }

        NearMemoryStats nm_stats;
        const auto execution_start = Clock::now();
        execute_region_v5(req, index, contract_result, pipeline.certs,
                          pipeline.schedules, pipeline.leases, generations,
                          sample.application_work_started, nullptr, &nm_stats);
        sample.near_memory_staging_ms = nm_stats.staging_ms;
        sample.near_memory_merge_ms = nm_stats.merge_ms;
        sample.near_memory_allocation_ms = nm_stats.allocation_ms;
        sample.near_memory_accumulation_ms = nm_stats.accumulation_ms;

        // Direct assertion (V5.6 correction): the estimator's
        // predicted staging strategy must match the backend's
        // actual strategy for every staged window.
        long long expected_dense = 0;
        long long expected_hash = 0;
        for (std::size_t w = 0; w < pipeline.certs.size(); ++w) {
            if (pipeline.schedules[w].mode != ScheduleMode::NearMemoryStaged) {
                continue;
            }
            const long long iters =
                pipeline.certs[w].window_end - pipeline.certs[w].window_begin;
            if (use_dense_staging(pipeline.certs[w].destination_span, iters)) {
                ++expected_dense;
            }
            else {
                ++expected_hash;
            }
        }
        const long long dense_diff =
            expected_dense > nm_stats.dense_staged_windows
                ? expected_dense - nm_stats.dense_staged_windows
                : nm_stats.dense_staged_windows - expected_dense;
        const long long hash_diff =
            expected_hash > nm_stats.hash_staged_windows
                ? expected_hash - nm_stats.hash_staged_windows
                : nm_stats.hash_staged_windows - expected_hash;
        sample.staging_mismatches = dense_diff + hash_diff;
        const auto execution_end = Clock::now();
        sample.execution_ms = milliseconds(execution_start, execution_end);

        sample.leases_expired = pipeline.leases.expired;
        sample.leases_revoked = pipeline.leases.revoked;

        if (!malformed_input) {
            sample.correct = (contract_result == sequential_result);
            sample.has_correctness_result = true;
        }
    } else {
        const DecisionAccounting acc = account_decisions(
            pipeline.certs, pipeline.schedules, true);
        sample.unsafe_windows = acc.unsafe_windows;
        sample.unsafe_iterations = acc.unsafe_iterations;
        sample.correct = true;
        sample.has_correctness_result = true;
        sample.leases_issued = 0;
    }

    sample.total_ms = sample.validation_ms + sample.execution_ms;
    sample.version5_10_ms = sample.total_ms;
    return sample;
}

BenchmarkSample run_v5_trial(
    long long N,
    const std::string& pattern,
    const SemanticRequirements& req,
    int threads,
    const CostModel& model,
    const std::string& distribution
) {
    return run_v5_trial_index(
        generate_workload(N, req.window_size, pattern, distribution),
        pattern, req, threads, model);
}

BenchmarkStats summarize(std::vector<double> values) {
    BenchmarkStats stats;

    if (values.empty()) {
        return stats;
    }

    std::sort(values.begin(), values.end());

    stats.min = values.front();
    stats.max = values.back();

    const double sum =
        std::accumulate(values.begin(), values.end(), 0.0);

    stats.mean = sum / static_cast<double>(values.size());

    const std::size_t n = values.size();

    if (n % 2 == 0) {
        stats.median =
            (values[n / 2 - 1] + values[n / 2]) / 2.0;
    }
    else {
        stats.median = values[n / 2];
    }

    double squared_difference_sum = 0.0;

    for (double value : values) {
        const double difference = value - stats.mean;
        squared_difference_sum += difference * difference;
    }

    // Sample standard deviation.
    if (n > 1) {
        stats.stddev =
            std::sqrt(squared_difference_sum /
                      static_cast<double>(n - 1));
    }

    return stats;
}

void print_stats(
    const std::string& label,
    const std::vector<double>& values
) {
    const BenchmarkStats stats = summarize(values);

    std::cout
        << label
        << " mean_ms=" << stats.mean
        << " median_ms=" << stats.median
        << " stddev_ms=" << stats.stddev
        << "\\n";
}

void run_conflict_sweep(
    const std::string& contract_filename,
    long long N,
    const CostModel& model
) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    SemanticRequirements base_req = load_requirements(contract_filename);
    const ObjectGenerations generations{1, 1};

    const std::vector<int> densities = {0, 1, 10, 25, 50, 75, 100};
    const std::vector<int> window_sizes = {256, 1024, 4096, 16384};
    const std::vector<int> thread_counts = {1, 2, 4};

    constexpr int warmup_trials = 3;
    constexpr int measured_trials = 10;

    std::cout << "conflict_sweep_warmup_trials=" << warmup_trials
              << " conflict_sweep_measured_trials=" << measured_trials
              << " N=" << N << "\n";
    std::cout << "density_percent,window_size,threads,implementation,"
                 "mean_ms,median_ms,stddev_ms,min_ms,max_ms,"
                 "evidence_validation_mean_ms,execution_mean_ms,"
                 "near_memory_staging_mean_ms,near_memory_merge_mean_ms,"
                 "correct_count\n";

    for (int density : densities) {
        for (int window_size : window_sizes) {
            SemanticRequirements req_base = base_req;
            req_base.window_size = window_size;
            if (req_base.max_inspected_elements < window_size) {
                req_base.max_inspected_elements = window_size;
            }

            // Controlled-conflict input: a deterministic subset of
            // windows collide (local/2), the rest are unique.
            std::vector<int> index(static_cast<std::size_t>(N));
            for (long long i = 0; i < N; ++i) {
                const long long w = i / window_size;
                const long long local = i % window_size;
                const bool colliding =
                    ((w * 37) % 100) < density;
                index[static_cast<std::size_t>(i)] = colliding
                    ? static_cast<int>(w * window_size + local / 2)
                    : static_cast<int>(i);
            }
            Data expected(static_cast<std::size_t>(N), 0);
            run_sequential(index, expected, 1);

            for (int threads : thread_counts) {
                // V5.5: always-near-memory vs always-CPU-atomic vs
                // cost-aware selection vs inspector-executor.
                struct SweepImpl {
                    const char* name;
                    SemanticRequirements::NearMemoryPolicy policy;
                    bool inspector_executor;
                };
                const std::vector<SweepImpl> impls = {
                    {"near_memory", SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible, false},
                    {"cpu_atomic", SemanticRequirements::NearMemoryPolicy::Never, false},
                    {"cost_aware", SemanticRequirements::NearMemoryPolicy::CostAware, false},
                    {"inspector_executor", SemanticRequirements::NearMemoryPolicy::CostAware, true},
                };
                for (const auto& impl : impls) {
                    SemanticRequirements req = req_base;
                    req.use_near_memory_model = true;
                    req.near_memory_policy = impl.policy;

                    omp_set_dynamic(0);
                    omp_set_num_threads(threads);

                    std::vector<double> totals, validations, executions,
                        stagings, merges;
                    int correct_count = 0;

                    auto one_trial = [&]() {
                        Data result(static_cast<std::size_t>(N), 0);
                        NearMemoryStats stats;
                        bool started = false;
                        if (impl.inspector_executor) {
                            const auto t0 = Clock::now();
                            const bool completed =
                                run_inspector_executor(req, index, result);
                            const auto t1 = Clock::now();
                            totals.push_back(milliseconds(t0, t1));
                            validations.push_back(0.0);
                            executions.push_back(milliseconds(t0, t1));
                            stagings.push_back(0.0);
                            merges.push_back(0.0);
                            if (completed && result == expected) ++correct_count;
                            return;
                        }
                        const auto t0 = Clock::now();
                        V5RunResult pipeline = run_v5_pipeline(
                            req, index, result, generations, model);
                        const auto t1 = Clock::now();
                        if (!pipeline.rejected_region) {
                            execute_region_v5(req, index, result,
                                              pipeline.certs,
                                              pipeline.schedules,
                                              pipeline.leases, generations,
                                              started, nullptr, &stats);
                        }
                        const auto t2 = Clock::now();
                        totals.push_back(milliseconds(t0, t2));
                        validations.push_back(milliseconds(t0, t1));
                        executions.push_back(milliseconds(t1, t2));
                        stagings.push_back(stats.staging_ms);
                        merges.push_back(stats.merge_ms);
                        if (started && result == expected) ++correct_count;
                    };

                    for (int w = 0; w < warmup_trials; ++w) one_trial();
                    totals.clear(); validations.clear(); executions.clear();
                    stagings.clear(); merges.clear();
                    correct_count = 0;
                    omp_set_num_threads(threads);
                    for (int t = 0; t < measured_trials; ++t) one_trial();

                    const auto total = summarize(totals);
                    const auto val = summarize(validations);
                    const auto exe = summarize(executions);
                    const auto stg = summarize(stagings);
                    const auto mrg = summarize(merges);
                    std::cout << density << "," << window_size << ","
                              << threads << ","
                              << impl.name
                              << "," << total.mean << "," << total.median
                              << "," << total.stddev << "," << total.min
                              << "," << total.max << "," << val.mean << ","
                              << exe.mean << "," << stg.mean << "," << mrg.mean
                              << "," << correct_count << "\n";
                }
            }
        }
    }
}

std::vector<int> generate_holdout_index(long long N, int window_size,
                                        int duplicate_factor,
                                        const std::string& distribution) {
    std::vector<int> index(static_cast<std::size_t>(N));
    const long long destinations_per_window =
        std::max<long long>(1, window_size / duplicate_factor);
    for (long long i = 0; i < N; ++i) {
        const long long window = i / window_size;
        const long long local = i % window_size;
        long long dest = window * window_size +
                         (local % destinations_per_window);
        if (distribution == "wide") {
            dest = (dest * 7919) % N;
        }
        else if (distribution == "graph") {
            // Workload-family holdout: graph-style paired edges.
            dest = ((i / 2) * 2654435761LL) % N;
        }
        index[static_cast<std::size_t>(i)] = static_cast<int>(dest);
    }
    return index;
}

bool solve2x2(double s11, double s12, double s22,
              double t1, double t2, double& x, double& y) {
    const double det = s11 * s22 - s12 * s12;
    if (std::fabs(det) < 1e-300) {
        return false;
    }
    x = (t1 * s22 - t2 * s12) / det;
    y = (s11 * t2 - s12 * t1) / det;
    return true;
}

bool solve_linear(int k, const std::vector<double>& m_in,
                  const std::vector<double>& t_in,
                  std::vector<double>& x) {
    std::vector<std::vector<double>> a(
        static_cast<std::size_t>(k),
        std::vector<double>(static_cast<std::size_t>(k + 1), 0.0));
    for (int r = 0; r < k; ++r) {
        for (int c = 0; c < k; ++c) {
            a[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
                m_in[static_cast<std::size_t>(r * k + c)];
        }
        a[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)] =
            t_in[static_cast<std::size_t>(r)];
    }
    for (int col = 0; col < k; ++col) {
        int pivot = col;
        for (int r = col + 1; r < k; ++r) {
            if (std::fabs(a[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)]) >
                std::fabs(a[static_cast<std::size_t>(pivot)][static_cast<std::size_t>(col)])) {
                pivot = r;
            }
        }
        if (std::fabs(a[static_cast<std::size_t>(pivot)][static_cast<std::size_t>(col)]) < 1e-300) {
            return false;
        }
        if (pivot != col) std::swap(a[static_cast<std::size_t>(col)], a[static_cast<std::size_t>(pivot)]);
        for (int r = 0; r < k; ++r) {
            if (r == col) continue;
            const double factor =
                a[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)] /
                a[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)];
            for (int c = col; c <= k; ++c) {
                a[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] -=
                    factor * a[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)];
            }
        }
    }
    x.assign(static_cast<std::size_t>(k), 0.0);
    for (int r = 0; r < k; ++r) {
        x[static_cast<std::size_t>(r)] =
            a[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)] /
            a[static_cast<std::size_t>(r)][static_cast<std::size_t>(r)];
    }
    return true;
}

bool solve3x3(double m[3][3], double t[3], double x[3]) {
    double a[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) a[r][c] = m[r][c];
        a[r][3] = t[r];
    }
    for (int col = 0; col < 3; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::fabs(a[r][col]) > std::fabs(a[pivot][col])) pivot = r;
        }
        if (std::fabs(a[pivot][col]) < 1e-300) return false;
        if (pivot != col) {
            for (int c = 0; c < 4; ++c) std::swap(a[col][c], a[pivot][c]);
        }
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double factor = a[r][col] / a[col][col];
            for (int c = col; c < 4; ++c) a[r][c] -= factor * a[col][c];
        }
    }
    for (int r = 0; r < 3; ++r) x[r] = a[r][3] / a[r][r];
    return true;
}

HoldoutMeasurement measure_holdout_config(
    long long default_N,
    const HoldoutConfig& config,
    const SemanticRequirements& base_req
) {
    const long long N =
        config.iterations > 0 ? config.iterations : default_N;

    HoldoutMeasurement m;
    m.config = config;
    m.iterations = N;

    const std::vector<int> index = generate_holdout_index(
        N, config.window_size, config.duplicate_factor,
        config.distribution);

    // Region features: window count and total distinct destinations.
    for (long long s = 0; s < N;
         s += static_cast<long long>(config.window_size)) {
        const long long e = std::min(
            s + static_cast<long long>(config.window_size), N);
        std::vector<int> w(
            index.begin() + static_cast<std::ptrdiff_t>(s),
            index.begin() + static_cast<std::ptrdiff_t>(e));
        std::sort(w.begin(), w.end());
        m.distinct_total += static_cast<long long>(
            std::unique(w.begin(), w.end()) - w.begin());

        const long long iters = e - s;
        const long long span = w.empty() ? 0 : (w.back() - w.front() + 1);
        if (use_dense_staging(span, iters)) {
            m.dense_iterations += iters;
        } else {
            m.hash_iterations += iters;
        }

        ++m.windows;
    }


    SemanticRequirements req = base_req;
    req.window_size = config.window_size;
    req.minimum_parallel_iterations = 0;  // exercise every window

    constexpr int warmup = 2;
    constexpr int trials = 8;

    auto measure = [&](SemanticRequirements::NearMemoryPolicy policy) {
        req.near_memory_policy = policy;
        for (int w = 0; w < warmup; ++w) {
            run_v5_trial_index(index, "collide", req, config.threads,
                               CostModel{});
        }
        std::vector<double> values;
        for (int t = 0; t < trials; ++t) {
            values.push_back(
                run_v5_trial_index(index, "collide", req, config.threads,
                                   CostModel{})
                    .execution_ms);
        }
        return summarize(values).mean;
    };

    m.cpu_ms = measure(
        SemanticRequirements::NearMemoryPolicy::Never);
    m.near_memory_ms = measure(
        SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible);

    return m;
}

void run_estimator_holdout(const std::string& contract_filename,
                           long long N) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    const SemanticRequirements base_req =
        load_requirements(contract_filename);

    // No (window, duplicate factor, distribution) triple repeats
    // across splits, so no workload instance is shared between
    // calibration and evaluation.
    // Expanded for V5.8. No (window, duplicate factor, distribution)
    // triple repeats across splits, so no workload instance is shared
    // between calibration and evaluation.
    const std::vector<HoldoutConfig> configs = {
        // Calibration set (7).
        {1024, 2, 1, "compact", "calibration"},
        {1024, 3, 4, "compact", "calibration"},
        {4096, 2, 1, "compact", "calibration"},
        {4096, 4, 4, "compact", "calibration"},
        {4096, 2, 4, "wide", "calibration"},
        {2048, 2, 4, "compact", "calibration"},
        {2048, 3, 1, "wide", "calibration"},
        // Validation set (4): unseen window sizes / distributions
        // and one unseen iteration count.
        {256, 2, 2, "compact", "validation"},
        {512, 2, 2, "compact", "validation"},
        {1024, 2, 2, "wide", "validation"},
        {4096, 3, 2, "compact", "validation", 400000},
        // Test set (7): unseen duplicate factors, distributions, a
        // workload-family holdout (graph), and unseen N.
        {1024, 4, 4, "compact", "test"},
        {1024, 4, 4, "wide", "test"},
        {4096, 4, 2, "wide", "test"},
        {4096, 2, 2, "graph", "test"},
        {1024, 2, 2, "graph", "test"},
        {2048, 3, 4, "compact", "test", 100000},
        {512, 3, 1, "wide", "test", 400000},
    };

    std::cout << "estimator_holdout N=" << N
              << " margin=" << base_req.near_memory_margin << "\n";
    std::cout << "config collection: 2 warm-up + 8 measured trials per backend\n";

    std::vector<HoldoutMeasurement> measurements;
    measurements.reserve(configs.size());

    for (const auto& config : configs) {
        measurements.push_back(
            measure_holdout_config(N, config, base_req));
    }

    // -------------------------
    // Fit on the calibration set.
    // -------------------------
    CostModel fitted;

    // CPU: t = a * (N * threads^-b) + c * windows. Grid-search b and
    // solve the linear parameters for each b.
    double best_b = 0.0;
    double best_a = 0.0;
    double best_c = 0.0;
    double best_thread_overhead = 0.0;
    double best_sse = std::numeric_limits<double>::max();

    // CPU: t = a*N*threads^-b + c*W + d*W*threads.
    // The last term lets per-window parallel-for overhead grow with
    // the team size instead of being fixed at its 4-thread value.
    for (int b_step = 0; b_step <= 100; ++b_step) {
        const double b = static_cast<double>(b_step) / 100.0;
        double mom[3][3] = {};
        double rhs[3] = {};

        for (const auto& m : measurements) {
            if (m.config.split != "calibration") continue;
            const double threads = static_cast<double>(m.config.threads);
            const double x[3] = {
                static_cast<double>(m.iterations) * std::pow(threads, -b),
                static_cast<double>(m.windows),
                static_cast<double>(m.windows) * threads
            };
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) mom[r][c] += x[r] * x[c];
                rhs[r] += x[r] * m.cpu_ms;
            }
        }

        double coef[3] = {};
        if (!solve3x3(mom, rhs, coef)) continue;

        double sse = 0;
        for (const auto& m : measurements) {
            if (m.config.split != "calibration") continue;
            const double threads = static_cast<double>(m.config.threads);
            const double pred =
                coef[0] * static_cast<double>(m.iterations) * std::pow(threads, -b) +
                coef[1] * static_cast<double>(m.windows) +
                coef[2] * static_cast<double>(m.windows) * threads;
            const double diff = pred - m.cpu_ms;
            sse += diff * diff;
        }

        if (sse < best_sse) {
            best_sse = sse;
            best_b = b;
            best_a = coef[0];
            best_c = coef[1];
            best_thread_overhead = coef[2];
        }
    }

    fitted.thread_exponent = best_b;
    // Convert ns-scale features to ms units: measurements are ms,
    // x1 ~ 1e6*threads, so a is in ms units. Degrees of freedom are
    // absorbed into the parameters (they are reported as fitted
    // ms-coefficients, not physical ns constants).
    fitted.cpu_ns_per_iter = best_a * 1e6;      // ms/iteration -> ns
    fitted.window_overhead_ns = best_c * 1e6;   // ms/window -> ns
    fitted.window_overhead_per_thread_ns =
        best_thread_overhead * 1e6;             // ms/window/thread -> ns

    // Near-memory (V5.8): t = d*dense_iters + h*hash_iters + e*distinct.
    // Fitting the hash coefficient separately (rather than assuming
    // 2.1x dense) removes the largest source of absolute prediction error.
    double mom[3][3] = {};
    double rhs[3] = {};
    for (const auto& m : measurements) {
        if (m.config.split != "calibration") continue;
        const double x[3] = {
            static_cast<double>(m.dense_iterations),
            static_cast<double>(m.hash_iterations),
            static_cast<double>(m.distinct_total)
        };
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) mom[r][c] += x[r] * x[c];
            rhs[r] += x[r] * m.near_memory_ms;
        }
    }
    double coef[3] = {};
    if (!solve3x3(mom, rhs, coef)) {
        throw std::runtime_error("Estimator fit failed (degenerate near-memory data)");
    }
    fitted.staging_ns_per_iter = coef[0] * 1e6;
    fitted.merge_ns_per_dest = coef[2] * 1e6;

    double hash_ratio = coef[0] > 0.0 ? coef[1] / coef[0] : 2.1;
    if (!(hash_ratio >= 1.0 && hash_ratio <= 8.0)) {
        std::cout << "  warning: fitted hash/dense ratio " << hash_ratio
                  << " outside [1, 8]; using 2.1\n";
        hash_ratio = 2.1;
    }
    fitted.hash_staging_ratio = hash_ratio;

    std::cout << "\nFitted model (calibration set only)\n";
    std::cout << "  cpu base coefficient: "
              << fitted.cpu_ns_per_iter << " ns/iter\n";
    std::cout << "  thread exponent: " << fitted.thread_exponent << "\n";
    std::cout << "  window overhead: "
              << fitted.window_overhead_ns << " ns/window\n";
    std::cout << "  window overhead per thread: "
              << fitted.window_overhead_per_thread_ns
              << " ns/window/thread\n";
    std::cout << "  staging: "
              << fitted.staging_ns_per_iter << " ns/iter\n";
    std::cout << "  merge: "
              << fitted.merge_ns_per_dest << " ns/distinct\n";
    std::cout << "  hash/dense staging ratio: "
              << fitted.hash_staging_ratio << "\n";

    // The fitted model is used explicitly for evaluation below and
    // exported so later runs can use exactly the evaluated model.

    const char* model_out_env = std::getenv("SEMANTIC_LEASES_COST_MODEL_OUT");
    const std::string model_path =
        model_out_env ? model_out_env : "cost_model_fitted.json";
    const std::string calibration =
        "estimator-holdout N=" + std::to_string(N) +
        " margin=" + std::to_string(base_req.near_memory_margin);

    save_cost_model(fitted, model_path, calibration);

    std::cout << "\nFitted model used for evaluation: YES\n";
    std::cout << "Fitted model exported to: " << model_path << "\n";
    std::cout << "Load with: SEMANTIC_LEASES_COST_MODEL=" << model_path << "\n";

    // -------------------------
    // Evaluate held-out sets.
    // -------------------------
    std::cout
        << "\nsplit,window,dup_factor,threads,distribution,"
        << "pred_cpu_ms,actual_cpu_ms,pred_nm_ms,actual_nm_ms,"
        << "selected,best,regret,cpu_rel_error,nm_rel_error\n";

    struct SplitSummary {
        int decisions = 0;
        int correct_decisions = 0;
        int near_memory_selected = 0;
        double regret_sum = 0.0;
        double regret_max = 0.0;
        int regret_over_5pct = 0;
        std::vector<double> regrets;
        double cpu_error_sum = 0.0;
        double nm_error_sum = 0.0;
    };
    std::map<std::string, SplitSummary> summaries;

    for (const auto& m : measurements) {
        if (m.config.split == "calibration") continue;

        const double threads_d =
            static_cast<double>(m.config.threads);
        const double x1 = static_cast<double>(m.iterations) *
            std::pow(threads_d, -fitted.thread_exponent);
        const double x2 = static_cast<double>(m.windows);
        const double pred_cpu =
            (fitted.cpu_ns_per_iter * x1 +
             fitted.window_overhead_ns * x2 +
             fitted.window_overhead_per_thread_ns * x2 * threads_d) / 1e6;
        const double pred_nm =
            (fitted.staging_ns_per_iter *
                 static_cast<double>(m.dense_iterations) +
             fitted.staging_ns_per_iter * fitted.hash_staging_ratio *
                 static_cast<double>(m.hash_iterations) +
             fitted.merge_ns_per_dest *
                 static_cast<double>(m.distinct_total)) / 1e6;

        const bool select_nm =
            pred_nm < base_req.near_memory_margin * pred_cpu;
        const bool actual_nm = m.near_memory_ms < m.cpu_ms;

        const double selected_ms =
            select_nm ? m.near_memory_ms : m.cpu_ms;
        const double best_ms =
            std::min(m.near_memory_ms, m.cpu_ms);
        const double regret =
            best_ms > 0.0 ? (selected_ms - best_ms) / best_ms : 0.0;

        const double cpu_rel_error =
            m.cpu_ms > 0.0 ? std::fabs(pred_cpu - m.cpu_ms) / m.cpu_ms : 0.0;
        const double nm_rel_error =
            m.near_memory_ms > 0.0
                ? std::fabs(pred_nm - m.near_memory_ms) / m.near_memory_ms
                : 0.0;

        std::cout << m.config.split << "," << m.config.window_size << ","
                  << m.config.duplicate_factor << ","
                  << m.config.threads << "," << m.config.distribution << ","
                  << pred_cpu << "," << m.cpu_ms << ","
                  << pred_nm << "," << m.near_memory_ms << ","
                  << (select_nm ? "near_memory" : "cpu_atomic") << ","
                  << (actual_nm ? "near_memory" : "cpu_atomic") << ","
                  << regret << "," << cpu_rel_error << ","
                  << nm_rel_error << "\n";

        auto& summary = summaries[m.config.split];
        ++summary.decisions;
        if (select_nm == actual_nm) ++summary.correct_decisions;
        if (select_nm) ++summary.near_memory_selected;
        summary.regret_sum += regret;
        summary.regret_max = std::max(summary.regret_max, regret);
        summary.regrets.push_back(regret);
        if (regret > 0.05) ++summary.regret_over_5pct;
        summary.cpu_error_sum += cpu_rel_error;
        summary.nm_error_sum += nm_rel_error;
    }

    std::cout << "\nHold-out summary (regret = (T_selected - T_best) / T_best)\n";
    std::cout
        << "split,decisions,decision_accuracy,near_memory_selected,"
        << "cpu_selected,mean_regret,p50_regret,p90_regret,max_regret,"
        << "decisions_regret_over_5pct,"
        << "mean_cpu_rel_error,mean_nm_rel_error\n";

    for (auto& entry : summaries) {
        SplitSummary& s = entry.second;
        const double n = static_cast<double>(s.decisions);
        std::sort(s.regrets.begin(), s.regrets.end());
        auto percentile = [&s](double q) {
            if (s.regrets.empty()) return 0.0;
            std::size_t idx = static_cast<std::size_t>(
                q * static_cast<double>(s.regrets.size() - 1));
            return s.regrets[idx];
        };
        std::cout << entry.first << "," << s.decisions << ","
                  << static_cast<double>(s.correct_decisions) / n << ","
                  << s.near_memory_selected << ","
                  << (s.decisions - s.near_memory_selected) << ","
                  << s.regret_sum / n << ","
                  << percentile(0.5) << ","
                  << percentile(0.9) << ","
                  << s.regret_max << ","
                  << s.regret_over_5pct << ","
                  << s.cpu_error_sum / n << ","
                  << s.nm_error_sum / n << "\n";
    }
}

void run_span_sweep(const std::string& contract_filename, long long N,
                    const CostModel& model) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    SemanticRequirements base_req = load_requirements(contract_filename);

    const std::vector<std::string> distributions = {"compact", "medium", "wide"};
    const std::vector<int> window_sizes = {1024, 4096};
    const std::vector<int> work_scales = {1, 8};
    const std::vector<std::string> implementations = {
        "near_memory", "cpu_atomic", "cost_aware", "inspector_executor"
    };

    constexpr int warmup_trials = 2;
    constexpr int measured_trials = 8;

    std::cout << "span_sweep_warmup_trials=" << warmup_trials
              << " span_sweep_measured_trials=" << measured_trials
              << " N=" << N << "\n";
    std::cout << "work_scale,window_size,distribution,implementation,"
                 "mean_ms,median_ms,stddev_ms,execution_mean_ms,"
                 "staging_mean_ms,merge_mean_ms,correct_count\n";

    for (int work_scale : work_scales) {
        base_req.work_scale = work_scale;

        for (int window_size : window_sizes) {
            SemanticRequirements req = base_req;
            req.window_size = window_size;
            if (req.max_inspected_elements < window_size) {
                req.max_inspected_elements = window_size;
            }

            for (const std::string& distribution : distributions) {
                for (const std::string& implementation : implementations) {
                    if (implementation == "near_memory") {
                        req.near_memory_policy =
                            SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible;
                    }
                    else if (implementation == "cpu_atomic") {
                        req.near_memory_policy =
                            SemanticRequirements::NearMemoryPolicy::Never;
                    }
                    else {
                        req.near_memory_policy =
                            SemanticRequirements::NearMemoryPolicy::CostAware;
                    }
                    req.use_near_memory_model =
                        implementation != "cpu_atomic";
                    req.minimum_parallel_iterations =
                        base_req.minimum_parallel_iterations;

                    omp_set_dynamic(0);
                    omp_set_num_threads(4);

                    std::vector<double> totals, executions, stagings, merges;
                    int correct_count = 0;

                    auto one_trial = [&]() {
                        const std::vector<int> index = generate_workload(
                            N, window_size, "collide", distribution);

                        if (implementation == "inspector_executor") {
                            Data result(static_cast<std::size_t>(N), 0);
                            const auto t0 = Clock::now();
                            const bool completed =
                                run_inspector_executor(req, index, result);
                            const auto t1 = Clock::now();
                            totals.push_back(milliseconds(t0, t1));
                            executions.push_back(milliseconds(t0, t1));
                            stagings.push_back(0.0);
                            merges.push_back(0.0);
                            Data expected(static_cast<std::size_t>(N), 0);
                            run_sequential(index, expected, 1);
                            if (completed && result == expected) ++correct_count;
                            return;
                        }

                        const BenchmarkSample sample = run_v5_trial_index(
                            index, "collide", req, 4, model);
                        totals.push_back(sample.total_ms);
                        executions.push_back(sample.execution_ms);
                        stagings.push_back(sample.near_memory_staging_ms);
                        merges.push_back(sample.near_memory_merge_ms);
                        if (sample.correct && sample.has_correctness_result) {
                            ++correct_count;
                        }
                    };

                    for (int w = 0; w < warmup_trials; ++w) one_trial();
                    totals.clear();
                    executions.clear();
                    stagings.clear();
                    merges.clear();
                    correct_count = 0;
                    for (int t = 0; t < measured_trials; ++t) one_trial();

                    const auto total = summarize(totals);
                    const auto exe = summarize(executions);
                    const auto stg = summarize(stagings);
                    const auto mrg = summarize(merges);
                    std::cout << work_scale << "," << window_size << ","
                              << distribution << "," << implementation << ","
                              << total.mean << "," << total.median << ","
                              << total.stddev << "," << exe.mean << ","
                              << stg.mean << "," << mrg.mean << ","
                              << correct_count << "\n";
                }
            }
        }
    }

}

void run_validation_profile(const std::string& contract_filename,
                            long long N,
                            const CostModel& model) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    const SemanticRequirements req = load_requirements(contract_filename);
    const ObjectGenerations generations{1, 1};

    const std::vector<std::string> patterns = {
        "unique", "mixed", "collide"
    };

    constexpr int trials = 10;

    std::cout << "validation_profile N=" << N
              << " window_size=" << req.window_size
              << " trials=" << trials << "\n";
    std::cout << "pattern,evidence_ms,certificate_validation_ms,"
                 "permission_and_scheduling_ms,validation_total_ms,execution_ms,"
                 "evidence_pct,certificate_pct,lease_pct\n";

    omp_set_dynamic(0);
    omp_set_num_threads(4);

    for (const std::string& pattern : patterns) {
        const std::vector<int> index =
            generate_workload(N, req.window_size, pattern);

        double evidence_total = 0.0;
        double certificate_total = 0.0;
        double lease_total = 0.0;
        double execution_total = 0.0;

        for (int t = 0; t < trials; ++t) {
            Data result(static_cast<std::size_t>(N), 0);
            V5RunResult pipeline =
                run_v5_pipeline(req, index, result, generations, model);
            evidence_total += pipeline.evidence_ms;
            certificate_total += pipeline.certificate_validation_ms;
            lease_total += pipeline.permission_and_scheduling_ms;

            bool started = false;
            NearMemoryStats stats;
            const auto e0 = Clock::now();
            if (!pipeline.rejected_region) {
                execute_region_v5(req, index, result, pipeline.certs,
                                  pipeline.schedules, pipeline.leases,
                                  generations, started, nullptr, &stats);
            }
            const auto e1 = Clock::now();
            execution_total += milliseconds(e0, e1);
        }

        const double n = static_cast<double>(trials);
        const double validation_total =
            (evidence_total + certificate_total + lease_total) / n;

        auto pct = [&](double part) {
            return validation_total > 0.0
                ? 100.0 * (part / n) / validation_total : 0.0;
        };

        std::cout << pattern << ","
                  << evidence_total / n << ","
                  << certificate_total / n << ","
                  << lease_total / n << ","
                  << validation_total << ","
                  << execution_total / n << ","
                  << pct(evidence_total) << ","
                  << pct(certificate_total) << ","
                  << pct(lease_total) << "\n";
    }
}

void run_lease_reuse(const std::string& contract_filename, long long N,
                     const CostModel& model) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    const SemanticRequirements req = load_requirements(contract_filename);
    const ObjectGenerations generations{1, 1};

    const std::vector<int> index =
        generate_workload(N, req.window_size, "mixed");

    Data expected(static_cast<std::size_t>(N), 0);
    run_sequential(index, expected, 1);

    RegionCache cache;
    LeaseManager persistent;
    bool leases_initialised = false;

    std::cout << "certificate_and_lease_reuse N=" << N << "\n";
    std::cout << "invocation,cache_hit,reusable_leases,correct,pipeline_ms,execution_ms\n";

    double cached_pipeline_total = 0.0;
    double cached_execution_total = 0.0;

    for (int invocation = 1; invocation <= 3; ++invocation) {
        Data out(static_cast<std::size_t>(N), 0);

        const auto t0 = Clock::now();
        V5RunResult pipeline = run_v5_pipeline_cached(
            req, index, out, generations, cache, model);
        const auto t1 = Clock::now();

        if (pipeline.rejected_region) {
            std::cout << "FAIL: region unexpectedly rejected\n";
            return;
        }

        if (!leases_initialised) {
            persistent = pipeline.leases;
            leases_initialised = true;
        }

        long long reusable = 0;
        for (std::size_t w = 0; w < pipeline.certs.size(); ++w) {
            for (int component : {0, 1}) {
                if (persistent.is_usable(pipeline.certs[w].region_id,
                                         static_cast<int>(w), component,
                                         generations)) {
                    ++reusable;
                    break;
                }
            }
        }

        bool started = false;
        const auto t2 = Clock::now();
        execute_region_v5(req, index, out, pipeline.certs,
                          pipeline.schedules, persistent, generations,
                          started, nullptr, nullptr,
                          /*expire_after_use=*/false);
        const auto t3 = Clock::now();

        const double pipeline_ms = milliseconds(t0, t1);
        const double execution_ms = milliseconds(t2, t3);
        cached_pipeline_total += pipeline_ms;
        cached_execution_total += execution_ms;

        const bool correct = started && (out == expected);
        std::cout << invocation << ","
                  << (invocation == 1 ? "NO" : "YES") << ","
                  << reusable << ","
                  << (correct ? "YES" : "NO") << ","
                  << pipeline_ms << "," << execution_ms << "\n";
        if (!correct) {
            std::cout << "FAIL: cached execution incorrect\n";
            return;
        }
    }

    // Baseline: no cache, fresh evidence/validation and leases.
    double uncached_total = 0.0;
    for (int invocation = 1; invocation <= 3; ++invocation) {
        Data out(static_cast<std::size_t>(N), 0);
        const auto t0 = Clock::now();
        V5RunResult fresh = run_v5_pipeline(req, index, out, generations, model);
        bool started = false;
        execute_region_v5(req, index, out, fresh.certs, fresh.schedules,
                          fresh.leases, generations, started);
        const auto t1 = Clock::now();
        uncached_total += milliseconds(t0, t1);
        if (fresh.rejected_region || !started || out != expected) {
            std::cout << "FAIL: uncached execution incorrect\n";
            return;
        }
    }

    const double cached_total = cached_pipeline_total + cached_execution_total;
    std::cout << "cache_hits=" << cache.hits
              << " cache_misses=" << cache.misses << "\n";
    std::cout << "cached_total_ms=" << cached_total
              << " uncached_total_ms=" << uncached_total
              << " speedup="
              << (cached_total > 0.0 ? uncached_total / cached_total : 0.0)
              << "\n";

    // Generation change: cached evidence and leases become unusable.
    ObjectGenerations mutated = generations;
    mutated.data_generation++;

    persistent.revoke_stale(mutated);

    Data out(static_cast<std::size_t>(N), 0);
    bool started = true;
    execute_region_v5(req, index, out, cache.certs, cache.schedules,
                      persistent, mutated, started, nullptr, nullptr,
                      /*expire_after_use=*/false);

    const bool all_zero =
        std::all_of(out.begin(), out.end(),
                    [](std::uint64_t v) { return v == 0; });

    std::cout << "after_generation_change: revoked="
              << persistent.revoked
              << " execution_started=" << (started ? "YES" : "NO")
              << " no_work=" << (all_zero ? "YES" : "NO") << "\n";

    if (started || !all_zero) {
        std::cout << "FAIL: stale leases executed after generation change\n";
        return;
    }

    std::cout << "Certificate and lease reuse demonstrated; "
                 "stale leases correctly unusable.\n";
}

void run_benchmark(
    const std::string& contract_filename,
    long long N,
    const CostModel& model
) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    SemanticRequirements base_req = load_requirements(contract_filename);

    const std::vector<std::string> patterns = {
        "unique", "mixed", "collide", "out_of_bounds",
        "boundary_collision", "repeated_indices", "graph_scatter",
        "scaled_index", "csr_spmv", "bfs_frontier"
    };
    const std::vector<int> thread_counts = {1, 2, 4};
    const std::vector<int> window_sizes = {256, 1024, 4096, 16384};

    // V5.2 methodology: 5 warm-up + 20 measured trials per
    // configuration; mean/median/stddev/min/max reported.
    constexpr int warmup_trials = 5;
    constexpr int measured_trials = 20;

    std::cout << "benchmark_warmup_trials=" << warmup_trials
              << " benchmark_measured_trials=" << measured_trials
              << " N=" << N << "\n";

    long long all_staging_mismatches = 0;

    std::cout
        << "pattern,window_size,threads,implementation,"
        << "mean_ms,median_ms,stddev_ms,min_ms,max_ms,"
        << "evidence_validation_mean_ms,execution_mean_ms,"
        << "near_memory_staging_mean_ms,near_memory_merge_mean_ms,"
        << "near_memory_allocation_mean_ms,near_memory_accumulation_mean_ms,"
        << "conflict_free_iterations_percentage,"
        << "atomic_iterations_percentage,"
        << "near_memory_iterations_percentage,"
        << "sequential_iterations_percentage,"
        << "correct_count,rejected_region_count,"
        << "application_work_started_count,"
        << "leases_issued_per_trial,leases_revoked_per_trial,"
        << "cert_bytes_mean_per_window\n";

    for (const std::string& pattern : patterns) {
        for (int window_size : window_sizes) {
            SemanticRequirements req = base_req;
            req.window_size = window_size;
            if (req.max_inspected_elements < window_size) {
                req.max_inspected_elements = window_size;
            }

            for (int threads : thread_counts) {
                for (int w = 0; w < warmup_trials; ++w) {
                    run_v5_trial(N, pattern, req, threads, model);
                }
                std::vector<BenchmarkSample> samples;
                samples.reserve(measured_trials);
                for (int t = 0; t < measured_trials; ++t) {
                    samples.push_back(run_v5_trial(N, pattern, req, threads, model));
                }

                std::vector<double> sequential_values, openmp_values,
                    version5_10_values, validation_values, execution_values,
                    inspector_values;
                int correct_count = 0, rejected_count = 0, work_started = 0;
                long long staging_mismatches_total = 0;
                int inspector_correct_count = 0;
                bool inspector_applicable = false;
                long long total_iters = 0, cf_iters = 0, atomic_iters = 0,
                          nm_iters = 0, seq_iters = 0,
                          leases_issued_total = 0, leases_revoked_total = 0;
                double cert_bytes_total = 0.0;
                double nm_staging_total = 0.0, nm_merge_total = 0.0;
                double nm_alloc_total = 0.0, nm_accum_total = 0.0;
                bool openmp_applicable = false;

                for (const auto& s : samples) {
                    sequential_values.push_back(s.sequential_ms);
                    version5_10_values.push_back(s.version5_10_ms);
                    validation_values.push_back(s.validation_ms);
                    execution_values.push_back(s.execution_ms);
                    cert_bytes_total += s.avg_certificate_bytes;
                    nm_staging_total += s.near_memory_staging_ms;
                    nm_merge_total += s.near_memory_merge_ms;
                    nm_alloc_total += s.near_memory_allocation_ms;
                    nm_accum_total += s.near_memory_accumulation_ms;
                    if (s.openmp_applicable) {
                        openmp_applicable = true;
                        openmp_values.push_back(s.openmp_ms);
                    }
                    if (s.inspector_applicable) {
                        inspector_applicable = true;
                        inspector_values.push_back(s.inspector_ms);
                        if (s.inspector_correct) ++inspector_correct_count;
                    }
                    if (s.correct && s.has_correctness_result) ++correct_count;
                    if (s.rejected_region) ++rejected_count;
                    if (s.application_work_started) ++work_started;
                    staging_mismatches_total += s.staging_mismatches;
                    total_iters += s.total_iterations;
                    cf_iters += s.conflict_free_iterations;
                    atomic_iters += s.atomic_iterations;
                    nm_iters += s.near_memory_iterations;
                    seq_iters += s.sequential_iterations;
                    leases_issued_total += s.leases_issued;
                    leases_revoked_total += s.leases_revoked;
                }

                auto pct = [](long long part, long long total) {
                    return total > 0 ? 100.0 * static_cast<double>(part) /
                                       static_cast<double>(total) : 0.0;
                };
                const double leases_per_trial = samples.empty() ? 0.0 :
                    static_cast<double>(leases_issued_total) / samples.size();
                const double revoked_per_trial = samples.empty() ? 0.0 :
                    static_cast<double>(leases_revoked_total) / samples.size();
                const double cert_bytes_mean = samples.empty() ? 0.0 :
                    cert_bytes_total / static_cast<double>(samples.size());
                const double nm_staging_mean = samples.empty() ? 0.0 :
                    nm_staging_total / static_cast<double>(samples.size());
                const double nm_merge_mean = samples.empty() ? 0.0 :
                    nm_merge_total / static_cast<double>(samples.size());
                const double nm_alloc_mean = samples.empty() ? 0.0 :
                    nm_alloc_total / static_cast<double>(samples.size());
                const double nm_accum_mean = samples.empty() ? 0.0 :
                    nm_accum_total / static_cast<double>(samples.size());

                const auto v52 = summarize(version5_10_values);
                const auto vs = summarize(validation_values);
                const auto es = summarize(execution_values);
                std::cout << pattern << "," << window_size << "," << threads
                          << ",version5_10," << v52.mean << "," << v52.median
                          << "," << v52.stddev << "," << v52.min << "," << v52.max
                          << "," << vs.mean << "," << es.mean << ","
                          << nm_staging_mean << "," << nm_merge_mean << ","
                          << nm_alloc_mean << "," << nm_accum_mean << ","
                          << pct(cf_iters, total_iters) << ","
                          << pct(atomic_iters, total_iters) << ","
                          << pct(nm_iters, total_iters) << ","
                          << pct(seq_iters, total_iters) << ","
                          << correct_count << "," << rejected_count << ","
                          << work_started << "," << leases_per_trial << ","
                          << revoked_per_trial << "," << cert_bytes_mean << "\n";

                const auto seq = summarize(sequential_values);
                std::cout << pattern << "," << window_size << "," << threads
                          << ",sequential," << seq.mean << "," << seq.median
                          << "," << seq.stddev << "," << seq.min << "," << seq.max
                          << ",0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n";

                if (openmp_applicable && !openmp_values.empty()) {
                    const auto omp = summarize(openmp_values);
                    std::cout << pattern << "," << window_size << "," << threads
                              << ",openmp," << omp.mean << "," << omp.median
                              << "," << omp.stddev << "," << omp.min << "," << omp.max
                              << ",0,0,0,0,0,0,100,0,0,0,0,0,0,0,0,0\n";
                }

                if (inspector_applicable && !inspector_values.empty()) {
                    const auto insp = summarize(inspector_values);
                    std::cout << pattern << "," << window_size << "," << threads
                              << ",inspector_executor," << insp.mean << ","
                              << insp.median << "," << insp.stddev << ","
                              << insp.min << "," << insp.max
                              << ",0,0,0,0,0,0,0,0,0,0,"
                              << inspector_correct_count << ",0,"
                              << static_cast<int>(inspector_values.size())
                              << ",0,0,0\n";
                }

                all_staging_mismatches += staging_mismatches_total;
            }
        }
    }

    // Direct assertion: estimator staging classification must match
    // the backend for every staged window in every trial.
    std::cout << "staging_classification_mismatches="
              << all_staging_mismatches << "\n";
}

// ============================================================
// V5.13 VALIDATION MODE COMPARISON
// ============================================================
// Independent validation (proof-producing, smaller trusted base)
// versus a trusted evaluator (no second check). Compares cost and
// decision correctness, and demonstrates the assurance difference
// with a forged certificate.

void run_validation_compare(const std::string& contract_filename,
                            long long N) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    const SemanticRequirements base_req =
        load_requirements(contract_filename);

    const std::vector<std::string> patterns = {"unique", "mixed", "collide"};
    constexpr int trials = 10;

    std::cout << "validation_mode_compare N=" << N << " trials=" << trials
              << "\n";
    std::cout << "pattern,validation_mode,validation_mean_ms,"
                 "total_mean_ms,correct_count\n";

    omp_set_dynamic(0);
    omp_set_num_threads(4);

    for (const std::string& pattern : patterns) {
        for (int mode = 0; mode < 2; ++mode) {
            const bool independent = (mode == 0);

            SemanticRequirements req = base_req;
            req.independent_validation = independent;

            std::vector<double> validation_values, total_values;
            int correct_count = 0;

            for (int t = 0; t < trials; ++t) {
                const BenchmarkSample sample =
                    run_v5_trial(1000000, pattern, req, 4, CostModel{});
                validation_values.push_back(sample.validation_ms);
                total_values.push_back(sample.total_ms);
                if (sample.correct && sample.has_correctness_result) {
                    ++correct_count;
                }
            }

            const auto validation = summarize(validation_values);
            const auto total = summarize(total_values);

            std::cout << pattern << ","
                      << (independent ? "independent_validator"
                                      : "trusted_evaluator")
                      << "," << validation.mean << "," << total.mean << ","
                      << correct_count << "\n";
        }
    }

    // Assurance difference: a forged bounds certificate is rejected by
    // the independent validator and accepted by the trusted evaluator
    // (which performs no second check).
    SemanticRequirements req = base_req;
    req.window_size = 4;
    const ObjectGenerations generations{1, 1};
    const std::vector<int> forged_index = {0, 99, 1, 2};

    Certificate forged = evaluate_window(
        req, forged_index, 4, 0, 0, 4, generations);
    forged.bounds_status = EvidenceStatus::Proved;
    forged.distinct_status = EvidenceStatus::Proved;
    forged.claims = {"bounded_indices_proved",
                     "distinct_write_indices_proved"};
    forged.inspected_elements = 4;
    forged.distinct_destinations = 4;
    forged.certificate_bytes = measure_certificate_bytes(forged);

    std::string why;
    const bool rejected = !validate_certificate(
        forged, req, forged_index, 4, generations, why);

    std::cout << "forged_certificate: independent_validator="
              << (rejected ? "REJECTED" : "ACCEPTED")
              << " trusted_evaluator=ACCEPTED (no check performed)\n";
}

// ============================================================
// V5.14 ACTIVITY REPORT
// ============================================================
// Data-movement and activity proxy metrics: staged and merged
// bytes, atomic updates, peak staging buffer, certificate bytes.
// These approximate energy-related activity; they are not joules.

void run_activity_report(const std::string& contract_filename,
                         long long N) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    const SemanticRequirements req = load_requirements(contract_filename);
    const ObjectGenerations generations{1, 1};

    const std::vector<std::string> patterns = {
        "unique", "mixed", "collide", "csr_spmv"
    };

    omp_set_dynamic(0);
    omp_set_num_threads(4);

    std::cout << "activity_report N=" << N
              << " window_size=" << req.window_size << " threads=4\n";
    std::cout << "pattern,iterations,windows,atomic_windows,"
                 "near_memory_windows,atomic_updates,staged_bytes,"
                 "merged_bytes,peak_staging_bytes,"
                 "certificate_bytes_total\n";

    for (const std::string& pattern : patterns) {
        const std::vector<int> index =
            generate_workload(N, req.window_size, pattern);

        Data result(static_cast<std::size_t>(N), 0);
        V5RunResult pipeline =
            run_v5_pipeline(req, index, result, generations, CostModel{});

        NearMemoryStats stats;
        bool started = false;
        if (!pipeline.rejected_region) {
            execute_region_v5(req, index, result, pipeline.certs,
                              pipeline.schedules, pipeline.leases,
                              generations, started, nullptr, &stats);
        }

        long long atomic_windows = 0;
        long long near_memory_windows = 0;
        long long certificate_bytes = 0;
        for (std::size_t w = 0; w < pipeline.certs.size(); ++w) {
            certificate_bytes += static_cast<long long>(
                pipeline.certs[w].certificate_bytes);
            if (pipeline.schedules[w].mode == ScheduleMode::AtomicParallel) {
                ++atomic_windows;
            }
            else if (pipeline.schedules[w].mode ==
                     ScheduleMode::NearMemoryStaged) {
                ++near_memory_windows;
            }
        }

        std::cout << pattern << "," << N << ","
                  << pipeline.certs.size() << ","
                  << atomic_windows << ","
                  << near_memory_windows << ","
                  << stats.atomic_updates << ","
                  << stats.staged_bytes << ","
                  << stats.merged_bytes << ","
                  << stats.peak_staging_bytes << ","
                  << certificate_bytes << "\n";
    }
}

// V7.0: Metal mechanism break-even sweep. Times one conflict-free
// submission (submit + completion barrier) against the CPU backend
// for batch sizes across two destination-span shapes, then fits
// metal_ms ~= launch + ns_per_iter * iterations per shape. The fit
// is printed, not auto-applied: update the CostModel defaults from
// it deliberately. On non-Apple platforms the factory is the stub
// and this reports SKIP.
int run_metal_sweep() {
    std::string why;
    std::unique_ptr<ExecutionBackend> metal = make_metal_backend(why);
    if (!metal) {
        std::cout << "SKIP: Metal backend unavailable (" << why << ")\n";
        return 0;
    }
    std::unique_ptr<ExecutionBackend> cpu = make_cpu_execution_backend();

    SemanticRequirements req;
    req.work_scale = 1;

    const long long wide_n = 1LL << 20;
    const long long sizes[] = {256,     1024,    4096,   16384,
                               65536,   262144,  1048576};
    const int warmup_trials = 2;
    const int measured_trials = 7;

    std::cout << "metal_sweep warmup_trials=" << warmup_trials
              << " measured_trials=" << measured_trials
              << " work_scale=1 cpu_threads=" << omp_get_max_threads()
              << " device=" << metal_backend_description() << "\n";
    std::cout << "span_mode,iterations,output_elements,metal_median_ms,"
                 "cpu_median_ms,ratio_metal_over_cpu,correct\n";

    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    for (const char* span_mode : {"compact", "wide"}) {
        const bool wide = std::string(span_mode) == "wide";
        std::vector<double> fit_x;
        std::vector<double> fit_y;

        for (const long long iters : sizes) {
            const long long out_n = wide ? wide_n : iters;
            std::vector<int> index(static_cast<std::size_t>(iters));
            const long long step = wide ? ((wide_n / iters) | 1LL) : 1;
            for (long long i = 0; i < iters; ++i) {
                index[static_cast<std::size_t>(i)] =
                    static_cast<int>((i * step) % out_n);
            }

            Data expected(static_cast<std::size_t>(out_n), 0);
            run_sequential(index, expected, 1);

            auto make_request = [&](Data& output) {
                ExecutionRequest request;
                request.requirements = &req;
                request.index = {index.data(), index.size()};
                request.output = {output.data(), output.size()};
                request.begin = 0;
                request.end = iters;
                request.mode = ScheduleMode::ConflictFreeParallel;
                request.destination_min = 0;
                request.destination_span = out_n;
                return request;
            };

            bool correct = true;
            {
                Data output(static_cast<std::size_t>(out_n), 0);
                CompletionToken token;
                std::string fail;
                const ExecutionRequest request = make_request(output);
                if (!metal->submit(request, token, fail) ||
                    !metal->wait(token, fail) || output != expected) {
                    correct = false;
                }
                Data cpu_output(static_cast<std::size_t>(out_n), 0);
                CompletionToken cpu_token;
                const ExecutionRequest cpu_request =
                    make_request(cpu_output);
                if (!cpu->submit(cpu_request, cpu_token, fail) ||
                    cpu_output != expected) {
                    correct = false;
                }
            }

            auto time_backend = [&](ExecutionBackend& backend,
                                    bool asynchronous) {
                std::vector<double> samples;
                for (int trial = 0; trial < warmup_trials + measured_trials;
                     ++trial) {
                    Data output(static_cast<std::size_t>(out_n), 0);
                    CompletionToken token;
                    std::string fail;
                    const ExecutionRequest request = make_request(output);
                    const auto start = Clock::now();
                    backend.submit(request, token, fail);
                    if (asynchronous) backend.wait(token, fail);
                    const auto stop = Clock::now();
                    if (trial >= warmup_trials) {
                        samples.push_back(milliseconds(start, stop));
                    }
                }
                return median_of(samples);
            };

            const double metal_ms = time_backend(*metal, true);
            const double cpu_ms = time_backend(*cpu, false);
            fit_x.push_back(static_cast<double>(iters));
            fit_y.push_back(metal_ms);

            std::cout << span_mode << "," << iters << "," << out_n << ","
                      << metal_ms << "," << cpu_ms << ","
                      << (cpu_ms > 0.0 ? metal_ms / cpu_ms : 0.0) << ","
                      << (correct ? "yes" : "NO") << "\n";
        }

        // Least-squares fit metal_ms = intercept + slope * iterations.
        const double n = static_cast<double>(fit_x.size());
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (std::size_t i = 0; i < fit_x.size(); ++i) {
            sx += fit_x[i];
            sy += fit_y[i];
            sxx += fit_x[i] * fit_x[i];
            sxy += fit_x[i] * fit_y[i];
        }
        const double denom = n * sxx - sx * sx;
        const double slope_ms = denom != 0.0 ? (n * sxy - sx * sy) / denom : 0.0;
        const double intercept_ms = (sy - slope_ms * sx) / n;
        std::cout << "# fit span_mode=" << span_mode
                  << " launch_overhead_ns=" << intercept_ms * 1e6
                  << " ns_per_iter=" << slope_ms * 1e6 << "\n";
    }
    MetalBackendStats stats;
    if (query_metal_backend_stats(metal.get(), stats)) {
        std::cout << "# backend_stats submissions=" << stats.submissions
                  << " iterations=" << stats.iterations
                  << " bytes_transferred=" << stats.bytes_transferred
                  << " (cumulative across this sweep)\n";
    }
    return 0;
}

// V7.0 loose end: disciplined refit of the Metal cost terms.
// Measures submit+wait medians on a calibration grid varying
// iterations and span independently, fits
//   metal_ns = launch + per_iter*iters + transfer*bytes
// by least squares (normal equations), then scores both the fit
// and the current CostModel defaults against held-out shapes.
// Prints suggested values; applying them is a deliberate edit to
// the header defaults (like the CPU estimator holdout flow).
int run_metal_holdout(const CostModel& current_model) {
    std::string why;
    std::unique_ptr<ExecutionBackend> metal = make_metal_backend(why);
    if (!metal) {
        std::cout << "SKIP: Metal backend unavailable (" << why << ")\n";
        return 0;
    }
    SemanticRequirements req;
    req.work_scale = 1;

    auto measure_median_ms = [&](long long iters, long long span) {
        const long long step = span >= iters ? ((span / iters) | 1LL) : 1;
        std::vector<int> index(static_cast<std::size_t>(iters));
        for (long long i = 0; i < iters; ++i) {
            index[static_cast<std::size_t>(i)] =
                step == 1 && span < iters
                    ? static_cast<int>(i % span)
                    : static_cast<int>((i * step) % span);
        }
        std::vector<double> samples;
        for (int trial = 0; trial < 6; ++trial) {
            Data output(static_cast<std::size_t>(span), 0);
            ExecutionRequest request;
            request.requirements = &req;
            request.index = {index.data(), index.size()};
            request.output = {output.data(), output.size()};
            request.begin = 0;
            request.end = iters;
            request.mode = ScheduleMode::ConflictFreeParallel;
            request.destination_min = 0;
            request.destination_span = span;
            CompletionToken token;
            std::string fail;
            const auto start = Clock::now();
            metal->submit(request, token, fail);
            metal->wait(token, fail);
            const auto stop = Clock::now();
            if (trial >= 1) samples.push_back(milliseconds(start, stop));
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    struct Shape {
        long long iters;
        long long span;
    };
    const Shape calibration[] = {{4096, 4096},
                                 {65536, 65536},
                                 {262144, 262144},
                                 {1048576, 1048576},
                                 {4096, 1048576},
                                 {65536, 1048576}};
    const Shape holdout[] = {{262144, 1048576}, {16384, 16384}};

    // Normal equations for [1, iters, bytes] -> ns.
    double ata[3][3] = {};
    double aty[3] = {};
    auto row_for = [](const Shape& s) {
        const double bytes =
            static_cast<double>(accelerator_transfer_bytes(s.iters, s.span));
        return std::array<double, 3>{1.0, static_cast<double>(s.iters),
                                     bytes};
    };
    std::cout << "metal_holdout calibration:\n";
    for (const Shape& shape : calibration) {
        const double ns = measure_median_ms(shape.iters, shape.span) * 1e6;
        const auto x = row_for(shape);
        for (int r = 0; r < 3; ++r) {
            aty[r] += x[r] * ns;
            for (int c = 0; c < 3; ++c) ata[r][c] += x[r] * x[c];
        }
        std::cout << "  iters=" << shape.iters << " span=" << shape.span
                  << " median_ns=" << ns << "\n";
    }
    // Gaussian elimination with partial pivoting.
    double aug[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) aug[r][c] = ata[r][c];
        aug[r][3] = aty[r];
    }
    bool singular = false;
    for (int col = 0; col < 3 && !singular; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::fabs(aug[r][col]) > std::fabs(aug[pivot][col])) {
                pivot = r;
            }
        }
        if (std::fabs(aug[pivot][col]) < 1e-12) {
            singular = true;
            break;
        }
        if (pivot != col) {
            for (int c = col; c < 4; ++c) std::swap(aug[pivot][c], aug[col][c]);
        }
        for (int r = col + 1; r < 3; ++r) {
            const double factor = aug[r][col] / aug[col][col];
            for (int c = col; c < 4; ++c) aug[r][c] -= factor * aug[col][c];
        }
    }
    double fitted[3] = {current_model.metal_launch_overhead_ns,
                        current_model.metal_ns_per_iter,
                        current_model.metal_transfer_ns_per_byte};
    if (!singular) {
        for (int r = 2; r >= 0; --r) {
            double value = aug[r][3];
            for (int c = r + 1; c < 3; ++c) value -= aug[r][c] * fitted[c];
            fitted[r] = value / aug[r][r];
        }
    }
    std::cout << "metal_holdout " << (singular ? "SINGULAR fallback=current\n"
                                               : "fit complete\n");
    std::cout << "suggested_metal_launch_overhead_ns=" << fitted[0] << "\n";
    std::cout << "suggested_metal_ns_per_iter=" << fitted[1] << "\n";
    std::cout << "suggested_metal_transfer_ns_per_byte=" << fitted[2] << "\n";

    auto predict_ns = [](const double params[3], const Shape& s) {
        const double bytes =
            static_cast<double>(accelerator_transfer_bytes(s.iters, s.span));
        return params[0] + params[1] * static_cast<double>(s.iters) +
               params[2] * bytes;
    };
    const double current_params[3] = {
        current_model.metal_launch_overhead_ns,
        current_model.metal_ns_per_iter,
        current_model.metal_transfer_ns_per_byte};
    std::cout << "metal_holdout held-out:\n";
    for (const Shape& shape : holdout) {
        const double measured = measure_median_ms(shape.iters, shape.span) * 1e6;
        const double fit_pred = predict_ns(fitted, shape);
        const double cur_pred = predict_ns(current_params, shape);
        auto pct = [](double pred, double actual) {
            return actual > 0.0 ? std::fabs(pred - actual) / actual * 100.0
                                : 0.0;
        };
        std::cout << "  iters=" << shape.iters << " span=" << shape.span
                  << " measured_ns=" << measured
                  << " fit_ns=" << fit_pred << " fit_err_pct=" << pct(fit_pred, measured)
                  << " current_ns=" << cur_pred
                  << " current_err_pct=" << pct(cur_pred, measured) << "\n";
    }
    return 0;
}

// V7.0 Tier-2: realistic-distribution kernel shapes expressed in
// the project's update model (A[index[i]] += work(i)): a Zipf
// histogram scatter, a CSR column-index stream, and a BFS frontier
// expansion. Each dataset runs through the full lease pipeline on
// the CPU backends, forced Metal backends (when available), and a
// naive OpenMP loop with matching semantics; every implementation
// is checked against the sequential oracle. This measures mechanism
// cost on realistic index distributions -- it does not claim to be
// an SpMV/BFS algorithm benchmark (the arithmetic per update is
// still work()).
int run_real_kernels(const std::string& contract_filename, long long N,
                     const CostModel& model) {
    SemanticRequirements req = load_requirements(contract_filename, 0);
    req.window_size = 4096;
    const ObjectGenerations generations{1, 1};
    const int warmup_trials = 1;
    const int measured_trials = 5;

    // Deterministic LCG for dataset generation (fixed seed: datasets
    // are reproducible across runs and machines).
    std::uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    auto next_u32 = [&]() {
        rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rng_state >> 32);
    };

    struct Dataset {
        std::string name;
        std::vector<int> index;
        long long output_size = 0;
    };
    std::vector<Dataset> datasets;

    {
        // Zipf-like histogram: bin = floor(bins * u^2) concentrates
        // updates on hot destinations.
        Dataset d;
        d.name = "zipf_histogram";
        d.output_size = 8192;
        d.index.resize(static_cast<std::size_t>(N));
        for (long long i = 0; i < N; ++i) {
            const double u =
                static_cast<double>(next_u32()) / 4294967296.0;
            d.index[static_cast<std::size_t>(i)] = static_cast<int>(
                static_cast<long long>(d.output_size * u * u)) %
            static_cast<int>(d.output_size);
        }
        datasets.push_back(std::move(d));
    }
    {
        // CSR-like column stream: irregular row lengths, columns
        // uniform over a 64K-wide output.
        Dataset d;
        d.name = "csr_scatter";
        d.output_size = 65536;
        d.index.reserve(static_cast<std::size_t>(N));
        while (static_cast<long long>(d.index.size()) < N) {
            const int degree = 1 + static_cast<int>(next_u32() % 16);
            for (int k = 0; k < degree &&
                            static_cast<long long>(d.index.size()) < N;
                 ++k) {
                d.index.push_back(static_cast<int>(
                    next_u32() % static_cast<std::uint32_t>(d.output_size)));
            }
        }
        datasets.push_back(std::move(d));
    }
    {
        // BFS frontier expansion over a generated graph: index is
        // the concatenated neighbour list of the largest BFS level
        // (cycled to reach N updates).
        const int nodes = 32768;
        std::vector<std::vector<int>> adjacency(static_cast<std::size_t>(nodes));
        for (int v = 0; v < nodes; ++v) {
            const int degree = 1 + static_cast<int>(next_u32() % 12);
            adjacency[static_cast<std::size_t>(v)].reserve(
                static_cast<std::size_t>(degree));
            for (int k = 0; k < degree; ++k) {
                adjacency[static_cast<std::size_t>(v)].push_back(
                    static_cast<int>(next_u32() %
                                     static_cast<std::uint32_t>(nodes)));
            }
        }
        std::vector<int> level(static_cast<std::size_t>(nodes), -1);
        std::vector<int> frontier{0};
        level[0] = 0;
        std::vector<int> largest{0};
        while (!frontier.empty()) {
            std::vector<int> next;
            for (int v : frontier) {
                for (int to : adjacency[static_cast<std::size_t>(v)]) {
                    if (level[static_cast<std::size_t>(to)] < 0) {
                        level[static_cast<std::size_t>(to)] = 1;
                        next.push_back(to);
                    }
                }
            }
            if (next.size() > largest.size()) largest = next;
            frontier = std::move(next);
        }
        Dataset d;
        d.name = "bfs_frontier";
        d.output_size = nodes;
        d.index.reserve(static_cast<std::size_t>(N));
        std::size_t cursor = 0;
        while (static_cast<long long>(d.index.size()) < N &&
               !largest.empty()) {
            for (int v : largest) {
                for (int to : adjacency[static_cast<std::size_t>(v)]) {
                    d.index.push_back(to);
                    if (static_cast<long long>(d.index.size()) >= N) break;
                }
                if (static_cast<long long>(d.index.size()) >= N) break;
            }
            ++cursor;
            if (cursor > 1000000) break;  // unreachable for N >= 1
        }
        datasets.push_back(std::move(d));
    }

    // Metal backends (forced): unavailable off Apple -> SKIP rows.
    std::string why;
    std::unique_ptr<ExecutionBackend> metal = make_metal_backend(why);
    std::unique_ptr<ExecutionBackend> metal_staged =
        make_metal_staged_backend(why);
    const bool have_metal = metal != nullptr && metal_staged != nullptr;

    std::cout << "real_kernels warmup_trials=" << warmup_trials
              << " measured_trials=" << measured_trials
              << " N=" << N << " metal=" << (have_metal ? "yes" : "skip")
              << "\n";
    std::cout << "dataset,iterations,output_elements,distinct,"
                 "impl,median_ms,correct\n";

    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    for (const Dataset& dataset : datasets) {
        Data expected(static_cast<std::size_t>(dataset.output_size), 0);
        run_sequential(dataset.index, expected, req.work_scale);

        std::vector<int> sorted = dataset.index;
        std::sort(sorted.begin(), sorted.end());
        const long long distinct =
            static_cast<long long>(
                std::unique(sorted.begin(), sorted.end()) - sorted.begin());
        const bool conflict_free = distinct ==
            static_cast<long long>(dataset.index.size());

        struct Impl {
            const char* name;
            int kind;  // 0 executor CPU, 1 executor Metal, 2 naive OMP
        };
        const Impl impls[] = {{"executor_cpu", 0},
                              {"executor_metal_force", 1},
                              {"openmp_naive", 2}};

        for (const Impl& impl : impls) {
            if (impl.kind == 1 && !have_metal) {
                std::cout << dataset.name << "," << dataset.index.size()
                          << "," << dataset.output_size << "," << distinct
                          << "," << impl.name << ",skip,skip\n";
                continue;
            }
            std::vector<double> samples;
            bool correct = true;
            for (int trial = 0; trial < warmup_trials + measured_trials;
                 ++trial) {
                Data output(static_cast<std::size_t>(dataset.output_size),
                            0);
                auto start = Clock::now();
                if (impl.kind == 2) {
                    if (conflict_free) {
                        #pragma omp parallel for schedule(static)
                        for (std::size_t i = 0; i < dataset.index.size(); ++i) {
                            output[static_cast<std::size_t>(
                                dataset.index[i])] +=
                                work(static_cast<long long>(i),
                                     req.work_scale);
                        }
                    } else {
                        #pragma omp parallel for schedule(static)
                        for (std::size_t i = 0; i < dataset.index.size(); ++i) {
                            #pragma omp atomic update
                            output[static_cast<std::size_t>(
                                dataset.index[i])] +=
                                work(static_cast<long long>(i),
                                     req.work_scale);
                        }
                    }
                } else {
                    V5RunResult pipeline = run_v5_pipeline(
                        req, dataset.index, output, generations, model);
                    start = Clock::now();  // time execution only
                    ExecutionBackendSet backends;
                    if (impl.kind == 1) {
                        backends.conflict_free = metal.get();
                        backends.atomic = metal.get();
                        backends.staged = metal_staged.get();
                    }
                    bool started = false;
                    execute_region_v5(
                        req, dataset.index, output, pipeline.certs,
                        pipeline.schedules, pipeline.leases, generations,
                        started, nullptr, nullptr, true,
                        impl.kind == 1 ? &backends : nullptr);
                    if (pipeline.rejected_region) correct = false;
                }
                const auto stop = Clock::now();
                if (trial == warmup_trials && output != expected) {
                    correct = false;
                }
                if (trial >= warmup_trials) {
                    samples.push_back(milliseconds(start, stop));
                }
            }
            std::cout << dataset.name << "," << dataset.index.size() << ","
                      << dataset.output_size << "," << distinct << ","
                      << impl.name << "," << median_of(samples) << ","
                      << (correct ? "yes" : "NO") << "\n";
        }
    }
    return 0;
}

// V7.0 Tier-2: Apple P/E-core topology + QoS throughput probe.
// macOS exposes no public thread-pinning API, so core-class
// placement cannot be controlled directly; instead this measures
// achieved throughput under different dispatch QoS classes (the
// scheduler's hint for performance vs efficiency placement) and
// reports the implied per-core factor as a *modelled* estimate for
// future component costs. No pipeline/lease behaviour changes.
int run_pe_cores() {
#if defined(__APPLE__)
    auto sysctl_int = [](const char* name) -> long long {
        int value = -1;
        std::size_t size = sizeof(value);
        if (sysctlbyname(name, &value, &size, nullptr, 0) != 0) return -1;
        return value;
    };
    const long long perf_cores = sysctl_int("hw.perflevel0.physicalcpu");
    const long long eff_cores = sysctl_int("hw.perflevel1.physicalcpu");
    const long long logical = sysctl_int("hw.logicalcpu");
    const long long physical = sysctl_int("hw.physicalcpu");
    std::cout << "pe_cores perf_physical=" << perf_cores
              << " eff_physical=" << eff_cores
              << " physical=" << physical << " logical=" << logical
              << "\n";

    struct ProbeContext {
        std::uint64_t* slots;
        long long inner_iterations;
    };
    auto probe_block = [](void* ctx_ptr, std::size_t index) {
        ProbeContext* ctx = static_cast<ProbeContext*>(ctx_ptr);
        std::uint64_t x = static_cast<std::uint64_t>(index + 1);
        for (long long k = 0; k < ctx->inner_iterations; ++k) {
            x = x * 1664525ULL + 1013904223ULL;
            x ^= (x >> 13);
        }
        ctx->slots[index] = x;
    };

    const std::size_t blocks = 256;
    const long long inner = 100000;
    std::vector<std::uint64_t> slots(blocks, 0);

    struct QoSProbe {
        const char* name;
        qos_class_t qos;
    };
    const QoSProbe probes[] = {
        {"user_interactive", QOS_CLASS_USER_INTERACTIVE},
        {"default", QOS_CLASS_DEFAULT},
        {"background", QOS_CLASS_BACKGROUND},
    };
    std::cout << "qos,best_seconds,ns_per_iteration\n";
    double interactive_seconds = 0.0;
    double background_seconds = 0.0;
    for (const QoSProbe& probe : probes) {
        dispatch_queue_t queue =
            dispatch_get_global_queue(probe.qos, 0);
        double best = 1e300;
        for (int trial = 0; trial < 3; ++trial) {
            ProbeContext ctx{slots.data(), inner};
            const auto start = Clock::now();
            dispatch_apply_f(blocks, queue, &ctx, probe_block);
            const auto stop = Clock::now();
            const double seconds = milliseconds(start, stop) / 1000.0;
            if (seconds < best) best = seconds;
        }
        const double total_ops =
            static_cast<double>(blocks) * static_cast<double>(inner);
        std::cout << probe.name << "," << best << ","
                  << (best * 1e9 / total_ops) << "\n";
        if (std::string(probe.name) == "user_interactive") {
            interactive_seconds = best;
        } else if (std::string(probe.name) == "background") {
            background_seconds = best;
        }
    }
    if (interactive_seconds > 0.0 && background_seconds > 0.0) {
        std::cout << "# implied_eff_core_slowdown~"
                  << (background_seconds / interactive_seconds)
                  << " (modelled QoS ratio; scheduler placement is "
                     "not directly observable)\n";
    }
    // Modelled schedule (loose-end closure for P/E integration):
    // macOS exposes no public pinning API, so core-class placement
    // cannot be enforced; this greedy simulation quantifies what a
    // P/E-aware assignment *would* buy with the measured QoS ratio
    // before any scheduler integration is attempted.
    if (perf_cores > 0 && eff_cores > 0 &&
        interactive_seconds > 0.0 && background_seconds > 0.0) {
        const double slowdown = background_seconds / interactive_seconds;
        const long long windows = 250;  // 1M iterations at window 4096
        std::vector<double> perf_finish(static_cast<std::size_t>(perf_cores), 0.0);
        std::vector<double> eff_finish(static_cast<std::size_t>(eff_cores), 0.0);
        // Greedy list scheduling: each window costs 1 unit on a perf
        // core and `slowdown` units on an efficiency core.
        for (long long w = 0; w < windows; ++w) {
            double* perf_next = &*std::min_element(perf_finish.begin(),
                                                    perf_finish.end());
            double* eff_next = &*std::min_element(eff_finish.begin(),
                                                  eff_finish.end());
            if (*perf_next <= *eff_next) {
                *perf_next += 1.0;
            } else {
                *eff_next += slowdown;
            }
        }
        const double mixed =
            std::max(*std::max_element(perf_finish.begin(), perf_finish.end()),
                     *std::max_element(eff_finish.begin(), eff_finish.end()));
        const double all_perf = static_cast<double>(windows) /
                                static_cast<double>(perf_cores);
        std::cout << "# pe_sim windows=" << windows
                  << " slowdown=" << slowdown
                  << " all_perf_units=" << all_perf
                  << " mixed_units=" << mixed
                  << " modelled_gain_pct="
                  << (all_perf > 0.0 ? (all_perf - mixed) / all_perf * 100.0
                                     : 0.0)
                  << " (simulation only; placement not enforceable)\n";
    }
    std::uint64_t sink = 0;
    for (std::uint64_t v : slots) sink ^= v;
    std::cout << "# probe_sink=" << sink << "\n";
    return 0;
#else
    std::cout << "SKIP: P/E core probe requires macOS\n";
    return 0;
#endif
}

// NVPTX mechanism break-even sweep (mirrors run_metal_sweep): times
// one conflict-free submission (submit + completion barrier) against
// the CPU backend across two destination-span shapes and fits
// per-shape launch/slope terms. From the two slopes the transfer
// term is derived (compact transfers 20 B/iter: 4 B index + 2x8 B
// span in/out; wide transfers 4 B/iter plus a constant span), giving
// suggested CostModel defaults. Printed, not auto-applied. Without
// libcuda/GPU the factory is unavailable and this reports SKIP.
int run_nvptx_sweep() {
    std::string why;
    std::unique_ptr<ExecutionBackend> nvptx = make_nvptx_backend(why);
    if (!nvptx) {
        std::cout << "SKIP: NVPTX backend unavailable (" << why << ")\n";
        return 0;
    }
    std::unique_ptr<ExecutionBackend> cpu = make_cpu_execution_backend();

    SemanticRequirements req;
    req.work_scale = 1;

    const long long wide_n = 1LL << 20;
    const long long sizes[] = {256,     1024,    4096,   16384,
                               65536,   262144,  1048576};
    const int warmup_trials = 2;
    const int measured_trials = 7;

    std::cout << "nvptx_sweep warmup_trials=" << warmup_trials
              << " measured_trials=" << measured_trials
              << " work_scale=1 cpu_threads=" << omp_get_max_threads()
              << " device=" << nvptx_backend_description() << "\n";
    std::cout << "span_mode,iterations,output_elements,nvptx_median_ms,"
                 "cpu_median_ms,ratio_nvptx_over_cpu,correct\n";

    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    double compact_slope_ms = 0.0, compact_intercept_ms = 0.0;
    double wide_slope_ms = 0.0;

    for (const char* span_mode : {"compact", "wide"}) {
        const bool wide = std::string(span_mode) == "wide";
        std::vector<double> fit_x;
        std::vector<double> fit_y;

        for (const long long iters : sizes) {
            const long long out_n = wide ? wide_n : iters;
            std::vector<int> index(static_cast<std::size_t>(iters));
            const long long step = wide ? ((wide_n / iters) | 1LL) : 1;
            for (long long i = 0; i < iters; ++i) {
                index[static_cast<std::size_t>(i)] =
                    static_cast<int>((i * step) % out_n);
            }

            Data expected(static_cast<std::size_t>(out_n), 0);
            run_sequential(index, expected, 1);

            auto make_request = [&](Data& output) {
                ExecutionRequest request;
                request.requirements = &req;
                request.index = {index.data(), index.size()};
                request.output = {output.data(), output.size()};
                request.begin = 0;
                request.end = iters;
                request.mode = ScheduleMode::ConflictFreeParallel;
                request.destination_min = 0;
                request.destination_span = out_n;
                return request;
            };

            bool correct = true;
            {
                Data output(static_cast<std::size_t>(out_n), 0);
                CompletionToken token;
                std::string fail;
                const ExecutionRequest request = make_request(output);
                if (!nvptx->submit(request, token, fail) ||
                    !nvptx->wait(token, fail) || output != expected) {
                    correct = false;
                }
                Data cpu_output(static_cast<std::size_t>(out_n), 0);
                CompletionToken cpu_token;
                const ExecutionRequest cpu_request =
                    make_request(cpu_output);
                if (!cpu->submit(cpu_request, cpu_token, fail) ||
                    cpu_output != expected) {
                    correct = false;
                }
            }

            auto time_backend = [&](ExecutionBackend& backend,
                                    bool asynchronous) {
                std::vector<double> samples;
                for (int trial = 0; trial < warmup_trials + measured_trials;
                     ++trial) {
                    Data output(static_cast<std::size_t>(out_n), 0);
                    CompletionToken token;
                    std::string fail;
                    const ExecutionRequest request = make_request(output);
                    const auto start = Clock::now();
                    backend.submit(request, token, fail);
                    if (asynchronous) backend.wait(token, fail);
                    const auto stop = Clock::now();
                    if (trial >= warmup_trials) {
                        samples.push_back(milliseconds(start, stop));
                    }
                }
                return median_of(samples);
            };

            const double nvptx_ms = time_backend(*nvptx, true);
            const double cpu_ms = time_backend(*cpu, false);
            fit_x.push_back(static_cast<double>(iters));
            fit_y.push_back(nvptx_ms);

            std::cout << span_mode << "," << iters << "," << out_n << ","
                      << nvptx_ms << "," << cpu_ms << ","
                      << (cpu_ms > 0.0 ? nvptx_ms / cpu_ms : 0.0) << ","
                      << (correct ? "yes" : "NO") << "\n";
        }

        // Least-squares fit nvptx_ms = intercept + slope * iterations.
        const double n = static_cast<double>(fit_x.size());
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (std::size_t i = 0; i < fit_x.size(); ++i) {
            sx += fit_x[i];
            sy += fit_y[i];
            sxx += fit_x[i] * fit_x[i];
            sxy += fit_x[i] * fit_y[i];
        }
        const double denom = n * sxx - sx * sx;
        const double slope_ms = denom != 0.0 ? (n * sxy - sx * sy) / denom : 0.0;
        const double intercept_ms = (sy - slope_ms * sx) / n;
        std::cout << "# fit span_mode=" << span_mode
                  << " launch_overhead_ns=" << intercept_ms * 1e6
                  << " ns_per_iter=" << slope_ms * 1e6 << "\n";
        if (wide) {
            wide_slope_ms = slope_ms;
        } else {
            compact_slope_ms = slope_ms;
            compact_intercept_ms = intercept_ms;
        }
    }

    // Derive the three CostModel terms: compact transfers 20 B/iter
    // (4 B index + 2x8 B span), wide transfers 4 B/iter (span fixed).
    double transfer_ns = (compact_slope_ms - wide_slope_ms) * 1e6 / 16.0;
    if (transfer_ns < 0.0) transfer_ns = 0.0;
    const double per_iter_ns = wide_slope_ms * 1e6 - 4.0 * transfer_ns;
    std::cout << "# suggested nvptx_launch_overhead_ns="
              << compact_intercept_ms * 1e6
              << " nvptx_ns_per_iter="
              << (per_iter_ns > 0.0 ? per_iter_ns : 0.0)
              << " nvptx_transfer_ns_per_byte=" << transfer_ns << "\n";

    NvptxBackendStats stats;
    if (query_nvptx_backend_stats(nvptx.get(), stats)) {
        std::cout << "# backend_stats submissions=" << stats.submissions
                  << " iterations=" << stats.iterations
                  << " bytes_transferred=" << stats.bytes_transferred
                  << " (cumulative across this sweep)\n";
    }
    return 0;
}

// NVPTX disciplined refit of the cost terms (mirrors
// run_metal_holdout): measures submit+wait medians on a calibration
// grid varying iterations and span independently, fits
//   nvptx_ns = launch + per_iter*iters + transfer*bytes
// by least squares (normal equations), then scores both the fit and
// the current CostModel defaults against held-out shapes. Prints
// suggested values; applying them is a deliberate header edit.
// Note: measurements in a GPU-passthrough container include shim
// transfer overhead; recalibrate on bare metal/WSL2 when available.
int run_nvptx_holdout(const CostModel& current_model) {
    std::string why;
    std::unique_ptr<ExecutionBackend> nvptx = make_nvptx_backend(why);
    if (!nvptx) {
        std::cout << "SKIP: NVPTX backend unavailable (" << why << ")\n";
        return 0;
    }
    SemanticRequirements req;
    req.work_scale = 1;

    auto measure_median_ms = [&](long long iters, long long span) {
        const long long step = span >= iters ? ((span / iters) | 1LL) : 1;
        std::vector<int> index(static_cast<std::size_t>(iters));
        for (long long i = 0; i < iters; ++i) {
            index[static_cast<std::size_t>(i)] =
                step == 1 && span < iters
                    ? static_cast<int>(i % span)
                    : static_cast<int>((i * step) % span);
        }
        std::vector<double> samples;
        for (int trial = 0; trial < 6; ++trial) {
            Data output(static_cast<std::size_t>(span), 0);
            ExecutionRequest request;
            request.requirements = &req;
            request.index = {index.data(), index.size()};
            request.output = {output.data(), output.size()};
            request.begin = 0;
            request.end = iters;
            request.mode = ScheduleMode::ConflictFreeParallel;
            request.destination_min = 0;
            request.destination_span = span;
            CompletionToken token;
            std::string fail;
            const auto start = Clock::now();
            nvptx->submit(request, token, fail);
            nvptx->wait(token, fail);
            const auto stop = Clock::now();
            if (trial >= 1) samples.push_back(milliseconds(start, stop));
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    struct Shape {
        long long iters;
        long long span;
    };
    const Shape calibration[] = {{4096, 4096},
                                 {65536, 65536},
                                 {262144, 262144},
                                 {1048576, 1048576},
                                 {4096, 1048576},
                                 {65536, 1048576}};
    const Shape holdout[] = {{262144, 1048576}, {16384, 16384}};

    // Normal equations for [1, iters, bytes] -> ns.
    double ata[3][3] = {};
    double aty[3] = {};
    auto row_for = [](const Shape& s) {
        const double bytes =
            static_cast<double>(accelerator_transfer_bytes(s.iters, s.span));
        return std::array<double, 3>{1.0, static_cast<double>(s.iters),
                                     bytes};
    };
    std::cout << "nvptx_holdout calibration (device: "
              << nvptx_backend_description() << "):\n";
    for (const Shape& shape : calibration) {
        const double ns = measure_median_ms(shape.iters, shape.span) * 1e6;
        const auto x = row_for(shape);
        for (int r = 0; r < 3; ++r) {
            aty[r] += x[r] * ns;
            for (int c = 0; c < 3; ++c) ata[r][c] += x[r] * x[c];
        }
        std::cout << "  iters=" << shape.iters << " span=" << shape.span
                  << " median_ns=" << ns << "\n";
    }
    // Gaussian elimination with partial pivoting.
    double aug[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) aug[r][c] = ata[r][c];
        aug[r][3] = aty[r];
    }
    bool singular = false;
    for (int col = 0; col < 3 && !singular; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::fabs(aug[r][col]) > std::fabs(aug[pivot][col])) {
                pivot = r;
            }
        }
        if (std::fabs(aug[pivot][col]) < 1e-12) {
            singular = true;
            break;
        }
        if (pivot != col) {
            for (int c = col; c < 4; ++c) std::swap(aug[pivot][c], aug[col][c]);
        }
        for (int r = col + 1; r < 3; ++r) {
            const double factor = aug[r][col] / aug[col][col];
            for (int c = col; c < 4; ++c) aug[r][c] -= factor * aug[col][c];
        }
    }
    double fitted[3] = {current_model.nvptx_launch_overhead_ns,
                        current_model.nvptx_ns_per_iter,
                        current_model.nvptx_transfer_ns_per_byte};
    if (!singular) {
        for (int r = 2; r >= 0; --r) {
            double value = aug[r][3];
            for (int c = r + 1; c < 3; ++c) value -= aug[r][c] * fitted[c];
            fitted[r] = value / aug[r][r];
        }
    }
    std::cout << "nvptx_holdout " << (singular ? "SINGULAR fallback=current\n"
                                               : "fit complete\n");
    std::cout << "suggested_nvptx_launch_overhead_ns=" << fitted[0] << "\n";
    std::cout << "suggested_nvptx_ns_per_iter=" << fitted[1] << "\n";
    std::cout << "suggested_nvptx_transfer_ns_per_byte=" << fitted[2] << "\n";

    auto predict_ns = [](const double params[3], const Shape& s) {
        const double bytes =
            static_cast<double>(accelerator_transfer_bytes(s.iters, s.span));
        return params[0] + params[1] * static_cast<double>(s.iters) +
               params[2] * bytes;
    };
    const double current_params[3] = {
        current_model.nvptx_launch_overhead_ns,
        current_model.nvptx_ns_per_iter,
        current_model.nvptx_transfer_ns_per_byte};
    std::cout << "nvptx_holdout held-out:\n";
    for (const Shape& shape : holdout) {
        const double measured = measure_median_ms(shape.iters, shape.span) * 1e6;
        const double fit_pred = predict_ns(fitted, shape);
        const double cur_pred = predict_ns(current_params, shape);
        auto pct = [](double pred, double actual) {
            return actual > 0.0 ? std::fabs(pred - actual) / actual * 100.0
                                : 0.0;
        };
        std::cout << "  iters=" << shape.iters << " span=" << shape.span
                  << " measured_ns=" << measured
                  << " fit_ns=" << fit_pred << " fit_err_pct=" << pct(fit_pred, measured)
                  << " current_ns=" << cur_pred
                  << " current_err_pct=" << pct(cur_pred, measured) << "\n";
    }
    return 0;
}

// NVPTX board-power energy probe (Tier-4): measures whole-GPU
// power via NVML while sustaining conflict-free submissions, and
// reports idle-baseline-subtracted energy per iteration and per MB
// transferred. This is the NVPTX analogue of the powermetrics-based
// energy_check.sh flow on Apple hardware; in a passthrough container
// the reading is board power including the passthrough overhead
// floor, so treat absolute values as environment-specific.
int run_nvptx_energy() {
#if defined(__linux__)
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::cout << "SKIP: NVPTX energy probe unavailable "
                     "(libnvidia-ml not visible)\n";
        return 0;
    }
    using NvmlResult = int;
    using PFN_init = NvmlResult (*)();
    using PFN_handle = NvmlResult (*)(unsigned int, void**);
    using PFN_power = NvmlResult (*)(void*, unsigned int*);
    using PFN_name = NvmlResult (*)(void*, char*, unsigned int);
    using PFN_shutdown = NvmlResult (*)();
    auto sym = [&](const char* name) { return dlsym(lib, name); };
    auto nvml_init = reinterpret_cast<PFN_init>(sym("nvmlInit_v2"));
    auto nvml_handle =
        reinterpret_cast<PFN_handle>(sym("nvmlDeviceGetHandleByIndex"));
    auto nvml_power =
        reinterpret_cast<PFN_power>(sym("nvmlDeviceGetPowerUsage"));
    auto nvml_name = reinterpret_cast<PFN_name>(sym("nvmlDeviceGetName"));
    auto nvml_shutdown = reinterpret_cast<PFN_shutdown>(sym("nvmlShutdown"));
    if (!nvml_init || !nvml_handle || !nvml_power || !nvml_shutdown) {
        std::cout << "SKIP: NVPTX energy probe unavailable "
                     "(NVML symbols missing)\n";
        dlclose(lib);
        return 0;
    }
    if (nvml_init() != 0) {
        std::cout << "SKIP: NVPTX energy probe unavailable "
                     "(nvmlInit failed)\n";
        dlclose(lib);
        return 0;
    }
    void* handle = nullptr;
    if (nvml_handle(0, &handle) != 0) {
        std::cout << "SKIP: NVPTX energy probe unavailable "
                     "(no NVML device)\n";
        nvml_shutdown();
        dlclose(lib);
        return 0;
    }
    char name[64] = {};
    if (nvml_name) nvml_name(handle, name, sizeof(name));
    auto read_power_mw = [&]() {
        unsigned int mw = 0;
        return nvml_power(handle, &mw) == 0 ? static_cast<double>(mw) : -1.0;
    };
    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    std::string why;
    std::unique_ptr<ExecutionBackend> nvptx = make_nvptx_backend(why);
    if (!nvptx) {
        std::cout << "SKIP: NVPTX backend unavailable (" << why << ")\n";
        nvml_shutdown();
        dlclose(lib);
        return 0;
    }

    // Idle baseline (median board power with no work submitted).
    std::vector<double> idle;
    for (int i = 0; i < 20; ++i) {
        const double mw = read_power_mw();
        if (mw >= 0.0) idle.push_back(mw);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const double idle_mw = idle.empty() ? 0.0 : median_of(idle);

    // Sustained conflict-free workload with periodic power samples.
    SemanticRequirements req;
    req.work_scale = 1;
    const long long iters = 65536;
    std::vector<int> index(static_cast<std::size_t>(iters));
    for (long long i = 0; i < iters; ++i) {
        index[static_cast<std::size_t>(i)] = static_cast<int>(i);
    }
    Data output(static_cast<std::size_t>(iters), 0);
    std::vector<double> active;
    long long total_iterations = 0;
    long long batches = 0;
    const auto t0 = Clock::now();
    auto next_sample = t0;
    while (true) {
        ExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {output.data(), output.size()};
        request.begin = 0;
        request.end = iters;
        request.mode = ScheduleMode::ConflictFreeParallel;
        request.destination_min = 0;
        request.destination_span = iters;
        CompletionToken token;
        std::string fail;
        nvptx->submit(request, token, fail);
        nvptx->wait(token, fail);
        ++batches;
        total_iterations += iters;
        const auto now = Clock::now();
        if (now >= next_sample) {
            const double mw = read_power_mw();
            if (mw >= 0.0) active.push_back(mw);
            next_sample = now + std::chrono::milliseconds(20);
        }
        if (now - t0 > std::chrono::milliseconds(3000)) break;
    }
    const double seconds = milliseconds(t0, Clock::now()) / 1000.0;
    double active_mw = 0.0;
    for (double v : active) active_mw += v;
    active_mw = active.empty() ? 0.0 : active_mw / active.size();
    const double delta_w = (active_mw - idle_mw) / 1000.0;
    const double energy_j = delta_w * seconds;
    const long long bytes = batches *
        accelerator_transfer_bytes(iters, iters);
    std::cout << "nvptx_energy device=" << name
              << " backend=" << nvptx_backend_description() << "\n";
    std::cout << "idle_board_power_w=" << idle_mw / 1000.0
              << " active_board_power_w=" << active_mw / 1000.0
              << " delta_w=" << delta_w << "\n";
    std::cout << "duration_s=" << seconds << " batches=" << batches
              << " iterations=" << total_iterations << "\n";
    if (bytes > 0) {
        std::cout << "energy_mj_per_mb="
                  << energy_j * 1000.0 / (bytes / 1e6) << "\n";
    }
    if (total_iterations > 0) {
        std::cout << "energy_mj_per_million_iterations="
                  << energy_j * 1000.0 / (total_iterations / 1e6) << "\n";
    }

    nvptx.reset();
    nvml_shutdown();
    dlclose(lib);
    return 0;
#else
    std::cout << "SKIP: NVPTX energy probe requires Linux with NVML\n";
    return 0;
#endif
}

// Tier-4 parity: reproducible FP indirect update on NVPTX vs naive
// atomic FP (mirrors run_metal_fp_repro below; same dataset, same
// tree-mirror oracle, bitwise comparisons).
int run_nvptx_fp_repro(long long N) {
    if (N <= 0) {
        std::cout << "FAIL: N must be positive\n";
        return 1;
    }
    const long long bins = 4096;
    std::vector<int> index(static_cast<std::size_t>(N));
    std::uint64_t rng_state = 0x2545f4914f6cdd1dULL;
    auto next_u32 = [&]() {
        rng_state = rng_state * 6364136223846793005ULL +
                    1442695040888963407ULL;
        return static_cast<std::uint32_t>(rng_state >> 32);
    };
    for (long long i = 0; i < N; ++i) {
        const double u =
            static_cast<double>(next_u32()) / 4294967296.0;
        index[static_cast<std::size_t>(i)] = static_cast<int>(
            static_cast<long long>(bins * u * u) % bins);
    }
    std::vector<float> initial(static_cast<std::size_t>(bins));
    for (long long i = 0; i < bins; ++i) {
        initial[static_cast<std::size_t>(i)] =
            100000.0f + static_cast<float>(i % 97) * 0.01f;
    }
    auto delta_of = [](long long i) {
        return static_cast<float>(work(i, 1)) * 0.0009765625f;
    };
    std::vector<std::pair<int, long long>> pairs;
    pairs.reserve(index.size());
    for (long long i = 0; i < N; ++i) {
        pairs.emplace_back(index[static_cast<std::size_t>(i)], i);
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<float> sorted_partials(static_cast<std::size_t>(N));
    for (long long k = 0; k < N; ++k) {
        sorted_partials[static_cast<std::size_t>(k)] =
            delta_of(pairs[static_cast<std::size_t>(k)].second);
    }
    std::vector<float> oracle = initial;
    for (long long start = 0; start < N;) {
        long long end = start + 1;
        while (end < N &&
               pairs[static_cast<std::size_t>(end)].first ==
                   pairs[static_cast<std::size_t>(start)].first) {
            ++end;
        }
        const long long len = end - start;
        for (long long offset = 1; offset < len; offset <<= 1) {
            for (long long pos = 0; pos + offset < len;
                 pos += 2 * offset) {
                sorted_partials[static_cast<std::size_t>(start + pos)] +=
                    sorted_partials[static_cast<std::size_t>(start + pos +
                                                              offset)];
            }
        }
        const int dest = pairs[static_cast<std::size_t>(start)].first;
        oracle[static_cast<std::size_t>(dest)] +=
            sorted_partials[static_cast<std::size_t>(start)];
        start = end;
    }
    auto bitwise_equal = [](const std::vector<float>& a,
                            const std::vector<float>& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(),
                           a.size() * sizeof(float)) == 0;
    };

    std::vector<float> repro_result = initial;
    std::string why;
    const bool repro_ok = run_nvptx_fp_reproducible(
        index.data(), index.size(), repro_result.data(), repro_result.size(),
        1, why);
    if (!repro_ok) {
        if (why.rfind("NVPTX backend unavailable", 0) == 0) {
            std::cout << "SKIP: " << why << "\n";
            return 0;
        }
        std::cout << "FAIL: NVPTX FP reproducible run failed: " << why
                  << "\n";
        return 1;
    }
    bool repro_identical = true;
    bool repro_matches_oracle = bitwise_equal(repro_result, oracle);
    for (int run = 0; run < 2; ++run) {
        std::vector<float> again = initial;
        if (!run_nvptx_fp_reproducible(index.data(), index.size(),
                                       again.data(), again.size(), 1,
                                       why) ||
            !bitwise_equal(again, repro_result)) {
            repro_identical = false;
        }
    }
    std::cout << "nvptx_fp_repro,impl=nvptx_segmented,reproducible="
              << (repro_identical ? "yes" : "NO")
              << ",equals_tree_oracle="
              << (repro_matches_oracle ? "yes" : "NO") << "\n";

    int atomic_matches = 0;
    for (int run = 0; run < 3; ++run) {
        std::vector<float> naive = initial;
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < N; ++i) {
            #pragma omp atomic update
            naive[static_cast<std::size_t>(
                index[static_cast<std::size_t>(i)])] += delta_of(i);
        }
        if (bitwise_equal(naive, oracle)) ++atomic_matches;
    }
    std::cout << "nvptx_fp_repro,impl=openmp_atomic_fp,oracle_matches="
              << atomic_matches << "/3\n";
    return (repro_identical && repro_matches_oracle) ? 0 : 1;
}


// Tier-4: reproducible FP indirect update on Metal vs naive atomic
// FP. Deltas are float(work(i)) * 2^-10 (exact scaling), summed per
// destination in iteration order by the sequential oracle and by
// the Metal segmented kernel; the OpenMP baseline accumulates with
// atomics in nondeterministic order. Bitwise comparisons are exact
// (memcmp), not tolerances.
int run_metal_fp_repro(long long N) {
    if (N <= 0) {
        std::cout << "FAIL: N must be positive\n";
        return 1;
    }
    const long long bins = 4096;
    std::vector<int> index(static_cast<std::size_t>(N));
    std::uint64_t rng_state = 0x2545f4914f6cdd1dULL;
    auto next_u32 = [&]() {
        rng_state = rng_state * 6364136223846793005ULL +
                    1442695040888963407ULL;
        return static_cast<std::uint32_t>(rng_state >> 32);
    };
    for (long long i = 0; i < N; ++i) {
        const double u =
            static_cast<double>(next_u32()) / 4294967296.0;
        index[static_cast<std::size_t>(i)] = static_cast<int>(
            static_cast<long long>(bins * u * u) % bins);
    }
    std::vector<float> initial(static_cast<std::size_t>(bins));
    for (long long i = 0; i < bins; ++i) {
        // Large magnitudes: ulp(1e5) > typical delta, so summation
        // order changes rounded results (naive atomics diverge).
        initial[static_cast<std::size_t>(i)] =
            100000.0f + static_cast<float>(i % 97) * 0.01f;
    }
    auto delta_of = [](long long i) {
        return static_cast<float>(work(i, 1)) * 0.0009765625f;
    };
    // Tree-mirror oracle: gather partials in (destination,
    // iteration) order, apply the same fixed pairwise rounds the
    // kernel uses, then add each segment total to the initial
    // value. Association is segment-length-determined only.
    std::vector<std::pair<int, long long>> pairs;
    pairs.reserve(index.size());
    for (long long i = 0; i < N; ++i) {
        pairs.emplace_back(index[static_cast<std::size_t>(i)], i);
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<float> sorted_partials(static_cast<std::size_t>(N));
    for (long long k = 0; k < N; ++k) {
        sorted_partials[static_cast<std::size_t>(k)] =
            delta_of(pairs[static_cast<std::size_t>(k)].second);
    }
    std::vector<float> oracle = initial;
    for (long long start = 0; start < N;) {
        long long end = start + 1;
        while (end < N &&
               pairs[static_cast<std::size_t>(end)].first ==
                   pairs[static_cast<std::size_t>(start)].first) {
            ++end;
        }
        const long long len = end - start;
        for (long long offset = 1; offset < len; offset <<= 1) {
            for (long long pos = 0; pos + offset < len;
                 pos += 2 * offset) {
                sorted_partials[static_cast<std::size_t>(start + pos)] +=
                    sorted_partials[static_cast<std::size_t>(start + pos +
                                                              offset)];
            }
        }
        const int dest = pairs[static_cast<std::size_t>(start)].first;
        oracle[static_cast<std::size_t>(dest)] +=
            sorted_partials[static_cast<std::size_t>(start)];
        start = end;
    }
    auto bitwise_equal = [](const std::vector<float>& a,
                            const std::vector<float>& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(),
                           a.size() * sizeof(float)) == 0;
    };

    std::vector<float> repro_result;
    std::string why;
    const bool repro_ok =
        run_metal_fp_reproducible(index, initial, repro_result, 1, why);
    if (!repro_ok) {
        if (why.rfind("Metal is only available", 0) == 0) {
            std::cout << "SKIP: Metal backend unavailable (" << why << ")\n";
            return 0;
        }
        std::cout << "FAIL: Metal FP reproducible run failed: " << why
                  << "\n";
        return 1;
    }
    bool repro_identical = true;
    bool repro_matches_oracle = bitwise_equal(repro_result, oracle);
    for (int run = 0; run < 2; ++run) {
        std::vector<float> again;
        if (!run_metal_fp_reproducible(index, initial, again, 1, why) ||
            !bitwise_equal(again, repro_result)) {
            repro_identical = false;
        }
    }
    std::vector<float> cpu_result;
    const bool cpu_ok =
        run_cpu_fp_reproducible(index, initial, cpu_result, 1, why);
    const bool cpu_matches_metal =
        cpu_ok && bitwise_equal(cpu_result, repro_result);
    std::cout << "metal_fp_repro,impl=cpu_tree,equals_metal="
              << (cpu_matches_metal ? "yes" : "NO") << "\n";
    repro_identical = repro_identical && cpu_matches_metal;
    std::cout << "metal_fp_repro,impl=metal_segmented,reproducible="
              << (repro_identical ? "yes" : "NO")
              << ",equals_tree_oracle="
              << (repro_matches_oracle ? "yes" : "NO") << "\n";

    int atomic_matches = 0;
    for (int run = 0; run < 3; ++run) {
        std::vector<float> naive = initial;
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < N; ++i) {
            #pragma omp atomic update
            naive[static_cast<std::size_t>(
                index[static_cast<std::size_t>(i)])] += delta_of(i);
        }
        if (bitwise_equal(naive, oracle)) ++atomic_matches;
    }
    std::cout << "metal_fp_repro,impl=openmp_atomic_fp,oracle_matches="
              << atomic_matches << "/3\n";
    return (repro_identical && repro_matches_oracle) ? 0 : 1;
}

// Stage-15 autotune: sweep window size x threads x backend on the
// actual contract workload and print the best configuration. Each
// configuration rebuilds the pipeline (window affects certs) and
// times pipeline+execution over 3 trials (median).
int run_autotune(const std::string& contract_filename, long long N,
                 const CostModel& model) {
    SemanticRequirements base_req = load_requirements(contract_filename, 0);
    const std::vector<int> index =
        generate_workload(N, base_req.window_size, "mixed");
    Data expected(static_cast<std::size_t>(N), 0);
    run_sequential(index, expected, base_req.work_scale);
    const ObjectGenerations generations{1, 1};

    std::string why;
    auto metal = make_metal_backend(why);
    auto metal_staged = make_metal_staged_backend(why);
    const bool have_metal = metal != nullptr && metal_staged != nullptr;

    std::cout << "autotune N=" << N << " metal=" << (have_metal ? "yes" : "skip") << "\n";
    std::cout << "window,threads,impl,median_ms,correct\n";
    double best_ms = 1e300;
    std::string best_desc;
    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    for (int window : {256, 4096, 16384}) {
        for (int threads : {1, 4}) {
            for (const char* impl_name : {"cpu", "metal_force"}) {
                const bool use_metal = std::string(impl_name) == "metal_force";
                if (use_metal && !have_metal) {
                    std::cout << window << "," << threads << "," << impl_name
                              << ",skip,skip\n";
                    continue;
                }
                SemanticRequirements req = base_req;
                req.window_size = window;
                req.max_inspected_elements =
                    std::max(base_req.max_inspected_elements,
                             static_cast<long long>(window));
                req.max_certificate_bytes =
                    std::max<long long>(base_req.max_certificate_bytes,
                                        1 << 20);
                std::vector<double> samples;
                bool correct = true;
                for (int trial = 0; trial < 3; ++trial) {
                    omp_set_num_threads(threads);
                    Data output(static_cast<std::size_t>(N), 0);
                    const auto start = Clock::now();
                    V5RunResult pipeline = run_v5_pipeline(
                        req, index, output, generations, model);
                    ExecutionBackendSet backends;
                    if (use_metal) {
                        backends.conflict_free = metal.get();
                        backends.atomic = metal.get();
                        backends.staged = metal_staged.get();
                    }
                    bool started = false;
                    execute_region_v5(req, index, output, pipeline.certs,
                                      pipeline.schedules, pipeline.leases,
                                      generations, started, nullptr, nullptr,
                                      true,
                                      use_metal ? &backends : nullptr);
                    const auto stop = Clock::now();
                    if (trial == 0 && (output != expected ||
                                       pipeline.rejected_region)) {
                        correct = false;
                    }
                    samples.push_back(milliseconds(start, stop));
                }
                const double median = median_of(samples);
                std::cout << window << "," << threads << "," << impl_name
                          << "," << median << ","
                          << (correct ? "yes" : "NO") << "\n";
                if (correct && median < best_ms) {
                    best_ms = median;
                    best_desc = std::string("window=") +
                                std::to_string(window) +
                                " threads=" + std::to_string(threads) +
                                " impl=" + impl_name;
                }
            }
        }
    }
    std::cout << "BEST " << best_desc << " median_ms=" << best_ms << "\n";
    omp_set_num_threads(omp_get_num_procs());
    return best_desc.empty() ? 1 : 0;
}

// Stage-15 energy-aware scheduling experiment: per-policy wall time
// and estimated energy from accounted activity bytes x the measured
// median 67.7 mJ/MB (Stage-12 powermetrics runs, N=1M mixed).
int run_energy_aware(const std::string& contract_filename, long long N,
                     const CostModel& model) {
    constexpr double kMjPerMb = 67.7;
    SemanticRequirements req = load_requirements(contract_filename, 0);
    const std::vector<int> index =
        generate_workload(N, req.window_size, "mixed");
    Data expected(static_cast<std::size_t>(N), 0);
    run_sequential(index, expected, req.work_scale);
    const ObjectGenerations generations{1, 1};
    std::string why;
    auto metal = make_metal_backend(why);
    auto metal_staged = make_metal_staged_backend(why);
    const bool have_metal = metal != nullptr && metal_staged != nullptr;

    double budget_mj = -1.0;
    if (const char* env = std::getenv("SEMANTIC_LEASES_ENERGY_BUDGET_MJ")) {
        budget_mj = std::atof(env);
    }
    std::cout << "energy_aware N=" << N << " budget_mj=" << budget_mj << "\n";
    std::cout << "policy,median_ms,accounted_mb,est_mj,correct\n";
    struct Row { std::string name; double ms; double mj; bool ok; };
    std::vector<Row> rows;
    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    struct Policy { const char* name; int kind; };  // 0 cpu 1 metal 2 cost-aware
    for (const Policy& policy : {Policy{"cpu_only", 0},
                                 Policy{"metal_forced", 1},
                                 Policy{"cost_aware", 2}}) {
        const bool use_metal = policy.kind != 0;
        if (use_metal && !have_metal) {
            std::cout << policy.name << ",skip,skip,skip,skip\n";
            continue;
        }
        std::vector<double> times;
        std::vector<double> energies;
        bool correct = true;
        for (int trial = 0; trial < 5; ++trial) {
            Data output(static_cast<std::size_t>(N), 0);
            V5RunResult pipeline =
                run_v5_pipeline(req, index, output, generations, model);
            NearMemoryStats stats;
            ExecutionBackendSet backends;
            if (use_metal) {
                backends.conflict_free = metal.get();
                backends.atomic = metal.get();
                backends.staged = metal_staged.get();
            }
            bool started = false;
            const auto start = Clock::now();
            execute_region_v5(
                req, index, output, pipeline.certs, pipeline.schedules,
                pipeline.leases, generations, started, nullptr, &stats, true,
                use_metal ? &backends : nullptr,
                policy.kind == 2 ? &model : nullptr);
            const auto stop = Clock::now();
            if (trial == 0 && (output != expected ||
                               pipeline.rejected_region)) {
                correct = false;
            }
            times.push_back(milliseconds(start, stop));
            // Mechanism-independent accounted activity (the proxy):
            // index reads for every iteration + atomic RMW bytes +
            // staged span bytes, derived from the schedules so all
            // policies (incl. Metal, which writes no CPU stats) are
            // accounted on the same basis.
            double accounted_bytes =
                static_cast<double>(index.size()) * 4.0;
            for (std::size_t w = 0; w < pipeline.certs.size(); ++w) {
                const long long iters = pipeline.certs[w].window_end -
                                        pipeline.certs[w].window_begin;
                if (pipeline.schedules[w].mode ==
                    ScheduleMode::AtomicParallel) {
                    accounted_bytes += static_cast<double>(iters) * 8.0;
                } else if (pipeline.schedules[w].mode ==
                           ScheduleMode::NearMemoryStaged) {
                    accounted_bytes += static_cast<double>(
                                           pipeline.certs[w].destination_span) *
                                       8.0;
                }
            }
            (void)stats;
            energies.push_back(accounted_bytes / 1048576.0 * kMjPerMb);
        }
        const double median_ms = median_of(times);
        const double median_mj = median_of(energies);
        const double accounted_mb =
            median_mj > 0 ? median_mj / kMjPerMb : 0.0;
        std::cout << policy.name << "," << median_ms << "," << accounted_mb
                  << "," << median_mj << "," << (correct ? "yes" : "NO")
                  << "\n";
        rows.push_back({policy.name, median_ms, median_mj, correct});
    }
    if (budget_mj >= 0.0) {
        const Row* pick = nullptr;
        for (const Row& row : rows) {
            if (row.ok && row.mj <= budget_mj &&
                (pick == nullptr || row.ms < pick->ms)) {
                pick = &row;
            }
        }
        if (pick) {
            std::cout << "PICK_UNDER_BUDGET policy=" << pick->name
                      << " est_mj=" << pick->mj << " median_ms=" << pick->ms
                      << "\n";
        } else {
            std::cout << "PICK_UNDER_BUDGET none (all policies over budget)\n";
        }
    }
    return 0;
}

// Stage-15 hybrid split benchmark: CPU-only vs Metal-only vs hybrid
// (CPU half concurrent with Metal half) on a conflict-free pattern.
int run_hybrid_split(const std::string& contract_filename, long long N,
                     const CostModel& model) {
    SemanticRequirements req = load_requirements(contract_filename, 0);
    const std::vector<int> index =
        generate_workload(N, req.window_size, "unique");
    Data expected(static_cast<std::size_t>(N), 0);
    run_sequential(index, expected, req.work_scale);
    const ObjectGenerations generations{1, 1};
    std::string why;
    auto metal = make_metal_backend(why);
    auto metal_staged = make_metal_staged_backend(why);
    const bool have_metal = metal != nullptr && metal_staged != nullptr;
    std::cout << "hybrid_split N=" << N
              << " metal=" << (have_metal ? "yes" : "skip") << "\n";
    std::cout << "impl,median_ms,correct\n";
    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    auto hybrid = have_metal
                      ? make_hybrid_backend(make_cpu_execution_backend(),
                                            make_metal_backend(why))
                      : nullptr;
    struct Impl { const char* name; int kind; };  // 0 cpu 1 metal 2 hybrid
    for (const Impl& impl : {Impl{"cpu_only", 0}, Impl{"metal_only", 1},
                             Impl{"hybrid", 2}}) {
        if (impl.kind != 0 && !have_metal) {
            std::cout << impl.name << ",skip,skip\n";
            continue;
        }
        std::vector<double> samples;
        bool correct = true;
        for (int trial = 0; trial < 5; ++trial) {
            Data output(static_cast<std::size_t>(N), 0);
            V5RunResult pipeline =
                run_v5_pipeline(req, index, output, generations, model);
            ExecutionBackendSet backends;
            if (impl.kind == 1) {
                backends.conflict_free = metal.get();
                backends.atomic = metal.get();
                backends.staged = metal_staged.get();
            } else if (impl.kind == 2) {
                backends.conflict_free = hybrid.get();
            }
            bool started = false;
            const auto start = Clock::now();
            execute_region_v5(req, index, output, pipeline.certs,
                              pipeline.schedules, pipeline.leases,
                              generations, started, nullptr, nullptr, true,
                              impl.kind == 0 ? nullptr : &backends);
            const auto stop = Clock::now();
            if (trial == 0 && (output != expected ||
                               pipeline.rejected_region)) {
                correct = false;
            }
            samples.push_back(milliseconds(start, stop));
        }
        std::cout << impl.name << "," << median_of(samples) << ","
                  << (correct ? "yes" : "NO") << "\n";
    }
    return 0;
}

// Stage-15 cross-region fusion prototype (API level): two regions
// sharing one index stream are submitted window-by-window to the
// same backend without waiting between regions, then both waits
// complete. Executor-internal fusion across execute_region_v5 calls
// remains future work; this demonstrates the overlap at the public
// pipeline/backend API surface.
int run_fused_regions(const std::string& contract_filename, long long N,
                      const CostModel& model) {
    SemanticRequirements req1 = load_requirements(contract_filename, 0);
    SemanticRequirements req2 = req1;
    req2.region_id = req1.region_id + 1;
    req2.requirements_hash = req1.requirements_hash + "-r2";
    req1.use_near_memory_model = false;
    req2.use_near_memory_model = false;
    const std::vector<int> index =
        generate_workload(N, req1.window_size, "mixed");
    Data expected(static_cast<std::size_t>(N), 0);
    run_sequential(index, expected, req1.work_scale);
    const ObjectGenerations generations{1, 1};
    std::string why;
    auto metal = make_metal_backend(why);
    const bool have_metal = metal != nullptr;
    std::cout << "fused_regions N=" << N
              << " impl=" << (have_metal ? "metal" : "cpu") << "\n";
    std::cout << "impl,median_ms,correct\n";
    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    auto make_backend = [&]() {
        if (have_metal) {
            auto fresh = make_metal_backend(why);
            if (fresh) return fresh;
        }
        return make_cpu_execution_backend();
    };

    // Sequential baseline: two whole-region executions.
    {
        std::vector<double> samples;
        bool correct = true;
        for (int trial = 0; trial < 3; ++trial) {
            Data out1(static_cast<std::size_t>(N), 0);
            Data out2(static_cast<std::size_t>(N), 0);
            auto backend = make_backend();
            const auto start = Clock::now();
            for (int region = 0; region < 2; ++region) {
                const SemanticRequirements& req =
                    region == 0 ? req1 : req2;
                Data& out = region == 0 ? out1 : out2;
                V5RunResult pipeline = run_v5_pipeline(
                    req, index, out, generations, model);
                ExecutionBackendSet backends;
                backends.conflict_free = backend.get();
                backends.atomic = backend.get();
                bool started = false;
                execute_region_v5(req, index, out, pipeline.certs,
                                  pipeline.schedules, pipeline.leases,
                                  generations, started, nullptr, nullptr,
                                  true, &backends);
            }
            const auto stop = Clock::now();
            if (trial == 0 && (out1 != expected || out2 != expected)) {
                correct = false;
            }
            samples.push_back(milliseconds(start, stop));
        }
        std::cout << "sequential_two_region," << median_of(samples) << ","
                  << (correct ? "yes" : "NO") << "\n";
    }

    // Fused: per window, submit region1 then region2 before waiting.
    {
        std::vector<double> samples;
        bool correct = true;
        for (int trial = 0; trial < 3; ++trial) {
            Data out1(static_cast<std::size_t>(N), 0);
            Data out2(static_cast<std::size_t>(N), 0);
            V5RunResult pipe1 =
                run_v5_pipeline(req1, index, out1, generations, model);
            V5RunResult pipe2 =
                run_v5_pipeline(req2, index, out2, generations, model);
            auto backend = make_backend();
            const auto start = Clock::now();
            const std::size_t windows =
                std::min(pipe1.certs.size(), pipe2.certs.size());
            bool ok = windows == pipe1.certs.size();
            for (std::size_t w = 0; ok && w < windows; ++w) {
                struct Half {
                    const SemanticRequirements* req;
                    V5RunResult* pipe;
                    Data* out;
                };
                const Half halves[2] = {{&req1, &pipe1, &out1},
                                        {&req2, &pipe2, &out2}};
                CompletionToken tokens[2];
                for (int h = 0; h < 2 && ok; ++h) {
                    const Certificate& cert = halves[h].pipe->certs[w];
                    ok = halves[h].pipe->leases.submit(
                        cert.region_id, static_cast<int>(w), 0, generations,
                        LeaseCompute, halves[h].req->requirements_hash);
                    if (!ok) break;
                    ExecutionRequest request;
                    request.requirements = halves[h].req;
                    request.index = {index.data(), index.size()};
                    request.output = {halves[h].out->data(),
                                       halves[h].out->size()};
                    request.begin = cert.window_begin;
                    request.end = cert.window_end;
                    request.mode = halves[h].pipe->schedules[w].mode;
                    request.destination_min = cert.destination_min;
                    request.destination_span = cert.destination_span;
                    std::string fail;
                    ok = backend->submit(request, tokens[h], fail);
                    if (!ok) {
                        std::cerr << "fused submit failed h=" << h
                                  << " w=" << w << " why=" << fail << "\n";
                    }
                }
                for (int h = 0; h < 2 && ok; ++h) {
                    std::string fail;
                    ok = tokens[h].state != ExecutionCompletion::Pending ||
                         backend->wait(tokens[h], fail);
                    ok = ok && tokens[h].state ==
                                   ExecutionCompletion::Completed;
                    if (ok) {
                        const Certificate& cert =
                            halves[h].pipe->certs[w];
                        ok = halves[h].pipe->leases.complete(
                            cert.region_id, static_cast<int>(w), 0, true);
                    }
                }
                if (!ok) correct = false;
            }
            const auto stop = Clock::now();
            if (trial == 0 && (out1 != expected || out2 != expected)) {
                correct = false;
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    if (out1[i] != expected[i]) {
                        std::cerr << "fused mismatch out1 idx=" << i
                                  << " got=" << out1[i]
                                  << " want=" << expected[i] << "\n";
                        break;
                    }
                }
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    if (out2[i] != expected[i]) {
                        std::cerr << "fused mismatch out2 idx=" << i
                                  << " got=" << out2[i]
                                  << " want=" << expected[i] << "\n";
                        break;
                    }
                }
            }
            samples.push_back(milliseconds(start, stop));
        }
        std::cout << "fused_api_level," << median_of(samples) << ","
                  << (correct ? "yes" : "NO") << "\n";
    }
    return 0;
}

// Stage-15 inspector caching experiment: repeated executions over
// the same index stream (timestepping pattern) with/without the
// RegionCache. Reports pipeline+execute medians and cache counters.
int run_schedule_cache(const std::string& contract_filename, long long N,
                       long long iterations, const CostModel& model) {
    SemanticRequirements req = load_requirements(contract_filename, 0);
    const std::vector<int> index =
        generate_workload(N, req.window_size, "mixed");
    Data expected(static_cast<std::size_t>(N), 0);
    run_sequential(index, expected, req.work_scale);
    const ObjectGenerations generations{1, 1};
    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    std::cout << "schedule_cache N=" << N << " iterations=" << iterations << "\n";
    std::cout << "phase,median_ms,correct\n";
    for (const char* phase : {"uncached", "cached"}) {
        const bool use_cache = std::string(phase) == "cached";
        RegionCache cache;
        std::vector<double> samples;
        bool correct = true;
        for (long long it = 0; it < iterations; ++it) {
            Data output(static_cast<std::size_t>(N), 0);
            const auto start = Clock::now();
            V5RunResult pipeline =
                use_cache ? run_v5_pipeline_cached(req, index, output,
                                                   generations, cache, model)
                          : run_v5_pipeline(req, index, output, generations,
                                            model);
            bool started = false;
            execute_region_v5(req, index, output, pipeline.certs,
                              pipeline.schedules, pipeline.leases,
                              generations, started, nullptr, nullptr, true,
                              nullptr);
            const auto stop = Clock::now();
            if (it == 0 && (output != expected ||
                            pipeline.rejected_region)) {
                correct = false;
            }
            samples.push_back(milliseconds(start, stop));
        }
        std::cout << phase << "," << median_of(samples) << ","
                  << (correct ? "yes" : "NO") << "\n";
        if (use_cache) {
            std::cout << "# cache hits=" << cache.hits
                      << " misses=" << cache.misses << "\n";
        }
    }
    return 0;
}

// Stage-15 speculation experiment: rare-duplicate vs frequent-duplicate
// streams under conflict_free=required (sequential scheduling).
// Measured on M4/work(): speculation does NOT beat plain sequential
// (rare: ~1.1x slower; frequent: ~1.5x) because pooled NEON CF is
// only break-even vs the scalar loop (no u64x64 NEON multiply) and
// scan/submit overheads dominate. It wins only where per-iteration
// work parallelises cleanly -- the mechanism is correct and bounded,
// the workload here is not favourable. Reported as measured.
int run_speculative(const std::string& contract_filename, long long N,
                    const CostModel& model) {
    SemanticRequirements req = load_requirements(contract_filename, 0);
    req.conflict_free = "required";
    req.use_near_memory_model = false;
    const ObjectGenerations generations{1, 1};

    struct Dataset { const char* name; std::vector<int> index; };
    std::vector<Dataset> datasets;
    {
        std::vector<int> idx(static_cast<std::size_t>(N));
        for (long long i = 0; i < N; ++i) {
            // One duplicate per 50000 iterations: long conflict-free
            // runs that the thread pool can actually parallelise.
            idx[static_cast<std::size_t>(i)] =
                (i % 50000 == 49999 && i > 0)
                    ? idx[static_cast<std::size_t>(i - 1)]
                    : static_cast<int>(i);
        }
        datasets.push_back({"rare_dup", std::move(idx)});
    }
    {
        std::vector<int> idx(static_cast<std::size_t>(N));
        for (long long i = 0; i < N; ++i) {
            idx[static_cast<std::size_t>(i)] = static_cast<int>(i % 512);
        }
        datasets.push_back({"frequent_dup", std::move(idx)});
    }

    std::cout << "speculative N=" << N << "\n";
    std::cout << "dataset,scale,impl,median_ms,segments,rollbacks,correct\n";
    auto median_of = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    for (const Dataset& dataset : datasets) {
      for (int scale : {1, 20}) {
        req.work_scale = scale;
        Data expected(static_cast<std::size_t>(N), 0);
        run_sequential(dataset.index, expected, req.work_scale);
        for (const char* impl_name : {"off", "on"}) {
            const bool speculative = std::string(impl_name) == "on";
            std::vector<double> samples;
            bool correct = true;
            AcceleratorStats last_stats;
            for (int trial = 0; trial < 5; ++trial) {
                Data output(static_cast<std::size_t>(N), 0);
                V5RunResult pipeline = run_v5_pipeline(
                    req, dataset.index, output, generations, model);
                ExecutionBackendSet backends;
                backends.speculative_segments = speculative;
                AcceleratorStats stats;
                bool started = false;
                const auto start = Clock::now();
                execute_region_v5(req, dataset.index, output, pipeline.certs,
                                  pipeline.schedules, pipeline.leases,
                                  generations, started, nullptr, nullptr,
                                  true, &backends, nullptr, &stats);
                const auto stop = Clock::now();
                if (trial == 0 && output != expected) correct = false;
                last_stats = stats;
                samples.push_back(milliseconds(start, stop));
            }
            std::cout << dataset.name << ",ws=" << scale << "," << impl_name
                      << "," << median_of(samples) << ","
                      << last_stats.speculative_segments << ","
                      << last_stats.speculative_rollbacks << ","
                      << (correct ? "yes" : "NO") << "\n";
        }
      }
    }
    return 0;
}

// Plan B Phase 1 (lite): tiled wavefront edit-distance DP in-tree.
// Persistent OpenMP region (one parallel region, barrier per tile
// anti-diagonal); tiles sequential internally. Bitwise-checked
// vs sequential row-major oracle. Certificate/permission
// integration (WavefrontParallel) follows once this gate passes.
int run_wavefront(long long N) {
    if (N <= 0) { std::cout << "FAIL: N must be positive\n"; return 1; }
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
    const long long W = N + 1;
    auto at = [&](long long i, long long j) -> std::size_t {
        return static_cast<std::size_t>(i * W + j);
    };
    std::vector<int> C(static_cast<std::size_t>(W * W), 0);
    auto cell = [&](long long i, long long j) {
        const int cost = (A[static_cast<std::size_t>(i - 1)] ==
                          B[static_cast<std::size_t>(j - 1)]) ? 0 : 1;
        const int a = C[at(i - 1, j)] + 1;
        const int b = C[at(i, j - 1)] + 1;
        const int c = C[at(i - 1, j - 1)] + cost;
        C[at(i, j)] = std::min(a, std::min(b, c));
    };
    auto sequential = [&]() {
        for (long long j = 0; j <= N; ++j) C[at(0, j)] = static_cast<int>(j);
        for (long long i = 1; i <= N; ++i) {
            C[at(i, 0)] = static_cast<int>(i);
            for (long long j = 1; j <= N; ++j) cell(i, j);
        }
    };
    const long long TILE = 64;
    const long long TN = (N + TILE - 1) / TILE;
    auto wavefront = [&]() {
#pragma omp parallel
        {
            // Border rows/cols set by one thread region-wide first.
#pragma omp single
            {
                for (long long i = 0; i <= N; ++i) {
                    C[at(i, 0)] = static_cast<int>(i);
                    C[at(0, i)] = static_cast<int>(i);
                }
            }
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
                        for (long long j = j0; j <= j1; ++j) cell(i, j);
                }
            }
        }
    };
    auto median_of = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    // Per-diagonal persistent-pool baseline (Plan B Phase 4-lite):
    // barrier per antidiagonal, no tiling - the design the tiled
    // form must beat, and the honest cost of naive wavefronts.
    auto wave_diag = [&]() {
#pragma omp parallel
        {
#pragma omp single
            {
                for (long long i = 0; i <= N; ++i) {
                    C[at(i, 0)] = static_cast<int>(i);
                    C[at(0, i)] = static_cast<int>(i);
                }
            }
            for (long long d = 2; d <= 2 * N; ++d) {
                const long long i0 = std::max(1LL, d - N);
                const long long i1 = std::min(N, d - 1);
#pragma omp for schedule(static)
                for (long long i = i0; i <= i1; ++i) {
                    const long long j = d - i;
                    if (j >= 1 && j <= N) cell(i, j);
                }
            }
        }
    };
    sequential();
    std::vector<int> ref = C;
    wavefront();
    const bool correct = (C == ref);
    wave_diag();
    const bool correct_diag = (C == ref);
    std::vector<double> ts, tw, td;
    for (int r = 0; r < 3; ++r) {
        auto t0 = Clock::now(); sequential();
        ts.push_back(milliseconds(t0, Clock::now()));
        t0 = Clock::now(); wavefront();
        tw.push_back(milliseconds(t0, Clock::now()));
        t0 = Clock::now(); wave_diag();
        td.push_back(milliseconds(t0, Clock::now()));
    }
    const double ms_seq = median_of(ts), ms_wave = median_of(tw);
    const double ms_diag = median_of(td);
    std::cout << "wavefront,N=" << N << ",seq_ms=" << ms_seq
              << ",diag_ms=" << ms_diag
              << ",tiled_ms=" << ms_wave
              << ",speedup=" << (ms_wave > 0 ? ms_seq / ms_wave : 0.0)
              << ",diag_correct=" << (correct_diag ? "yes" : "NO")
              << ",correct=" << (correct ? "yes" : "NO") << "\n";
    return correct ? 0 : 1;
}

// Plan D Phase 5: certified FP evaluation (CPU). Sweep tolerances
// x patterns; adaptive planned execution vs legacy tree, bound
// compliance vs double-double oracle, promotion rate.
int run_fp_certified(const std::string& contract_filename, long long N) {
    if (N <= 0) { std::cout << "FAIL: N must be positive\n"; return 1; }
    SemanticRequirements req = load_requirements(contract_filename);
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.work_scale = 1;
    auto backend = make_cpu_fp_backend();
    std::uint64_t rs = 0xFEEDFACEULL;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    auto median_of = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::cout << "pattern,tol,impl,ms,violations,promotion_pct,build_ok\n";
    for (const char* pattern : {"uniform", "zipf"}) {
        const long long span = 8192;
        std::vector<int> index(static_cast<std::size_t>(N));
        std::vector<float> deltas(static_cast<std::size_t>(N));
        for (long long i = 0; i < N; ++i) {
            const double u = nu32() / 4294967296.0;
            index[static_cast<std::size_t>(i)] =
                std::string(pattern) == "zipf"
                    ? static_cast<int>(span * u * u)
                    : static_cast<int>(nu32() % static_cast<std::uint32_t>(span));
            const double e = static_cast<int>(nu32() % 13) - 6;
            deltas[static_cast<std::size_t>(i)] = static_cast<float>(
                (nu32() & 1 ? -1.0 : 1.0) * std::pow(2.0, e) *
                (0.5 + nu32() / 4294967296.0));
        }
        std::vector<float> initial(static_cast<std::size_t>(span));
        for (auto& v : initial)
            v = static_cast<float>((nu32() / 4294967296.0 - 0.5) * 2000.0);
        // Exact oracle per destination (double-double).
        std::vector<double> exact(static_cast<std::size_t>(span));
        {
            std::vector<std::vector<float>> segs(static_cast<std::size_t>(span));
            for (long long i = 0; i < N; ++i)
                segs[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])]
                    .push_back(deltas[static_cast<std::size_t>(i)]);
            for (long long d = 0; d < span; ++d) {
                double hi = initial[static_cast<std::size_t>(d)], lo = 0.0;
                for (float fv : segs[static_cast<std::size_t>(d)]) {
                    const double xv = fv;
                    const double t = hi + xv;
                    const double bb = t - hi;
                    lo += (hi - (t - bb)) + (xv - bb);
                    hi = t;
                }
                exact[static_cast<std::size_t>(d)] = hi + lo;
            }
        }
        auto count_viol = [&](const std::vector<float>& A,
                              const FpSegmentPlan* plan) {
            long long v = 0;
            if (plan) {
                for (long long sgi = 0; sgi < plan->segment_count; ++sgi) {
                    const int d = plan->seg_dest[static_cast<std::size_t>(sgi)];
                    const double err = std::fabs(
                        static_cast<double>(A[static_cast<std::size_t>(d)]) -
                        exact[static_cast<std::size_t>(d)]);
                    if (!(err <= plan->seg_bound_abs[static_cast<std::size_t>(sgi)] *
                                     (1.0 + 1e-9) + 1e-300))
                        ++v;
                }
            }
            return v;
        };
        for (double tol : {1e-3, 1e-4, 1e-5}) {
            SemanticRequirements treq = req;
            treq.fp_error_tolerance_rel = tol;
            treq.fp_error_tolerance_abs_ulps = 4.0;
            FpSegmentPlan plan;
            std::string why;
            const bool built = build_fp_segment_plan(
                treq, index, &deltas, initial, 0, N, true, plan, why);
            if (!built) {
                std::cout << pattern << "," << tol << ",adaptive,0,0,0,0\n";
                continue;
            }
            std::vector<double> ts_planned, ts_legacy;
            std::vector<float> Aplan = initial, Alegacy = initial;
            for (int r = 0; r < 3; ++r) {
                Aplan = initial;
                FpExecutionRequest rq;
                rq.requirements = &treq; rq.index = {index.data(), index.size()};
                rq.deltas = &deltas; rq.plan = &plan; rq.output = {Aplan.data(), Aplan.size()};
                rq.begin = 0; rq.end = N;
                CompletionToken tok; std::string w2;
                auto t0 = Clock::now();
                backend->submit_fp(rq, tok, w2);
                ts_planned.push_back(milliseconds(t0, Clock::now()));
                Alegacy = initial;
                FpExecutionRequest lq;
                lq.requirements = &treq; lq.index = {index.data(), index.size()};
                lq.output = {Alegacy.data(), Alegacy.size()}; lq.begin = 0; lq.end = N;
                t0 = Clock::now();
                backend->submit_fp(lq, tok, w2);
                ts_legacy.push_back(milliseconds(t0, Clock::now()));
            }
            const double promo = N > 0
                ? 100.0 * static_cast<double>(plan.promoted_iterations) /
                      static_cast<double>(N)
                : 0.0;
            std::cout << pattern << "," << tol << ",adaptive,"
                      << median_of(ts_planned) << ","
                      << count_viol(Aplan, &plan) << "," << promo << ",1\n";
            std::cout << pattern << "," << tol << ",legacy_tree,"
                      << median_of(ts_legacy) << ",0,0,1\n";
            std::fflush(stdout);
        }
    }
    return 0;
}

// FP stream-budget evaluation: multi-window stream with and
// without error-budget carry-over. Same generated stream and
// oracle as --fp-certified; windows execute sequentially with
// planner credit threaded across them (stream) or reset per
// window (legacy). Prints promotion + violations vs the
// double-double oracle; the stream invariant is per
// destination: sum(seg_bounds) <= sum(allowed) + credit_in(dest),
// checked via the end-of-stream bound accumulation. The span
// is small (512) so windows contain long segments where
// promotion actually occurs; with a large span segments are
// tiny and Partial4 always certifies (no credit needed).
int run_fp_stream(const std::string& contract_filename, long long N,
                  long long window_iters) {
    if (N <= 0) { std::cout << "FAIL: N must be positive\n"; return 1; }
    SemanticRequirements req = load_requirements(contract_filename);
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.work_scale = 1;
    auto backend = make_cpu_fp_backend();
    std::uint64_t rs = 0xFEEDFACEULL;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    const long long span = 512;
    const long long W = window_iters > 0 ? window_iters : 65536;
    bool any_fail = false;
    std::cout << "pattern,impl,ms,violations,promotion_pct,credit_sum,build_ok\n";
    for (const char* pattern : {"uniform", "zipf"}) {
        std::vector<int> index(static_cast<std::size_t>(N));
        std::vector<float> deltas(static_cast<std::size_t>(N));
        for (long long i = 0; i < N; ++i) {
            const double u = nu32() / 4294967296.0;
            index[static_cast<std::size_t>(i)] =
                std::string(pattern) == "zipf"
                    ? static_cast<int>(span * u * u)
                    : static_cast<int>(nu32() % static_cast<std::uint32_t>(span));
            const double e = static_cast<int>(nu32() % 13) - 6;
            deltas[static_cast<std::size_t>(i)] = static_cast<float>(
                (nu32() & 1 ? -1.0 : 1.0) * std::pow(2.0, e) *
                (0.5 + nu32() / 4294967296.0));
        }
        std::vector<float> initial(static_cast<std::size_t>(span));
        for (auto& v : initial)
            v = static_cast<float>((nu32() / 4294967296.0 - 0.5) * 2000.0);
        std::vector<double> exact(static_cast<std::size_t>(span));
        {
            std::vector<std::vector<float>> segs(static_cast<std::size_t>(span));
            for (long long i = 0; i < N; ++i)
                segs[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])]
                    .push_back(deltas[static_cast<std::size_t>(i)]);
            for (long long d = 0; d < span; ++d) {
                double hi = initial[static_cast<std::size_t>(d)], lo = 0.0;
                for (float fv : segs[static_cast<std::size_t>(d)]) {
                    const double xv = fv;
                    const double t = hi + xv;
                    const double bb = t - hi;
                    lo += (hi - (t - bb)) + (xv - bb);
                    hi = t;
                }
                exact[static_cast<std::size_t>(d)] = hi + lo;
            }
        }
        for (double tol : {1e-3, 1e-4}) {
            for (int impl = 0; impl < 2; ++impl) {
                const bool stream = impl == 0;
                SemanticRequirements treq = req;
                treq.fp_error_tolerance_rel = tol;
                treq.fp_error_tolerance_abs_ulps = 4.0;
                treq.fp_error_stream_budget = stream;
                std::vector<float> cur = initial;
                std::vector<double> bound_sum(
                    static_cast<std::size_t>(span), 0.0);
                std::vector<double> credit(
                    static_cast<std::size_t>(span), 0.0);
                long long promo = 0;
                bool ok = true;
                const auto t0 = Clock::now();
                for (long long b = 0; b < N && ok; b += W) {
                    const long long e = std::min(b + W, N);
                    FpSegmentPlan plan;
                    std::string why;
                    if (!build_fp_segment_plan(
                            treq, index, &deltas, cur, b, e, true, plan,
                            why, true, true,
                            stream ? &credit : nullptr)) {
                        ok = false;
                        break;
                    }
                    promo += plan.promoted_iterations;
                    for (std::size_t sgi = 0;
                         sgi < plan.seg_dest.size(); ++sgi) {
                        bound_sum[static_cast<std::size_t>(plan.seg_dest[sgi])] +=
                            plan.seg_bound_abs[sgi];
                    }
                    FpExecutionRequest rq;
                    rq.requirements = &treq;
                    rq.index = {index.data(), index.size()};
                    rq.deltas = &deltas;
                    rq.plan = &plan;
                    rq.output = {cur.data(), cur.size()};
                    rq.begin = b;
                    rq.end = e;
                    CompletionToken tok;
                    std::string w2;
                    if (!backend->submit_fp(rq, tok, w2) ||
                        !backend->wait_fp(tok, w2)) {
                        ok = false;
                        break;
                    }
                }
                const double ms = milliseconds(t0, Clock::now());
                long long viol = 0;
                if (ok) {
                    for (long long d = 0; d < span; ++d) {
                        const double err = std::fabs(
                            static_cast<double>(cur[static_cast<std::size_t>(d)]) -
                            exact[static_cast<std::size_t>(d)]);
                        if (!(err <= bound_sum[static_cast<std::size_t>(d)] *
                                         (1.0 + 1e-9) +
                                     1e-300))
                            ++viol;
                    }
                }
                const double promo_pct =
                    N > 0 ? 100.0 * static_cast<double>(promo) /
                                static_cast<double>(N)
                          : 0.0;
                std::cout << pattern << ","
                          << (stream ? "stream" : "legacy") << "," << ms
                          << "," << viol << "," << promo_pct << ","
                          << (stream ? std::accumulate(credit.begin(),
                                                       credit.end(), 0.0)
                                     : 0.0)
                          << ","
                          << (ok ? 1 : 0) << "\n";
                std::fflush(stdout);
                if (!ok || viol > 0) any_fail = true;
            }
        }
    }
    return any_fail ? 1 : 0;
}

// Plan N evaluation: coverage statistics + modelled RFO savings.
int run_write_coverage(const std::string& contract_filename, long long N) {
    SemanticRequirements req = load_requirements(contract_filename);
    req.window_size = 4096;
    req.max_inspected_elements = std::max<long long>(N, 4096);
    req.max_certificate_bytes = 1 << 20;
    const ObjectGenerations generations{1, 1};
    std::cout << "pattern,n,covered_pct,modelled_saved_bytes,total_write_bytes\n";
    for (const char* pattern : {"unique", "mixed", "compact", "wide", "sparse"}) {
        std::vector<int> index;
        if (std::string(pattern) == "sparse") {
            // Sparse-span stress: destinations over 4N range, so
            // per-window span >> distinct (coverage must drop).
            index.resize(static_cast<std::size_t>(N));
            std::uint64_t st = 0x5EEDULL;
            for (long long i = 0; i < N; ++i) {
                st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                index[static_cast<std::size_t>(i)] = static_cast<int>(
                    (st >> 33) % static_cast<std::uint64_t>(4 * N));
            }
        } else {
            index = generate_workload(N, req.window_size, pattern);
        }
        long long covered = 0, total_dest = 0;
        for (long long s = 0; s < N; s += req.window_size) {
            const long long e = std::min(s + req.window_size, N);
            const std::size_t arr_sz =
                std::string(pattern) == "sparse"
                    ? static_cast<std::size_t>(4 * N)
                    : index.size();
            const Certificate c = evaluate_window(
                req, index, arr_sz, static_cast<int>(s / req.window_size),
                s, e, generations);
            if (c.coverage_status == EvidenceStatus::Proved)
                covered += c.covered_elements;
            total_dest += c.distinct_destinations;
        }
        const double pct = total_dest > 0
            ? 100.0 * static_cast<double>(covered) /
                  static_cast<double>(total_dest)
            : 0.0;
        std::cout << pattern << "," << N << "," << pct << ","
                  << covered * 8 << "," << total_dest * 8 << "\n";
        std::fflush(stdout);
    }
    return 0;
}

// Plan E Phase 1-lite: sparsity-adaptive compaction.
// Timed shape: elementwise expensive store y[i] = nz ? workf(d) : 0
// (prototype gate shape; y zero-fill counted in compact timing).
// Accumulation shape is correctness-checked only (incl. the
// -0.0 signed-zero rule): measured slower than branch-dense
// (0.79x) in prototyping, so no timing claim is made for it.
int run_density(long long N) {
    if (N <= 0) { std::cout << "FAIL: N must be positive\n"; return 1; }
    std::uint64_t rs = 0xD3115EEDULL;
    auto next_u32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    auto workf = [](float x) {
        float a = x + 1.0f, b = x * 1.0001f;
        for (int k = 0; k < 20; ++k) { a = a * 1.0001f + b; b = b * 0.9999f + a * 0.001f; }
        return a + b;
    };
    auto median_of = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    // Correctness mini-check: accumulation shape + signed zero.
    {
        const long long n2 = 100000, span2 = 4096;
        std::vector<int> idx2(static_cast<std::size_t>(n2));
        std::vector<float> d2(static_cast<std::size_t>(n2));
        for (long long i = 0; i < n2; ++i) {
            idx2[static_cast<std::size_t>(i)] =
                static_cast<int>(next_u32() % static_cast<std::uint32_t>(span2));
            d2[static_cast<std::size_t>(i)] =
                (next_u32() % 100 < 5)
                    ? static_cast<float>(next_u32() / 4294967296.0f)
                    : 0.0f;
        }
        std::vector<float> init2(static_cast<std::size_t>(span2), 0.0f);
        init2[7] = -0.0f;
        for (long long i = 0; i < n2; ++i)
            if (idx2[static_cast<std::size_t>(i)] == 7) d2[static_cast<std::size_t>(i)] = 0.0f;
        std::vector<float> dense_o = init2, compact_o = init2;
        for (long long i = 0; i < n2; ++i)
            dense_o[static_cast<std::size_t>(idx2[static_cast<std::size_t>(i)])] +=
                d2[static_cast<std::size_t>(i)];
        std::vector<char> seen(static_cast<std::size_t>(span2), 0);
        for (long long i = 0; i < n2; ++i) {
            const int dest = idx2[static_cast<std::size_t>(i)];
            const float d = d2[static_cast<std::size_t>(i)];
            bool keep = d != 0.0f;
            if (!keep && std::signbit(init2[static_cast<std::size_t>(dest)]) &&
                init2[static_cast<std::size_t>(dest)] == 0.0f &&
                !seen[static_cast<std::size_t>(dest)]) {
                keep = true;
                seen[static_cast<std::size_t>(dest)] = 1;
            }
            if (keep)
                compact_o[static_cast<std::size_t>(dest)] += d;
        }
        const bool ok =
            std::memcmp(dense_o.data(), compact_o.data(),
                        dense_o.size() * sizeof(float)) == 0 &&
            std::signbit(dense_o[7]) == std::signbit(compact_o[7]);
        std::cout << "density_accum_correctness=" << (ok ? "yes" : "NO") << "\n";
        if (!ok) return 1;
    }

    std::cout << "density_pct,dense_ms,compact_ms,speedup,correct\n";
    for (long long pct : {1LL, 5LL, 20LL, 50LL}) {
        std::vector<float> delta(static_cast<std::size_t>(N));
        for (long long i = 0; i < N; ++i)
            delta[static_cast<std::size_t>(i)] =
                (static_cast<long long>(next_u32() % 100) < pct)
                    ? static_cast<float>(next_u32() / 4294967296.0f)
                    : 0.0f;
        std::vector<float> y(static_cast<std::size_t>(N));
        auto dense_run = [&](std::vector<float>& out) {
            for (long long i = 0; i < N; ++i) {
                const float d = delta[static_cast<std::size_t>(i)];
                out[static_cast<std::size_t>(i)] = d != 0.0f ? workf(d) : 0.0f;
            }
        };
        auto compact_run = [&](std::vector<float>& out) {
            std::fill(out.begin(), out.end(), 0.0f);
            std::vector<int> list;
            list.reserve(static_cast<std::size_t>(N * pct / 100 + 16));
            for (long long i = 0; i < N; ++i)
                if (delta[static_cast<std::size_t>(i)] != 0.0f)
                    list.push_back(static_cast<int>(i));
            for (int ii : list)
                out[static_cast<std::size_t>(ii)] =
                    workf(delta[static_cast<std::size_t>(ii)]);
        };
        std::vector<float> ref, got;
        dense_run(ref = y);
        compact_run(got = y);
        const bool correct =
            std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
        std::vector<double> td, tc;
        for (int r = 0; r < 3; ++r) {
            std::vector<float> o(static_cast<std::size_t>(N));
            auto t0 = Clock::now(); dense_run(o);
            td.push_back(milliseconds(t0, Clock::now()));
            t0 = Clock::now(); compact_run(o);
            tc.push_back(milliseconds(t0, Clock::now()));
        }
        const double md = median_of(td), mc = median_of(tc);
        std::cout << pct << "," << md << "," << mc << ","
                  << (mc > 0 ? md / mc : 0.0) << ","
                  << (correct ? "yes" : "NO") << "\n";
        std::fflush(stdout);
        if (!correct) return 1;
    }
    return 0;
}

// Plan J Phase 4: memory-class disposition evaluation.
// Injects classes (index read-only, output streaming, output
// producer->consumer windows 0->1) and reports per-window
// dispositions + modelled coherence bytes saved by proved
// read-only classes (index buffer bytes per window, proxy).
int run_memory_classes(const std::string& contract_filename, long long N) {
    SemanticRequirements req = load_requirements(contract_filename);
    req.window_size = 4096;
    req.max_inspected_elements = std::max<long long>(N, 4096);
    req.max_certificate_bytes = 1 << 20;
    const std::string idx_name =
        req.inputs.empty() ? "idx" : req.inputs[0];
    const std::string out_name =
        req.outputs.empty() ? "A" : req.outputs[0];
    req.memory_classes = {
        {idx_name, "read_only_shared", -1, -1},
        {out_name, "streaming", -1, -1},
        {out_name, "producer_consumer", 0, 1},
    };
    const ObjectGenerations generations{1, 1};
    std::cout << "pattern,windows,proved_windows,modelled_saved_bytes\n";
    for (const char* pattern : {"unique", "mixed", "wide"}) {
        const std::vector<int> index =
            generate_workload(N, req.window_size, pattern);
        Data A(index.size(), 0);
        const auto certs = evaluate_region(req, index, A, generations);
        long long proved = 0;
        for (const auto& c : certs) {
            const bool all_proved =
                c.memory_summary.find(idx_name + ":read_only_shared=proved") !=
                std::string::npos;
            if (all_proved) ++proved;
        }
        const long long saved =
            proved * static_cast<long long>(req.window_size) *
            static_cast<long long>(sizeof(int));
        std::cout << pattern << "," << certs.size() << "," << proved
                  << "," << saved << "\n";
        std::fflush(stdout);
    }
    return 0;
}

// Plan L skeleton: algorithmic segmented-reduce binding.
// Descriptor families: segmented_reduce with refinement contracts
// {bitwise, bounded(tol)}. Candidates: sequential reference body,
// legacy tree submit, certified planned submit. Admissibility:
//   bitwise  -> only the reference body itself (bitwise-equal);
//   bounded(tol) -> planned submit iff its certified bound meets
//                   tol and oracle-verified within bound here.
// Prints the binding choice per tolerance (skeleton, CPU only).
int run_ard_reduce(long long N) {
    if (N <= 0) { std::cout << "FAIL: N must be positive\n"; return 1; }
    std::uint64_t rs = 0xA8D1234ULL;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    const long long span = 4096;
    std::vector<int> index(static_cast<std::size_t>(N));
    std::vector<float> deltas(static_cast<std::size_t>(N));
    for (long long i = 0; i < N; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>(nu32() % static_cast<std::uint32_t>(span));
        deltas[static_cast<std::size_t>(i)] = static_cast<float>(
            (nu32() / 4294967296.0 - 0.5) * 4.0);
    }
    std::vector<float> initial(static_cast<std::size_t>(span), 10.0f);
    SemanticRequirements req = parse_requirements(
        stage_test::make_entry(1, "8899aabbccddeeff"));
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.work_scale = 1;
    auto backend = make_cpu_fp_backend();
    auto median_of = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    // Double-double oracle per destination.
    std::vector<double> exact(static_cast<std::size_t>(span));
    {
        std::vector<std::vector<float>> segs(static_cast<std::size_t>(span));
        for (long long i = 0; i < N; ++i)
            segs[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])]
                .push_back(deltas[static_cast<std::size_t>(i)]);
        for (long long d = 0; d < span; ++d) {
            double hi = initial[static_cast<std::size_t>(d)], lo = 0.0;
            for (float fv : segs[static_cast<std::size_t>(d)]) {
                const double t = hi + fv;
                const double bb = t - hi;
                lo += (hi - (t - bb)) + (static_cast<double>(fv) - bb);
                hi = t;
            }
            exact[static_cast<std::size_t>(d)] = hi + lo;
        }
    }
    std::cout << "tol,chosen,ms,within_bound,bitwise_vs_reference\n";
    // Reference body: sequential fold (the descriptor's semantics).
    auto run_sequential_ref = [&](std::vector<float>& A) {
        A = initial;
        for (long long i = 0; i < N; ++i)
            A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
                deltas[static_cast<std::size_t>(i)];
    };
    std::vector<float> ref;
    run_sequential_ref(ref);
    for (double tol : {0.0, 1e-3, 1e-5}) {
        std::string chosen;
        std::vector<float> A;
        double ms = 0.0;
        bool within = true;
        if (tol == 0.0) {
            chosen = "reference_sequential";
            std::vector<double> ts;
            for (int r = 0; r < 3; ++r) {
                auto t0 = Clock::now(); run_sequential_ref(A);
                ts.push_back(milliseconds(t0, Clock::now()));
            }
            ms = median_of(ts);
        } else {
            SemanticRequirements treq = req;
            treq.fp_error_tolerance_rel = tol;
            treq.fp_error_tolerance_abs_ulps = 4.0;
            FpSegmentPlan plan;
            std::string why;
            const bool built = build_fp_segment_plan(
                treq, index, &deltas, initial, 0, N, true, plan, why);
            if (built) {
                chosen = "certified_plan";
                std::vector<double> ts;
                for (int r = 0; r < 3; ++r) {
                    A = initial;
                    FpExecutionRequest rq;
                    rq.requirements = &treq; rq.index = {index.data(), index.size()};
                    rq.deltas = &deltas; rq.plan = &plan; rq.output = {A.data(), A.size()};
                    rq.begin = 0; rq.end = N;
                    CompletionToken tok; std::string w2;
                    auto t0 = Clock::now();
                    backend->submit_fp(rq, tok, w2);
                    ts.push_back(milliseconds(t0, Clock::now()));
                }
                ms = median_of(ts);
                long long viol = 0;
                for (long long sgi = 0; sgi < plan.segment_count; ++sgi) {
                    const int d = plan.seg_dest[static_cast<std::size_t>(sgi)];
                    const double err = std::fabs(
                        static_cast<double>(A[static_cast<std::size_t>(d)]) -
                        exact[static_cast<std::size_t>(d)]);
                    if (!(err <= plan.seg_bound_abs[static_cast<std::size_t>(sgi)] *
                                     (1.0 + 1e-9) + 1e-300))
                        ++viol;
                }
                within = viol == 0;
            } else {
                chosen = "reference_sequential";
                std::vector<double> ts;
                for (int r = 0; r < 3; ++r) {
                    auto t0 = Clock::now(); run_sequential_ref(A);
                    ts.push_back(milliseconds(t0, Clock::now()));
                }
                ms = median_of(ts);
            }
        }
        const bool bitwise = A.size() == ref.size() &&
            std::memcmp(A.data(), ref.data(), A.size() * sizeof(float)) == 0;
        std::cout << tol << "," << chosen << "," << ms << ","
                  << (within ? "yes" : "NO") << ","
                  << (bitwise ? "yes" : "no") << "\n";
        std::fflush(stdout);
    }
    return 0;
}

// Scaling S3: coverage report — % of dynamic iterations in each
// permission class per pattern (the headline scaling metric).
int run_coverage_report(const std::string& contract_filename, long long N) {
    SemanticRequirements req = load_requirements(contract_filename);
    req.window_size = 4096;
    req.max_inspected_elements = std::max<long long>(N, 4096);
    req.max_certificate_bytes = 1 << 20;
    const ObjectGenerations generations{1, 1};
    const CostModel model;
    std::cout << "pattern,n,cf_pct,atomic_pct,nm_pct,seq_pct,certified_pct\n";
    for (const char* pattern : {"unique", "mixed", "compact", "wide",
                                "graph_scatter"}) {
        const std::vector<int> index =
            generate_workload(N, req.window_size, pattern);
        Data A(index.size(), 0);
        V5RunResult pipe = run_v5_pipeline(req, index, A, generations, model);
        const DecisionAccounting acc =
            account_decisions(pipe.certs, pipe.schedules, false);
        auto pct = [&](long long v) {
            return N > 0 ? 100.0 * static_cast<double>(v) /
                               static_cast<double>(N)
                         : 0.0;
        };
        const double certified = 100.0 - pct(acc.sequential_iterations -
                                             (acc.sequential_iterations -
                                              acc.conflict_free_iterations -
                                              acc.atomic_iterations -
                                              acc.near_memory_iterations));
        std::cout << pattern << "," << N << ","
                  << pct(acc.conflict_free_iterations) << ","
                  << pct(acc.atomic_iterations) << ","
                  << pct(acc.near_memory_iterations) << ","
                  << pct(acc.sequential_iterations) << ","
                  << pct(acc.conflict_free_iterations +
                         acc.atomic_iterations +
                         acc.near_memory_iterations)
                  << "\n";
        (void)certified;
        std::fflush(stdout);
    }
    return 0;
}
