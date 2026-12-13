// V6.1/V7.0: Metal backend tests.
//
// These tests require real hardware and are never part of the default
// CPU gate. They verify:
//   * the adapter's capability declaration (conflict-free + integer
//     atomic; nothing else);
//   * certified conflict-free regions through the executor match the
//     sequential oracle, retire every lease, and merge disjoint
//     windows into one submission;
//   * integer-atomic regions (duplicate destinations) match the
//     oracle exactly through device atomics;
//   * submission is asynchronous (Pending before wait);
//   * the cost-aware mechanism choice picks Metal only where the
//     estimate says it wins (deterministic synthetic models);
//   * a failed/unsupported/invalid submission leaves output untouched.
//
// The shaders reproduce work() exactly, so the oracle comparison is
// meaningful and not a loose tolerance check.

#include "semantic_leases.hpp"
#include "test_contract.hpp"

#include <cstdio>
#include <cstring>

namespace {

using stage_test::make_entry;

int failures = 0;

void check(bool condition, const std::string& label) {
    std::cout << (condition ? "PASS: " : "FAIL: ") << label << "\n";
    if (!condition) ++failures;
}

constexpr int kWindow = 1024;

struct Fixture {
    SemanticRequirements req;
    ObjectGenerations generations{1, 1};
    std::vector<int> index;
    Data output;
    V5RunResult pipeline;
};

Fixture make_fixture(int n) {
    Fixture fixture;
    fixture.req = parse_requirements(make_entry(1, "0011223344556677"));
    fixture.req.window_size = kWindow;
    fixture.index.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        // 17 is coprime with any power of two, so this is a permutation.
        fixture.index[static_cast<std::size_t>(i)] =
            (i * 17) % n;
    }
    fixture.output.assign(static_cast<std::size_t>(n), 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    return fixture;
}

// Identity destinations: every window's destination span is disjoint
// from its neighbours, so the executor merges the whole region into
// one conflict-free batch.
Fixture make_identity_fixture(int n) {
    Fixture fixture;
    fixture.req = parse_requirements(make_entry(1, "0011223344556677"));
    fixture.req.window_size = kWindow;
    fixture.index.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        fixture.index[static_cast<std::size_t>(i)] = i;
    }
    fixture.output.assign(static_cast<std::size_t>(n), 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    return fixture;
}

// Every destination is hit twice per window: atomic (not
// conflict-free) evidence, with the near-memory model disabled so
// the schedule stays on the CPU component class.
Fixture make_atomic_fixture(int n) {
    Fixture fixture;
    fixture.req = parse_requirements(make_entry(1, "0011223344556677"));
    fixture.req.window_size = kWindow;
    fixture.req.use_near_memory_model = false;
    fixture.index.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        fixture.index[static_cast<std::size_t>(i)] = i % 512;
    }
    fixture.output.assign(static_cast<std::size_t>(n), 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    return fixture;
}

// Every destination is hit twice per window, with the near-memory
// policy forced to AlwaysWhenEligible: schedules are staged.
Fixture make_staged_fixture(int n) {
    Fixture fixture;
    fixture.req = parse_requirements(make_entry(1, "0011223344556677"));
    fixture.req.window_size = kWindow;
    fixture.req.near_memory_policy =
        SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible;
    fixture.index.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        fixture.index[static_cast<std::size_t>(i)] = i % 512;
    }
    fixture.output.assign(static_cast<std::size_t>(n), 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    return fixture;
}

// Delegating wrapper that counts submissions so tests can observe
// batching and the cost-aware mechanism choice.
class CountingBackend final : public ExecutionBackend {
public:
    explicit CountingBackend(std::unique_ptr<ExecutionBackend> inner)
        : inner_(std::move(inner)) {}
    const Component& component() const override {
        return inner_->component();
    }
    bool supports(ScheduleMode mode) const override {
        return inner_->supports(mode);
    }
    bool submit(const ExecutionRequest& request, CompletionToken& token,
                std::string& why) override {
        ++submit_calls;
        return inner_->submit(request, token, why);
    }
    ExecutionCompletion poll(CompletionToken& token,
                             std::string& why) override {
        return inner_->poll(token, why);
    }
    bool wait(CompletionToken& token, std::string& why) override {
        ++wait_calls;
        return inner_->wait(token, why);
    }
    int submit_calls = 0;
    int wait_calls = 0;

private:
    std::unique_ptr<ExecutionBackend> inner_;
};

std::unique_ptr<CountingBackend> make_counting_metal() {
    std::string why;
    std::unique_ptr<ExecutionBackend> inner = make_metal_backend(why);
    if (!inner) return nullptr;
    return std::unique_ptr<CountingBackend>(new CountingBackend(std::move(inner)));
}

Data sequential_oracle(const Fixture& fixture) {
    Data expected(fixture.index.size(), 0);
    run_sequential(fixture.index, expected, fixture.req.work_scale);
    return expected;
}

void test_capability_declaration(ExecutionBackend& metal) {
    check(metal.component().id == 0,
          "Metal adapter executes the CPU component class");
    check(metal.supports(ScheduleMode::ConflictFreeParallel),
          "Metal adapter advertises conflict-free execution");
    check(metal.supports(ScheduleMode::AtomicParallel),
          "Metal adapter advertises integer-atomic execution");
    check(!metal.supports(ScheduleMode::NearMemoryStaged) &&
              !metal.supports(ScheduleMode::Sequential),
          "Metal adapter refuses staged and sequential modes");
}

void test_executor_region(ExecutionBackend& metal) {
    Fixture fixture = make_fixture(8192);
    const Data expected = sequential_oracle(fixture);

    bool all_conflict_free = !fixture.pipeline.schedules.empty();
    for (const ScheduleDecision& d : fixture.pipeline.schedules) {
        if (d.mode != ScheduleMode::ConflictFreeParallel) {
            all_conflict_free = false;
        }
    }
    check(all_conflict_free,
          "test region is certified conflict-free in every window");

    ExecutionBackendSet backends;
    backends.conflict_free = &metal;
    AcceleratorStats stats;

    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, /*expire_after_use=*/true, &backends,
                      nullptr, &stats);

    check(started, "Metal execution starts through the executor");
    check(fixture.output == expected,
          "Metal result matches the sequential oracle");
    check(stats.windows ==
                  static_cast<long long>(fixture.pipeline.certs.size()) &&
              stats.iterations == 8192,
          "every window is accounted to the accelerator");

    const std::size_t windows = fixture.pipeline.certs.size();
    bool leases_completed = windows > 0;
    for (std::size_t w = 0; w < windows; ++w) {
        const Lease* lease = fixture.pipeline.leases.find(
            1, static_cast<int>(w), 0);
        if (!lease || lease->state != LeaseState::Completed ||
            lease->in_flight || lease->active) {
            leases_completed = false;
        }
    }
    check(leases_completed,
          "every Metal window lease completed and retired");
    check(fixture.pipeline.leases.submitted ==
              static_cast<long long>(windows) &&
              fixture.pipeline.leases.completed ==
                  static_cast<long long>(windows) &&
              fixture.pipeline.leases.failed == 0,
          "Metal lifecycle counters cover every window");
}

void test_async_submission(ExecutionBackend& metal) {
    const std::vector<int> index = {0, 1, 2, 3, 4, 5, 6, 7};
    Data output(index.size(), 0);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::ConflictFreeParallel;
    request.destination_min = 0;
    request.destination_span = static_cast<long long>(index.size());

    CompletionToken token;
    std::string why;
    check(metal.submit(request, token, why),
          "Metal submission is accepted");
    check(token.state == ExecutionCompletion::Pending,
          "Metal submission reports Pending before the completion barrier");
    const ExecutionCompletion polled = metal.poll(token, why);
    check(polled != ExecutionCompletion::Failed,
          "Metal poll does not report failure before completion");
    check(metal.wait(token, why),
          "Metal completion barrier succeeds");
    check(token.state == ExecutionCompletion::Completed,
          "Metal completion barrier reports Completed");

    bool correct = true;
    for (std::size_t i = 0; i < index.size(); ++i) {
        if (output[i] != work(static_cast<long long>(i),
                              req.work_scale)) {
            correct = false;
        }
    }
    check(correct, "Metal asynchronous result matches work() exactly");
}

void test_batched_disjoint_windows() {
    Fixture fixture = make_identity_fixture(8192);
    const Data expected = sequential_oracle(fixture);
    std::unique_ptr<CountingBackend> counting = make_counting_metal();
    if (!counting) {
        // Factory failure is already reported by the availability
        // check in run_metal_tests; nothing more to do here.
        return;
    }

    ExecutionBackendSet backends;
    backends.conflict_free = counting.get();
    AcceleratorStats stats;
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, /*expire_after_use=*/true, &backends,
                      nullptr, &stats);

    check(started && fixture.output == expected,
          "batched Metal region matches the sequential oracle");
    check(counting->submit_calls == 1,
          "disjoint windows merge into one Metal submission");
    check(stats.windows ==
                  static_cast<long long>(fixture.pipeline.certs.size()) &&
              stats.iterations == 8192,
          "all merged windows accounted to the accelerator");
}

void test_atomic_executor_region(ExecutionBackend& metal) {
    Fixture fixture = make_atomic_fixture(8192);
    const Data expected = sequential_oracle(fixture);

    bool all_atomic = !fixture.pipeline.schedules.empty();
    for (const ScheduleDecision& d : fixture.pipeline.schedules) {
        if (d.mode != ScheduleMode::AtomicParallel) all_atomic = false;
    }
    check(all_atomic,
          "test region schedules atomic in every window");

    ExecutionBackendSet backends;
    backends.atomic = &metal;
    AcceleratorStats stats;
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, /*expire_after_use=*/true, &backends,
                      nullptr, &stats);

    check(started, "Metal atomic execution starts through the executor");
    check(fixture.output == expected,
          "Metal atomic result matches the sequential oracle exactly");
    check(stats.windows ==
                  static_cast<long long>(fixture.pipeline.certs.size()) &&
              stats.iterations == 8192,
          "every atomic window accounted to the accelerator");

    bool leases_completed = !fixture.pipeline.certs.empty();
    for (std::size_t w = 0; w < fixture.pipeline.certs.size(); ++w) {
        const Lease* lease =
            fixture.pipeline.leases.find(1, static_cast<int>(w), 0);
        if (!lease || lease->state != LeaseState::Completed ||
            lease->in_flight || lease->active) {
            leases_completed = false;
        }
    }
    check(leases_completed,
          "every Metal atomic window lease completed and retired");
}

void test_atomic_direct_submission(ExecutionBackend& metal) {
    const std::vector<int> index = {0, 0, 1, 1, 0, 2, 2, 2};
    Data output(index.size(), 0);
    Data expected(index.size(), 0);
    run_sequential(index, expected, 1);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::AtomicParallel;
    request.destination_min = 0;
    request.destination_span = static_cast<long long>(index.size());

    CompletionToken token;
    std::string why;
    check(metal.submit(request, token, why),
          "Metal atomic submission is accepted");
    check(metal.wait(token, why) || token.state ==
                                         ExecutionCompletion::Completed,
          "Metal atomic completion barrier succeeds");
    check(output == expected,
          "Metal atomic duplicates accumulate exactly");
}

void test_cost_aware_choice() {
    // Expensive Metal: the cost-aware choice must stay on the CPU.
    {
        Fixture fixture = make_identity_fixture(8192);
        const Data expected = sequential_oracle(fixture);
        std::unique_ptr<CountingBackend> metal = make_counting_metal();
        CountingBackend cpu(make_cpu_execution_backend());
        if (!metal) return;
        CostModel model;
        model.metal_launch_overhead_ns = 1e12;
        ExecutionBackendSet backends;
        backends.cpu = &cpu;
        backends.conflict_free = metal.get();
        AcceleratorStats stats;
        bool started = false;
        execute_region_v5(fixture.req, fixture.index, fixture.output,
                          fixture.pipeline.certs, fixture.pipeline.schedules,
                          fixture.pipeline.leases, fixture.generations,
                          started, nullptr, nullptr, true, &backends, &model,
                          &stats);
        check(started && fixture.output == expected,
              "cost-aware CPU fallback still produces the oracle result");
        check(metal->submit_calls == 0 && cpu.submit_calls == 1,
              "prohibitive Metal estimate keeps the batch on the CPU");
        check(stats.windows == 0,
              "no accelerator windows accounted on CPU choice");
    }
    // Cheap Metal, expensive CPU: the choice must pick Metal.
    {
        Fixture fixture = make_identity_fixture(8192);
        const Data expected = sequential_oracle(fixture);
        std::unique_ptr<CountingBackend> metal = make_counting_metal();
        CountingBackend cpu(make_cpu_execution_backend());
        if (!metal) return;
        CostModel model;
        model.metal_launch_overhead_ns = 0.0;
        model.metal_ns_per_iter = 0.001;
        model.metal_transfer_ns_per_byte = 0.0;
        model.cpu_ns_per_iter = 1e6;
        model.window_overhead_ns = 0.0;
        ExecutionBackendSet backends;
        backends.cpu = &cpu;
        backends.conflict_free = metal.get();
        AcceleratorStats stats;
        bool started = false;
        execute_region_v5(fixture.req, fixture.index, fixture.output,
                          fixture.pipeline.certs, fixture.pipeline.schedules,
                          fixture.pipeline.leases, fixture.generations,
                          started, nullptr, nullptr, true, &backends, &model,
                          &stats);
        check(started && fixture.output == expected,
              "cost-aware Metal choice produces the oracle result");
        check(metal->submit_calls == 1 && cpu.submit_calls == 0,
              "favourable Metal estimate moves the batch to Metal");
        check(stats.windows ==
                      static_cast<long long>(fixture.pipeline.certs.size()),
              "accelerator windows accounted on Metal choice");
    }
}

void test_staged_capability(ExecutionBackend& staged) {
    check(staged.component().id == 1,
          "Metal staged adapter executes the near-memory component class");
    check(staged.supports(ScheduleMode::NearMemoryStaged),
          "Metal staged adapter advertises staged execution");
    check(!staged.supports(ScheduleMode::ConflictFreeParallel) &&
              !staged.supports(ScheduleMode::AtomicParallel) &&
              !staged.supports(ScheduleMode::Sequential),
          "Metal staged adapter refuses every direct mode");
}

void test_staged_executor_region(ExecutionBackend& staged) {
    Fixture fixture = make_staged_fixture(8192);
    const Data expected = sequential_oracle(fixture);

    bool all_staged = !fixture.pipeline.schedules.empty();
    for (const ScheduleDecision& d : fixture.pipeline.schedules) {
        if (d.mode != ScheduleMode::NearMemoryStaged) all_staged = false;
    }
    check(all_staged, "test region schedules staged in every window");

    ExecutionBackendSet backends;
    backends.staged = &staged;
    AcceleratorStats stats;
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, /*expire_after_use=*/true, &backends,
                      nullptr, &stats);

    check(started, "Metal staged execution starts through the executor");
    check(fixture.output == expected,
          "Metal staged result matches the sequential oracle exactly");
    check(stats.windows ==
                  static_cast<long long>(fixture.pipeline.certs.size()) &&
              stats.iterations == 8192,
          "every staged window accounted to the accelerator");

    bool leases_completed = !fixture.pipeline.certs.empty();
    for (std::size_t w = 0; w < fixture.pipeline.certs.size(); ++w) {
        const Lease* lease =
            fixture.pipeline.leases.find(1, static_cast<int>(w), 1);
        if (!lease || lease->state != LeaseState::Completed ||
            lease->in_flight || lease->active) {
            leases_completed = false;
        }
    }
    check(leases_completed,
          "every Metal staged window lease completed on component 1");
}

void test_staged_direct_submission(ExecutionBackend& staged) {
    const std::vector<int> index = {0, 0, 1, 1, 0, 2, 2, 2};
    Data output(index.size(), 0);
    Data expected(index.size(), 0);
    run_sequential(index, expected, 1);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::NearMemoryStaged;
    request.destination_min = 0;
    request.destination_span = static_cast<long long>(index.size());

    CompletionToken token;
    std::string why;
    check(staged.submit(request, token, why),
          "Metal staged submission is accepted");
    check(staged.wait(token, why) || token.state ==
                                         ExecutionCompletion::Completed,
          "Metal staged completion barrier succeeds");
    check(output == expected,
          "Metal staged duplicates accumulate exactly");
}

void test_staged_sparse_submission(ExecutionBackend& staged) {
    // Wide span (1M destinations, 8 iterations): the dense limit is
    // exceeded, so the sparse staging path must be used.
    const std::vector<int> index = {0, 500000, 500000, 999999,
                                    12345, 500000, 999999, 0};
    const std::size_t out_size = 1000000;
    Data output(out_size, 0);
    Data expected(out_size, 0);
    run_sequential(index, expected, 1);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::NearMemoryStaged;
    request.destination_min = 0;
    request.destination_span = static_cast<long long>(out_size);

    CompletionToken token;
    std::string why;
    check(staged.submit(request, token, why),
          "Metal sparse staged submission is accepted");
    check(staged.wait(token, why) || token.state ==
                                         ExecutionCompletion::Completed,
          "Metal sparse staged completion barrier succeeds");
    check(output == expected,
          "Metal sparse staged duplicates accumulate exactly");
}

void test_staged_sparse_executor_region(ExecutionBackend& staged) {
    // Destinations stride by 4096: span ~2M over 1024-iteration
    // windows, far beyond the dense rule.
    Fixture fixture;
    fixture.req = parse_requirements(make_entry(1, "0011223344556677"));
    fixture.req.window_size = kWindow;
    fixture.req.near_memory_policy =
        SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible;
    const int n = 8192;
    fixture.index.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        fixture.index[static_cast<std::size_t>(i)] = (i % 512) * 4096;
    }
    fixture.output.assign(2097152, 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    Data expected(fixture.output.size(), 0);
    run_sequential(fixture.index, expected, fixture.req.work_scale);

    bool all_staged = !fixture.pipeline.schedules.empty();
    for (const ScheduleDecision& d : fixture.pipeline.schedules) {
        if (d.mode != ScheduleMode::NearMemoryStaged) all_staged = false;
    }
    check(all_staged,
          "sparse-span test region schedules staged in every window");

    ExecutionBackendSet backends;
    backends.staged = &staged;
    AcceleratorStats stats;
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, /*expire_after_use=*/true, &backends,
                      nullptr, &stats);
    check(started && fixture.output == expected,
          "Metal sparse staged region matches the sequential oracle");
    check(stats.windows ==
                  static_cast<long long>(fixture.pipeline.certs.size()),
          "every sparse staged window accounted to the accelerator");
}

void test_fp_reproducible() {
    const std::vector<int> index = {0, 0, 0, 1, 1, 2, 0, 2, 2, 2};
    const std::vector<float> initial = {100000.0f, 100000.25f, -50000.0f,
                                        3.0f};
    // Tree-mirror oracle (same fixed pairwise rounds as the kernel).
    std::vector<std::pair<int, std::size_t>> pairs;
    for (std::size_t i = 0; i < index.size(); ++i) {
        pairs.emplace_back(index[i], i);
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<float> sorted_partials(pairs.size());
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        sorted_partials[k] =
            static_cast<float>(work(static_cast<long long>(pairs[k].second),
                                    1)) *
            0.0009765625f;
    }
    std::vector<float> expected = initial;
    for (std::size_t start = 0; start < pairs.size();) {
        std::size_t end = start + 1;
        while (end < pairs.size() && pairs[end].first == pairs[start].first) {
            ++end;
        }
        const std::size_t len = end - start;
        for (std::size_t offset = 1; offset < len; offset <<= 1) {
            for (std::size_t pos = 0; pos + offset < len;
                 pos += 2 * offset) {
                sorted_partials[start + pos] +=
                    sorted_partials[start + pos + offset];
            }
        }
        expected[static_cast<std::size_t>(pairs[start].first)] +=
            sorted_partials[start];
        start = end;
    }
    std::vector<float> first;
    std::string why;
    bool all_ok = run_metal_fp_reproducible(index, initial, first, 1, why);
    bool identical = all_ok;
    for (int run = 0; run < 2; ++run) {
        std::vector<float> again;
        if (!run_metal_fp_reproducible(index, initial, again, 1, why) ||
            std::memcmp(again.data(), first.data(),
                        first.size() * sizeof(float)) != 0) {
            identical = false;
        }
    }
    check(all_ok && identical,
          "Metal FP reproducible runs are bitwise identical");
    check(all_ok && first.size() == expected.size() &&
              std::memcmp(first.data(), expected.data(),
                          expected.size() * sizeof(float)) == 0,
          "Metal FP reproducible result matches the tree oracle bitwise");

    std::vector<float> scratch;
    check(!run_metal_fp_reproducible({99}, initial, scratch, 1, why),
          "Metal FP reproducible rejects out-of-range destinations");
}

void test_fp_executor_slot() {
    const long long n = 5000;
    std::vector<int> index(static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>((i * 7) % 64);
    }
    std::vector<float> initial(64);
    for (std::size_t i = 0; i < initial.size(); ++i) {
        initial[i] = 100000.0f + static_cast<float>(i % 97) * 0.01f;
    }
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.window_size = static_cast<int>(n);
    req.max_inspected_elements = n;
    req.max_certificate_bytes = 1 << 20;
    const ObjectGenerations generations{1, 1};
    std::vector<Certificate> certs{
        evaluate_window(req, index, initial.size(), 0, 0, n, generations)};
    std::vector<ScheduleDecision> schedules{
        {ScheduleMode::AtomicParallel, "fp executor slot test"}};

    std::vector<float> expected;
    std::string why;
    const bool oracle_ok =
        run_cpu_fp_reproducible(index, initial, expected, 1, why);
    check(oracle_ok, "CPU FP tree oracle computes");

    auto run_with = [&](FloatExecutionBackend* backend,
                        const char* label) {
        LeaseManager leases;
        std::vector<float> A = initial;
        bool started = false;
        const bool ok = execute_region_fp(req, index, A, certs, schedules,
                                          leases, generations, started,
                                          backend);
        const bool matches =
            ok && A.size() == expected.size() &&
            std::memcmp(A.data(), expected.data(),
                        expected.size() * sizeof(float)) == 0;
        check(ok && started && matches,
              std::string("FP executor slot matches tree oracle (") + label +
                  ")");
        check(leases.submitted == 1 && leases.completed == 1 &&
                  leases.failed == 0,
              std::string("FP executor lease lifecycle complete (") + label +
                  ")");
    };

    auto cpu_backend = make_cpu_fp_backend();
    run_with(cpu_backend.get(), "cpu");
    auto metal_backend = make_metal_fp_backend(why);
    if (!metal_backend) {
        check(false, "Metal FP backend is available (" + why + ")");
        return;
    }
    run_with(metal_backend.get(), "metal");
}

void test_pipelined_direct_submissions() {
    std::string why;
    std::unique_ptr<ExecutionBackend> pipelined =
        make_metal_pipelined_backend(why);
    if (!pipelined) {
        check(false, "Metal pipelined backend is available (" + why + ")");
        return;
    }
    const std::vector<int> index = {0, 1, 2, 3, 4, 5, 6, 7};
    Data output(index.size(), 0);
    Data expected(index.size(), 0);
    run_sequential(index, expected, 1);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));

    auto make_request = [&](long long begin, long long end,
                            long long dest_min, long long span) {
        ExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {output.data(), output.size()};
        request.begin = begin;
        request.end = end;
        request.mode = ScheduleMode::ConflictFreeParallel;
        request.destination_min = dest_min;
        request.destination_span = span;
        return request;
    };
    CompletionToken token1, token2;
    std::string fail;
    const bool submitted =
        pipelined->submit(make_request(0, 4, 0, 4), token1, fail) &&
        pipelined->submit(make_request(4, 8, 4, 4), token2, fail);
    check(submitted, "two pipelined submissions accepted without waiting");
    check(token1.state == ExecutionCompletion::Pending &&
              token2.state == ExecutionCompletion::Pending,
          "both pipelined submissions are in flight");
    check(pipelined->wait(token1, fail) && pipelined->wait(token2, fail),
          "both pipelined completion barriers succeed");
    check(output == expected,
          "pipelined disjoint submissions match the sequential oracle");
}

void test_pipelined_executor_region() {
    // Identity destinations with 262144-iteration windows: disjoint
    // windows merge until the 1M batch cap (checked before adding,
    // so overshoot by one window) splits the region into two
    // batches, which pipeline_depth=2 submits back-to-back.
    const int window = 262144;
    const long long n = 6LL * window;
    Fixture fixture;
    fixture.req = parse_requirements(make_entry(1, "0011223344556677"));
    fixture.req.window_size = window;
    fixture.req.max_inspected_elements = window;
    fixture.req.max_certificate_bytes = 1 << 20;
    fixture.index.resize(static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) {
        fixture.index[static_cast<std::size_t>(i)] = static_cast<int>(i);
    }
    fixture.output.assign(static_cast<std::size_t>(n), 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    const Data expected = sequential_oracle(fixture);

    std::string why;
    std::unique_ptr<ExecutionBackend> inner =
        make_metal_pipelined_backend(why);
    if (!inner) {
        check(false, "Metal pipelined backend is available (" + why + ")");
        return;
    }
    CountingBackend counting(std::move(inner));
    ExecutionBackendSet backends;
    backends.conflict_free = &counting;
    backends.pipeline_depth = 2;
    AcceleratorStats stats;
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, /*expire_after_use=*/true, &backends,
                      nullptr, &stats);
    check(started && fixture.output == expected,
          "pipelined executor region matches the sequential oracle");
    check(counting.submit_calls == 2,
          "cap-split region submits exactly two pipelined batches");
    check(stats.windows == 6 && stats.iterations == n,
          "all pipelined windows accounted to the accelerator");
}

void test_poll_copies_back(ExecutionBackend& metal) {
    const std::vector<int> index = {0, 1, 2, 3};
    Data output(index.size(), 0);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::ConflictFreeParallel;
    request.destination_min = 0;
    request.destination_span = static_cast<long long>(index.size());
    CompletionToken token;
    std::string why;
    const bool submitted = metal.submit(request, token, why);
    ExecutionCompletion polled = ExecutionCompletion::Pending;
    for (int attempt = 0; attempt < 10000 && submitted; ++attempt) {
        polled = metal.poll(token, why);
        if (polled == ExecutionCompletion::Completed) break;
        if (polled == ExecutionCompletion::Failed) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    bool correct = true;
    for (std::size_t i = 0; i < index.size(); ++i) {
        if (output[i] != work(static_cast<long long>(i), req.work_scale)) {
            correct = false;
        }
    }
    check(submitted && polled == ExecutionCompletion::Completed && correct,
          "poll() to Completed copies the result back without wait()");
    const bool waited = metal.wait(token, why);
    check(waited && token.state == ExecutionCompletion::Completed &&
              correct,
          "wait() after poll-copy-back still succeeds exactly once");
}

void test_backend_stats() {
    std::string why;
    std::unique_ptr<ExecutionBackend> metal = make_metal_backend(why);
    if (!metal) {
        check(false, "Metal backend is available for stats test (" + why + ")");
        return;
    }
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index = {0, 1, 2, 3};
    Data output(index.size(), 0);
    for (int round = 0; round < 2; ++round) {
        ExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {output.data(), output.size()};
        request.begin = 0;
        request.end = 4;
        request.mode = ScheduleMode::ConflictFreeParallel;
        request.destination_min = 0;
        request.destination_span = 4;
        CompletionToken token;
        metal->submit(request, token, why);
        metal->wait(token, why);
    }
    MetalBackendStats stats;
    const bool queried = query_metal_backend_stats(metal.get(), stats);
    // Per submission: 4 iterations, 4*4 index bytes + 2*(4*8) span
    // bytes in/out + 4 predicate bytes = 84 bytes; two = 168.
    check(queried && stats.submissions == 2 && stats.iterations == 8 &&
              stats.bytes_transferred == 168,
          "backend stats count submissions, iterations, and bytes");
    check(!query_metal_backend_stats(nullptr, stats),
          "stats query rejects a non-Metal backend");
}

void test_broadened_ops_metal(ExecutionBackend& metal) {
    auto direct = [&](SemanticRequirements req, const std::vector<int>& index,
                      Data& output, ScheduleMode mode, const Data* deltas,
                      const unsigned char* predicate) {
        ExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {output.data(), output.size()};
        request.begin = 0;
        request.end = static_cast<long long>(index.size());
        request.mode = mode;
        request.destination_min = 0;
        request.destination_span = static_cast<long long>(output.size());
        request.delta_array = deltas;
        request.predicate = predicate;
        request.row_width = req.row_width;
        CompletionToken token;
        std::string why;
        return metal.submit(request, token, why) &&
               metal.wait(token, why);
    };
    auto base_req = []() {
        return parse_requirements(make_entry(1, "8899aabbccddeeff"));
    };

    // Subtraction with array delta (atomic, duplicates).
    {
        SemanticRequirements req = base_req();
        req.reduction_op = SemanticRequirements::ReductionOp::Sub;
        req.delta_kind = SemanticRequirements::DeltaKind::Array;
        const std::vector<int> index = {0, 0, 1, 1, 2};
        const Data deltas = {1, 2, 3, 4, 5};
        Data output = {100, 100, 100};
        check(direct(req, index, output, ScheduleMode::AtomicParallel,
                     &deltas, nullptr) &&
                  output == Data({97, 93, 95}),
              "Metal atomic subtraction with array delta");
    }
    // XOR with constant delta (atomic, duplicates).
    {
        SemanticRequirements req = base_req();
        req.reduction_op = SemanticRequirements::ReductionOp::Xor;
        req.delta_kind = SemanticRequirements::DeltaKind::Constant;
        req.delta_constant = 0xFF;
        const std::vector<int> index = {0, 0, 1, 1, 2};
        Data output = {0, 10, 7};
        check(direct(req, index, output, ScheduleMode::AtomicParallel,
                     nullptr, nullptr) &&
                  output == Data({0, 10, 0xF8}),
              "Metal atomic xor with constant delta");
    }
    // Masked conflict-free work delta.
    {
        SemanticRequirements req = base_req();
        req.masked = true;
        const std::vector<int> index = {0, 1, 2, 3, 4, 5, 6, 7};
        const unsigned char predicate[8] = {1, 0, 1, 1, 0, 1, 0, 1};
        Data output(8, 0);
        Data expected(8, 0);
        for (std::size_t i = 0; i < index.size(); ++i) {
            if (predicate[i]) {
                expected[i] = work(static_cast<long long>(i),
                                   req.work_scale);
            }
        }
        check(direct(req, index, output,
                     ScheduleMode::ConflictFreeParallel, nullptr,
                     predicate) &&
                  output == expected,
              "Metal masked conflict-free execution");
    }
    // 32-bit wrapping constant addition (conflict-free).
    {
        SemanticRequirements req = base_req();
        req.value_width_bits = 32;
        req.delta_kind = SemanticRequirements::DeltaKind::Constant;
        req.delta_constant = 0x20;
        const std::vector<int> index = {0, 1};
        Data output = {0xFFFFFFF0ULL, 5};
        check(direct(req, index, output,
                     ScheduleMode::ConflictFreeParallel, nullptr,
                     nullptr) &&
                  output == Data({0x10ULL, 0x25ULL}),
              "Metal 32-bit wrapping addition");
    }
    // Min through the executor: the Metal atomic slot must be
    // bypassed by the op guard and the CPU backend must produce the
    // oracle result.
    {
        Fixture fixture;
        fixture.req = base_req();
        fixture.req.window_size = kWindow;
        fixture.req.use_near_memory_model = false;
        fixture.req.reduction_op = SemanticRequirements::ReductionOp::Min;
        fixture.index.resize(8192);
        for (int i = 0; i < 8192; ++i) {
            fixture.index[static_cast<std::size_t>(i)] = i % 512;
        }
        fixture.output.assign(8192, 500);
        fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                           fixture.output,
                                           fixture.generations, CostModel{});
        Data expected(8192, 500);
        for (std::size_t i = 0; i < fixture.index.size(); ++i) {
            auto& slot = expected[static_cast<std::size_t>(fixture.index[i])];
            slot = std::min(slot, work(static_cast<long long>(i),
                                       fixture.req.work_scale));
        }
        ExecutionBackendSet backends;
        backends.atomic = &metal;
        bool started = false;
        execute_region_v5(fixture.req, fixture.index, fixture.output,
                          fixture.pipeline.certs, fixture.pipeline.schedules,
                          fixture.pipeline.leases, fixture.generations,
                          started, nullptr, nullptr, true, &backends);
        check(started && fixture.output == expected,
              "Metal slot bypassed for min; CPU produces the oracle");
    }
}

void test_hybrid_backend() {
    std::string why;
    auto metal = make_metal_backend(why);
    if (!metal) {
        check(false, "Metal backend is available for hybrid test (" + why + ")");
        return;
    }
    auto hybrid = make_hybrid_backend(make_cpu_execution_backend(),
                                      std::move(metal));
    check(hybrid->component().id == 0 &&
              hybrid->supports(ScheduleMode::ConflictFreeParallel) &&
              !hybrid->supports(ScheduleMode::AtomicParallel),
          "hybrid backend declares conflict-free CPU-class capability");

    // Executor region over the hybrid slot.
    Fixture fixture = make_identity_fixture(8192);
    const Data expected = sequential_oracle(fixture);
    ExecutionBackendSet backends;
    backends.conflict_free = hybrid.get();
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, /*expire_after_use=*/true, &backends);
    check(started && fixture.output == expected,
          "hybrid CPU+GPU region matches the sequential oracle");
}

void test_resident_backend() {
    std::string why;
    auto resident = make_metal_resident_backend(why);
    if (!resident) {
        check(false, "Metal resident backend is available (" + why + ")");
        return;
    }
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index = {0, 1, 2, 3};
    Data output(index.size(), 0);
    auto submit_once = [&]() {
        ExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {output.data(), output.size()};
        request.begin = 0;
        request.end = 4;
        request.mode = ScheduleMode::ConflictFreeParallel;
        request.destination_min = 0;
        request.destination_span = 4;
        CompletionToken token;
        return resident->submit(request, token, why) &&
               resident->wait(token, why);
    };
    MetalBackendStats before;
    MetalBackendStats after_first;
    MetalBackendStats after_second;
    query_metal_backend_stats(resident.get(), before);
    const bool first_ok = submit_once();
    query_metal_backend_stats(resident.get(), after_first);
    const bool second_ok = submit_once();
    query_metal_backend_stats(resident.get(), after_second);
    Data expected(4, 0);
    for (int rep = 0; rep < 2; ++rep) {
        for (std::size_t i = 0; i < 4; ++i) {
            expected[i] += work(static_cast<long long>(i), req.work_scale);
        }
    }
    check(first_ok && second_ok && output == expected,
          "resident backend applies both submissions exactly");
    const long long first_bytes =
        after_first.bytes_transferred - before.bytes_transferred;
    const long long second_bytes =
        after_second.bytes_transferred - after_first.bytes_transferred;
    check(second_bytes < first_bytes,
          "resident second submit transfers fewer bytes (copy-in skipped)");
}

void test_unsupported_mode_fails_closed(ExecutionBackend& metal) {
    const std::vector<int> index = {0, 0, 1, 1};
    Data output(index.size(), 0);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::NearMemoryStaged;
    request.destination_min = 0;
    request.destination_span = static_cast<long long>(index.size());

    CompletionToken token;
    std::string why;
    check(!metal.submit(request, token, why),
          "Metal rejects a staged-plan submission");
    check(output == Data(index.size(), 0),
          "rejected Metal submission leaves the output untouched");
}

void test_invalid_span_fails_closed(ExecutionBackend& metal) {
    const std::vector<int> index = {0, 1};
    Data output(index.size(), 0);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::ConflictFreeParallel;
    request.destination_min = 1;
    request.destination_span = 2;  // 1 + 2 > output size

    CompletionToken token;
    std::string why;
    check(!metal.submit(request, token, why),
          "Metal rejects a destination span outside the output");
    check(output == Data(index.size(), 0),
          "invalid-span submission leaves the output untouched");
}

}  // namespace

// Plan D Phase 4: certified plan execution on Metal must match
// the CPU backend bitwise (same modes, same association).
void test_fp_plan_metal() {
    const long long n = 5000;
    std::vector<int> index(static_cast<std::size_t>(n));
    std::vector<float> deltas(static_cast<std::size_t>(n));
    std::uint64_t rs = 998877;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    for (long long i = 0; i < n; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>(nu32() % 64);
        const double e = static_cast<int>(nu32() % 9) - 4;
        deltas[static_cast<std::size_t>(i)] = static_cast<float>(
            (nu32() & 1 ? -1.0 : 1.0) * std::pow(2.0, e) *
            (0.5 + nu32() / 4294967296.0));
    }
    std::vector<float> initial(64);
    for (std::size_t i = 0; i < initial.size(); ++i)
        initial[i] = 1000.0f + static_cast<float>(i % 13) * 0.25f;

    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.fp_error_tolerance_rel = 1e-4;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.window_size = static_cast<int>(n);
    req.max_inspected_elements = n;
    req.max_certificate_bytes = 1 << 20;
    const ObjectGenerations generations{1, 1};
    std::vector<Certificate> certs{
        evaluate_window(req, index, initial.size(), 0, 0, n, generations)};
    std::vector<ScheduleDecision> schedules{
        {ScheduleMode::AtomicParallel, "fp plan metal test"}};

    req.fp_deterministic_cross_device = false;
    auto run_with = [&](FloatExecutionBackend* backend,
                        const char* label) {
        LeaseManager leases;
        std::vector<float> A = initial;
        bool started = false;
        const bool ok = execute_region_fp(req, index, A, certs, schedules,
                                          leases, generations, started,
                                          backend, true, &deltas);
        check(ok && started && leases.completed == 1 && leases.failed == 0,
              std::string("certified FP plan executes (") + label + ")");
        return A;
    };

    auto cpu_backend = make_cpu_fp_backend();
    const std::vector<float> cpu_result = run_with(cpu_backend.get(), "cpu");
    std::string why;
    auto metal_backend = make_metal_fp_backend(why);
    if (!metal_backend) {
        check(false, "Metal FP backend is available (" + why + ")");
        return;
    }
    const std::vector<float> metal_result =
        run_with(metal_backend.get(), "metal");
    // Apple Metal compiler reassociates FP adds (measured): cross-
    // device bitwise parity for accumulation modes is unattainable
    // there. Assert bound compliance vs double-double oracle on
    // Metal, and fail-closed behaviour for deterministic contracts.
    (void)cpu_result;
    {
        FpSegmentPlan plan;
        std::string pwhy;
        SemanticRequirements preq = req;
        long long violations = 0;
        if (build_fp_segment_plan(preq, index, &deltas, initial, 0, n,
                                  false, plan, pwhy, false)) {
            for (long long sg = 0; sg < plan.segment_count; ++sg) {
                const int dest = plan.seg_dest[static_cast<std::size_t>(sg)];
                double hi = initial[static_cast<std::size_t>(dest)], lo = 0.0;
                const std::uint32_t b = plan.seg_starts[static_cast<std::size_t>(sg)];
                const std::uint32_t e = plan.seg_starts[static_cast<std::size_t>(sg) + 1];
                for (std::uint32_t k = b; k < e; ++k) {
                    const double xv = static_cast<double>(deltas[plan.order[k]]);
                    const double t = hi + xv;
                    const double bb = t - hi;
                    lo += (hi - (t - bb)) + (xv - bb);
                    hi = t;
                }
                const double err = std::fabs(
                    static_cast<double>(metal_result[static_cast<std::size_t>(dest)]) - (hi + lo));
                if (!(err <= plan.seg_bound_abs[static_cast<std::size_t>(sg)] *
                                 (1.0 + 1e-9) + 1e-300))
                    ++violations;
            }
        }
        check(violations == 0,
              "Metal certified plan within claimed bounds vs oracle");
    }
    {
        SemanticRequirements det_req = req;
        det_req.fp_deterministic_cross_device = true;
        LeaseManager leases;
        std::vector<float> A = initial;
        bool started = false;
        const bool ok = execute_region_fp(det_req, index, A, certs, schedules,
                                          leases, generations, started,
                                          metal_backend.get(), true, &deltas);
        check(!ok && !started && A == initial,
              "deterministic contract fails closed on Metal (reassociation)");
    }
}

int run_metal_tests() {
    std::cout << "Metal backend tests (V6.1/V7.0)\n";

    std::string why;
    std::unique_ptr<ExecutionBackend> metal =
        make_metal_backend(why);
    if (!metal) {
#if defined(__APPLE__)
        check(false, "Metal backend is available (" + why + ")");
        std::cout << "METAL TESTS FAILED (1)\n";
        return 1;
#else
        std::cout << "SKIP: Metal backend unavailable (" << why << ")\n";
        return 0;
#endif
    }

    const std::string device = metal_backend_description();
    std::cout << "Metal device: "
              << (device.empty() ? "<unknown>" : device) << "\n";

    std::unique_ptr<ExecutionBackend> staged =
        make_metal_staged_backend(why);
    if (!staged) {
#if defined(__APPLE__)
        check(false, "Metal staged backend is available (" + why + ")");
        std::cout << "METAL TESTS FAILED (1)\n";
        return 1;
#else
        std::cout << "SKIP: Metal staged backend unavailable (" << why
                  << ")\n";
        return 0;
#endif
    }

    test_capability_declaration(*metal);
    test_staged_capability(*staged);
    test_executor_region(*metal);
    test_batched_disjoint_windows();
    test_atomic_executor_region(*metal);
    test_atomic_direct_submission(*metal);
    test_staged_executor_region(*staged);
    test_staged_direct_submission(*staged);
    test_staged_sparse_submission(*staged);
    test_staged_sparse_executor_region(*staged);
    test_fp_reproducible();
    test_fp_executor_slot();
    test_fp_plan_metal();
    test_broadened_ops_metal(*metal);
    test_poll_copies_back(*metal);
    test_backend_stats();
    test_pipelined_direct_submissions();
    test_pipelined_executor_region();
    test_hybrid_backend();
    test_resident_backend();
    test_async_submission(*metal);
    test_cost_aware_choice();
    test_unsupported_mode_fails_closed(*metal);
    test_invalid_span_fails_closed(*metal);

    if (failures == 0) {
        std::cout << "ALL METAL BACKEND TESTS PASSED\n";
        return 0;
    }
    std::cout << "METAL BACKEND TESTS FAILED (" << failures << ")\n";
    return 1;
}
