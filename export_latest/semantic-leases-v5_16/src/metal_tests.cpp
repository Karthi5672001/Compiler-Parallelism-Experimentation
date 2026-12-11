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
    request.index = &index;
    request.output = &output;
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
    request.index = &index;
    request.output = &output;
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
    request.index = &index;
    request.output = &output;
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
    request.index = &index;
    request.output = &output;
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
        request.index = &index;
        request.output = &output;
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
    request.index = &index;
    request.output = &output;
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
        request.index = &index;
        request.output = &output;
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
    // bytes in/out = 80 bytes; two submissions = 160.
    check(queried && stats.submissions == 2 && stats.iterations == 8 &&
              stats.bytes_transferred == 160,
          "backend stats count submissions, iterations, and bytes");
    check(!query_metal_backend_stats(nullptr, stats),
          "stats query rejects a non-Metal backend");
}

void test_unsupported_mode_fails_closed(ExecutionBackend& metal) {
    const std::vector<int> index = {0, 0, 1, 1};
    Data output(index.size(), 0);
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));

    ExecutionRequest request;
    request.requirements = &req;
    request.index = &index;
    request.output = &output;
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
    request.index = &index;
    request.output = &output;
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
    test_poll_copies_back(*metal);
    test_backend_stats();
    test_pipelined_direct_submissions();
    test_pipelined_executor_region();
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
