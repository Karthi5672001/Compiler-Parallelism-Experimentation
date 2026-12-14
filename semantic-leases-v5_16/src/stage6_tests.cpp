// V6.0 backend-independent execution and lease-lifecycle tests.
//
// These tests exercise the execution-side contract:
//   * the CPU and near-memory adapters preserve the old results;
//   * a lease is Submitted while work is in flight, cannot be reused
//     or retired, and is retired only after completion;
//   * a failed asynchronous use is never retried automatically;
//   * a backend whose capability query disagrees with the plan is
//     rejected before any work starts.
//
// The asynchronous backend here is a test double. It performs the
// update on completion to keep the oracle comparison meaningful, but
// it deliberately reports Pending from submit().

#include "semantic_leases.hpp"
#include "semantic_leases_c.h"
#include "test_contract.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace {

using stage_test::make_entry;

int failures = 0;

void check(bool condition, const std::string& label) {
    std::cout << (condition ? "PASS: " : "FAIL: ") << label << "\n";
    if (!condition) ++failures;
}

// Portable environment mutation for tests: POSIX setenv/unsetenv
// are undeclared under MinGW; _putenv_s is the CRT equivalent and
// getenv observes it in-process. Empty value disables the
// dispatch kill switch (dispatcher.cpp checks v[0] != '\0').
void test_setenv(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

void test_unsetenv(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
}

struct Fixture {
    SemanticRequirements req;
    ObjectGenerations generations{1, 1};
    std::vector<int> index;
    Data output;
    V5RunResult pipeline;
};

Fixture make_fixture(const std::vector<int>& index,
                     const std::string& hash = "aabbccdd11223344") {
    Fixture fixture;
    fixture.req = parse_requirements(make_entry(1, hash));
    fixture.index = index;
    fixture.output.assign(index.size(), 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    return fixture;
}

Data sequential_oracle(const Fixture& fixture) {
    Data expected(fixture.index.size(), 0);
    run_sequential(fixture.index, expected, fixture.req.work_scale);
    return expected;
}

bool execute(Fixture& fixture, bool expire_after_use = true,
             const ExecutionBackendSet* backends = nullptr) {
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, expire_after_use, backends);
    return started;
}

// Test double: submission is asynchronous; completion happens in
// wait(). If `fail` is set, the device reports failure and the output
// is left untouched.
class MockAsyncBackend final : public ExecutionBackend {
public:
    MockAsyncBackend(LeaseManager* manager, bool fail = false,
                     int* pending_observations = nullptr)
        : manager_(manager),
          fail_(fail),
          pending_observations_(pending_observations) {}

    const Component& component() const override {
        static const Component cpu = make_cpu_component();
        return cpu;
    }

    bool supports(ScheduleMode mode) const override {
        return mode == ScheduleMode::ConflictFreeParallel ||
               mode == ScheduleMode::AtomicParallel ||
               mode == ScheduleMode::Sequential;
    }

    bool submit(const ExecutionRequest& request, CompletionToken& token,
                std::string&) override {
        ++submit_calls;
        request_ = request;
        token.id = 1;
        token.state = ExecutionCompletion::Pending;
        return true;
    }

    ExecutionCompletion poll(CompletionToken& token,
                             std::string&) override {
        return token.state;
    }

    bool wait(CompletionToken& token, std::string& why) override {
        ++wait_calls;
        if (manager_ && pending_observations_) {
            Lease* lease = manager_->find(1, 0, 0);
            if (lease && lease->state == LeaseState::Submitted &&
                lease->in_flight && lease->active) {
                ++*pending_observations_;
            }
        }
        if (fail_) {
            token.state = ExecutionCompletion::Failed;
            why = "simulated device failure";
            return false;
        }

        const SlIntSpan& index = request_.index;
        SlDataSpan A = request_.output;
        for (long long i = request_.begin; i < request_.end; ++i) {
            A[static_cast<std::size_t>(
                index[static_cast<std::size_t>(i)])] +=
                work(i, request_.requirements->work_scale);
        }
        token.state = ExecutionCompletion::Completed;
        return true;
    }

    int submit_calls = 0;
    int wait_calls = 0;

private:
    LeaseManager* manager_ = nullptr;
    bool fail_ = false;
    int* pending_observations_ = nullptr;
    ExecutionRequest request_;
};

// Test double: claims a component id that does not match the plan.
class WrongComponentBackend final : public ExecutionBackend {
public:
    const Component& component() const override {
        static const Component near_memory = make_near_memory_component();
        return near_memory;
    }
    bool supports(ScheduleMode mode) const override {
        return mode == ScheduleMode::ConflictFreeParallel;
    }
    bool submit(const ExecutionRequest&, CompletionToken& token,
                std::string&) override {
        ++submit_calls;
        token.state = ExecutionCompletion::Completed;
        return true;
    }
    ExecutionCompletion poll(CompletionToken& token,
                             std::string&) override {
        return token.state;
    }
    bool wait(CompletionToken&, std::string&) override { return true; }
    int submit_calls = 0;
};

void test_cpu_backend_preserves_behaviour() {
    Fixture fixture = make_fixture({0, 1, 2, 3});
    const Data expected = sequential_oracle(fixture);

    const bool started = execute(fixture);
    check(started, "CPU adapter executes a conflict-free window");
    check(fixture.output == expected,
          "CPU adapter produces the sequential oracle result");

    const Lease* lease = fixture.pipeline.leases.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Completed,
          "CPU execution records completion");
    check(lease != nullptr && !lease->in_flight && !lease->active &&
              lease->consumed,
          "window lease retired after completion");
    check(fixture.pipeline.leases.submitted == 1 &&
              fixture.pipeline.leases.completed == 1 &&
              fixture.pipeline.leases.failed == 0,
          "CPU lifecycle counters are exact");

    auto cpu = make_cpu_execution_backend();
    auto near_memory = make_near_memory_execution_backend();
    ExecutionBackendSet backends;
    backends.cpu = cpu.get();
    backends.near_memory = near_memory.get();
    backends.sequential = cpu.get();

    check(cpu->component().id == 0 &&
              cpu->supports(ScheduleMode::ConflictFreeParallel) &&
              cpu->supports(ScheduleMode::AtomicParallel) &&
              cpu->supports(ScheduleMode::Sequential) &&
              !cpu->supports(ScheduleMode::NearMemoryStaged),
          "CPU backend capability query");
    check(near_memory->component().id == 1 &&
              near_memory->supports(ScheduleMode::NearMemoryStaged),
          "near-memory backend capability query");

    Fixture explicit_fixture = make_fixture({0, 1, 2, 3});
    const Data explicit_expected = sequential_oracle(explicit_fixture);
    check(execute(explicit_fixture, true, &backends),
          "explicit backend set executes");
    check(explicit_fixture.output == explicit_expected,
          "explicit backend set preserves the result");
}

void test_lease_lifecycle_transitions() {
    const std::string hash = "fedcba9876543210";
    SemanticRequirements req = parse_requirements(make_entry(1, hash));
    const ObjectGenerations generations{1, 1};
    const std::vector<int> index = {0, 1, 2, 3};
    Data output(4, 0);
    Certificate cert = evaluate_window(req, index, 4, 0, 0, 4, generations);
    cert.alias_status = EvidenceStatus::Proved;
    const Component cpu = make_cpu_component();

    LeaseManager manager;
    check(manager.issue(cert, cpu, Permission::ConflictFreeParallel,
                        generations, req, LeaseScope::Window, LeaseCompute,
                        ScheduleMode::ConflictFreeParallel),
          "lifecycle lease issued");
    check(manager.find(1, 0, 0)->state == LeaseState::Issued,
          "lease starts Issued");

    check(manager.submit(1, 0, 0, generations, LeaseCompute, hash),
          "lease submitted");
    const Lease* lease = manager.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Submitted &&
              lease->in_flight,
          "lease enters Submitted/in-flight");
    check(!manager.is_usable(1, 0, 0, generations, LeaseCompute, hash),
          "in-flight lease is not reusable");

    manager.expire_any_component(1, 0);
    lease = manager.find(1, 0, 0);
    check(lease != nullptr && lease->active && lease->in_flight &&
              lease->state == LeaseState::Submitted,
          "expiry cannot retire an in-flight lease");
    check(manager.expired == 0,
          "in-flight expiry does not count as retirement");

    check(!manager.issue(cert, cpu, Permission::ConflictFreeParallel,
                         generations, req, LeaseScope::Window, LeaseCompute,
                         ScheduleMode::ConflictFreeParallel),
          "issue cannot overwrite an in-flight lease");

    check(manager.complete(1, 0, 0, /*retire=*/true),
          "completion accepted");
    lease = manager.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Completed &&
              !lease->in_flight && !lease->active && lease->consumed,
          "completion retires a window lease");
    check(manager.submitted == 1 && manager.completed == 1,
          "submitted/completed counters advance once");
    check(!manager.complete(1, 0, 0, true),
          "double completion rejected");

    Certificate invocation_cert = cert;
    invocation_cert.region_id = 2;
    check(manager.issue(invocation_cert, cpu,
                        Permission::ConflictFreeParallel, generations, req,
                        LeaseScope::Invocation, LeaseCompute,
                        ScheduleMode::ConflictFreeParallel),
          "invocation-scoped lease issued");
    check(manager.submit(2, 0, 0, generations, LeaseCompute, hash),
          "invocation-scoped lease submitted");
    manager.expire_invocation_scoped();
    lease = manager.find(2, 0, 0);
    check(lease != nullptr && lease->active && lease->in_flight &&
              lease->state == LeaseState::Submitted,
          "invocation expiry cannot retire an in-flight lease");
    check(manager.complete(2, 0, 0, /*retire=*/true),
          "invocation-scoped completion accepted");
    lease = manager.find(2, 0, 0);
    check(lease != nullptr && lease->active &&
              lease->state == LeaseState::Completed,
          "invocation-scoped lease survives window retirement");
    manager.expire_invocation_scoped();
    lease = manager.find(2, 0, 0);
    check(lease != nullptr && !lease->active,
          "completed invocation lease expires at invocation end");

    LeaseManager failed;
    check(failed.issue(cert, cpu, Permission::ConflictFreeParallel,
                       generations, req, LeaseScope::Window, LeaseCompute,
                       ScheduleMode::ConflictFreeParallel),
          "failure-test lease issued");
    check(failed.submit(1, 0, 0, generations, LeaseCompute, hash),
          "failure-test lease submitted");
    check(failed.fail(1, 0, 0, "device lost"),
          "failure recorded");
    lease = failed.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Failed &&
              lease->revoked && !lease->active && !lease->in_flight,
          "failure revokes and clears in-flight");
    check(failed.failed == 1 && failed.revoked == 1,
          "failure counters advance");
    check(!failed.complete(1, 0, 0, true),
          "failed use cannot be completed");

    LeaseManager revoked_in_flight;
    check(revoked_in_flight.issue(
              cert, cpu, Permission::ConflictFreeParallel, generations, req,
              LeaseScope::Window, LeaseCompute,
              ScheduleMode::ConflictFreeParallel),
          "revocation-test lease issued");
    check(revoked_in_flight.submit(1, 0, 0, generations, LeaseCompute, hash),
          "revocation-test lease submitted");
    revoked_in_flight.revoke_stale(ObjectGenerations{2, 1});
    lease = revoked_in_flight.find(1, 0, 0);
    check(lease != nullptr && lease->revoked && !lease->active &&
              lease->in_flight,
          "stale in-flight lease is revoked for future use");
    check(revoked_in_flight.complete(1, 0, 0, true),
          "completion is still recorded after revocation");
    lease = revoked_in_flight.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Completed &&
              !lease->in_flight,
          "revoked in-flight lease completes without resurrection");

    LeaseManager reusable;
    check(reusable.issue(cert, cpu, Permission::ConflictFreeParallel,
                         generations, req, LeaseScope::Window, LeaseCompute,
                         ScheduleMode::ConflictFreeParallel),
          "reusable lease issued");
    check(reusable.submit(1, 0, 0, generations, LeaseCompute, hash),
          "reusable lease submitted");
    check(reusable.complete(1, 0, 0, /*retire=*/false),
          "completion without retirement accepted");
    check(reusable.is_usable(1, 0, 0, generations, LeaseCompute, hash),
          "non-retired lease survives for deliberate reuse");
    check(reusable.submit(1, 0, 0, generations, LeaseCompute, hash),
          "reusable lease submitted again");
    check(reusable.find(1, 0, 0)->submissions == 2,
          "repeat submissions are counted");
}

void test_async_completion_gates_retirement() {
    Fixture fixture = make_fixture({0, 1, 2, 3});
    const Data expected = sequential_oracle(fixture);

    int pending_observations = 0;
    MockAsyncBackend backend(&fixture.pipeline.leases, false,
                             &pending_observations);
    ExecutionBackendSet backends;
    backends.cpu = &backend;
    backends.sequential = &backend;

    check(execute(fixture, true, &backends),
          "asynchronous execution starts");
    check(fixture.output == expected,
          "asynchronous completion produces the oracle result");
    check(pending_observations == 1,
          "wait observes an in-flight, still-active lease");
    check(backend.submit_calls == 1 && backend.wait_calls == 1,
          "one submission and one completion barrier");

    const Lease* lease = fixture.pipeline.leases.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Completed &&
              !lease->in_flight && !lease->active,
          "lease retired only after the completion barrier");
    check(fixture.pipeline.leases.submitted == 1 &&
              fixture.pipeline.leases.completed == 1 &&
              fixture.pipeline.leases.failed == 0,
          "async lifecycle counters are exact");
}

void test_async_failure_is_not_retried() {
    Fixture fixture = make_fixture({0, 1, 2, 3});
    const Data expected_zero(fixture.output.size(), 0);

    MockAsyncBackend backend(&fixture.pipeline.leases, true);
    ExecutionBackendSet backends;
    backends.cpu = &backend;
    backends.sequential = &backend;

    check(execute(fixture, true, &backends),
          "failed asynchronous execution reports that work started");
    check(fixture.output == expected_zero,
          "failed submission leaves the output untouched");
    check(backend.submit_calls == 1 && backend.wait_calls == 1,
          "failed asynchronous use is not retried");
    check(fixture.pipeline.leases.failed == 1,
          "failure counter advanced");
    check(fixture.pipeline.leases.submitted == 1 &&
              fixture.pipeline.leases.completed == 0,
          "failed use is not counted as completed");

    const Lease* lease = fixture.pipeline.leases.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Failed &&
              lease->revoked && !lease->active && !lease->in_flight,
          "failure revokes the lease and clears in-flight");
    check(lease != nullptr && lease->submissions == 1,
          "failed lease records exactly one submission");
}

void test_reuse_across_invocations() {
    Fixture fixture = make_fixture({0, 1, 2, 3});
    const Data expected = sequential_oracle(fixture);

    check(execute(fixture, /*expire_after_use=*/false),
          "first invocation executes");
    check(fixture.output == expected, "first invocation correct");

    const Lease* lease = fixture.pipeline.leases.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Completed &&
              lease->active && !lease->in_flight,
          "completed lease remains available when retirement is deferred");

    fixture.output.assign(fixture.output.size(), 0);
    check(execute(fixture, /*expire_after_use=*/false),
          "second invocation reuses the lease");
    check(fixture.output == expected, "second invocation correct");
    check(fixture.pipeline.leases.submitted == 2 &&
              fixture.pipeline.leases.completed == 2,
          "lease reuse advances lifecycle counters");
}

void test_atomic_and_near_memory_adapters() {
    const std::vector<int> colliding = {0, 0, 1, 1, 2, 2, 3, 3};

    Fixture atomic = make_fixture(colliding);
    atomic.req.use_near_memory_model = false;
    atomic.pipeline = run_v5_pipeline(atomic.req, atomic.index, atomic.output,
                                      atomic.generations, CostModel{});
    const Data atomic_expected = sequential_oracle(atomic);
    const bool all_atomic = !atomic.pipeline.schedules.empty() &&
        std::all_of(atomic.pipeline.schedules.begin(),
                    atomic.pipeline.schedules.end(),
                    [](const ScheduleDecision& d) {
                        return d.mode == ScheduleMode::AtomicParallel;
                    });
    check(all_atomic,
          "atomic schedule selected for every colliding window");
    check(execute(atomic), "atomic adapter executes");
    check(atomic.output == atomic_expected,
          "atomic adapter preserves the oracle result");
    bool atomic_leases_completed = true;
    for (std::size_t w = 0; w < atomic.pipeline.certs.size(); ++w) {
        const Lease* lease =
            atomic.pipeline.leases.find(1, static_cast<int>(w), 0);
        if (!lease || lease->state != LeaseState::Completed) {
            atomic_leases_completed = false;
        }
    }
    check(atomic_leases_completed,
          "every atomic lease completes through the adapter");

    Fixture near = make_fixture(colliding);
    near.req.use_near_memory_model = true;
    near.req.near_memory_policy =
        SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible;
    near.pipeline = run_v5_pipeline(near.req, near.index, near.output,
                                    near.generations, CostModel{});
    const Data near_expected = sequential_oracle(near);
    const bool all_near = !near.pipeline.schedules.empty() &&
        std::all_of(near.pipeline.schedules.begin(),
                    near.pipeline.schedules.end(),
                    [](const ScheduleDecision& d) {
                        return d.mode == ScheduleMode::NearMemoryStaged;
                    });
    check(all_near,
          "near-memory schedule selected for every eligible window");
    check(execute(near), "near-memory adapter executes");
    check(near.output == near_expected,
          "near-memory adapter preserves the oracle result");
    bool near_leases_completed = true;
    for (std::size_t w = 0; w < near.pipeline.certs.size(); ++w) {
        const Lease* lease =
            near.pipeline.leases.find(1, static_cast<int>(w), 1);
        if (!lease || lease->state != LeaseState::Completed) {
            near_leases_completed = false;
        }
    }
    check(near_leases_completed,
          "every near-memory lease completes on component 1");
}

void test_capability_mismatch_fails_closed() {
    Fixture fixture = make_fixture({0, 1, 2, 3});
    const Data expected_zero(fixture.output.size(), 0);

    WrongComponentBackend backend;
    ExecutionBackendSet backends;
    backends.cpu = &backend;
    backends.sequential = &backend;

    check(!execute(fixture, true, &backends),
          "backend/plan component mismatch starts no work");
    check(fixture.output == expected_zero,
          "capability mismatch leaves the output untouched");
    check(backend.submit_calls == 0,
          "capability mismatch reaches no backend submission");
    check(fixture.pipeline.leases.submitted == 0,
          "capability mismatch submits no lease");
}

void test_broadened_ops() {
    auto base_req = []() {
        SemanticRequirements req =
            parse_requirements(make_entry(1, "0011223344556677"));
        req.window_size = 1024;
        return req;
    };
    auto dup_index = [](int n) {
        std::vector<int> index(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) index[static_cast<std::size_t>(i)] = i % 512;
        return index;
    };
    auto run_case = [&](Fixture& fixture, const Data* deltas,
                        const unsigned char* predicate,
                        const Data& expected, const std::string& label) {
        bool started = false;
        execute_region_v5(fixture.req, fixture.index, fixture.output,
                          fixture.pipeline.certs, fixture.pipeline.schedules,
                          fixture.pipeline.leases, fixture.generations,
                          started, nullptr, nullptr, true, nullptr, nullptr,
                          nullptr, deltas, predicate);
        check(started && fixture.output == expected, label);
    };

    // Subtraction with constant delta.
    {
        Fixture f;
        f.req = base_req();
        f.req.reduction_op = SemanticRequirements::ReductionOp::Sub;
        f.req.delta_kind = SemanticRequirements::DeltaKind::Constant;
        f.req.delta_constant = 1;
        f.index = dup_index(8192);
        f.output.assign(8192, 100);
        f.pipeline = run_v5_pipeline(f.req, f.index, f.output,
                                     f.generations, CostModel{});
        Data expected(8192, 100);
        for (int d = 0; d < 512; ++d) expected[static_cast<std::size_t>(d)] -= 16;
        run_case(f, nullptr, nullptr, expected, "broadened: subtract constant");
    }
    // XOR with array delta.
    {
        Fixture f;
        f.req = base_req();
        f.req.reduction_op = SemanticRequirements::ReductionOp::Xor;
        f.req.delta_kind = SemanticRequirements::DeltaKind::Array;
        f.index = dup_index(8192);
        f.output.assign(8192, 0);
        Data deltas(f.index.size());
        for (std::size_t i = 0; i < deltas.size(); ++i) deltas[i] = i % 7;
        f.pipeline = run_v5_pipeline(f.req, f.index, f.output,
                                     f.generations, CostModel{});
        Data expected(8192, 0);
        for (std::size_t i = 0; i < f.index.size(); ++i) {
            expected[static_cast<std::size_t>(f.index[i])] ^= deltas[i];
        }
        run_case(f, &deltas, nullptr, expected, "broadened: xor array delta");
    }
    // Min with work delta over a nonzero initial output.
    {
        Fixture f;
        f.req = base_req();
        f.req.reduction_op = SemanticRequirements::ReductionOp::Min;
        f.index = dup_index(8192);
        f.output.assign(8192, 500);
        f.pipeline = run_v5_pipeline(f.req, f.index, f.output,
                                     f.generations, CostModel{});
        Data expected(8192, 500);
        for (std::size_t i = 0; i < f.index.size(); ++i) {
            auto& slot = expected[static_cast<std::size_t>(f.index[i])];
            slot = std::min(slot, work(static_cast<long long>(i),
                                       f.req.work_scale));
        }
        run_case(f, nullptr, nullptr, expected, "broadened: min work delta");
    }
    // Masked addition: every third iteration skipped.
    {
        Fixture f;
        f.req = base_req();
        f.req.masked = true;
        f.index = dup_index(8192);
        f.output.assign(8192, 0);
        std::vector<unsigned char> predicate(f.index.size(), 1);
        for (std::size_t i = 0; i < predicate.size(); i += 3) predicate[i] = 0;
        f.pipeline = run_v5_pipeline(f.req, f.index, f.output,
                                     f.generations, CostModel{});
        Data expected(8192, 0);
        for (std::size_t i = 0; i < f.index.size(); ++i) {
            if (!predicate[i]) continue;
            expected[static_cast<std::size_t>(f.index[i])] +=
                work(static_cast<long long>(i), f.req.work_scale);
        }
        run_case(f, nullptr, predicate.data(), expected,
                 "broadened: masked addition");
    }
    // Saturating 32-bit constant addition (duplicates -> sequential).
    {
        Fixture f;
        f.req = base_req();
        f.req.value_width_bits = 32;
        f.req.saturating = true;
        f.req.delta_kind = SemanticRequirements::DeltaKind::Constant;
        f.req.delta_constant = 1;
        f.index = dup_index(8192);
        f.output.assign(8192, 0xFFFFFFF0ULL);
        f.pipeline = run_v5_pipeline(f.req, f.index, f.output,
                                     f.generations, CostModel{});
        Data expected(8192, 0xFFFFFFF0ULL);
        for (int d = 0; d < 512; ++d) {
            expected[static_cast<std::size_t>(d)] = 0xFFFFFFFFULL;
        }
        run_case(f, nullptr, nullptr, expected,
                 "broadened: saturating 32-bit addition");
    }
    // Row-vector updates: row_width=2, constant delta per lane.
    {
        Fixture f;
        f.req = base_req();
        f.req.row_width = 2;
        f.req.delta_kind = SemanticRequirements::DeltaKind::Constant;
        f.req.delta_constant = 3;
        f.index.resize(8192);
        for (int i = 0; i < 8192; ++i) {
            f.index[static_cast<std::size_t>(i)] = i % 256;
        }
        f.output.assign(512, 10);
        f.pipeline = run_v5_pipeline(f.req, f.index, f.output,
                                     f.generations, CostModel{});
        Data expected(512, 10);
        for (int i = 0; i < 8192; ++i) {
            const std::size_t row = static_cast<std::size_t>(f.index[static_cast<std::size_t>(i)]);
            expected[row * 2] += 3;
            expected[row * 2 + 1] += 3;
        }
        run_case(f, nullptr, nullptr, expected, "broadened: row-vector updates");
    }
}

// Recording wrapper: captures the action bits the executor passes down.
class RecordingBackend final : public ExecutionBackend {
public:
    explicit RecordingBackend(std::unique_ptr<ExecutionBackend> inner)
        : inner_(std::move(inner)) {}
    const Component& component() const override { return inner_->component(); }
    bool supports(ScheduleMode mode) const override {
        return inner_->supports(mode);
    }
    bool submit(const ExecutionRequest& request, CompletionToken& token,
                std::string& why) override {
        last_actions = request.actions;
        modes_seen.push_back(request.mode);
        ++submit_calls;
        return inner_->submit(request, token, why);
    }
    ExecutionCompletion poll(CompletionToken& token,
                             std::string& why) override {
        return inner_->poll(token, why);
    }
    bool wait(CompletionToken& token, std::string& why) override {
        return inner_->wait(token, why);
    }
    unsigned last_actions = 0;
    int submit_calls = 0;
    std::vector<ScheduleMode> modes_seen;
private:
    std::unique_ptr<ExecutionBackend> inner_;
};

// Sleepy wrapper: delays wait() so lease deadlines trip between windows.
class SleepyBackend final : public ExecutionBackend {
public:
    explicit SleepyBackend(std::unique_ptr<ExecutionBackend> inner)
        : inner_(std::move(inner)) {}
    const Component& component() const override { return inner_->component(); }
    bool supports(ScheduleMode mode) const override {
        return inner_->supports(mode);
    }
    bool submit(const ExecutionRequest& request, CompletionToken& token,
                std::string& why) override {
        return inner_->submit(request, token, why);
    }
    ExecutionCompletion poll(CompletionToken& token,
                             std::string& why) override {
        return inner_->poll(token, why);
    }
    bool wait(CompletionToken& token, std::string& why) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        return inner_->wait(token, why);
    }
private:
    std::unique_ptr<ExecutionBackend> inner_;
};

void test_backend_action_hints() {
    // Prefetch hint reaches the backend as an action bit (CPU path).
    {
        Fixture fixture = make_fixture({0, 1, 2, 3});
        fixture.req.prefetch_hint = true;
        // Rebuild the pipeline under the hinted requirements.
        fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                           fixture.output,
                                           fixture.generations, CostModel{});
        RecordingBackend recording(make_cpu_execution_backend());
        ExecutionBackendSet backends;
        backends.cpu = &recording;
        backends.sequential = &recording;
        bool started = false;
        execute_region_v5(fixture.req, fixture.index, fixture.output,
                          fixture.pipeline.certs, fixture.pipeline.schedules,
                          fixture.pipeline.leases, fixture.generations,
                          started, nullptr, nullptr, true, &backends);
        check(started && recording.submit_calls >= 1 &&
                  (recording.last_actions & LeasePrefetch) != 0,
              "prefetch hint reaches the backend as an action");
    }
    // OwnObject hint reaches the near-memory backend as an action.
    {
        std::vector<int> index(8192);
        for (int i = 0; i < 8192; ++i) {
            index[static_cast<std::size_t>(i)] = i % 512;
        }
        Fixture fixture;
        fixture.req = parse_requirements(make_entry(1, "0011223344556677"));
        fixture.req.window_size = 1024;
        fixture.req.own_object_hint = true;
        fixture.req.near_memory_policy =
            SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible;
        fixture.index = index;
        fixture.output.assign(index.size(), 0);
        fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                           fixture.output,
                                           fixture.generations, CostModel{});
        RecordingBackend recording(make_near_memory_execution_backend());
        ExecutionBackendSet backends;
        backends.near_memory = &recording;
        bool started = false;
        execute_region_v5(fixture.req, fixture.index, fixture.output,
                          fixture.pipeline.certs, fixture.pipeline.schedules,
                          fixture.pipeline.leases, fixture.generations,
                          started, nullptr, nullptr, true, &backends);
        check(started && recording.submit_calls >= 1 &&
                  (recording.last_actions & LeaseOwnObject) != 0,
              "own-object hint reaches the backend as an action");
    }
}

void test_lease_deadline() {
    std::vector<int> index(8192);
    for (int i = 0; i < 8192; ++i) index[static_cast<std::size_t>(i)] = i % 512;
    Fixture fixture = make_fixture(index);
    fixture.req.use_near_memory_model = false;
    fixture.req.window_size = 1024;
    // Deadline margins (flake hardening): 1ms tripped before the
    // first submit under CI load. With 8 windows x 3ms sleepy
    // waits and a 10ms deadline, the first submit has ~100x the
    // previous headroom while completion still stops early.
    fixture.req.lease_deadline_ms = 10;
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    SleepyBackend slow(
        std::unique_ptr<ExecutionBackend>(new MockAsyncBackend(
            &fixture.pipeline.leases, false)));
    ExecutionBackendSet mock_backends;
    mock_backends.cpu = &slow;
    mock_backends.sequential = &slow;
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, true, &mock_backends);
    const Data expected = sequential_oracle(fixture);
    check(started, "deadline run starts before the deadline trips");
    check(fixture.output != expected,
          "deadline stops execution before all windows complete");
    check(fixture.pipeline.leases.completed <
              static_cast<long long>(fixture.pipeline.certs.size()),
          "deadline leaves later window leases incomplete");
}

void test_lease_cancel() {
    Fixture fixture = make_fixture({0, 1, 2, 3});
    Lease* lease = fixture.pipeline.leases.find(1, 0, 0);
    check(lease != nullptr && lease->state == LeaseState::Issued,
          "cancel test lease starts Issued");
    check(fixture.pipeline.leases.cancel(1, 0, 0, "operator cancel"),
          "Issued lease can be cancelled");
    const bool started = execute(fixture);
    check(!started &&
              fixture.output == Data(fixture.index.size(), 0),
          "cancelled lease blocks execution fail-closed");

    Fixture second = make_fixture({0, 1, 2, 3});
    check(second.pipeline.leases.submit(1, 0, 0, second.generations),
          "lease submits for cancel test");
    check(!second.pipeline.leases.cancel(1, 0, 0),
          "in-flight lease cannot be cancelled");
    check(second.pipeline.leases.fail(1, 0, 0, "test cleanup"),
          "in-flight lease fails terminally after refused cancel");
}

void test_online_recalibration() {
    Fixture fixture = make_fixture({0, 1, 2, 3});
    SleepyBackend slow(std::unique_ptr<ExecutionBackend>(
        new MockAsyncBackend(&fixture.pipeline.leases, false)));
    ExecutionBackendSet backends;
    backends.conflict_free = &slow;
    backends.online_recalibration = true;
    CostModel model;
    // Cheap-Metal model so the accelerator slot is chosen; the
    // mock's 3 ms waits then drag the adapted estimate far upward.
    model.metal_launch_overhead_ns = 0.0;
    model.metal_ns_per_iter = 0.001;
    model.metal_transfer_ns_per_byte = 0.0;
    const double initial_ns = model.metal_ns_per_iter;
    AcceleratorStats stats;
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, true, &backends, &model, &stats);
    check(started && stats.recalibration_samples >= 1 &&
              stats.adapted_metal_ns_per_iter > 1000.0 * initial_ns,
          "online recalibration adapts Metal estimate from measured waits");
}

void test_speculative_segments() {
    // Mostly-distinct window with one late duplicate: schedules
    // Sequential (conflict_free=required), speculation should try
    // conflict-free, roll back, and still produce the oracle.
    std::vector<int> index(8192);
    for (int i = 0; i < 8192; ++i) index[static_cast<std::size_t>(i)] = i;
    index[8000] = index[7999];
    Fixture fixture;
    fixture.req = parse_requirements(make_entry(1, "0011223344556677"));
    fixture.req.window_size = 8192;
    fixture.req.max_inspected_elements = 8192;
    fixture.req.conflict_free = "required";
    fixture.index = index;
    fixture.output.assign(index.size(), 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    const Data expected = sequential_oracle(fixture);
    RecordingBackend recording(make_cpu_execution_backend());
    ExecutionBackendSet backends;
    backends.cpu = &recording;
    backends.sequential = &recording;
    backends.speculative_segments = true;
    AcceleratorStats stats;
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, true, &backends, nullptr, &stats);
    check(started && fixture.output == expected,
          "speculative segment rollback produces the sequential result");
    check(stats.speculative_segments >= 1 &&
              stats.speculative_rollbacks >= 1,
          "speculation attempted segments and rolled back the duplicate");
    bool saw_cf = false, saw_seq_after = false;
    for (std::size_t i = 0; i < recording.modes_seen.size(); ++i) {
        if (recording.modes_seen[i] ==
            ScheduleMode::ConflictFreeParallel) {
            saw_cf = true;
        } else if (saw_cf && recording.modes_seen[i] ==
                                 ScheduleMode::Sequential) {
            saw_seq_after = true;
        }
    }
    check(saw_cf && saw_seq_after,
          "speculative CF attempt is followed by sequential re-execution");
}

// Focus-6 substrate (Plan N): write-coverage evidence from the
// existing fused scan; validator re-derives independently.
void test_write_coverage() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.window_size = 64;
    req.max_inspected_elements = 4096;
    req.max_certificate_bytes = 1 << 20;
    const ObjectGenerations generations{1, 1};

    // Full coverage: every position in span [2,6] written.
    const std::vector<int> full = {2, 3, 4, 5, 6, 3, 4};
    const Certificate c_full = evaluate_window(req, full, 16, 0, 0,
                                               static_cast<long long>(full.size()),
                                               generations);
    check(c_full.coverage_status == EvidenceStatus::Proved &&
              c_full.covered_elements == 5,
          "write coverage proved on full span");
    std::string why;
    check(validate_certificate(c_full, req, full, 16, generations, why),
          "proved coverage certificate validates");

    // One hole (5 missing) -> Disproved, still valid certificate.
    const std::vector<int> hole = {2, 3, 4, 6, 3};
    const Certificate c_hole = evaluate_window(req, hole, 16, 0, 0,
                                               static_cast<long long>(hole.size()),
                                               generations);
    check(c_hole.coverage_status == EvidenceStatus::Disproved &&
              c_hole.covered_elements == 4,
          "write coverage disproved on span hole");
    check(validate_certificate(c_hole, req, hole, 16, generations, why),
          "disproved coverage certificate validates");

    // Forged Proved on a holed stream must be rejected.
    Certificate forged = c_hole;
    forged.coverage_status = EvidenceStatus::Proved;
    forged.covered_elements = 5;
    forged.claims.push_back("write_coverage_proved");
    forged.certificate_bytes = measure_certificate_bytes(forged);
    check(!validate_certificate(forged, req, hole, 16, generations, why),
          "forged coverage claim rejected");

    // Sector granularity: dests {0,4} cover both 4-element sectors
    // of span [0,4] while leaving most elements unwritten.
    const std::vector<int> sect = {0, 4, 0, 4};
    const Certificate c_sect = evaluate_window(req, sect, 16, 0, 0,
                                               static_cast<long long>(sect.size()),
                                               generations);
    check(c_sect.sector_status == EvidenceStatus::Proved &&
              c_sect.covered_sectors == 2 && c_sect.total_sectors == 2 &&
              c_sect.coverage_status == EvidenceStatus::Disproved,
          "sector coverage proved while element coverage disproved");
    check(validate_certificate(c_sect, req, sect, 16, generations, why),
          "sector coverage certificate validates");
    Certificate forged_sect = c_sect;
    forged_sect.covered_sectors = 1;
    forged_sect.certificate_bytes = measure_certificate_bytes(forged_sect);
    check(!validate_certificate(forged_sect, req, sect, 16, generations, why),
          "forged sector coverage rejected");
}

// Plan D Phase 1: segment-plan bound soundness vs a double-double
// oracle over seeded randomized configurations. The claimed bound
// must never be violated by the selected mode's true result.
void test_fp_segment_bounds() {
    struct Lcg {
        std::uint64_t s;
        explicit Lcg(std::uint64_t seed) : s(seed | 1) {}
        std::uint32_t next() {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<std::uint32_t>(s >> 32);
        }
        double uni() { return next() / 4294967296.0; }
    };
    // Double-double exact sum of fp32 operands (TwoSum chain).
    auto dd_exact = [](const std::vector<float>& vals, double x0) {
        double hi = x0, lo = 0.0;
        for (float fv : vals) {
            const double x = static_cast<double>(fv);
            const double s = hi + x;
            const double bb = s - hi;
            lo += (hi - (s - bb)) + (x - bb);
            hi = s;
        }
        return hi + lo;
    };
    auto mode_result = [](FpMode mode, const std::vector<float>& vals,
                          float x0) {
        if (mode == FpMode::Sequential || mode == FpMode::Tree) {
            // Tree mirror: pairwise rounds (matches executor kernel).
            std::vector<float> w = vals;
            for (std::size_t off = 1; off < w.size(); off <<= 1)
                for (std::size_t p = 0; p + off < w.size(); p += 2 * off)
                    w[p] += w[p + off];
            double t = w.empty() ? 0.0 : static_cast<double>(w[0]);
            if (mode == FpMode::Sequential) {
                t = 0.0;
                for (float v : vals) t = static_cast<double>(
                    static_cast<float>(t + v));  // accumulate in fp32
                return static_cast<double>(x0) + t;
            }
            return static_cast<double>(static_cast<float>(
                static_cast<double>(x0) +
                static_cast<double>(static_cast<float>(t))));
        }
        if (mode == FpMode::Partial4) {
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (std::size_t k = 0; k < vals.size(); k += 4) {
                a0 += vals[k];
                if (k + 1 < vals.size()) a1 += vals[k + 1];
                if (k + 2 < vals.size()) a2 += vals[k + 2];
                if (k + 3 < vals.size()) a3 += vals[k + 3];
            }
            return static_cast<double>(x0 + ((a0 + a1) + (a2 + a3)));
        }
        if (mode == FpMode::Neumaier) {
            float s = 0, c = 0;
            for (float v : vals) {
                const float t = s + v;
                if (std::fabs(s) >= std::fabs(v)) c += (s - t) + v;
                else c += (v - t) + s;
                s = t;
            }
            return static_cast<double>(x0 + (s + c));
        }
        // Fp64Accum
        double t = 0;
        for (float v : vals) t += static_cast<double>(v);
        return static_cast<double>(static_cast<float>(
            static_cast<double>(x0) + t));
    };

    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.fp_error_tolerance_rel = 1e-4;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.work_scale = 1;

    Lcg rng(0xC0FFEE);
    long long configs = 0;
    long long violations = 0;
    long long promoted = 0;
    int campaign = 400;
    if (const char* env = std::getenv("SEG_CERT_CAMPAIGN"))
        campaign = std::max(1, std::atoi(env));
    for (int cfg = 0; cfg < campaign; ++cfg) {
        const long long N = 64 + static_cast<long long>(rng.uni() * 2048);
        const long long span = 1 + static_cast<long long>(rng.uni() * 64);
        const int spread = static_cast<int>(rng.uni() * 41) - 20;
        std::vector<int> index(static_cast<std::size_t>(N));
        std::vector<float> deltas(static_cast<std::size_t>(N));
        for (long long i = 0; i < N; ++i) {
            index[static_cast<std::size_t>(i)] =
                static_cast<int>(rng.next() %
                                 static_cast<std::uint32_t>(span));
            const double e = (static_cast<int>(rng.next() % 5) - 2) *
                             static_cast<double>(spread);
            const double sign = rng.uni() < 0.5 ? -1.0 : 1.0;
            deltas[static_cast<std::size_t>(i)] = static_cast<float>(
                sign * std::pow(2.0, e) * (0.5 + rng.uni()));
        }
        std::vector<float> initial(static_cast<std::size_t>(span));
        for (auto& v : initial)
            v = static_cast<float>((rng.uni() - 0.5) * 2000.0);

        FpSegmentPlan plan;
        std::string why;
        if (!build_fp_segment_plan(req, index, &deltas, initial, 0, N,
                                   true, plan, why)) {
            continue;  // fail-closed is acceptable outcome here
        }
        ++configs;
        promoted += plan.promoted_iterations;
        for (long long s = 0; s < plan.segment_count; ++s) {
            const std::uint32_t b = plan.seg_starts[static_cast<std::size_t>(s)];
            const std::uint32_t e = plan.seg_starts[static_cast<std::size_t>(s) + 1];
            const int dest = plan.seg_dest[static_cast<std::size_t>(s)];
            std::vector<float> vals;
            for (std::uint32_t k = b; k < e; ++k)
                vals.push_back(deltas[plan.order[k]]);
            const double exact =
                dd_exact(vals, initial[static_cast<std::size_t>(dest)]);
            const double got = mode_result(
                plan.seg_mode[static_cast<std::size_t>(s)], vals,
                initial[static_cast<std::size_t>(dest)]);
            const double err = std::fabs(got - exact);
            const double bound = plan.seg_bound_abs[static_cast<std::size_t>(s)];
            if (!(err <= bound * (1.0 + 1e-9) + 1e-300)) ++violations;
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "FP segment bounds never violated (%lld configs, %lld promoted iters)",
                  configs, promoted);
    check(violations == 0 && configs >= 50 && configs >= campaign / 2, buf);

    // Legacy tolerances => uncertified mirror, still builds.
    SemanticRequirements legacy = req;
    legacy.fp_error_tolerance_rel = 0.0;
    legacy.fp_error_tolerance_abs_ulps = 0.0;
    FpSegmentPlan lp;
    std::string why;
    const std::vector<int> idx2 = {0, 0, 1};
    const std::vector<float> init2 = {1.0f, 2.0f};
    check(build_fp_segment_plan(legacy, idx2, nullptr, init2, 0, 3, true,
                                lp, why) &&
              !lp.certified && lp.segment_count == 2,
          "legacy zero tolerances mirror to uncertified tree plan");
}

// Plan D Phase 2: CPU backend executes a certified segment plan;
// results stay within claimed bounds vs the double-double oracle.
// Null plan keeps the legacy tree bitwise (vs run_cpu_fp_reproducible).
void test_fp_plan_executor() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.fp_error_tolerance_rel = 1e-4;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.work_scale = 1;

    std::uint64_t rs = 0xBADA55ULL;
    auto next_u32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    const long long N = 5000;
    const long long span = 97;
    std::vector<int> index(static_cast<std::size_t>(N));
    std::vector<float> deltas(static_cast<std::size_t>(N));
    for (long long i = 0; i < N; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>(next_u32() % static_cast<std::uint32_t>(span));
        const double e = static_cast<int>(next_u32() % 13) - 6;
        deltas[static_cast<std::size_t>(i)] = static_cast<float>(
            (next_u32() & 1 ? -1.0 : 1.0) * std::pow(2.0, e) *
            (0.5 + (next_u32() / 4294967296.0)));
    }
    std::vector<float> initial(static_cast<std::size_t>(span));
    for (auto& v : initial)
        v = static_cast<float>((next_u32() / 4294967296.0 - 0.5) * 4000.0);

    FpSegmentPlan plan;
    std::string why;
    const bool built = build_fp_segment_plan(req, index, &deltas, initial,
                                             0, N, true, plan, why);
    check(built && plan.certified, "segment plan builds for executor test");

    auto backend = make_cpu_fp_backend();
    FpExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.deltas = &deltas;
    request.plan = &plan;
    request.begin = 0;
    request.end = N;
    std::vector<float> A = initial;
    request.output = {A.data(), A.size()};
    CompletionToken token;
    const bool ok = backend->submit_fp(request, token, why) &&
                    backend->wait_fp(token, why);
    check(ok, "CPU FP backend executes certified plan");

    // Oracle: double-double exact per destination, bound check.
    long long violations = 0;
    for (long long s = 0; s < plan.segment_count; ++s) {
        const int dest = plan.seg_dest[static_cast<std::size_t>(s)];
        double hi = initial[static_cast<std::size_t>(dest)], lo = 0.0;
        const std::uint32_t b = plan.seg_starts[static_cast<std::size_t>(s)];
        const std::uint32_t e = plan.seg_starts[static_cast<std::size_t>(s) + 1];
        for (std::uint32_t k = b; k < e; ++k) {
            const double x = static_cast<double>(
                deltas[plan.order[k]]);
            const double t = hi + x;
            const double bb = t - hi;
            lo += (hi - (t - bb)) + (x - bb);
            hi = t;
        }
        const double exact = hi + lo;
        const double err = std::fabs(
            static_cast<double>(A[static_cast<std::size_t>(dest)]) - exact);
        if (!(err <= plan.seg_bound_abs[static_cast<std::size_t>(s)] *
                         (1.0 + 1e-9) + 1e-300))
            ++violations;
    }
    check(violations == 0, "planned CPU execution within claimed bounds");

    // Legacy null-plan path unchanged (bitwise vs free function).
    std::vector<float> expected, got = initial;
    std::string why2;
    check(run_cpu_fp_reproducible(index, initial, expected, 1, why2),
          "legacy CPU FP oracle computes");
    FpExecutionRequest legacy_req;
    legacy_req.requirements = &req;
    legacy_req.index = {index.data(), index.size()};
    legacy_req.output = {got.data(), got.size()};
    legacy_req.begin = 0;
    legacy_req.end = N;
    CompletionToken token2;
    check(backend->submit_fp(legacy_req, token2, why2) &&
              backend->wait_fp(token2, why2) &&
              got.size() == expected.size() &&
              std::memcmp(got.data(), expected.data(),
                          got.size() * sizeof(float)) == 0,
          "null-plan CPU FP execution matches legacy tree bitwise");
}

// Plan B Phase 1: wavefront distance evidence + permission.
void test_wavefront_evidence() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.window_size = 64;
    req.max_inspected_elements = 4096;
    req.max_certificate_bytes = 1 << 20;
    req.wavefront_requested = true;
    req.wavefront_width = 4;
    const ObjectGenerations generations{1, 1};

    // Flattened 4x4 grid written column-wise: dest = col repeats
    // across rows (levels), never within a level.
    std::vector<int> idx(16);
    for (int i = 0; i < 16; ++i) idx[static_cast<std::size_t>(i)] = i % 4;
    const Certificate c = evaluate_wavefront_window(req, idx, 4, 0, 0, 16,
                                                    generations);
    check(c.distance_status == EvidenceStatus::Proved &&
              c.level_count == 7 && c.max_level_width == 4,
          "wavefront distance proved on column stream");
    std::string why;
    check(validate_certificate(c, req, idx, 4, generations, why),
          "wavefront certificate validates");
    check(determine_permission(c, req) ==
              Permission::WavefrontParallel,
          "wavefront permission granted on proved distance");

    std::vector<int> bad(16);
    for (int i = 0; i < 16; ++i)
        bad[static_cast<std::size_t>(i)] = ((i / 4) + (i % 4)) % 2;
    const Certificate cb = evaluate_wavefront_window(req, bad, 4, 0, 0, 16,
                                                     generations);
    check(cb.distance_status == EvidenceStatus::Disproved &&
              determine_permission(cb, req) !=
                  Permission::WavefrontParallel,
          "wavefront distance disproved on intra-level duplicate");

    Certificate forged = c;
    forged.level_count = 99;
    forged.certificate_bytes = measure_certificate_bytes(forged);
    check(!validate_certificate(forged, req, idx, 4, generations, why),
          "forged wavefront level count rejected");
}

// Plan D Phase 3: executor preflight certification (fail-closed
// before any lease) and certified execution through leases.
void test_fp_executor_preflight() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.fp_error_tolerance_rel = 1e-4;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.work_scale = 1;
    const ObjectGenerations generations{1, 1};

    const long long n = 2000;
    std::vector<int> index(static_cast<std::size_t>(n));
    std::vector<float> deltas(static_cast<std::size_t>(n));
    std::uint64_t rs = 12345;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    for (long long i = 0; i < n; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>(nu32() % 32);
        deltas[static_cast<std::size_t>(i)] =
            static_cast<float>((nu32() / 4294967296.0 - 0.5) * 10.0);
    }
    std::vector<float> initial(32, 100.0f);
    req.window_size = static_cast<int>(n);
    req.max_inspected_elements = n;
    req.max_certificate_bytes = 1 << 20;
    std::vector<Certificate> certs{
        evaluate_window(req, index, initial.size(), 0, 0, n, generations)};
    std::vector<ScheduleDecision> schedules{
        {ScheduleMode::AtomicParallel, "fp preflight test"}};

    auto backend = make_cpu_fp_backend();
    {
        LeaseManager leases;
        std::vector<float> A = initial;
        bool started = false;
        const bool ok = execute_region_fp(req, index, A, certs, schedules,
                                          leases, generations, started,
                                          backend.get(), true, &deltas);
        check(ok && started && leases.submitted == 1 &&
                  leases.completed == 1 && leases.failed == 0,
              "certified FP execution through executor completes leases");
    }
    {
        SemanticRequirements hard = req;
        hard.fp_error_tolerance_rel = 0.0;
        hard.fp_error_tolerance_abs_ulps = 0.001;
        LeaseManager leases;
        std::vector<float> A = initial;
        bool started = false;
        const bool ok = execute_region_fp(hard, index, A, certs, schedules,
                                          leases, generations, started,
                                          backend.get(), true, &deltas);
        check(!ok && !started && A == initial,
              "unmeetable FP tolerance fails closed before any work");
    }
}

// Plan J Phase 2: memory-class disposition verification.

// Cache-hit parity regression (PIC F3 finding): FP-relaxed plans
// fail CPU-component eligibility on lease re-issue; the hit path
// must fall back like the miss path, not reject the region.
void test_pipeline_cache_fp_hit() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.fp_error_tolerance_rel = 1e-4;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.window_size = 256;
    req.max_inspected_elements = 4096;
    req.max_certificate_bytes = 1 << 20;
    const ObjectGenerations generations{1, 1};
    const std::vector<int> index = generate_workload(1024, 256, "mixed");
    Data A(index.size(), 0);
    RegionCache cache;
    const CostModel model;
    V5RunResult first =
        run_v5_pipeline_cached(req, index, A, generations, cache, model);
    check(!first.rejected_region && cache.misses == 1,
          "fp cache first run misses cleanly");
    V5RunResult second =
        run_v5_pipeline_cached(req, index, A, generations, cache, model);
    check(!second.rejected_region && cache.hits == 1,
          "fp cache hit does not reject region");
}

void test_memory_classes_verification() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.window_size = 4;
    req.max_inspected_elements = 4096;
    req.max_certificate_bytes = 1 << 20;
    req.memory_classes = {
        {"idx", "read_only_shared", -1, -1},
        {"A", "streaming", -1, -1},
        {"A", "producer_consumer", 0, 1},
    };
    const ObjectGenerations generations{1, 1};
    std::vector<int> index = {0, 1, 2, 3, 0, 1, 2, 3};
    Data A(4, 0);
    const auto certs = evaluate_region(req, index, A, generations);
    check(certs.size() == 2, "memory-class region has two windows");
    std::string why;
    bool all_valid = true;
    for (const auto& c : certs)
        all_valid &= validate_certificate(c, req, index, A.size(),
                                          generations, why, &A);
    check(all_valid, "memory-class certificates validate (" + why + ")");
    const std::string& w0 = certs[0].memory_summary;
    const std::string& w1 = certs[1].memory_summary;
    check(w0.find("idx:read_only_shared=proved") != std::string::npos &&
              w0.find("A:streaming=advisory") != std::string::npos &&
              w0.find("A:producer_consumer=pending") != std::string::npos,
          "window0 dispositions: read-only proved, handoff pending");
    check(w1.find("A:producer_consumer=proved") != std::string::npos,
          "window1 handoff proved on consumer window");
    // Forged summary rejected.
    Certificate forged = certs[0];
    forged.memory_summary = "idx:read_only_shared=disproved";
    forged.certificate_bytes = measure_certificate_bytes(forged);
    check(!validate_certificate(forged, req, index, A.size(),
                                generations, why, &A),
          "forged memory disposition rejected");
    // Garbage classes never change validity (advisory/disproved only).
    SemanticRequirements garbage = req;
    garbage.memory_classes = {{"ZZZ", "streaming", -1, -1},
                              {"QQQ", "thread_private", -1, -1}};
    garbage.memory_classes[1].klass = "producer_consumer";
    garbage.memory_classes[1].producer_window = 0;
    garbage.memory_classes[1].consumer_window = 1;
    garbage.memory_classes[1].object = "QQQ";
    const auto gcerts = evaluate_region(garbage, index, A, generations);
    bool gvalid = true;
    for (const auto& c : gcerts)
        gvalid &= validate_certificate(c, garbage, index, A.size(),
                                       generations, why, &A);
    check(gvalid, "garbage memory classes degrade safely");
}

// Plan E: density compaction in the inspector-executor path.
// Sparse array deltas: compact execution must equal dense bitwise.
void test_density_executor() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.delta_kind = SemanticRequirements::DeltaKind::Array;
    req.reduction_op = SemanticRequirements::ReductionOp::Add;
    req.window_size = 4096;
    req.max_inspected_elements = 100000;
    req.max_certificate_bytes = 1 << 20;
    req.minimum_parallel_iterations = 1 << 30;  // force sequential branch

    const long long n = 50000;
    std::vector<int> index(static_cast<std::size_t>(n));
    Data deltas(static_cast<std::size_t>(n), 0);
    std::uint64_t rs = 424242;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    for (long long i = 0; i < n; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>(nu32() % 512);
        if (nu32() % 100 < 5)
            deltas[static_cast<std::size_t>(i)] = nu32() % 1000;
    }
    Data dense(512, 7), compact(512, 7);
    SemanticRequirements dre = req;
    dre.density_requested = true;
    dre.density_theta = 0.15;
    const bool okd = run_inspector_executor(req, index, dense, &deltas);
    const bool okc = run_inspector_executor(dre, index, compact, &deltas);
    check(okd && okc && dense == compact,
          "density-compacted execution equals dense (integer RMW)");
    // Above theta: falls back to dense loop, same result.
    SemanticRequirements hot = dre;
    hot.density_theta = 0.001;
    Data hotA(512, 7);
    check(run_inspector_executor(hot, index, hotA, &deltas) &&
              hotA == dense,
          "density above theta falls back to dense execution");
}

// Plan D completion: contract-driven FP certification end-to-end
// (JSON tolerances + array deltas -> parser -> executor preflight).
void test_fp_contract_e2e() {
    json doc = make_entry(1, "8899aabbccddeeff");
    doc["requirements"]["dependence"]["delta"] = {{"kind", "array"}};
    doc["requirements"]["numerical"]["error_tolerance_rel"] = 1e-4;
    doc["requirements"]["numerical"]["error_tolerance_abs_ulps"] = 4.0;
    const SemanticRequirements req = parse_requirements(doc);
    check(req.fp_error_tolerance_rel == 1e-4 &&
              req.fp_error_tolerance_abs_ulps == 4.0 &&
              req.delta_kind == SemanticRequirements::DeltaKind::Array,
          "FP tolerances parse from contract JSON");

    const ObjectGenerations generations{1, 1};
    const long long n = 3000;
    std::vector<int> index(static_cast<std::size_t>(n));
    std::vector<float> deltas(static_cast<std::size_t>(n));
    std::uint64_t rs = 777;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    for (long long i = 0; i < n; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>(nu32() % 48);
        deltas[static_cast<std::size_t>(i)] = static_cast<float>(
            (nu32() / 4294967296.0 - 0.5) * 8.0);
    }
    std::vector<float> initial(48, 50.0f);
    SemanticRequirements ereq = req;
    // JSON parser forbids relaxed+strict combo (V5 rule); the
    // runtime experiment pattern overrides post-parse (as in
    // test_fp_executor_slot). Tolerances above came from JSON.
    ereq.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    ereq.numerical_mode = "relaxed";
    ereq.window_size = static_cast<int>(n);
    ereq.max_inspected_elements = n;
    ereq.max_certificate_bytes = 1 << 20;
    std::vector<Certificate> certs{
        evaluate_window(ereq, index, initial.size(), 0, 0, n, generations)};
    // Sequential schedule: JSON numerical.mode must be "strict"
    // (V5 parser rule); certification is schedule-independent.
    std::vector<ScheduleDecision> schedules{
        {ScheduleMode::Sequential, "contract e2e"}};
    auto backend = make_cpu_fp_backend();
    LeaseManager leases;
    std::vector<float> A = initial;
    bool started = false;
    const bool ok = execute_region_fp(ereq, index, A, certs, schedules,
                                      leases, generations, started,
                                      backend.get(), true, &deltas);
    check(ok && started,
          "contract-driven certified FP execution completes");
}

// Plan B completion: window-boundary correctness. Width 64 with
// window 100 (not a multiple): levels are global, windows are
// sequential barriers; evidence must still prove + validate.

// Automation A0 dispatcher: leased success commits without the
// fallback; every failure path runs the fallback on untouched
// caller buffers (internal-copy commit discipline).
struct DispatchTestCtx {
    const int* index = nullptr;
    std::size_t n = 0;
    std::uint64_t* out = nullptr;
    const std::uint64_t* w = nullptr;
    float* out_f = nullptr;
    const float* w_f = nullptr;
    bool called = false;
    bool run_loop = true;
};

void dispatch_fallback_int(void* p) {
    auto* c = static_cast<DispatchTestCtx*>(p);
    c->called = true;
    if (!c->run_loop) return;
    for (std::size_t i = 0; i < c->n; ++i) c->out[c->index[i]] += c->w[i];
}

void dispatch_fallback_fp(void* p) {
    auto* c = static_cast<DispatchTestCtx*>(p);
    c->called = true;
    if (!c->run_loop) return;
    for (std::size_t i = 0; i < c->n; ++i) c->out_f[c->index[i]] += c->w_f[i];
}

std::string write_dispatch_contract(const json& doc) {
    const auto path =
        std::filesystem::temp_directory_path() / "sl_dispatch_test.json";
    std::ofstream(path) << doc.dump();
    return path.string();
}

void test_dispatcher() {
    const int index[] = {2, 0, 2, 5, 1, 2};
    const std::uint64_t w[] = {10, 20, 30, 40, 50, 60};
    const std::size_t n = 6, cap = 6;
    const std::uint64_t initial[] = {100, 200, 300, 400, 500, 600};
    std::uint64_t oracle[6];
    std::memcpy(oracle, initial, sizeof(oracle));
    for (std::size_t i = 0; i < n; ++i) oracle[index[i]] += w[i];

    json doc = make_entry(1, "8899aabbccddeeff");
    doc["requirements"]["dependence"]["delta"] = {{"kind", "array"}};
    doc["evidence"]["window_size"] = 64;
    const std::string path = write_dispatch_contract(doc);

    {   // Leased success: commits, fallback never runs.
        std::uint64_t out[6];
        std::memcpy(out, initial, sizeof(out));
        DispatchTestCtx ctx;
        ctx.index = index; ctx.n = n; ctx.out = out; ctx.w = w;
        const DispatchFallback fb{&dispatch_fallback_int, &ctx};
        const bool ok = sl_dispatch_region_int(path.c_str(), 0, index, n,
                                               out, cap, w, &fb);
        check(ok && !ctx.called &&
                  std::memcmp(out, oracle, sizeof(out)) == 0,
              "dispatcher int commits leased result without fallback");
    }
    {   // Out-of-bounds index: no commit, fallback runs (flag only;
        // the real fallback loop would itself be UB on OOB data).
        const int bad_index[] = {2, 9, 2, 5, 1, 2};
        std::uint64_t out[6];
        std::memcpy(out, initial, sizeof(out));
        DispatchTestCtx ctx;
        ctx.index = bad_index; ctx.n = n; ctx.out = out; ctx.w = w;
        ctx.run_loop = false;
        const DispatchFallback fb{&dispatch_fallback_int, &ctx};
        const bool ok = sl_dispatch_region_int(path.c_str(), 0, bad_index, n,
                                               out, cap, w, &fb);
        check(!ok && ctx.called &&
                  std::memcmp(out, initial, sizeof(out)) == 0,
              "dispatcher int OOB falls back with output untouched");
    }
    {   // Kill switch: fallback loop produces the oracle result.
        test_setenv("SEMANTIC_LEASES_DISABLE", "1");
        std::uint64_t out[6];
        std::memcpy(out, initial, sizeof(out));
        DispatchTestCtx ctx;
        ctx.index = index; ctx.n = n; ctx.out = out; ctx.w = w;
        const DispatchFallback fb{&dispatch_fallback_int, &ctx};
        const bool ok = sl_dispatch_region_int(path.c_str(), 0, index, n,
                                               out, cap, w, &fb);
        test_unsetenv("SEMANTIC_LEASES_DISABLE");
        check(!ok && ctx.called &&
                  std::memcmp(out, oracle, sizeof(out)) == 0,
              "dispatcher int disabled-env runs fallback loop");
    }

    // FP relaxed contract via the certified-plan executor.
    json fdoc = make_entry(1, "8899aabbccddeeff");
    fdoc["requirements"]["dependence"]["semantics"] =
        "floating_point_relaxed";
    fdoc["requirements"]["dependence"]["value_width_bits"] = 32;
    fdoc["requirements"]["dependence"]["delta"] = {{"kind", "array"}};
    fdoc["requirements"]["numerical"]["mode"] = "relaxed";
    fdoc["evidence"]["window_size"] = 64;
    const std::string fpath = write_dispatch_contract(fdoc);
    const float wf[] = {1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f};
    const float finitial[] = {10.f, 20.f, 30.f, 40.f, 50.f, 60.f};
    float foracle[6];
    std::memcpy(foracle, finitial, sizeof(foracle));
    for (std::size_t i = 0; i < n; ++i) foracle[index[i]] += wf[i];
    {
        float out[6];
        std::memcpy(out, finitial, sizeof(out));
        DispatchTestCtx ctx;
        ctx.index = index; ctx.n = n; ctx.out_f = out; ctx.w_f = wf;
        const DispatchFallback fb{&dispatch_fallback_fp, &ctx};
        const bool ok = sl_dispatch_region_fp(fpath.c_str(), 0, index, n,
                                              out, cap, wf, &fb);
        bool close = true;
        for (int i = 0; i < 6; ++i) {
            const double tol =
                1e-3 * std::max(1.0, static_cast<double>(std::fabs(foracle[i])));
            close = close && std::fabs(out[i] - foracle[i]) <= tol;
        }
        check(ok && !ctx.called && close,
              "dispatcher fp commits certified result without fallback");
    }

    {   // A1 by-hash entry (extern "C"): correct hash commits with
        // capacity derived from the index stream (capacity < 0).
        std::uint64_t out[6];
        std::memcpy(out, initial, sizeof(out));
        const bool ok = sl_dispatch_region_int_by_hash(
            path.c_str(), "8899aabbccddeeff", index, n, out, -1, w);
        check(ok && std::memcmp(out, oracle, sizeof(out)) == 0,
              "dispatcher by-hash int commits (derived capacity)");
    }
    {   // Unknown hash: no commit, output untouched (generated code
        // would fall through to the original loop).
        std::uint64_t out[6];
        std::memcpy(out, initial, sizeof(out));
        const bool ok = sl_dispatch_region_int_by_hash(
            path.c_str(), "0000000000000000", index, n, out, -1, w);
        check(!ok && std::memcmp(out, initial, sizeof(out)) == 0,
              "dispatcher by-hash unknown hash touches nothing");
    }
}

void test_wavefront_boundary() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.wavefront_requested = true;
    req.wavefront_width = 64;
    req.window_size = 100;
    req.max_inspected_elements = 4096;
    req.max_certificate_bytes = 1 << 20;
    const ObjectGenerations generations{1, 1};
    std::vector<int> idx(256);
    for (int i = 0; i < 256; ++i) idx[static_cast<std::size_t>(i)] = i;  // identity cells
    const Certificate c1 = evaluate_wavefront_window(req, idx, 256, 1, 100,
                                                     200, generations);
    std::string why;
    check(c1.distance_status == EvidenceStatus::Proved &&
              validate_certificate(c1, req, idx, 256, generations, why),
          "wavefront evidence proves across window boundary (w=64, win=100)");
    check(c1.level_count > 0 && c1.max_level_width <= 64,
          "boundary window level widths bounded by width");
}

// Plan E completion: density compaction in the main executor
// (execute_region_v5 Sequential branch) equals dense execution.
void test_density_main_executor() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.delta_kind = SemanticRequirements::DeltaKind::Array;
    req.reduction_op = SemanticRequirements::ReductionOp::Add;
    req.window_size = 4096;
    req.max_inspected_elements = 100000;
    req.max_certificate_bytes = 1 << 20;
    req.minimum_parallel_iterations = 1 << 30;  // Sequential schedules

    const long long n = 50000;
    std::vector<int> index(static_cast<std::size_t>(n));
    Data deltas(static_cast<std::size_t>(n), 0);
    std::uint64_t rs = 31337;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    for (long long i = 0; i < n; ++i) {
        index[static_cast<std::size_t>(i)] =
            static_cast<int>(nu32() % 512);
        if (nu32() % 100 < 5)
            deltas[static_cast<std::size_t>(i)] = nu32() % 1000;
    }
    const ObjectGenerations generations{1, 1};
    const CostModel model;
    auto run_path = [&](bool density_on) {
        SemanticRequirements r = req;
        r.density_requested = density_on;
        r.density_theta = 0.15;
        Data A(512, 7);
        V5RunResult pipe = run_v5_pipeline(r, index, A, generations, model);
        bool started = false;
        execute_region_v5(r, index, A, pipe.certs, pipe.schedules,
                          pipe.leases, generations, started, nullptr,
                          nullptr, true, nullptr, nullptr, nullptr,
                          &deltas, nullptr);
        return A;
    };
    const Data dense = run_path(false);
    const Data compact = run_path(true);
    Data expected(512, 7);
    for (long long i = 0; i < n; ++i)
        expected[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            deltas[static_cast<std::size_t>(i)];
    check(dense == expected && compact == expected,
          "main-executor density compaction equals dense oracle");
}

// TEST_SUITE_PLAN Sec.5: certificate mutation fuzzing. Every
// mutation of a checked field (attacker recomputes serialised
// size) must be rejected by the independent validator.
void test_cert_mutation_fuzz() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.window_size = 256;
    req.max_inspected_elements = 4096;
    req.max_certificate_bytes = 1 << 20;
    req.wavefront_requested = true;
    req.wavefront_width = 16;
    const ObjectGenerations generations{1, 1};
    const std::vector<int> index = generate_workload(1024, 256, "mixed");
    Data A(index.size(), 0);
    const auto certs = evaluate_region(req, index, A, generations);
    check(!certs.empty(), "mutation fuzz base certificates exist");

    std::uint64_t rs = 0xABCDE5ULL;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    long long accepted = 0;
    int trials = 5000;
    if (const char* env = std::getenv("CERT_MUTATION_TRIALS"))
        trials = std::max(1, std::atoi(env));
    for (int t = 0; t < trials; ++t) {
        Certificate mut = certs[nu32() % certs.size()];
        switch (nu32() % 6) {
            case 0: mut.covered_elements += 1; break;
            case 1: mut.level_count += 1; break;
            case 2: mut.covered_sectors += 1; break;
            case 3:
                mut.bounds_status = mut.bounds_status == EvidenceStatus::Proved
                    ? EvidenceStatus::Disproved : EvidenceStatus::Proved;
                break;
            case 4:
                mut.distinct_status =
                    mut.distinct_status == EvidenceStatus::Proved
                        ? EvidenceStatus::Disproved : EvidenceStatus::Proved;
                break;
            default:
                mut.destination_span += 1;
                break;
        }
        mut.certificate_bytes = measure_certificate_bytes(mut);
        std::string why;
        if (validate_certificate(mut, req, index, A.size(), generations,
                                 why, &A))
            ++accepted;
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf),
                  "certificate mutations all rejected (%d trials, %lld accepted)",
                  trials, accepted);
    check(accepted == 0, buf);
}

}  // namespace

// Schema v2 ranked destinations: flat = row*row_stride + idx,
// row = iter / trip_count. Evidence + execution must both
// materialise the flat stream; unknown trip must reject.
void test_ranked_row_stride() {
    const long long rows = 8, cols = 8, trip = 8;
    const long long n = rows * trip;
    std::vector<int> index;
    for (long long t = 0; t < n; ++t)
        index.push_back(static_cast<int>((t * 3 + 1) % cols));

    json doc = make_entry(1, "c0ffee00aa111111");
    doc["region"]["trip_count"] = trip;
    doc["requirements"]["dependence"]["row_stride_elems"] = cols;
    const SemanticRequirements req = parse_requirements(doc);
    check(req.row_stride_elems == cols && req.trip_count == trip,
          "ranked contract parses row_stride + trip_count");

    Data out(static_cast<std::size_t>(rows * cols), 0);
    const ObjectGenerations generations{1, 1};
    V5RunResult pipe =
        run_v5_pipeline(req, index, out, generations, CostModel{});
    check(!pipe.rejected_region, "ranked pipeline accepts evidence");
    bool started = false;
    execute_region_v5(req, index, out, pipe.certs, pipe.schedules,
                      pipe.leases, generations, started);
    check(started, "ranked execution started");

    Data oracle(static_cast<std::size_t>(rows * cols), 0);
    for (long long t = 0; t < n; ++t) {
        const long long row = t / trip;
        const long long dest = row * cols + index[static_cast<std::size_t>(t)];
        oracle[static_cast<std::size_t>(dest)] +=
            work(t, req.work_scale);
    }
    check(out == oracle, "ranked execution matches sequential oracle");

    // Unknown inner trip: row recovery impossible -> reject.
    json bad = make_entry(1, "c0ffee00aa111111");
    bad["region"]["trip_count"] = -1;
    bad["requirements"]["dependence"]["row_stride_elems"] = cols;
    const SemanticRequirements bad_req = parse_requirements(bad);
    Data out2(static_cast<std::size_t>(rows * cols), 0);
    V5RunResult bad_pipe =
        run_v5_pipeline(bad_req, index, out2, generations, CostModel{});
    check(bad_pipe.rejected_region,
          "ranked with unknown trip is rejected fail-closed");
}

// FP stream budget: benign windows accumulate PER-DESTINATION
// credit that lets a later harsh window certify a cheaper rung.
// Invariant per destination:
//   bound(dest) <= allowed(dest) + credit_in(dest), and
//   sum_t bounds(dest,t) <= sum_t allowed(dest,t) + credit0(dest)
// with credit0 = 0 here. Flag-off behaviour is identical to
// legacy and the credit vector is untouched.
void test_fp_stream_budget() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.fp_error_tolerance_rel = 1e-4;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.work_scale = 1;
    req.fp_error_stream_budget = true;

    const long long span = 64;
    // Large initial magnitude: the benign window's per-destination
    // allowance (rel_tol * |exact| ~ 10) dwarfs its bound (~0.012),
    // banking ~10 credit per destination.
    std::vector<float> initial(static_cast<std::size_t>(span), 100000.0f);
    std::vector<int> idx1, idx2;
    std::vector<float> d1, d2;
    for (long long i = 0; i < 4096; ++i) {
        idx1.push_back(static_cast<int>(i % span));
        d1.push_back(1e-3f);
        idx2.push_back(static_cast<int>(i % span));
        // Harsh window, per destination: first delta -95000,
        // then alternating -5000/+5000 (32/31 split), summing to
        // exactly -100000, so the exact result is ~0 while the
        // scale S ~ 510000. Allowance ~0.12 but the Partial4
        // bound ~0.50, so legacy must promote every segment to
        // Fp64Accum; banked per-destination credit (~10) lets
        // the stream planner keep Partial4 everywhere.
        const long long block = i / span;
        d2.push_back(block == 0 ? -95000.0f
                                : ((block % 2) ? -5000.0f : 5000.0f));
    }
    auto build = [](const SemanticRequirements& r,
                    const std::vector<int>& idx,
                    const std::vector<float>& d,
                    const std::vector<float>& init, FpSegmentPlan& plan,
                    std::vector<double>* credits) {
        std::string why;
        return build_fp_segment_plan(r, idx, &d, init, 0,
                                     static_cast<long long>(idx.size()),
                                     true, plan, why, true, true, credits);
    };
    std::vector<double> credits(static_cast<std::size_t>(span), 0.0);
    FpSegmentPlan p1;
    check(build(req, idx1, d1, initial, p1, &credits) &&
              !credits.empty() &&
              *std::min_element(credits.begin(), credits.end()) > 0.0,
          "stream budget banks per-destination slack credit");

    FpSegmentPlan legacy_plan;
    SemanticRequirements legacy_req = req;
    legacy_req.fp_error_stream_budget = false;
    check(build(legacy_req, idx2, d2, initial, legacy_plan, nullptr),
          "legacy window2 plan builds");

    const std::vector<double> credits_in = credits;
    FpSegmentPlan stream_plan;
    check(build(req, idx2, d2, initial, stream_plan, &credits),
          "stream window2 plan builds with credit");
    check(!credits.empty() &&
              *std::min_element(credits.begin(), credits.end()) >= 0.0,
          "stream credit stays non-negative per destination");

    // Per-destination invariants over both windows.
    const double kU32 = 5.960464477539063e-8;
    auto allowed_of = [&](const FpSegmentPlan& plan, std::size_t s) {
        return req.fp_error_tolerance_rel * plan.seg_exact_abs[s] +
               req.fp_error_tolerance_abs_ulps * kU32 *
                   plan.seg_scale[s];
    };
    std::vector<double> cum_bound(static_cast<std::size_t>(span), 0.0);
    std::vector<double> cum_allowed(static_cast<std::size_t>(span), 0.0);
    bool seg_invariant = true;
    for (std::size_t s = 0; s < stream_plan.seg_dest.size(); ++s) {
        const std::size_t dest =
            static_cast<std::size_t>(stream_plan.seg_dest[s]);
        if (!(stream_plan.seg_bound_abs[s] <=
              allowed_of(stream_plan, s) + credits_in[dest] * (1.0 + 1e-9) +
                  1e-300))
            seg_invariant = false;
        cum_bound[dest] += stream_plan.seg_bound_abs[s];
        cum_allowed[dest] += allowed_of(stream_plan, s);
    }
    for (std::size_t s = 0; s < p1.seg_dest.size(); ++s) {
        const std::size_t dest = static_cast<std::size_t>(p1.seg_dest[s]);
        cum_bound[dest] += p1.seg_bound_abs[s];
        cum_allowed[dest] += allowed_of(p1, s);
    }
    bool cum_invariant = true;
    for (long long d = 0; d < span; ++d) {
        const std::size_t dd = static_cast<std::size_t>(d);
        if (!(cum_bound[dd] <= cum_allowed[dd] * (1.0 + 1e-9) + 1e-300))
            cum_invariant = false;
    }
    check(seg_invariant,
          "stream invariant: bound(dest) <= allowed(dest) + credit_in(dest)");
    check(cum_invariant,
          "stream invariant: cumulative bounds <= cumulative allowed per dest");
    check(stream_plan.promoted_iterations <
              legacy_plan.promoted_iterations,
          "banked credit strictly reduces promotion vs legacy");

    // Flag off: credit vector is ignored (legacy plans identical,
    // vector untouched).
    FpSegmentPlan off_plan;
    std::vector<double> ignored(static_cast<std::size_t>(span), 7.0);
    const std::vector<double> ignored_before = ignored;
    SemanticRequirements off_req = req;
    off_req.fp_error_stream_budget = false;
    check(build(off_req, idx2, d2, initial, off_plan, &ignored) &&
              off_plan.seg_mode == legacy_plan.seg_mode &&
              ignored == ignored_before,
          "flag off: credits ignored, legacy plan preserved");
}

// FP C ABI: sl_run_fp_workload_ex/inplace execute the certified
// FP path on CPU, honour caller initial values (inplace), bank
// stream-budget credit in the context across calls, and fail
// closed on null deltas / bad accelerator.
void test_fp_c_api() {
    namespace fs = std::filesystem;
    const fs::path path =
        fs::temp_directory_path() / "sl_fp_capi_contract.json";
    {
        json entry = make_entry(1, "8899aabbccddeeff");
        json& num = entry["requirements"]["numerical"];
        num["error_tolerance_rel"] = 1e-4;
        num["error_tolerance_abs_ulps"] = 4.0;
        num["fp_error_stream_budget"] = true;
        entry["requirements"]["dependence"]["delta"] = {{"kind", "array"}};
        std::ofstream out(path);
        out << entry.dump();
    }
    SlContext* ctx = sl_create_context(path.string().c_str());
    check(ctx != nullptr,
          std::string("FP C API context loads stream-budget contract (") +
              (ctx ? "" : sl_last_error()) + ")");
    if (!ctx) return;

    const std::size_t n = 512;
    std::vector<int> index(n);
    std::vector<float> deltas(n);
    for (std::size_t i = 0; i < n; ++i) {
        index[i] = static_cast<int>((i * 7) % 64);
        deltas[i] = 0.25f * static_cast<float>(1 + (i % 5));
    }
    std::vector<double> oracle(64, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        oracle[static_cast<std::size_t>(index[i])] += deltas[i];

    std::vector<float> output(64, 123.0f);  // _ex must zero first
    int rc = sl_run_fp_workload_ex(ctx, index.data(), n, deltas.data(),
                                   output.data(), output.size(), 0);
    bool ok = (rc == 0);
    double max_err = 0.0;
    for (std::size_t d = 0; d < 64; ++d)
        max_err = std::max(
            max_err, std::fabs(static_cast<double>(output[d]) - oracle[d]));
    check(ok && max_err < 1e-3,
          "FP C API _ex matches double oracle (zero-init) rc=" +
              std::to_string(rc) + " max_err=" + std::to_string(max_err) +
              " err=" + (rc == 0 ? std::string{} : sl_last_error()));

    // Inplace second call accumulates onto caller values (and
    // spends/banks context credit across calls).
    rc = sl_run_fp_workload_inplace(ctx, index.data(), n, deltas.data(),
                                    output.data(), output.size(), 0);
    max_err = 0.0;
    for (std::size_t d = 0; d < 64; ++d)
        max_err = std::max(
            max_err,
            std::fabs(static_cast<double>(output[d]) - 2.0 * oracle[d]));
    check(rc == 0 && max_err < 1e-3,
          "FP C API _inplace accumulates across calls");

    check(sl_run_fp_workload_ex(ctx, index.data(), n, nullptr,
                                output.data(), output.size(), 0) == -1,
          "FP C API rejects null deltas");
    check(sl_run_fp_workload_ex(ctx, index.data(), n, deltas.data(),
                                output.data(), output.size(), 99) == -1,
          "FP C API rejects bad accelerator mode");

    sl_destroy_context(ctx);
    std::error_code ec;
    fs::remove(path, ec);
}

// Regression (found by the Plan P Phase 0 harness): multi-window
// certified plans must be built against evolved state, not the
// initial state. Destination grows to 1e9 in window 1; window 2
// deltas are +-1 netting +1. Planned against initial (0), the
// window-2 Fp64 bound is ~1e-7 while the true segment error is
// 1 (one ulp of 1e9). With simulation preflight the window-2
// plan sees the 1e9 start value and bounds honestly.
void test_fp_multiwindow_growth() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.fp_error_tolerance_rel = 1e-4;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.work_scale = 1;
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.window_size = 1000;
    req.max_inspected_elements = 100000;
    req.max_certificate_bytes = 1 << 20;

    const long long span = 64;
    const long long W1 = 1000, W2 = 1000;
    std::vector<int> index(static_cast<std::size_t>(W1 + W2), 0);
    std::vector<float> deltas(static_cast<std::size_t>(W1 + W2));
    for (long long i = 0; i < W1; ++i) deltas[static_cast<std::size_t>(i)] = 1e6f;
    for (long long i = 0; i < W2; ++i) {
        deltas[static_cast<std::size_t>(W1 + i)] = (i % 2 == 0) ? 1.0f : -1.0f;
    }
    deltas[static_cast<std::size_t>(W1 + W2 - 1)] = 0.0f;  // net +1
    std::vector<float> initial(static_cast<std::size_t>(span), 0.0f);
    const ObjectGenerations gens{1, 1};

    // Old (unsound) window-2 bound: plan against initial state.
    FpSegmentPlan old_plan;
    std::string why;
    const bool old_ok = build_fp_segment_plan(
        req, index, &deltas, initial, W1, W1 + W2, true, old_plan, why,
        true, true);
    double old_bound = 0.0;
    if (old_ok) {
        for (std::size_t s = 0; s < old_plan.seg_dest.size(); ++s) {
            if (old_plan.seg_dest[s] == 0) old_bound = old_plan.seg_bound_abs[s];
        }
    }
    check(old_ok && old_bound < 1.0,
          "multiwindow growth: initial-based window2 bound is tiny (old bug)");  

    std::vector<Certificate> certs{
        evaluate_window(req, index, initial.size(), 0, 0, W1, gens),
        evaluate_window(req, index, initial.size(), 0, W1, W1 + W2, gens)};
    std::vector<ScheduleDecision> schedules{
        {ScheduleMode::Sequential, "growth w1"},
        {ScheduleMode::Sequential, "growth w2"}};
    auto backend = make_cpu_fp_backend();
    LeaseManager leases;
    std::vector<float> A = initial;
    bool started = false;
    const bool ok = execute_region_fp(req, index, A, certs, schedules,
                                      leases, gens, started, backend.get(),
                                      true, &deltas);
    check(ok && started, "multiwindow growth: executor completes");

    // Exact total: 1000*1e6 + 1 = 1000000001 (double-exact).
    const double exact = 1000.0 * 1e6 + 1.0;
    const double err = std::fabs(static_cast<double>(A[0]) - exact);
    check(err == 1.0,
          "multiwindow growth: window2 segment error is 1 ulp of 1e9");

    // Simulated (sound) window-2 bound: plan against evolved state.
    std::vector<float> simA = initial;
    FpSegmentPlan p1;
    check(build_fp_segment_plan(req, index, &deltas, simA, 0, W1, true,
                                p1, why, true, true) &&
              fp_apply_segment_plan(p1, &deltas, 0, simA.data(), 1, why),
          "multiwindow growth: simulated window1 plan applies");
    FpSegmentPlan p2;
    const bool sim_ok = build_fp_segment_plan(
        req, index, &deltas, simA, W1, W1 + W2, true, p2, why, true, true);
    double new_bound = 0.0;
    if (sim_ok) {
        for (std::size_t s = 0; s < p2.seg_dest.size(); ++s) {
            if (p2.seg_dest[s] == 0) new_bound = p2.seg_bound_abs[s];
        }
    }
    check(sim_ok && err <= new_bound * (1.0 + 1e-9),
          "multiwindow growth: simulated bound covers the true error");
    check(old_bound < err && err <= new_bound,
          "multiwindow growth: old bound violated, new bound sound");
}

void test_fp_digest_memo() {
    SemanticRequirements req = parse_requirements(
        make_entry(1, "8899aabbccddeeff"));
    req.fp_error_tolerance_rel = 1e-3;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.work_scale = 1;
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;

    const long long N = 500, span = 16;
    std::vector<int> index(static_cast<std::size_t>(N));
    std::vector<float> deltas(static_cast<std::size_t>(N), 0.25f);
    for (long long i = 0; i < N; ++i)
        index[static_cast<std::size_t>(i)] =
            static_cast<int>((i * 7) % span);
    std::vector<float> initial(static_cast<std::size_t>(span), 1.0f);

    FpDigestMemo memo;
    FpSegmentPlan p1, p2, p3;
    std::string why;
    bool hit1 = true, hit2 = false;
    check(build_fp_segment_plan(req, index, &deltas, initial, 0, N, true,
                                p1, why, true, true, nullptr, &hit1, &memo),
          "fp digest memo: first build succeeds");
    check(!memo.witness_by_range.empty() && !memo.delta_by_range.empty(),
          "fp digest memo: witness+delta digests memoised");
    check(build_fp_segment_plan(req, index, &deltas, initial, 0, N, true,
                                p2, why, true, true, nullptr, &hit2, &memo) &&
              hit2 && p2.seg_mode == p1.seg_mode &&
              p2.seg_bound_abs == p1.seg_bound_abs,
          "fp digest memo: second build is an exact cache hit");
    check(build_fp_segment_plan(req, index, &deltas, initial, 0, N, true,
                                p3, why, true, true) &&
              p3.seg_mode == p1.seg_mode &&
              p3.seg_bound_abs == p1.seg_bound_abs,
          "fp digest memo: memoised plan equals unmemoised plan");

    // Pointer change must invalidate the memo (no stale digests).
    std::vector<int> index2(static_cast<std::size_t>(N));
    for (long long i = 0; i < N; ++i)
        index2[static_cast<std::size_t>(i)] =
            static_cast<int>((N - i) % span);
    FpSegmentPlan p4, p5;
    check(build_fp_segment_plan(req, index2, &deltas, initial, 0, N, true,
                                p4, why, true, true, nullptr, nullptr, &memo) &&
              memo.idx_ptr == index2.data(),
          "fp digest memo: buffer switch resets the memo");
    check(build_fp_segment_plan(req, index2, &deltas, initial, 0, N, true,
                                p5, why, true, true) &&
              p5.seg_bound_abs == p4.seg_bound_abs,
          "fp digest memo: post-switch plan equals unmemoised plan");

    // Initial-values digest memoisation (v2): memoised within one
    // version; mutating initial + bumping the version must yield
    // exactly the unmemoised plan on the mutated state.
    check(!memo.initial_by_range.empty(),
          "fp digest memo: initial digest memoised");
    initial[0] += 1000.0f;
    ++memo.initial_version;
    FpSegmentPlan p6, p7;
    check(build_fp_segment_plan(req, index2, &deltas, initial, 0, N, true,
                                p6, why, true, true, nullptr, nullptr,
                                &memo) &&
              build_fp_segment_plan(req, index2, &deltas, initial, 0, N,
                                    true, p7, why, true, true) &&
              p6.seg_mode == p7.seg_mode &&
              p6.seg_bound_abs == p7.seg_bound_abs &&
              p6.seg_scale != p4.seg_scale,
          "fp digest memo: version bump tracks initial mutation");
}

int run_stage6_tests() {
    std::cout << "Stage 6 executor tests (V6.0)\n";
    test_cpu_backend_preserves_behaviour();
    test_lease_lifecycle_transitions();
    test_async_completion_gates_retirement();
    test_async_failure_is_not_retried();
    test_reuse_across_invocations();
    test_atomic_and_near_memory_adapters();
    test_capability_mismatch_fails_closed();
    test_broadened_ops();
    test_backend_action_hints();
    test_lease_deadline();
    test_lease_cancel();
    test_online_recalibration();
    test_speculative_segments();
    test_write_coverage();
    test_fp_segment_bounds();
    test_fp_plan_executor();
    test_wavefront_evidence();
    test_fp_executor_preflight();
    test_pipeline_cache_fp_hit();
    test_memory_classes_verification();
    test_fp_contract_e2e();
    test_density_executor();
    test_wavefront_boundary();
    test_density_main_executor();
    test_cert_mutation_fuzz();
    test_dispatcher();
    test_ranked_row_stride();
    test_fp_stream_budget();
    test_fp_c_api();
    test_fp_multiwindow_growth();
    test_fp_digest_memo();

    if (failures == 0) {
        std::cout << "ALL STAGE 6 EXECUTOR TESTS PASSED\n";
        return 0;
    }
    std::cout << "STAGE 6 EXECUTOR TESTS FAILED (" << failures << ")\n";
    return 1;
}
