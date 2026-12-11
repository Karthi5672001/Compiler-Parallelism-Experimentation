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
#include "test_contract.hpp"

#include <cstdio>

namespace {

using stage_test::make_entry;

int failures = 0;

void check(bool condition, const std::string& label) {
    std::cout << (condition ? "PASS: " : "FAIL: ") << label << "\n";
    if (!condition) ++failures;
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

        const std::vector<int>& index = *request_.index;
        Data& A = *request_.output;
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

}  // namespace

int run_stage6_tests() {
    std::cout << "Stage 6 executor tests (V6.0)\n";
    test_cpu_backend_preserves_behaviour();
    test_lease_lifecycle_transitions();
    test_async_completion_gates_retirement();
    test_async_failure_is_not_retried();
    test_reuse_across_invocations();
    test_atomic_and_near_memory_adapters();
    test_capability_mismatch_fails_closed();

    if (failures == 0) {
        std::cout << "ALL STAGE 6 EXECUTOR TESTS PASSED\n";
        return 0;
    }
    std::cout << "STAGE 6 EXECUTOR TESTS FAILED (" << failures << ")\n";
    return 1;
}
