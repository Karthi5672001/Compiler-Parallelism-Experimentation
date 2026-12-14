// NVPTX backend tests (hardware opt-in).
//
// These tests require a real NVIDIA GPU visible to the process and
// are never part of the default CPU gate: when the factory reports
// unavailable (no libcuda, no suitable device) the suite prints SKIP
// and exits 0. They verify:
//   * capability declarations (CPU-class adapter: conflict-free +
//     integer atomic; staged adapter: near-memory class, staged
//     only);
//   * certified conflict-free and integer-atomic regions through
//     the executor match the sequential oracle exactly (device
//     atomics are exact for integer-modular addition);
//   * staged regions (dense and sparse wide-span) through the
//     executor and directly match the oracle;
//   * submission is asynchronous (Pending before wait), poll() to
//     Completed copies the result back exactly once, and the
//     multi-stream pipelined adapter completes concurrent
//     submissions;
//   * the cost-aware mechanism choice picks the GPU only where the
//     NVPTX estimate says it wins (deterministic synthetic models);
//   * unsupported modes and invalid spans fail closed, leaving the
//     output untouched;
//   * backend stats account submissions/iterations/bytes.
//
// The PTX kernels reproduce work() exactly, so the oracle comparison
// is meaningful and not a loose tolerance check.

#include "semantic_leases.hpp"
#include "semantic_leases_c.h"
#include "test_contract.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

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
        fixture.index[static_cast<std::size_t>(i)] = (i * 17) % n;
    }
    fixture.output.assign(static_cast<std::size_t>(n), 0);
    fixture.pipeline = run_v5_pipeline(fixture.req, fixture.index,
                                       fixture.output, fixture.generations,
                                       CostModel{});
    return fixture;
}

// Identity destinations: every window's destination span is disjoint
// from its neighbours, so the executor can pipeline batches.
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

Data sequential_oracle(const Fixture& fixture) {
    Data expected(fixture.index.size(), 0);
    run_sequential(fixture.index, expected, fixture.req.work_scale);
    return expected;
}

// Poll until completion (bounded), mirroring how a caller that does
// not want to block in wait() drives a backend.
ExecutionCompletion poll_until_done(ExecutionBackend& backend,
                                    CompletionToken& token,
                                    std::string& why) {
    for (int spin = 0; spin < 10000; ++spin) {
        ExecutionCompletion state = backend.poll(token, why);
        if (state != ExecutionCompletion::Pending) return state;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return ExecutionCompletion::Pending;
}

void execute_fixture(Fixture& fixture, const ExecutionBackendSet& backends,
                     const CostModel* accelerator_model,
                     AcceleratorStats* stats) {
    bool started = false;
    execute_region_v5(fixture.req, fixture.index, fixture.output,
                      fixture.pipeline.certs, fixture.pipeline.schedules,
                      fixture.pipeline.leases, fixture.generations, started,
                      nullptr, nullptr, /*expire_after_use=*/true, &backends,
                      accelerator_model, stats);
}

void test_capability_declaration(ExecutionBackend& nvptx) {
    check(nvptx.component().id == 0,
          "NVPTX adapter executes the CPU component class");
    check(nvptx.supports(ScheduleMode::ConflictFreeParallel),
          "NVPTX adapter advertises conflict-free execution");
    check(nvptx.supports(ScheduleMode::AtomicParallel),
          "NVPTX adapter advertises integer-atomic execution");
    check(!nvptx.supports(ScheduleMode::NearMemoryStaged),
          "NVPTX CPU-class adapter refuses staged execution");
    check(!nvptx.supports(ScheduleMode::Sequential),
          "NVPTX adapter refuses sequential execution");
    check(nvptx_backend_description().find(", graphs") !=
              std::string::npos,
          "NVPTX backend reports CUDA graph capture support");
    check(nvptx_backend_description().find(", pdl") != std::string::npos,
          "NVPTX backend reports programmatic dependent launch support");
    // TMA probe: this WSL2 driver (621.40) exposes
    // cuTensorMapEncodeTiled; the assertion is the probe's own
    // tagged outcome either way (yes = encode succeeded here).
    check(nvptx_backend_description().find("tma=yes") !=
              std::string::npos,
          "NVPTX driver accepts TMA tensormap encode (probe)");
}

void test_staged_capability(ExecutionBackend& staged) {
    check(staged.component().id == 1,
          "NVPTX staged adapter executes the near-memory component class");
    check(staged.supports(ScheduleMode::NearMemoryStaged),
          "NVPTX staged adapter advertises staged execution");
    check(!staged.supports(ScheduleMode::ConflictFreeParallel),
          "NVPTX staged adapter refuses conflict-free execution");
    check(!staged.supports(ScheduleMode::AtomicParallel),
          "NVPTX staged adapter refuses atomic execution");
}

void test_executor_region(ExecutionBackend& nvptx) {
    Fixture fixture = make_fixture(8192);
    check(!fixture.pipeline.rejected_region,
          "NVPTX executor fixture region is not rejected");

    ExecutionBackendSet backends;
    backends.conflict_free = &nvptx;
    AcceleratorStats stats;
    execute_fixture(fixture, backends, nullptr, &stats);

    check(fixture.output == sequential_oracle(fixture),
          "NVPTX executor region matches the sequential oracle "
          "(8192 iterations)");
    check(fixture.pipeline.leases.failed == 0,
          "NVPTX executor region fails no leases");
    check(fixture.pipeline.leases.submitted > 0 &&
              fixture.pipeline.leases.submitted ==
                  fixture.pipeline.leases.completed,
          "NVPTX executor region completes every submitted lease");
    check(stats.iterations ==
              static_cast<long long>(fixture.index.size()),
          "NVPTX accelerator accounting covers every iteration");
}

void test_atomic_executor_region(ExecutionBackend& nvptx) {
    Fixture fixture = make_atomic_fixture(8192);

    ExecutionBackendSet backends;
    backends.atomic = &nvptx;
    AcceleratorStats stats;
    execute_fixture(fixture, backends, nullptr, &stats);

    check(fixture.output == sequential_oracle(fixture),
          "NVPTX atomic executor region matches the sequential oracle "
          "exactly (duplicate destinations)");
    check(fixture.pipeline.leases.failed == 0,
          "NVPTX atomic executor region fails no leases");
    check(stats.iterations ==
              static_cast<long long>(fixture.index.size()),
          "NVPTX atomic accounting covers every iteration");
}

void test_staged_executor_region(ExecutionBackend& staged) {
    Fixture fixture = make_staged_fixture(8192);

    ExecutionBackendSet backends;
    backends.staged = &staged;
    AcceleratorStats stats;
    execute_fixture(fixture, backends, nullptr, &stats);

    check(fixture.output == sequential_oracle(fixture),
          "NVPTX staged executor region matches the sequential oracle");
    check(fixture.pipeline.leases.failed == 0,
          "NVPTX staged executor region fails no leases");
}

void test_atomic_direct_submission(ExecutionBackend& nvptx) {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index = {0, 0, 1, 1};
    Data output(index.size(), 0);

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
    Data expected(index.size(), 0);
    run_sequential(index, expected, req.work_scale);
    const bool ok = nvptx.submit(request, token, why) &&
                    nvptx.wait(token, why) && output == expected;
    check(ok, "NVPTX atomic direct submission matches the oracle "
              "under duplicate destinations");
}

void test_staged_direct_submission(ExecutionBackend& staged) {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index = {2, 0, 2, 1};
    Data output(index.size(), 0);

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
    Data expected(index.size(), 0);
    run_sequential(index, expected, req.work_scale);
    const bool ok = staged.submit(request, token, why) &&
                    staged.wait(token, why) && output == expected;
    check(ok, "NVPTX staged (dense) direct submission matches the oracle");
}

void test_staged_sparse_direct_submission(ExecutionBackend& staged) {
    // Wide span, few iterations: span (1M) >> dense limit
    // (max(4096, 4*4)), so the sparse staging path must be taken.
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index = {0, 500000, 999999, 500000};
    Data output(1000000, 0);

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::NearMemoryStaged;
    request.destination_min = 0;
    request.destination_span = static_cast<long long>(output.size());

    CompletionToken token;
    std::string why;
    Data expected(output.size(), 0);
    run_sequential(index, expected, req.work_scale);
    const bool ok = staged.submit(request, token, why) &&
                    staged.wait(token, why) && output == expected;
    check(ok, "NVPTX staged (sparse, wide span) direct submission "
              "matches the oracle");
}

void test_staged_tma_direct(ExecutionBackend& staged) {
    // TMA tile staged path (Plan P production wiring): tensor-
    // shaped request (64x8) must match the sequential oracle,
    // including duplicate destinations within tiles.
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const long long cols = 64, rows = 8;
    const long long span = cols * rows;
    std::vector<int> index;
    std::uint32_t s = 777;
    for (int i = 0; i < 2000; ++i) {
        s = s * 1664525u + 1013904223u;
        index.push_back(static_cast<int>((s >> 8) % span));
    }
    Data output(static_cast<std::size_t>(span), 7);

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::NearMemoryStaged;
    request.destination_min = 0;
    request.destination_span = span;
    request.tensor_cols = cols;
    request.tensor_rows = rows;

    CompletionToken token;
    std::string why;
    Data expected(static_cast<std::size_t>(span), 7);
    run_sequential(index, expected, req.work_scale);
    const bool ok = staged.submit(request, token, why) &&
                    staged.wait(token, why) && output == expected;
    check(ok, "NVPTX staged (TMA tile) direct submission matches the "
              "oracle (" +
                  why + ")");

    // Second identical-shape submission: exercises the graph
    // capture/replay path for the TMA kernel (or its documented
    // direct-launch fallback). Output accumulates a second time.
    Data expected2 = expected;
    run_sequential(index, expected2, req.work_scale);
    CompletionToken token2;
    std::string why2;
    const bool ok2 = staged.submit(request, token2, why2) &&
                     staged.wait(token2, why2) && output == expected2;
    check(ok2, "NVPTX staged (TMA tile) repeat submission matches the "
               "oracle (" +
                   why2 + ")");
}

void test_direct_subspan_and_poll(ExecutionBackend& nvptx) {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index = {0, 1, 5, 6, 7, 2, 3, 4};
    Data output(index.size(), 100);

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 2;
    request.end = 5;
    request.mode = ScheduleMode::ConflictFreeParallel;
    request.destination_min = 4;
    request.destination_span = 4;

    CompletionToken token;
    std::string why;
    const bool submitted = nvptx.submit(request, token, why);
    check(submitted && token.state == ExecutionCompletion::Pending,
          "NVPTX submission is asynchronous (Pending at submit)");

    const ExecutionCompletion polled = poll_until_done(nvptx, token, why);
    Data expected(index.size(), 100);
    for (long long i = request.begin; i < request.end; ++i) {
        expected[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            work(i, req.work_scale);
    }
    check(polled == ExecutionCompletion::Completed && output == expected,
          "poll() to Completed copies the sub-span result back");

    const bool waited = nvptx.wait(token, why);
    check(waited && token.state == ExecutionCompletion::Completed &&
              output == expected,
          "wait() after poll-copy-back succeeds exactly once");
}

void test_direct_vec2_contiguous(ExecutionBackend& nvptx) {
    // Contiguous slice (index[i] == dest_min + i): exercises the
    // vectorized vec2 kernel plus the scalar tail (5 = 2 + 2 + 1).
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index = {4, 5, 6, 7, 8};
    Data output(10, 100);

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::ConflictFreeParallel;
    request.destination_min = 4;
    request.destination_span = 5;

    CompletionToken token;
    std::string why;
    Data expected(10, 100);
    for (long long i = 0; i < static_cast<long long>(index.size()); ++i) {
        expected[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            work(i, req.work_scale);
    }
    const bool ok = nvptx.submit(request, token, why) &&
                    nvptx.wait(token, why) && output == expected;
    check(ok, "NVPTX vec contiguous direct submission (vec+tail) "
              "matches the oracle");
}

void test_direct_delta_array_cf(ExecutionBackend& nvptx) {
    // DeltaKind::Array: per-iteration deltas come from the delta
    // buffer, not work(). Expected via the shared sl_apply_op.
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.delta_kind = SemanticRequirements::DeltaKind::Array;
    const std::vector<int> index = {2, 0, 3, 1};
    Data delta_array = {10, 20, 30, 40};
    Data output(4, 100);

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.delta_array = &delta_array;
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = static_cast<long long>(index.size());
    request.mode = ScheduleMode::ConflictFreeParallel;
    request.destination_min = 0;
    request.destination_span = 4;

    Data expected(4, 100);
    for (long long i = 0; i < 4; ++i) {
        auto& slot = expected[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])];
        slot = sl_apply_op(slot, delta_array[static_cast<std::size_t>(i)],
                           req.reduction_op, req.saturating,
                           sl_width_mask(req.value_width_bits));
    }
    CompletionToken token;
    std::string why;
    const bool ok = nvptx.submit(request, token, why) &&
                    nvptx.wait(token, why) && output == expected;
    check(ok, "NVPTX delta-array CF direct submission matches "
              "sl_apply_op oracle");
}

void test_direct_constant_sub_atomic(ExecutionBackend& nvptx) {
    // DeltaKind::Constant + Sub on the atomic path: dest -= 5 twice.
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.delta_kind = SemanticRequirements::DeltaKind::Constant;
    req.delta_constant = 5;
    req.reduction_op = SemanticRequirements::ReductionOp::Sub;
    const std::vector<int> index = {0, 0, 1, 1};
    Data output = {20, 20};

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = 4;
    request.mode = ScheduleMode::AtomicParallel;
    request.destination_min = 0;
    request.destination_span = 2;

    CompletionToken token;
    std::string why;
    const bool ok = nvptx.submit(request, token, why) &&
                    nvptx.wait(token, why) && output == Data({10, 10});
    check(ok, "NVPTX constant-delta sub atomic submission matches oracle");
}

void test_atomic_xor_delta(ExecutionBackend& nvptx) {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.delta_kind = SemanticRequirements::DeltaKind::Array;
    req.reduction_op = SemanticRequirements::ReductionOp::Xor;
    const std::vector<int> index = {0, 0, 1, 1};
    Data delta_array = {0xF0, 0x0F, 0xFF, 0x00};
    Data output = {0x12, 0x34};

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.delta_array = &delta_array;
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = 4;
    request.mode = ScheduleMode::AtomicParallel;
    request.destination_min = 0;
    request.destination_span = 2;

    Data expected = {0x12, 0x34};
    for (long long i = 0; i < 4; ++i) {
        auto& slot = expected[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])];
        slot = sl_apply_op(slot, delta_array[static_cast<std::size_t>(i)],
                           req.reduction_op, req.saturating,
                           sl_width_mask(req.value_width_bits));
    }
    CompletionToken token;
    std::string why;
    const bool ok = nvptx.submit(request, token, why) &&
                    nvptx.wait(token, why) && output == expected;
    check(ok, "NVPTX xor-array atomic submission matches oracle");
}

void test_masked_cf(ExecutionBackend& nvptx) {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.masked = true;
    const std::vector<int> index = {0, 1, 2, 3};
    const std::vector<unsigned char> predicate = {1, 0, 1, 0};
    Data output(4, 7);

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.predicate = predicate.data();
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = 4;
    request.mode = ScheduleMode::ConflictFreeParallel;
    request.destination_min = 0;
    request.destination_span = 4;

    Data expected = {7, 7, 7, 7};
    expected[0] += work(0, req.work_scale);
    expected[2] += work(2, req.work_scale);
    CompletionToken token;
    std::string why;
    const bool ok = nvptx.submit(request, token, why) &&
                    nvptx.wait(token, why) && output == expected;
    check(ok, "NVPTX masked CF submission skips predicate-zero iterations");
}

void test_staged_delta_array(ExecutionBackend& staged) {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.delta_kind = SemanticRequirements::DeltaKind::Array;
    const std::vector<int> index = {2, 0, 2, 1};
    Data delta_array = {10, 20, 30, 40};
    Data output(4, 100);

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.delta_array = &delta_array;
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = 4;
    request.mode = ScheduleMode::NearMemoryStaged;
    request.destination_min = 0;
    request.destination_span = 4;

    Data expected(4, 100);
    for (long long i = 0; i < 4; ++i) {
        auto& slot = expected[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])];
        slot = sl_apply_op(slot, delta_array[static_cast<std::size_t>(i)],
                           req.reduction_op, req.saturating,
                           sl_width_mask(req.value_width_bits));
    }
    CompletionToken token;
    std::string why;
    const bool ok = staged.submit(request, token, why) &&
                    staged.wait(token, why) && output == expected;
    check(ok, "NVPTX staged delta-array direct submission matches oracle");
}

void test_atomic_min_rejected(ExecutionBackend& nvptx) {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.reduction_op = SemanticRequirements::ReductionOp::Min;
    const std::vector<int> index = {0, 1};
    Data output = {5, 9};

    ExecutionRequest request;
    request.requirements = &req;
    request.index = {index.data(), index.size()};
    request.output = {output.data(), output.size()};
    request.begin = 0;
    request.end = 2;
    request.mode = ScheduleMode::AtomicParallel;
    request.destination_min = 0;
    request.destination_span = 2;

    CompletionToken token;
    std::string why;
    const bool submitted = nvptx.submit(request, token, why);
    check(!submitted && output == Data({5, 9}),
          "NVPTX atomic rejects min semantics fail-closed");
}

void test_pipelined_direct_submissions(ExecutionBackend& pipelined) {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index_a = {0, 1, 2, 3};
    const std::vector<int> index_b = {4, 5, 6, 7};
    Data output_a(index_a.size(), 0), output_b(8, 0);

    auto make_request = [&](const std::vector<int>& index, Data& output,
                            long long dest_min, long long span) {
        ExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {output.data(), output.size()};
        request.begin = 0;
        request.end = static_cast<long long>(index.size());
        request.mode = ScheduleMode::ConflictFreeParallel;
        request.destination_min = dest_min;
        request.destination_span = span;
        return request;
    };

    CompletionToken token_a, token_b;
    std::string why;
    const bool a_ok = pipelined.submit(
        make_request(index_a, output_a, 0, static_cast<long long>(index_a.size())),
        token_a, why);
    const bool b_ok = pipelined.submit(
        make_request(index_b, output_b, 4, 4), token_b, why);
    check(a_ok && b_ok &&
              token_a.state == ExecutionCompletion::Pending &&
              token_b.state == ExecutionCompletion::Pending,
          "pipelined NVPTX submissions are both in flight before any wait");

    Data expected_a(index_a.size(), 0), expected_b(output_b.size(), 0);
    run_sequential(index_a, expected_a, req.work_scale);
    run_sequential(index_b, expected_b, req.work_scale);
    const bool waited = pipelined.wait(token_a, why) &&
                        pipelined.wait(token_b, why);
    check(waited && output_a == expected_a && output_b == expected_b,
          "pipelined NVPTX submissions match their oracles");
}

void test_pipelined_executor_region(ExecutionBackend& pipelined) {
    Fixture fixture = make_identity_fixture(8192);

    ExecutionBackendSet backends;
    backends.conflict_free = &pipelined;
    backends.pipeline_depth = 2;
    backends.accelerator_kind = AcceleratorKind::Nvptx;
    AcceleratorStats stats;
    execute_fixture(fixture, backends, nullptr, &stats);

    check(fixture.output == sequential_oracle(fixture),
          "NVPTX pipelined executor region matches the sequential oracle");
    check(fixture.pipeline.leases.failed == 0 &&
              fixture.pipeline.leases.submitted ==
                  fixture.pipeline.leases.completed,
          "NVPTX pipelined executor region completes every lease");
    check(stats.iterations ==
              static_cast<long long>(fixture.index.size()),
          "NVPTX pipelined accounting covers every iteration");
}

void test_cost_aware_choice(ExecutionBackend& nvptx) {
    // Cheap NVPTX estimate: the accelerator must be chosen.
    {
        Fixture fixture = make_fixture(8192);
        CostModel model;
        model.nvptx_launch_overhead_ns = 0.0;
        model.nvptx_ns_per_iter = 0.001;
        model.nvptx_transfer_ns_per_byte = 0.0;
        ExecutionBackendSet backends;
        backends.conflict_free = &nvptx;
        backends.accelerator_kind = AcceleratorKind::Nvptx;
        AcceleratorStats stats;
        execute_fixture(fixture, backends, &model, &stats);
        check(fixture.output == sequential_oracle(fixture) &&
                  stats.iterations ==
                      static_cast<long long>(fixture.index.size()),
              "cost-aware choice selects NVPTX where its estimate wins");
    }
    // Prohibitive NVPTX launch cost: the CPU must be chosen, and the
    // result stays correct either way.
    {
        Fixture fixture = make_fixture(8192);
        CostModel model;
        model.nvptx_launch_overhead_ns = 1e12;
        ExecutionBackendSet backends;
        backends.conflict_free = &nvptx;
        backends.accelerator_kind = AcceleratorKind::Nvptx;
        AcceleratorStats stats;
        execute_fixture(fixture, backends, &model, &stats);
        check(fixture.output == sequential_oracle(fixture) &&
                  stats.iterations == 0,
              "cost-aware choice keeps work on the CPU where the "
              "NVPTX estimate loses");
    }
}

void test_backend_stats() {
    // Fresh backend: counters are cumulative per backend instance,
    // so this test must not observe earlier tests' submissions.
    std::string factory_why;
    std::unique_ptr<ExecutionBackend> fresh =
        make_nvptx_backend(factory_why);
    if (!fresh) {
        check(false, "NVPTX backend is available for stats test (" +
                         factory_why + ")");
        return;
    }
    ExecutionBackend& backend = *fresh;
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
        std::string why;
        backend.submit(request, token, why);
        backend.wait(token, why);
    }
    NvptxBackendStats stats;
    const bool queried = query_nvptx_backend_stats(&backend, stats);
    // Per submission: 4 iterations, 4*4 index bytes in +
    // 2*(4*8) span bytes in/out = 80 bytes; two submissions = 160.
    check(queried && stats.submissions == 2 && stats.iterations == 8 &&
              stats.bytes_transferred == 160,
          "NVPTX backend stats count submissions, iterations, and bytes");
    check(!query_nvptx_backend_stats(nullptr, stats),
          "NVPTX stats query rejects a non-NVPTX backend");
}

void test_unsupported_modes_fail_closed(ExecutionBackend& nvptx) {
    const std::vector<int> index = {0, 0, 1, 1};
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    for (ScheduleMode mode :
         {ScheduleMode::NearMemoryStaged, ScheduleMode::Sequential}) {
        Data output(index.size(), 7);
        ExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {output.data(), output.size()};
        request.begin = 0;
        request.end = static_cast<long long>(index.size());
        request.mode = mode;
        request.destination_min = 0;
        request.destination_span = static_cast<long long>(index.size());
        CompletionToken token;
        std::string why;
        const bool submitted = nvptx.submit(request, token, why);
        check(!submitted && output == Data(index.size(), 7),
              "NVPTX rejects unsupported mode " +
                  std::string(mode == ScheduleMode::NearMemoryStaged
                                  ? "staged"
                                  : "sequential") +
                  " and leaves the output untouched");
    }
}

void test_fp_reproducible() {
    // Tree-mirror oracle (same association as the device kernels):
    // gather partials in (destination, iteration) order, apply the
    // fixed pairwise rounds, add segment totals to the initial
    // values. Bitwise comparison, not tolerance.
    const long long n = 4096;
    const long long bins = 64;
    std::vector<int> index(static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) {
        index[static_cast<std::size_t>(i)] = static_cast<int>(i % bins);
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
    for (long long i = 0; i < n; ++i) {
        pairs.emplace_back(index[static_cast<std::size_t>(i)], i);
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<float> sorted_partials(static_cast<std::size_t>(n));
    for (long long k = 0; k < n; ++k) {
        sorted_partials[static_cast<std::size_t>(k)] =
            delta_of(pairs[static_cast<std::size_t>(k)].second);
    }
    std::vector<float> oracle = initial;
    for (long long start = 0; start < n;) {
        long long end = start + 1;
        while (end < n &&
               pairs[static_cast<std::size_t>(end)].first ==
                   pairs[static_cast<std::size_t>(start)].first) {
            ++end;
        }
        const long long len = end - start;
        for (long long offset = 1; offset < len; offset <<= 1) {
            for (long long pos = 0; pos + offset < len; pos += 2 * offset) {
                sorted_partials[static_cast<std::size_t>(start + pos)] +=
                    sorted_partials[static_cast<std::size_t>(start + pos +
                                                              offset)];
            }
        }
        oracle[static_cast<std::size_t>(
            pairs[static_cast<std::size_t>(start)].first)] +=
            sorted_partials[static_cast<std::size_t>(start)];
        start = end;
    }
    auto bitwise_equal = [](const std::vector<float>& a,
                            const std::vector<float>& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(),
                           a.size() * sizeof(float)) == 0;
    };

    std::vector<float> result = initial, again = initial;
    std::string why;
    const bool ok = run_nvptx_fp_reproducible(
        index.data(), index.size(), result.data(), result.size(), 1, why);
    check(ok, "NVPTX FP reproducible run succeeds (" + why + ")");
    check(ok && bitwise_equal(result, oracle),
          "NVPTX FP result bitwise equals the tree oracle");
    const bool ok2 = run_nvptx_fp_reproducible(
        index.data(), index.size(), again.data(), again.size(), 1, why);
    check(ok2 && bitwise_equal(again, result),
          "NVPTX FP result is bitwise reproducible across runs");
}

void test_fp_executor_slot() {
    // Stage-15 FP slot on NVPTX: execute_region_fp leases against the
    // nvptx_fp component and the synchronous submit must reproduce
    // the CPU tree oracle bitwise (mirrors metal_tests.cpp).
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
        {ScheduleMode::AtomicParallel, "nvptx fp executor slot test"}};

    std::vector<float> expected;
    std::string why;
    const bool oracle_ok =
        run_cpu_fp_reproducible(index, initial, expected, 1, why);
    check(oracle_ok, "CPU FP tree oracle computes (nvptx slot test)");

    auto backend = make_nvptx_fp_backend(why);
    check(backend != nullptr,
          "NVPTX FP backend factory succeeds (" + why + ")");
    if (!backend) return;

    LeaseManager leases;
    std::vector<float> A = initial;
    bool started = false;
    const bool ok = execute_region_fp(req, index, A, certs, schedules,
                                      leases, generations, started,
                                      backend.get());
    const bool matches =
        ok && A.size() == expected.size() &&
        std::memcmp(A.data(), expected.data(),
                    expected.size() * sizeof(float)) == 0;
    check(ok && started && matches,
          "NVPTX FP executor slot matches tree oracle");
    check(leases.submitted == 1 && leases.completed == 1 &&
              leases.failed == 0,
          "NVPTX FP executor lease lifecycle complete");
}

void test_fp_plan_nvptx() {
    // Plan D certified execution on NVPTX: tolerances force the
    // executor preflight to build segment plans; the NVPTX plan
    // kernels must reproduce the CPU plan execution bitwise.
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
    std::vector<float> deltas(static_cast<std::size_t>(n));
    std::uint32_t s = 12345;
    for (long long i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        deltas[static_cast<std::size_t>(i)] =
            static_cast<float>((s >> 8) & 0xffffffu) / 8388608.0f - 1.0f;
    }

    auto make_req = [&](bool deterministic) {
        SemanticRequirements req =
            parse_requirements(make_entry(1, "8899aabbccddeeff"));
        req.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
        req.numerical_mode = "relaxed";
        req.window_size = static_cast<int>(n);
        req.max_inspected_elements = n;
        req.max_certificate_bytes = 1 << 20;
        req.fp_error_tolerance_rel = deterministic ? 1e-3 : 1e-5;
        req.fp_deterministic_cross_device = deterministic;
        return req;
    };

    std::string why;
    auto nvptx_backend = make_nvptx_fp_backend(why);
    check(nvptx_backend != nullptr,
          "NVPTX FP plan backend factory succeeds (" + why + ")");
    if (!nvptx_backend) return;
    auto cpu_backend = make_cpu_fp_backend();

    const ObjectGenerations generations{1, 1};
    for (bool deterministic : {false, true}) {
        const SemanticRequirements req = make_req(deterministic);
        std::vector<Certificate> certs{evaluate_window(
            req, index, initial.size(), 0, 0, n, generations)};
        std::vector<ScheduleDecision> schedules{
            {ScheduleMode::AtomicParallel, "nvptx fp plan test"}};
        const char *label = deterministic ? "deterministic" : "certified";

        std::vector<float> expected = initial;
        {
            LeaseManager leases;
            bool started = false;
            const bool ok = execute_region_fp(
                req, index, expected, certs, schedules, leases, generations,
                started, cpu_backend.get(), true, &deltas);
            check(ok && started, std::string("CPU FP plan executes (") +
                                     label + ")");
        }
        LeaseManager leases;
        std::vector<float> got = initial;
        bool started = false;
        const bool ok = execute_region_fp(
            req, index, got, certs, schedules, leases, generations, started,
            nvptx_backend.get(), true, &deltas);
        const bool matches =
            ok && got.size() == expected.size() &&
            std::memcmp(got.data(), expected.data(),
                        expected.size() * sizeof(float)) == 0;
        check(ok && started && matches,
              std::string("NVPTX FP plan bitwise equals CPU plan (") +
                  label + ")");
        check(leases.submitted == 1 && leases.completed == 1 &&
                  leases.failed == 0,
              std::string("NVPTX FP plan lease lifecycle complete (") +
                  label + ")");
    }
}

void test_fp_resident_backend() {
    // FP resident backend: module/allocations cached across
    // submits; copy-ins still happen, so host-mutated deltas
    // between submits must be honoured (soundness contract).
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
    std::vector<float> deltas(static_cast<std::size_t>(n));
    std::uint32_t s = 999;
    for (long long i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        deltas[static_cast<std::size_t>(i)] =
            static_cast<float>((s >> 8) & 0xffffffu) / 8388608.0f - 1.0f;
    }
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    req.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    req.numerical_mode = "relaxed";
    req.window_size = static_cast<int>(n);
    req.max_inspected_elements = n;
    req.max_certificate_bytes = 1 << 20;
    req.fp_error_tolerance_rel = 1e-5;
    const ObjectGenerations generations{1, 1};
    std::vector<Certificate> certs{evaluate_window(
        req, index, initial.size(), 0, 0, n, generations)};
    std::vector<ScheduleDecision> schedules{
        {ScheduleMode::AtomicParallel, "nvptx fp resident test"}};

    std::string why;
    auto resident = make_nvptx_fp_resident_backend(why);
    check(resident != nullptr,
          "NVPTX FP resident backend factory succeeds (" + why + ")");
    if (!resident) return;
    auto cpu_backend = make_cpu_fp_backend();
    auto run_one = [&](FloatExecutionBackend* be,
                       const std::vector<float>& d,
                       std::vector<float>& out) {
        out = initial;
        LeaseManager leases;
        bool started = false;
        return execute_region_fp(req, index, out, certs, schedules, leases,
                                 generations, started, be, true, &d) &&
               started;
    };
    std::vector<float> expected, got;
    const bool ok1 = run_one(cpu_backend.get(), deltas, expected);
    const bool ok2 = run_one(resident.get(), deltas, got);
    check(ok1 && ok2 && got.size() == expected.size() &&
              std::memcmp(got.data(), expected.data(),
                          expected.size() * sizeof(float)) == 0,
          "NVPTX FP resident first submit bitwise equals CPU plan");
    deltas[0] += 12345.0f;
    deltas[static_cast<std::size_t>(n - 1)] -= 999.0f;
    const bool ok3 = run_one(cpu_backend.get(), deltas, expected);
    const bool ok4 = run_one(resident.get(), deltas, got);
    check(ok3 && ok4 && got.size() == expected.size() &&
              std::memcmp(got.data(), expected.data(),
                          expected.size() * sizeof(float)) == 0,
          "NVPTX FP resident honours host-mutated deltas on resubmit");
}

void test_tma_tile_copy() {
    // TMA data path: cp.async.bulk.tensor global->shared->global
    // tile copy verified against the host oracle. Devices or
    // drivers without TMA report the documented skip prefix.
    std::string why;
    const bool ok = nvptx_tma_tile_copy_probe(why);
    const bool unavailable = why.rfind("NVPTX TMA unavailable", 0) == 0;
    check(ok || unavailable,
          "NVPTX TMA tile copy via shared memory" +
              (ok ? std::string{}
                  : std::string(" (skipped: ") + why + ")"));
}

void test_resident_backend() {
    // Resident mode: second submit with identical host buffers
    // skips copy-ins (stats bytes drop by index+span), results
    // accumulate identically; a different buffer re-uploads.
    std::string why;
    auto resident = make_nvptx_resident_backend(why);
    check(resident != nullptr,
          std::string("resident NVPTX backend available (") +
              (resident ? "" : why) + ")");
    if (!resident) return;
    SemanticRequirements req =
        parse_requirements(make_entry(1, "8899aabbccddeeff"));
    const std::vector<int> index = {0, 1, 2, 3};
    Data output(index.size(), 0);
    auto make_req = [&](Data& out) {
        ExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {out.data(), out.size()};
        request.begin = 0;
        request.end = 4;
        request.mode = ScheduleMode::ConflictFreeParallel;
        request.destination_min = 0;
        request.destination_span = 4;
        return request;
    };
    Data expected(index.size(), 0);
    run_sequential(index, expected, req.work_scale);

    CompletionToken token;
    std::string w2;
    NvptxBackendStats s1, s2;
    const bool ok1 = resident->submit(make_req(output), token, w2) &&
                     resident->wait(token, w2);
    const Data after_first = output;  // snapshot before submit 2
    const bool q1 = query_nvptx_backend_stats(resident.get(), s1);
    const bool ok2 = resident->submit(make_req(output), token, w2) &&
                     resident->wait(token, w2);
    const bool q2 = query_nvptx_backend_stats(resident.get(), s2);
    Data doubled(index.size(), 0);
    for (std::size_t i = 0; i < index.size(); ++i)
        doubled[i] = expected[i] * 2;
    check(ok1 && after_first == expected,
          "resident NVPTX first submit matches oracle");
    check(ok2 && output == doubled,
          "resident NVPTX second submit accumulates identically");
    // Standard accounting is 80 bytes/submit (16 index + 2*32 span).
    // Resident: first 80, second only the 32-byte copy-back = 112.
    check(q1 && q2 && s1.bytes_transferred == 80 &&
              s2.bytes_transferred == 112 && s2.submissions == 2,
          "resident NVPTX skips copy-in bytes on repeat submit");

    // A different host buffer must re-upload and be correct.
    Data output2(index.size(), 0);
    const bool ok3 = resident->submit(make_req(output2), token, w2) &&
                     resident->wait(token, w2);
    check(ok3 && output2 == expected,
          "resident NVPTX new buffer re-uploads correctly");
}

void test_c_api_nvptx() {
    // Additive C ABI: sl_run_workload_ex with NVPTX modes (4 =
    // cost-aware, 3 = forced) executes the contract workload on
    // the GPU and matches the sequential work() oracle.
    namespace fs = std::filesystem;
    const fs::path path = fs::temp_directory_path() / "sl_nvptx_capi_contract.json";
    {
        std::ofstream out(path);
        out << make_entry(1, "8899aabbccddeeff");
    }
    SlContext *ctx = sl_create_context(path.string().c_str());
    check(ctx != nullptr,
          std::string("C API context from contract file (") +
              (ctx ? "" : sl_last_error()) + ")");
    if (!ctx) return;

    const std::size_t n = 512;
    std::vector<int> index(n);
    for (std::size_t i = 0; i < n; ++i) {
        index[i] = static_cast<int>((i * 7) % 64);
    }
    Data expected(64, 0);
    for (std::size_t i = 0; i < n; ++i) {
        expected[static_cast<std::size_t>(index[i])] +=
            work(static_cast<long long>(i), 1);
    }
    for (int mode : {4, 3}) {
        std::vector<std::uint64_t> output(64, 0);
        const int rc = sl_run_workload_ex(ctx, index.data(), n, output.data(),
                                          output.size(), mode);
        check(rc == 0 && output == expected,
              std::string("C API NVPTX workload (mode ") +
                  std::to_string(mode) + ") matches sequential oracle" +
                  (rc == 0 ? "" : std::string(": ") + sl_last_error()));
    }
    sl_destroy_context(ctx);
    std::error_code ec;
    fs::remove(path, ec);
}

void test_invalid_span_fails_closed(ExecutionBackend& nvptx) {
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
    check(!nvptx.submit(request, token, why),
          "NVPTX rejects a destination span outside the output");
    check(output == Data(index.size(), 0),
          "invalid-span submission leaves the output untouched");
}

}  // namespace

int run_nvptx_tests() {
    std::cout << "NVPTX backend tests (conflict-free, atomic, staged, "
                 "cost-aware, pipelined)\n";

    std::string why;
    std::unique_ptr<ExecutionBackend> nvptx = make_nvptx_backend(why);
    if (!nvptx) {
        std::cout << "SKIP: NVPTX backend unavailable (" << why << ")\n";
        return 0;
    }

    const std::string device = nvptx_backend_description();
    std::cout << "NVPTX device: "
              << (device.empty() ? "<unknown>" : device) << "\n";

    std::unique_ptr<ExecutionBackend> staged =
        make_nvptx_staged_backend(why);
    if (!staged) {
        check(false, "NVPTX staged backend is available (" + why + ")");
    }
    std::unique_ptr<ExecutionBackend> pipelined =
        make_nvptx_pipelined_backend(why);
    if (!pipelined) {
        check(false,
              "NVPTX pipelined backend is available (" + why + ")");
    }

    test_capability_declaration(*nvptx);
    if (staged) test_staged_capability(*staged);
    test_executor_region(*nvptx);
    test_atomic_executor_region(*nvptx);
    if (staged) test_staged_executor_region(*staged);
    test_atomic_direct_submission(*nvptx);
    if (staged) {
        test_staged_direct_submission(*staged);
        test_staged_tma_direct(*staged);
        test_staged_sparse_direct_submission(*staged);
    }
    test_direct_subspan_and_poll(*nvptx);
    test_direct_vec2_contiguous(*nvptx);
    test_direct_delta_array_cf(*nvptx);
    test_direct_constant_sub_atomic(*nvptx);
    test_atomic_xor_delta(*nvptx);
    test_masked_cf(*nvptx);
    test_atomic_min_rejected(*nvptx);
    if (staged) test_staged_delta_array(*staged);
    if (pipelined) {
        test_pipelined_direct_submissions(*pipelined);
        test_pipelined_executor_region(*pipelined);
    }
    test_cost_aware_choice(*nvptx);
    test_fp_reproducible();
    test_fp_executor_slot();
    test_fp_plan_nvptx();
    test_fp_resident_backend();
    test_tma_tile_copy();
    test_resident_backend();
    test_c_api_nvptx();
    test_backend_stats();
    test_unsupported_modes_fail_closed(*nvptx);
    test_invalid_span_fails_closed(*nvptx);

    if (failures == 0) {
        std::cout << "ALL NVPTX BACKEND TESTS PASSED\n";
        return 0;
    }
    std::cout << "NVPTX BACKEND TESTS FAILED (" << failures << ")\n";
    return 1;
}
