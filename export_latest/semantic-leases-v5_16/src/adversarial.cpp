#include "semantic_leases.hpp"

int run_adversarial_tests(const SemanticRequirements& base_req) {
    int failures = 0;
    auto check = [&failures](bool ok, const std::string& name) {
        std::cout << (ok ? "PASS: " : "FAIL: ") << name << "\n";
        if (!ok) ++failures;
    };

    SemanticRequirements req = base_req;
    req.window_size = 4;
    req.max_inspected_elements = 4096;
    req.max_certificate_bytes = 4096;
    req.minimum_parallel_iterations = 1;
    const ObjectGenerations gen{1, 1};
    const Component cpu = make_cpu_component();

    // --- 1a. Forged bounds claim ---
    {
        const std::vector<int> idx = {0, 99, 1, 2};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        check(cert.bounds_status == EvidenceStatus::Disproved,
              "forged-bounds setup: evaluator disproves bounds");
        cert.bounds_status = EvidenceStatus::Proved;
        cert.distinct_status = EvidenceStatus::Proved;
        cert.claims = {"bounded_indices_proved", "distinct_write_indices_proved"};
        cert.inspected_elements = 4;
        cert.distinct_destinations = 4;
        cert.certificate_bytes = measure_certificate_bytes(cert);
        std::string why;
        check(!validate_certificate(cert, req, idx, 4, gen, why),
              "forged bounds certificate rejected (" + why + ")");
    }

    // --- 1b. Forged distinctness claim ---
    {
        const std::vector<int> idx = {0, 0, 1, 2};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        check(cert.distinct_status == EvidenceStatus::Disproved,
              "forged-distinct setup: evaluator disproves distinctness");
        cert.distinct_status = EvidenceStatus::Proved;
        cert.claims = {"bounded_indices_proved", "distinct_write_indices_proved"};
        cert.distinct_destinations = 4;
        cert.certificate_bytes = measure_certificate_bytes(cert);
        std::string why;
        check(!validate_certificate(cert, req, idx, 4, gen, why),
              "forged distinctness certificate rejected (" + why + ")");
    }

    // --- 1c. Genuine certificate accepted ---
    {
        const std::vector<int> idx = {0, 1, 2, 3};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        std::string why;
        check(validate_certificate(cert, req, idx, 4, gen, why),
              "genuine certificate accepted");
    }

    // --- 2. Stale lease / revocation + fallback ---
    {
        const std::vector<int> idx = {0, 1, 2, 3, 0, 1, 2, 3};
        Data A(4, 0), expected(4, 0);
        run_sequential(idx, expected, 1);

        auto certs = evaluate_region(req, idx, A, gen);
        LeaseManager manager;
        bool all_issued = true;
        for (const auto& c : certs) {
            const Permission perm = determine_permission(c, req);
            all_issued &= manager.issue(c, cpu, perm, gen, req);
        }
        check(all_issued && manager.issued == 2, "stale-lease setup: leases issued");

        ObjectGenerations mutated = gen;
        mutated.data_generation++;  // simulate object mutation
        manager.revoke_stale(mutated);
        check(manager.revoked == 2 &&
                  !manager.is_usable(1, 0, 0, mutated) &&
                  !manager.is_usable(1, 1, 0, mutated),
              "stale leases revoked after generation change");

        std::vector<ScheduleDecision> schedules(
            certs.size(), {ScheduleMode::ConflictFreeParallel, "test"});
        bool started = true;
        execute_region_v5(req, idx, A, certs, schedules, manager, mutated, started);
        check(!started, "execution prevented with revoked leases");
        check(A == Data(4, 0), "no application work performed with revoked leases");

        run_sequential(idx, A, 1);
        check(A == expected, "sequential fallback correct after revocation");
    }

    // --- 3. Insufficient evidence (budget) ---
    {
        SemanticRequirements tiny = req;
        tiny.max_inspected_elements = 2;
        const std::vector<int> idx(4, 0);
        Certificate cert = evaluate_window(tiny, idx, 4, 0, 0, 4, gen);
        check(cert.bounds_status == EvidenceStatus::Unknown &&
                  cert.distinct_status == EvidenceStatus::Unknown,
              "budget exhaustion yields Unknown, not Disproved");
        LeaseManager manager;
        const Permission perm = determine_permission(cert, tiny);
        check(perm == Permission::None &&
                  !manager.issue(cert, cpu, perm, gen, tiny) &&
                  manager.issued == 0,
              "no permission or lease from insufficient evidence");
    }

    // --- 4. conflict_free=required never degrades to atomic ---
    {
        SemanticRequirements required = req;
        required.conflict_free = "required";
        const std::vector<int> idx = {0, 0, 1, 2};
        Certificate cert = evaluate_window(required, idx, 4, 0, 0, 4, gen);
        check(cert.bounds_status == EvidenceStatus::Proved &&
                  cert.distinct_status == EvidenceStatus::Disproved &&
                  determine_permission(cert, required) ==
                      Permission::SequentialConventional,
              "required conflict-free -> sequential, never atomic");
    }

    // --- 5. Strict reduction semantics gate atomic eligibility ---
    {
        const std::vector<int> idx = {0, 0, 1, 2};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        const Permission perm = determine_permission(cert, req);
        check(perm == Permission::AtomicReduction &&
                  component_eligible(cpu, perm, 4, req),
              "integer modular addition: atomic eligible");

        SemanticRequirements relaxed = req;
        relaxed.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
        relaxed.numerical_mode = "strict";
        check(!component_eligible(cpu, perm, 4, relaxed),
              "relaxed FP semantics: integer CPU not eligible");
    }

    // --- 6. Lease identity (region, window, component) ---
    {
        const std::vector<int> idx = {0, 1, 2, 3};
        Certificate c1 = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        Certificate c2 = c1;
        c2.region_id = 2;
        c2.certificate_bytes = measure_certificate_bytes(c2);
        LeaseManager manager;
        const Permission perm = Permission::ConflictFreeParallel;
        manager.issue(c1, cpu, perm, gen, req);
        SemanticRequirements req2 = req;
        req2.region_id = 2;
        manager.issue(c2, cpu, perm, gen, req2);
        check(manager.find(1, 0, 0) != nullptr &&
                  manager.find(2, 0, 0) != nullptr &&
                  manager.find(1, 0, 0) != manager.find(2, 0, 0) &&
                  manager.find(1, 0, 1) == nullptr,
              "leases distinguished by region/window/component");
        manager.revoke_window(1, 0, 0);
        check(!manager.is_usable(1, 0, 0, gen) &&
                  manager.is_usable(2, 0, 0, gen),
              "revoking one region's lease leaves the other usable");
    }

    // --- 7. Ineligible atomic permission -> sequential fallback ---
    {
        SemanticRequirements fp = req;
        fp.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointStrict;
        const BenchmarkSample sample =
            run_v5_trial(8, "collide", fp, 1, CostModel{});
        check(sample.correct && sample.application_work_started &&
                  sample.atomic_windows == 0 && sample.sequential_windows > 0,
              "ineligible atomic permission falls back to sequential, correct");
    }

    // --- 8. Concurrent mutation DURING leased execution ---
    // Mutator synchronises on the lease ownership mutex: while
    // execution holds it, mutation/invalidation cannot interleave
    // between generation check and use (TOCTOU model).
    {
        const std::vector<int> idx = {0, 1, 2, 3, 3, 2, 1, 0};
        Data A(4, 0), expected(4, 0);
        run_sequential(idx, expected, 1);

        auto certs = evaluate_region(req, idx, A, gen);
        LeaseManager manager;
        for (const auto& c : certs) {
            manager.issue(c, cpu, determine_permission(c, req), gen, req);
        }
        std::vector<ScheduleDecision> schedules(
            certs.size(), {ScheduleMode::ConflictFreeParallel, "test"});

        std::atomic<int> seq{0};
        std::atomic<bool> inside{false};
        std::atomic<bool> attempting{false};
        ObjectGenerations mutated = gen;

        std::function<void()> hook = [&]() {
            inside.store(true);
            seq.store(1);
            while (!attempting.load()) std::this_thread::yield();
        };

        bool started = false;
        std::thread worker([&]() {
            execute_region_v5(req, idx, A, certs, schedules, manager, gen,
                              started, &hook);
        });
        std::thread mutator([&]() {
            while (!inside.load()) std::this_thread::yield();
            attempting.store(true);
            std::lock_guard<std::mutex> lock(*manager.ownership_mutex);
            mutated.data_generation++;
            seq.store(2);
            manager.revoke_stale(mutated);
        });
        worker.join();
        mutator.join();

        check(started && A == expected,
              "concurrent mutation during execution: leased work completes correctly");
        check(seq.load() == 2,
              "concurrent mutation sequenced after in-lock execution point");
        check(manager.revoked == 0,
              "mutation after execution: leases already expired, none revoked mid-flight");
    }

    // --- 9. Concurrent mutation COMPLETED before execution ---
    {
        const std::vector<int> idx = {0, 1, 2, 3, 3, 2, 1, 0};
        Data A(4, 0), expected(4, 0);
        run_sequential(idx, expected, 1);

        auto certs = evaluate_region(req, idx, A, gen);
        LeaseManager manager;
        for (const auto& c : certs) {
            manager.issue(c, cpu, determine_permission(c, req), gen, req);
        }
        ObjectGenerations mutated = gen;
        std::thread mutator([&]() {
            std::lock_guard<std::mutex> lock(*manager.ownership_mutex);
            mutated.data_generation++;
            manager.revoke_stale(mutated);
        });
        mutator.join();

        std::vector<ScheduleDecision> schedules(
            certs.size(), {ScheduleMode::ConflictFreeParallel, "test"});
        bool started = true;
        execute_region_v5(req, idx, A, certs, schedules, manager, mutated, started);
        check(!started && A == Data(4, 0) &&
                  manager.revoked == static_cast<long long>(certs.size()),
              "mutation before execution: leases revoked, no work");

        run_sequential(idx, A, 1);
        check(A == expected,
              "mutation before execution: sequential fallback correct");
    }

    // --- 10. Near-memory staged execution correctness ---
    {
        const std::vector<int> idx = {0, 0, 1, 1, 2, 2};
        Data staged(3, 0), expected(3, 0);
        run_sequential(idx, expected, 1);
        NearMemoryStats stats;
        execute_near_memory_window(idx, 0, 6, staged, &stats, -1, 0, 1);
        check(staged == expected && stats.staged_windows == 1,
              "near-memory staged reduction correct on duplicates");
    }

    // --- 11. Cost estimator ordering (V5.5, recalibrated) ---
    {
        // 4096-iteration colliding window: footprint/span 2048.
        std::vector<int> idx(4096);
        for (int i = 0; i < 4096; ++i) idx[static_cast<std::size_t>(i)] = i / 2;
        SemanticRequirements big_req = req;
        big_req.window_size = 4096;
        Certificate cert = evaluate_window(big_req, idx, 4096, 0, 0, 4096, gen);
        const CostEstimates one_thread =
            estimate_costs(cert, req, 1, CostModel{});
        const CostEstimates many_threads =
            estimate_costs(cert, req, 16, CostModel{});
        check(cert.distinct_status == EvidenceStatus::Disproved &&
                  one_thread.near_memory_ms < one_thread.cpu_atomic_ms &&
                  many_threads.cpu_atomic_ms < many_threads.near_memory_ms,
              "cost estimator: near-memory wins at 1 thread, CPU at 16");
    }

    // --- 12. Forged footprint-span certificate rejected ---
    {
        const std::vector<int> idx = {0, 1, 2, 3};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        cert.destination_span += 10;
        cert.certificate_bytes = measure_certificate_bytes(cert);
        std::string why;
        check(!validate_certificate(cert, req, idx, 4, gen, why),
              "forged span certificate rejected (" + why + ")");
    }

    // --- 13. Dense hint mismatch falls back to hash staging ---
    {
        const std::vector<int> idx = {5, 6, 5};
        Data staged(8, 0), expected(8, 0);
        run_sequential(idx, expected, 1);
        NearMemoryStats stats;
        // Deliberately wrong hint range [0, 2): destinations 5,6 are
        // outside it, so dense staging must be abandoned safely.
        execute_near_memory_window(idx, 0, 3, staged, &stats, 0, 2, 1);
        check(staged == expected && stats.hash_staged_windows == 1 &&
                  stats.dense_staged_windows == 0,
              "dense hint mismatch falls back to hash staging, correct");
    }

    // --- 14. Permission lattice and set-based matching (V5.12) ---
    {
        check(permission_rank(Permission::None) <
                      permission_rank(Permission::SequentialConventional) &&
                  permission_rank(Permission::SequentialConventional) <
                      permission_rank(Permission::AtomicReduction) &&
                  permission_rank(Permission::AtomicReduction) <
                      permission_rank(Permission::ConflictFreeParallel),
              "permission lattice is totally ordered");

        check(permission_allows(Permission::ConflictFreeParallel,
                                Permission::AtomicReduction) &&
                  !permission_allows(Permission::AtomicReduction,
                                     Permission::ConflictFreeParallel),
              "permission_allows respects the lattice");

        check(permission_join(Permission::AtomicReduction,
                              Permission::ConflictFreeParallel) ==
                      Permission::ConflictFreeParallel &&
                  permission_meet(Permission::AtomicReduction,
                                  Permission::ConflictFreeParallel) ==
                      Permission::AtomicReduction,
              "permission join/meet");

        const Component cpu = make_cpu_component();
        const Component near_memory = make_near_memory_component();
        check(guarantees_match(RequiresConflictFree, cpu) &&
                  !guarantees_match(RequiresConflictFree, near_memory),
              "set-based matching distinguishes component guarantees");
    }

    // --- 15. Strict floating-point reduction is not atomic-safe ---
    {
        Certificate cert;
        cert.bounds_status = EvidenceStatus::Proved;
        cert.distinct_status = EvidenceStatus::Disproved;

        SemanticRequirements fp = req;
        fp.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointStrict;
        fp.numerical_mode = "strict";
        check(determine_permission(cert, fp) ==
                  Permission::SequentialConventional,
              "strict FP duplicates -> sequential only");

        SemanticRequirements relaxed = fp;
        relaxed.numerical_mode = "relaxed";
        check(determine_permission(cert, relaxed) ==
                  Permission::AtomicReduction,
              "relaxed FP duplicates -> atomic permitted");

        SemanticRequirements integer = req;
        integer.reduction_semantics =
            SemanticRequirements::ReductionSemantics::IntegerModularAddition;
        check(determine_permission(cert, integer) ==
                  Permission::AtomicReduction,
              "integer-modular duplicates -> atomic permitted");
    }

    // --- 16. Revocation causes (V5.14) ---
    {
        const std::vector<int> idx = {0, 1, 2, 3};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        cert.certificate_bytes = measure_certificate_bytes(cert);

        LeaseManager ownership;
        ownership.issue(cert, cpu, Permission::ConflictFreeParallel, gen, req);
        ownership.revoke_ownership_loss();
        check(ownership.revoked_ownership_loss == 1 &&
                  !ownership.is_usable(1, 0, 0, gen),
              "ownership loss revokes leases");

        Data out(4, 0);
        bool started = true;
        const std::vector<Certificate> certs = {cert};
        const std::vector<ScheduleDecision> schedules = {
            {ScheduleMode::ConflictFreeParallel, "test"}};
        execute_region_v5(req, idx, out, certs, schedules, ownership, gen,
                          started);
        check(!started && out == Data(4, 0),
              "revoked-by-ownership-loss leases cannot execute");

        LeaseManager failure;
        failure.issue(cert, cpu, Permission::ConflictFreeParallel, gen, req);
        failure.issue(cert, make_near_memory_component(),
                      Permission::AtomicReduction, gen, req);
        failure.revoke_component_failure(1);
        check(failure.revoked_component_failure == 1 &&
                  failure.is_usable(1, 0, 0, gen) &&
                  !failure.is_usable(1, 0, 1, gen),
              "component failure revokes only that component's leases");

        LeaseManager migration;
        migration.issue(cert, cpu, Permission::ConflictFreeParallel, gen, req);
        migration.revoke_migration();
        check(migration.revoked_migration == 1 &&
                  !migration.is_usable(1, 0, 0, gen),
              "migration revokes leases");

        LeaseManager generation;
        generation.issue(cert, cpu, Permission::ConflictFreeParallel, gen, req);
        ObjectGenerations mutated = gen;
        mutated.data_generation++;
        generation.revoke_stale(mutated);
        check(generation.revoked_generation_change == 1,
              "generation-change revocation counted by cause");
    }

    // --- 17. Reproducible reduction tier (V5.15) ---
    {
        check(permission_rank(Permission::AtomicReduction) <
                      permission_rank(Permission::ReproducibleReduction) &&
                  permission_rank(Permission::ReproducibleReduction) <
                      permission_rank(Permission::ConflictFreeParallel),
              "reproducible reduction lies between atomic and conflict-free");

        const Component cpu = make_cpu_component();
        const Component reproducible = make_reproducible_component();

        SemanticRequirements required = req;
        required.requires_reproducible_reduction = true;
        check(!component_eligible(cpu, Permission::AtomicReduction, 4, required) &&
                  component_eligible(reproducible, Permission::AtomicReduction,
                                     4, required),
              "reproducible requirement selects the reproducible engine");

        SemanticRequirements optional = req;
        optional.requires_reproducible_reduction = false;
        check(component_eligible(cpu, Permission::AtomicReduction, 4, optional),
              "without the requirement, CPU remains atomic-eligible");
    }

    // --- 18. Lease scopes and data-movement actions (V5.16) ---
    {
        // Duplicates are needed so the certificate earns an atomic
        // permission (a distinct window would be conflict-free and
        // could not schedule staged execution).
        const std::vector<int> idx = {0, 0, 1, 2};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        cert.certificate_bytes = measure_certificate_bytes(cert);

        // Scope determines lifespan.
        LeaseManager scoped;
        scoped.issue(cert, cpu, Permission::ConflictFreeParallel, gen, req,
                     LeaseScope::Window);
        scoped.issue(cert, cpu, Permission::ConflictFreeParallel, gen, req,
                     LeaseScope::Invocation);
        scoped.issue(cert, cpu, Permission::ConflictFreeParallel, gen, req,
                     LeaseScope::Process);
        // Only one lease per (region, window, component) identity
        // exists, so scope is tested one manager at a time.
        LeaseManager window_scope;
        window_scope.issue(cert, cpu, Permission::ConflictFreeParallel, gen,
                           req, LeaseScope::Window);
        window_scope.expire_any_component(1, 0);
        check(!window_scope.is_usable(1, 0, 0, gen),
              "window-scoped lease expires at window completion");

        LeaseManager invocation_scope;
        invocation_scope.issue(cert, cpu, Permission::ConflictFreeParallel,
                               gen, req, LeaseScope::Invocation);
        invocation_scope.expire_invocation_scoped();
        check(!invocation_scope.is_usable(1, 0, 0, gen),
              "invocation-scoped lease expires at invocation end");

        LeaseManager process_scope;
        process_scope.issue(cert, cpu, Permission::ConflictFreeParallel, gen,
                            req, LeaseScope::Process);
        process_scope.expire_invocation_scoped();
        check(process_scope.is_usable(1, 0, 0, gen),
              "process-scoped lease survives invocation end");

        // Data-movement action gating.
        LeaseManager compute_only;
        compute_only.issue(cert, make_near_memory_component(),
                           Permission::AtomicReduction, gen, req,
                           LeaseScope::Window, LeaseCompute);
        Data out(4, 0);
        bool started = true;
        const std::vector<Certificate> certs = {cert};
        const std::vector<ScheduleDecision> schedules = {
            {ScheduleMode::NearMemoryStaged, "test"}};
        execute_region_v5(req, idx, out, certs, schedules, compute_only, gen,
                          started);
        check(!started && out == Data(4, 0),
              "staged execution requires the stage-data action");

        LeaseManager staging_action;
        staging_action.issue(cert, make_near_memory_component(),
                             Permission::AtomicReduction, gen, req,
                             LeaseScope::Window,
                             LeaseCompute | LeaseStageData);
        Data out2(4, 0);
        bool started2 = false;
        execute_region_v5(req, idx, out2, certs, schedules, staging_action,
                          gen, started2);
        Data expected(4, 0);
        run_sequential(idx, expected, req.work_scale);
        check(started2 && out2 == expected,
              "stage-data action authorises staged execution");
    }

    std::cout << (failures == 0 ? "ALL ADVERSARIAL TESTS PASSED\n"
                                : "ADVERSARIAL TESTS FAILED\n");
    return failures;
}
