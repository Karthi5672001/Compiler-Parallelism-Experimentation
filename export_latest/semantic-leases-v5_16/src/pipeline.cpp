#include "semantic_leases.hpp"

V5RunResult run_v5_pipeline(const SemanticRequirements& req,
                            const int* index,
                            std::size_t index_n,
                            const uint64_t* A_data,
                            std::size_t array_size,
                            const ObjectGenerations& generations,
                            const CostModel& model) {
    V5RunResult out;

    // Ranked destinations (schema v2): materialise the flat
    // stream row*row_stride+idx once; evidence/validation then
    // see ordinary flat destinations. The alias obligation is
    // still discharged against the CALLER's index buffer below
    // (the materialised copy would trivially look disjoint).
    std::vector<int> ranked_owned;
    const int* alias_index = index;
    if (req.row_stride_elems > 0) {
        if (req.trip_count <= 0) {
            out.rejected_region = true;
            return out;
        }
        ranked_owned.resize(index_n);
        const std::size_t stride =
            static_cast<std::size_t>(req.row_stride_elems);
        const std::size_t trip = static_cast<std::size_t>(req.trip_count);
        for (std::size_t i = 0; i < index_n; ++i) {
            ranked_owned[i] =
                static_cast<int>((i / trip) * stride) + index[i];
        }
        index = ranked_owned.data();
    }

    const auto evidence_start = Clock::now();
    out.certs = evaluate_region(req, index, index_n, A_data, array_size,
                                generations);
    if (!ranked_owned.empty()) {
        // Alias verdict must reflect the caller's buffers, not
        // the materialised copy (see above).
        const bool disjoint = byte_ranges_disjoint(
            alias_index, index_n * sizeof(int), A_data,
            array_size * sizeof(std::uint64_t));
        if (!disjoint) {
            for (auto& cert : out.certs)
                cert.alias_status = EvidenceStatus::Disproved;
        }
    }
    const auto evidence_end = Clock::now();
    out.evidence_ms = milliseconds(evidence_start, evidence_end);

    const Component cpu = make_cpu_component();
    const Component near_memory = make_near_memory_component();

    const auto validation_stage_start = Clock::now();

    // V5.7: windows are validated independently, so validate them
    // across the OpenMP team. The reduction is deterministic (count
    // of failures), so the decision is identical to the serial loop.
    if (req.independent_validation) {
        int invalid_certificates = 0;
        const long long window_total =
            static_cast<long long>(out.certs.size());

        #pragma omp parallel for schedule(static) reduction(+:invalid_certificates)
        for (long long w = 0; w < window_total; ++w) {
            std::string why;
            if (!validate_certificate(out.certs[static_cast<std::size_t>(w)],
                                      req, index, index_n, array_size, generations, why,
                                      A_data, array_size)) {
                ++invalid_certificates;
            }
        }

        out.certificates_valid = (invalid_certificates == 0);
    }
    else {
        // Trusted-evaluator mode (V5.13): the evaluator's certificates
        // are accepted without an independent check. Faster, but the
        // evaluator moves into the trusted computing base.
        out.certificates_valid = true;
    }

    const auto validation_stage_end = Clock::now();
    out.certificate_validation_ms =
        milliseconds(validation_stage_start, validation_stage_end);

    const auto lease_stage_start = Clock::now();

    out.permissions.reserve(out.certs.size());
    out.schedules.reserve(out.certs.size());
    out.plans.reserve(out.certs.size());

    bool any_unsafe = !out.certificates_valid;
    for (const auto& cert : out.certs) {
        if (cert.bounds_status != EvidenceStatus::Proved) any_unsafe = true;
        if (cert.alias_status == EvidenceStatus::Disproved) any_unsafe = true;
    }
    out.rejected_region = any_unsafe;

    auto base_plan = [](const Certificate& cert,
                        const SemanticRequirements& req, ScheduleMode mode,
                        int component_id, Permission permission,
                        const std::string& reason) {
        ExecutionPlan plan;
        plan.region_id = cert.region_id;
        plan.window_id = cert.window_id;
        plan.window_begin = cert.window_begin;
        plan.window_end = cert.window_end;
        plan.mode = mode;
        plan.component_id = component_id;
        plan.permission = permission;
        plan.requirements_hash = req.requirements_hash;
        plan.reason = reason;
        return plan;
    };

    if (!any_unsafe) {
        for (const auto& cert : out.certs) {
            const Permission perm = determine_permission(cert, req);
            out.permissions.push_back(perm);
            const long long iters = cert.window_end - cert.window_begin;

            // Sequential fallback is a plan too: it must pass the same
            // evidence checks (bounds, alias, hash) before it can run.
            ExecutionPlan sequential = base_plan(
                cert, req, ScheduleMode::Sequential, 0,
                Permission::SequentialConventional,
                "Conventional sequential execution");

            ExecutionPlan conflict_free;
            bool have_conflict_free = false;
            if (perm == Permission::ConflictFreeParallel) {
                conflict_free = base_plan(
                    cert, req, ScheduleMode::ConflictFreeParallel, 0,
                    Permission::ConflictFreeParallel,
                    "Lease granted; profitability threshold met");
                std::string why;
                have_conflict_free =
                    verify_plan(conflict_free, cert, req, why);
            }

            ExecutionPlan atomic_plan;
            bool have_atomic = false;
            if (perm == Permission::AtomicReduction) {
                atomic_plan = base_plan(
                    cert, req, ScheduleMode::AtomicParallel, 0,
                    Permission::AtomicReduction,
                    "Lease granted; profitability threshold met");
                std::string why;
                have_atomic = verify_plan(atomic_plan, cert, req, why);
            }

            // Capability matching first; cost compares only plans that
            // already passed verify_plan().
            // Stage-15: the near-memory models operate on scalar
            // elements; row-vector regions are never staged.
            const bool nm_eligible =
                req.row_width == 1 &&
                component_eligible(near_memory, perm, iters, req);
            if (nm_eligible) {
                ++out.near_memory_eligible_windows;
            }
            ExecutionPlan near_plan;
            bool have_near = false;
            CostEstimates cost_est;
            if (perm == Permission::AtomicReduction && nm_eligible &&
                req.use_near_memory_model &&
                iters >= req.minimum_parallel_iterations) {
                near_plan = base_plan(
                    cert, req, ScheduleMode::NearMemoryStaged, 1,
                    Permission::AtomicReduction,
                    "Near-memory lease; staged reduction (model)");
                std::string why;
                if (verify_plan(near_plan, cert, req, why)) {
                    switch (req.near_memory_policy) {
                        case SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible:
                            have_near = true;
                            break;
                        case SemanticRequirements::NearMemoryPolicy::Never:
                            have_near = false;
                            break;
                        case SemanticRequirements::NearMemoryPolicy::CostAware:
                            have_near = near_memory_profitable(
                                cert, req, omp_get_max_threads(), model,
                                &cost_est);
                            break;
                    }
                    if (have_near) {
                        near_plan.estimated_cost_ms = cost_est.near_memory_ms;
                        near_plan.dense_staging = cost_est.dense_staging;
                        if (req.near_memory_policy ==
                            SemanticRequirements::NearMemoryPolicy::CostAware) {
                            near_plan.reason +=
                                "; est_nm_ms=" +
                                std::to_string(cost_est.near_memory_ms) +
                                " est_cpu_ms=" +
                                std::to_string(cost_est.cpu_atomic_ms) +
                                (cost_est.dense_staging ? "; dense-staging"
                                                        : "; hash-staging");
                        }
                    }
                }
            }

            ExecutionPlan chosen = sequential;
            if (have_conflict_free) {
                chosen = conflict_free;
            }
            else if (have_near) {
                chosen = near_plan;
            }
            else if (have_atomic) {
                chosen = atomic_plan;
            }
            else if (perm != Permission::SequentialConventional) {
                chosen.reason =
                    "No eligible component for permission; sequential fallback";
            }

            // Profitability threshold: a legal parallel lease below the
            // threshold is still issued, but scheduled sequentially
            // (V5.1 policy, preserved).
            if ((chosen.mode == ScheduleMode::ConflictFreeParallel ||
                 chosen.mode == ScheduleMode::AtomicParallel ||
                 chosen.mode == ScheduleMode::NearMemoryStaged) &&
                iters < req.minimum_parallel_iterations) {
                chosen.mode = ScheduleMode::Sequential;
                chosen.component_id = 0;
                chosen.reason =
                    "Lease legal but below profitability threshold; "
                    "sequential scheduled";
            }

            const Component& component =
                chosen.mode == ScheduleMode::NearMemoryStaged ? near_memory
                                                              : cpu;
            const unsigned actions =
                chosen.mode == ScheduleMode::NearMemoryStaged
                    ? (LeaseCompute | LeaseStageData)
                    : LeaseCompute;

            const bool issued = out.leases.issue(
                cert, component, chosen.permission, generations, req,
                LeaseScope::Window, actions, chosen.mode);
            if (!issued) {
                // Plans verified above, so this is defensive: fall back
                // to a conventional sequential lease.
                chosen.mode = ScheduleMode::Sequential;
                chosen.component_id = 0;
                chosen.permission = Permission::SequentialConventional;
                chosen.reason =
                    "No eligible component for permission; sequential fallback";
                out.leases.issue(cert, cpu, chosen.permission, generations,
                                 req, LeaseScope::Window, LeaseCompute,
                                 chosen.mode);
                out.schedules.push_back({chosen.mode, chosen.reason});
            }
            else {
                out.schedules.push_back({chosen.mode, chosen.reason});
            }
            out.plans.push_back(chosen);
        }
    } else {
        for (const auto& cert : out.certs) {
            out.permissions.push_back(determine_permission(cert, req));
            out.schedules.push_back({ScheduleMode::Sequential, "Region rejected"});
            out.plans.push_back(base_plan(
                cert, req, ScheduleMode::Sequential, -1, Permission::None,
                "Region rejected"));
        }
    }

    const auto lease_stage_end = Clock::now();
    out.permission_and_scheduling_ms =
        milliseconds(lease_stage_start, lease_stage_end);

    return out;
}

DecisionAccounting account_decisions(
    const std::vector<Certificate>& certs,
    const std::vector<ScheduleDecision>& schedules,
    bool rejected_region
) {
    DecisionAccounting acc;
    for (std::size_t w = 0; w < certs.size(); ++w) {
        const long long iters =
            certs[w].window_end - certs[w].window_begin;

        if (rejected_region) {
            if (certs[w].bounds_status != EvidenceStatus::Proved) {
                ++acc.unsafe_windows;
                acc.unsafe_iterations += iters;
            }
            continue;
        }

        switch (schedules[w].mode) {
            case ScheduleMode::ConflictFreeParallel:
                ++acc.conflict_free_windows;
                acc.conflict_free_iterations += iters;
                break;
            case ScheduleMode::AtomicParallel:
                ++acc.atomic_windows;
                acc.atomic_iterations += iters;
                break;
            case ScheduleMode::NearMemoryStaged:
                ++acc.near_memory_windows;
                acc.near_memory_iterations += iters;
                break;
            case ScheduleMode::WavefrontParallel:
                ++acc.wavefront_windows;
                acc.wavefront_iterations += iters;
                break;
            case ScheduleMode::Sequential:
                ++acc.sequential_windows;
                acc.sequential_iterations += iters;
                break;
        }
    }
    return acc;
}

bool same_generations(const ObjectGenerations& a,
                      const ObjectGenerations& b) {
    return a.index_generation == b.index_generation &&
           a.data_generation == b.data_generation;
}

V5RunResult run_v5_pipeline_cached(
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    const uint64_t* A_data,
    std::size_t array_size,
    const ObjectGenerations& generations,
    RegionCache& cache,
    const CostModel& model
) {
    const long long N = static_cast<long long>(index_n);

    if (cache.valid &&
        cache.region_id == req.region_id &&
        cache.requirements_hash == req.requirements_hash &&
        cache.iterations == N &&
        cache.window_size == req.window_size &&
        same_generations(cache.generations, generations)) {

        ++cache.hits;

        V5RunResult out;
        out.certs = cache.certs;
        out.schedules = cache.schedules;
        out.plans = cache.plans;
        out.permissions = cache.permissions;
        out.near_memory_eligible_windows =
            cache.near_memory_eligible_windows;
        out.certificates_valid = true;
        out.rejected_region = false;
        // Stage-15: leases are per-execution state and are never
        // cached -- re-issue them from the cached plans so a cache
        // hit is fully executable (the previous hit path returned
        // an empty LeaseManager, which the executor rightfully
        // rejected at preflight).
        {
            const Component cpu = make_cpu_component();
            const Component near_memory = make_near_memory_component();
            for (std::size_t w = 0; w < out.plans.size(); ++w) {
                ExecutionPlan& plan = out.plans[w];
                const Component& component =
                    plan.component_id == 1 ? near_memory : cpu;
                const unsigned actions =
                    plan.mode == ScheduleMode::NearMemoryStaged
                        ? (LeaseCompute | LeaseStageData)
                        : LeaseCompute;
                if (!out.leases.issue(out.certs[w], component,
                                      plan.permission, generations, req,
                                      LeaseScope::Window, actions,
                                      plan.mode)) {
                    // Mirror the miss path's sequential fallback
                    // instead of rejecting the whole region (hit/miss
                    // parity): eligibility failure here is the cached
                    // plan's component vs the contract (e.g. FP-relaxed
                    // plans vs the strict CPU component), which the miss
                    // path also tolerates -- the FP executor issues its
                    // own leases via the FP backend component.
                    plan.mode = ScheduleMode::Sequential;
                    plan.component_id = 0;
                    plan.permission = Permission::SequentialConventional;
                    plan.reason = "Cache-hit sequential fallback";
                    if (w < out.schedules.size()) {
                        out.schedules[w] = {ScheduleMode::Sequential,
                                            "Cache-hit sequential fallback"};
                    }
                    out.leases.issue(out.certs[w], cpu, plan.permission,
                                     generations, req, LeaseScope::Window,
                                     LeaseCompute, plan.mode);
                }
            }
        }
        return out;
    }

    ++cache.misses;

    V5RunResult out = run_v5_pipeline(req, index, index_n, A_data, array_size,
                                      generations, model);

    cache.valid = !out.rejected_region;
    cache.region_id = req.region_id;
    cache.requirements_hash = req.requirements_hash;
    cache.iterations = N;
    cache.window_size = req.window_size;
    cache.generations = generations;
    cache.certs = out.certs;
    cache.schedules = out.schedules;
    cache.plans = out.plans;
    cache.permissions = out.permissions;
    cache.near_memory_eligible_windows = out.near_memory_eligible_windows;

    return out;
}
