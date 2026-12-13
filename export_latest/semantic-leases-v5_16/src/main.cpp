#include "semantic_leases.hpp"

namespace {

const char* schedule_mode_name(ScheduleMode mode) {
    switch (mode) {
        case ScheduleMode::ConflictFreeParallel: return "conflict_free_parallel";
        case ScheduleMode::AtomicParallel: return "atomic_parallel";
        case ScheduleMode::NearMemoryStaged: return "near_memory_staged";
        case ScheduleMode::WavefrontParallel: return "wavefront_parallel";
        case ScheduleMode::Sequential: return "sequential";
    }
    return "sequential";
}

const char* permission_name(Permission permission) {
    switch (permission) {
        case Permission::None: return "none";
        case Permission::SequentialConventional: return "sequential";
        case Permission::AtomicReduction: return "atomic_reduction";
        case Permission::ReproducibleReduction: return "reproducible_reduction";
        case Permission::ConflictFreeParallel: return "conflict_free";
        case Permission::WavefrontParallel: return "wavefront";
    }
    return "none";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        // Optional: load a fitted cost model exported by
        // --estimator-holdout so scheduling uses exactly the model
        // that was evaluated.
        CostModel cost_model;
        if (const char* model_path = std::getenv("SEMANTIC_LEASES_COST_MODEL")) {
            cost_model = load_cost_model(model_path);
            std::cerr << "Loaded cost model: " << model_path << "\n";
        }

        long long N = 1000000;
        std::string pattern = "mixed";
        std::string contract_filename = "contract_from_llvm.json";

        // V6.1/V7.0: --metal makes the Metal backend available and
        // the executor chooses it per batch only where the cost
        // model estimates it cheaper than the CPU; --metal-force
        // uses it unconditionally (the V6.1 behaviour).
        int region_index = 0;
        bool use_metal = false;
        bool force_metal = false;
        bool pipeline_metal = false;
        // --nvptx selects the NVPTX mechanism (mutually exclusive
        // with the Metal flags); --nvptx-force uses it
        // unconditionally, --nvptx-pipeline adds 2-stream pipelining.
        bool use_nvptx = false;
        bool force_nvptx = false;
        bool pipeline_nvptx = false;
        {
            int write = 1;
            for (int read = 1; read < argc; ++read) {
                if (std::string(argv[read]) == "--region" &&
                    read + 1 < argc) {
                    region_index = std::stoi(argv[++read]);
                }
                else if (std::string(argv[read]) == "--metal") {
                    use_metal = true;
                }
                else if (std::string(argv[read]) == "--metal-force") {
                    use_metal = true;
                    force_metal = true;
                }
                else if (std::string(argv[read]) == "--metal-pipeline") {
                    use_metal = true;
                    force_metal = true;
                    pipeline_metal = true;
                }
                else if (std::string(argv[read]) == "--nvptx") {
                    use_nvptx = true;
                }
                else if (std::string(argv[read]) == "--nvptx-force") {
                    use_nvptx = true;
                    force_nvptx = true;
                }
                else if (std::string(argv[read]) == "--nvptx-pipeline") {
                    use_nvptx = true;
                    force_nvptx = true;
                    pipeline_nvptx = true;
                }
                else {
                    argv[write++] = argv[read];
                }
            }
            argc = write;
        }
        if (use_metal && use_nvptx) {
            std::cerr << "--metal and --nvptx are mutually exclusive "
                         "accelerator mechanisms.\n";
            return 1;
        }
        if (region_index < 0) {
            std::cerr << "--region must be >= 0.\n";
            return 1;
        }

        if (argc > 1 && std::string(argv[1]) == "--stage5-tests") {
            return run_stage5_tests();
        }

        if (argc > 1 && std::string(argv[1]) == "--executor-tests") {
            return run_stage6_tests();
        }

        if (argc > 1 && std::string(argv[1]) == "--metal-tests") {
            return run_metal_tests();
        }

        if (argc > 1 && std::string(argv[1]) == "--nvptx-tests") {
            return run_nvptx_tests();
        }

        if (argc > 1 && std::string(argv[1]) == "--fp-stream") {
            const long long fs_N = argc > 2 ? std::stoll(argv[2]) : 1000000;
            const std::string fs_contract =
                argc > 3 ? argv[3] : contract_filename;
            const long long fs_W = argc > 4 ? std::stoll(argv[4]) : 65536;
            return run_fp_stream(fs_contract, fs_N, fs_W);
        }

        if (argc > 1 && std::string(argv[1]) == "--fp-certified") {
            const long long fc_N = argc > 2 ? std::stoll(argv[2]) : 1000000;
            const std::string fc_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_fp_certified(fc_contract, fc_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--write-coverage") {
            const long long wc_N = argc > 2 ? std::stoll(argv[2]) : 1000000;
            const std::string wc_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_write_coverage(wc_contract, wc_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--ard-reduce") {
            const long long ard_N = argc > 2 ? std::stoll(argv[2]) : 1000000;
            return run_ard_reduce(ard_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--memory-classes") {
            const long long mc_N = argc > 2 ? std::stoll(argv[2]) : 1000000;
            const std::string mc_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_memory_classes(mc_contract, mc_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--coverage-report") {
            const long long cr_N = argc > 2 ? std::stoll(argv[2]) : 1000000;
            const std::string cr_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_coverage_report(cr_contract, cr_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--density") {
            const long long d_N = argc > 2 ? std::stoll(argv[2]) : 8000000;
            return run_density(d_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--wavefront") {
            const long long wf_N = argc > 2 ? std::stoll(argv[2]) : 2048;
            return run_wavefront(wf_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--metal-sweep") {
            return run_metal_sweep();
        }

        if (argc > 1 && std::string(argv[1]) == "--nvptx-sweep") {
            return run_nvptx_sweep();
        }

        if (argc > 1 && std::string(argv[1]) == "--metal-holdout") {
            return run_metal_holdout(cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--nvptx-holdout") {
            return run_nvptx_holdout(cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--nvptx-energy") {
            return run_nvptx_energy();
        }

        if (argc > 1 && std::string(argv[1]) == "--autotune") {
            const long long at_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string at_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_autotune(at_contract, at_N, cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--energy-aware") {
            const long long ea_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string ea_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_energy_aware(ea_contract, ea_N, cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--hybrid-split") {
            const long long hs_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string hs_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_hybrid_split(hs_contract, hs_N, cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--fused-regions") {
            const long long fr_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string fr_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_fused_regions(fr_contract, fr_N, cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--schedule-cache") {
            const long long sc_N = argc > 2 ? std::stoll(argv[2]) : N;
            const long long sc_iters = argc > 3 ? std::stoll(argv[3]) : 5;
            const std::string sc_contract =
                argc > 4 ? argv[4] : contract_filename;
            return run_schedule_cache(sc_contract, sc_N, sc_iters,
                                      cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--speculative") {
            const long long sp_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string sp_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_speculative(sp_contract, sp_N, cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--metal-fp-repro") {
            const long long fp_N = argc > 2 ? std::stoll(argv[2]) : N;
            return run_metal_fp_repro(fp_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--nvptx-fp-repro") {
            const long long fp_N = argc > 2 ? std::stoll(argv[2]) : N;
            return run_nvptx_fp_repro(fp_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--sign-contract") {
            if (argc < 4) {
                std::cerr << "usage: --sign-contract <in.json> <out.json>\n";
                return 1;
            }
            const char* key = std::getenv("SEMANTIC_LEASES_CONTRACT_KEY");
            if (!key || key[0] == '\0') {
                std::cerr << "SEMANTIC_LEASES_CONTRACT_KEY is not set\n";
                return 1;
            }
            std::ifstream in(argv[2]);
            if (!in) {
                std::cerr << "cannot open " << argv[2] << "\n";
                return 1;
            }
            json doc;
            in >> doc;
            const json signed_doc = sign_contract_document(doc, key);
            std::ofstream out(argv[3]);
            if (!out) {
                std::cerr << "cannot write " << argv[3] << "\n";
                return 1;
            }
            out << signed_doc.dump(2) << "\n";
            return 0;
        }

        if (argc > 1 && std::string(argv[1]) == "--real-kernels") {
            const long long rk_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string rk_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_real_kernels(rk_contract, rk_N, cost_model);
        }

        if (argc > 1 && std::string(argv[1]) == "--pe-cores") {
            return run_pe_cores();
        }

        if (argc > 1 && std::string(argv[1]) == "--conflict-sweep") {
            const long long sweep_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string sweep_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_conflict_sweep(sweep_contract, sweep_N, cost_model);
            return 0;
        }

        if (argc > 1 && std::string(argv[1]) == "--formal-model") {
            return run_formal_model();
        }

        if (argc > 1 && std::string(argv[1]) == "--validation-compare") {
            const long long compare_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string compare_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_validation_compare(compare_contract, compare_N);
            return 0;
        }

        if (argc > 1 && std::string(argv[1]) == "--fuzz") {
            const int fuzz_cases = argc > 2 ? std::stoi(argv[2]) : 500;
            const std::string fuzz_contract =
                argc > 3 ? argv[3] : contract_filename;
            const std::uint64_t fuzz_seed =
                argc > 4 ? std::stoull(argv[4]) : 12345ULL;
            return run_fuzz(fuzz_contract, fuzz_cases, fuzz_seed);
        }

        if (argc > 1 && std::string(argv[1]) == "--activity-report") {
            const long long activity_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string activity_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_activity_report(activity_contract, activity_N);
            return 0;
        }

        if (argc > 1 && std::string(argv[1]) == "--numerical-modes") {
            const long long numerical_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string numerical_contract =
                argc > 3 ? argv[3] : contract_filename;
            return run_numerical_modes(numerical_contract, numerical_N);
        }

        if (argc > 1 && std::string(argv[1]) == "--lease-reuse") {
            const long long reuse_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string reuse_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_lease_reuse(reuse_contract, reuse_N, cost_model);
            return 0;
        }

        if (argc > 1 && std::string(argv[1]) == "--estimator-holdout") {
            const long long holdout_N = argc > 2 ? std::stoll(argv[2]) : 200000;
            const std::string holdout_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_estimator_holdout(holdout_contract, holdout_N);
            return 0;
        }

        if (argc > 1 && std::string(argv[1]) == "--span-sweep") {
            const long long sweep_N = argc > 2 ? std::stoll(argv[2]) : 200000;
            const std::string sweep_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_span_sweep(sweep_contract, sweep_N, cost_model);
            return 0;
        }

        if (argc > 1 && std::string(argv[1]) == "--validation-profile") {
            const long long profile_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string profile_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_validation_profile(profile_contract, profile_N, cost_model);
            return 0;
        }

        if (argc > 1 && std::string(argv[1]) == "--adversarial-tests") {
            const std::string test_contract =
                argc > 2 ? argv[2] : contract_filename;
            const SemanticRequirements req =
                load_requirements(test_contract);
            return run_adversarial_tests(req) == 0 ? 0 : 1;
        }

        if (argc > 1 && std::string(argv[1]) == "--benchmark") {
            const long long benchmark_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string benchmark_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_benchmark(benchmark_contract, benchmark_N, cost_model);
            return 0;
        }

        if (argc > 1) N = std::stoll(argv[1]);
        if (argc > 2) pattern = argv[2];
        if (argc > 3) contract_filename = argv[3];

        if (N <= 0 || N > std::numeric_limits<int>::max()) {
            std::cerr << "N must be positive and fit in a 32-bit int.\n";
            return 1;
        }
        if (pattern != "unique" && pattern != "mixed" && pattern != "collide" &&
            pattern != "out_of_bounds" && pattern != "boundary_collision" &&
            pattern != "repeated_indices" && pattern != "graph_scatter" &&
            pattern != "scaled_index" && pattern != "csr_spmv" &&
            pattern != "bfs_frontier") {
            std::cerr << "Pattern must be unique, mixed, collide, "
                         "out_of_bounds, boundary_collision, repeated_indices, "
                         "graph_scatter, scaled_index, csr_spmv or "
                         "bfs_frontier.\n";
            return 1;
        }

        // "embedded" reads the requirements from the versioned
        // metadata section emitted by the LLVM pass; otherwise a JSON
        // sidecar is used (backward-compatible path).
        SemanticRequirements req;
        if (contract_filename == "embedded") {
            const std::vector<std::string> records =
                read_embedded_requirements_records();
            if (records.empty()) {
                throw std::runtime_error(
                    "No embedded requirements metadata found; "
                    "use the conventional JSON path instead");
            }
            if (region_index >= static_cast<int>(records.size())) {
                throw std::runtime_error(
                    "Embedded region index " + std::to_string(region_index) +
                    " out of range (found " +
                    std::to_string(records.size()) + " record(s))");
            }
            const json embedded_doc =
                json::parse(records[static_cast<std::size_t>(region_index)]);
            verify_contract_signature(embedded_doc);
            req = parse_requirements(embedded_doc);
            std::cerr << "Loaded embedded requirements metadata ("
                      << records.size() << " record(s), region "
                      << region_index + 1 << ")\n";
        }
        else {
            req = load_requirements(contract_filename, region_index);
        }
        const int window_size = req.window_size;
        const ObjectGenerations generations{1, 1};

        std::vector<int> index =
            generate_workload(N, window_size, pattern);

        Data contract_result(static_cast<std::size_t>(N), 0);
        Data sequential_result(static_cast<std::size_t>(N), 0);
        Data parallel_result(static_cast<std::size_t>(N), 0);

        std::cout << "\nSemantic Leases Test (Version 5.12)\n";
        std::cout << "---------------------------------------------\n";
        std::cout << "Requirements file: " << contract_filename << "\n";
        std::cout << "Region ID: " << req.region_id << "\n";
        std::cout << "Region kind: " << req.region_kind << "\n";
        if (!req.requirements_hash.empty()) {
            std::cout << "Requirements hash: " << req.requirements_hash
                      << "\n";
        }
        std::cout << "Index/output alias: " << req.index_output_alias << "\n";
        std::cout << "Iterations: " << N << "\n";
        std::cout << "Window size: " << req.window_size << "\n";
        std::cout << "Input pattern: " << pattern << "\n";
        std::cout << "Available OpenMP threads: " << omp_get_max_threads() << "\n";

        std::cout << "\nSemantic requirements\n";
        std::cout << "  bounds: " << req.bounds << "\n";
        std::cout << "  access_mode: " << req.access_mode << "\n";
        std::cout << "  conflict_free: " << req.conflict_free << "\n";
        std::cout << "  reduction: " << req.reduction << "\n";
        std::cout << "  numerical.mode: " << req.numerical_mode << "\n";
        std::cout << "  effects.unknown_calls: "
                  << (req.unknown_calls_allowed ? "true" : "false") << "\n";

        std::cout << "\nEvidence budgets\n";
        std::cout << "  max_inspected_elements: " << req.max_inspected_elements << "\n";
        std::cout << "  max_certificate_bytes: " << req.max_certificate_bytes << "\n";

        std::cout << "\nScheduling policy (profitability, not legality)\n";
        std::cout << "  minimum_parallel_iterations: "
                  << req.minimum_parallel_iterations << "\n";
        std::cout << "  fallback: sequential\n";

        const bool malformed_input = (pattern == "out_of_bounds");

        // V6.1/V7.0: opt-in Metal mechanism. The scheduler and leases
        // are unchanged; the executor's accelerator slots are
        // replaced for conflict-free and integer-atomic plans.
        std::unique_ptr<ExecutionBackend> metal_backend;
        std::unique_ptr<ExecutionBackend> metal_staged_backend;
        ExecutionBackendSet metal_backends;
        if (use_metal) {
            std::string why;
            metal_backend = pipeline_metal
                                ? make_metal_pipelined_backend(why)
                                : make_metal_backend(why);
            if (!metal_backend) {
                throw std::runtime_error(
                    "Metal backend unavailable: " + why);
            }
            metal_staged_backend = make_metal_staged_backend(why);
            if (!metal_staged_backend) {
                throw std::runtime_error(
                    "Metal staged backend unavailable: " + why);
            }
            metal_backends.conflict_free = metal_backend.get();
            metal_backends.atomic = metal_backend.get();
            metal_backends.staged = metal_staged_backend.get();
            metal_backends.pipeline_depth = pipeline_metal ? 2 : 0;
            std::cout << "Accelerator mechanism: Metal ("
                      << metal_backend_description()
                      << (pipeline_metal ? ", pipelined x2 (forced)"
                                         : force_metal ? ", forced"
                                                       : ", cost-aware")
                      << ")\n";
        }

        // NVPTX mechanism: conflict-free and integer-atomic windows
        // on the GPU plus the staged adapter for near-memory plans.
        // --nvptx is cost-aware (like --metal); --nvptx-force and
        // --nvptx-pipeline select the accelerator unconditionally.
        std::unique_ptr<ExecutionBackend> nvptx_backend;
        std::unique_ptr<ExecutionBackend> nvptx_staged_backend;
        ExecutionBackendSet nvptx_backends;
        if (use_nvptx) {
            std::string why;
            nvptx_backend = pipeline_nvptx
                                ? make_nvptx_pipelined_backend(why)
                                : make_nvptx_backend(why);
            if (!nvptx_backend) {
                throw std::runtime_error(
                    "NVPTX backend unavailable: " + why);
            }
            nvptx_staged_backend = make_nvptx_staged_backend(why);
            if (!nvptx_staged_backend) {
                throw std::runtime_error(
                    "NVPTX staged backend unavailable: " + why);
            }
            nvptx_backends.conflict_free = nvptx_backend.get();
            nvptx_backends.atomic = nvptx_backend.get();
            nvptx_backends.staged = nvptx_staged_backend.get();
            nvptx_backends.pipeline_depth = pipeline_nvptx ? 2 : 0;
            nvptx_backends.accelerator_kind = AcceleratorKind::Nvptx;
            std::cout << "Accelerator mechanism: NVPTX ("
                      << nvptx_backend_description()
                      << (pipeline_nvptx ? ", pipelined x2 (forced)"
                                         : force_nvptx ? ", forced"
                                                     : ", cost-aware")
                      << ")\n";
        }


        // Phase 1+2+3+4: evidence, certificates, validation, leases, schedule.
        const auto validation_start = Clock::now();
        V5RunResult pipeline =
            run_v5_pipeline(req, index, contract_result, generations,
                            cost_model);
        const auto validation_end = Clock::now();
        const double validation_ms =
            milliseconds(validation_start, validation_end);

        if (const char* report_path =
                std::getenv("SEMANTIC_LEASES_PLAN_REPORT")) {
            json report = json::array();
            for (const auto& plan : pipeline.plans) {
                report.push_back({
                    {"region_id", plan.region_id},
                    {"window_id", plan.window_id},
                    {"begin", plan.window_begin},
                    {"end", plan.window_end},
                    {"mode", schedule_mode_name(plan.mode)},
                    {"component_id", plan.component_id},
                    {"permission", permission_name(plan.permission)},
                    {"requirements_hash", plan.requirements_hash},
                    {"estimated_cost_ms", plan.estimated_cost_ms},
                    {"dense_staging", plan.dense_staging},
                    {"reason", plan.reason},
                });
            }
            std::ofstream out(report_path);
            if (!out.is_open()) {
                throw std::runtime_error(
                    "Could not write plan report: " +
                    std::string(report_path));
            }
            out << report.dump(2) << "\n";
            std::cerr << "Wrote plan report: " << report_path << "\n";
        }

        const std::size_t total_windows = pipeline.certs.size();
        const bool rejected_region = pipeline.rejected_region;

        long long conflict_free_windows = 0, atomic_windows = 0,
                  near_memory_windows = 0,
                  sequential_windows = 0, unsafe_windows = 0;
        long long conflict_free_iterations = 0, atomic_iterations = 0,
                  near_memory_iterations = 0,
                  sequential_iterations = 0, unsafe_iterations = 0;
        std::size_t cert_bytes_max = 0;
        double cert_bytes_total = 0.0;
        long long bounds_proved = 0, bounds_disproved = 0, bounds_unknown = 0;
        long long distinct_proved = 0, distinct_disproved = 0, distinct_unknown = 0;

        for (std::size_t w = 0; w < total_windows; ++w) {
            const auto& cert = pipeline.certs[w];
            cert_bytes_total += static_cast<double>(cert.certificate_bytes);
            cert_bytes_max = std::max(cert_bytes_max, cert.certificate_bytes);
            switch (cert.bounds_status) {
                case EvidenceStatus::Proved: ++bounds_proved; break;
                case EvidenceStatus::Disproved: ++bounds_disproved; break;
                case EvidenceStatus::Unknown: ++bounds_unknown; break;
            }
            switch (cert.distinct_status) {
                case EvidenceStatus::Proved: ++distinct_proved; break;
                case EvidenceStatus::Disproved: ++distinct_disproved; break;
                case EvidenceStatus::Unknown: ++distinct_unknown; break;
            }
        }

        {
            const DecisionAccounting acc = account_decisions(
                pipeline.certs, pipeline.schedules, rejected_region);
            conflict_free_windows = acc.conflict_free_windows;
            conflict_free_iterations = acc.conflict_free_iterations;
            atomic_windows = acc.atomic_windows;
            atomic_iterations = acc.atomic_iterations;
            near_memory_windows = acc.near_memory_windows;
            near_memory_iterations = acc.near_memory_iterations;
            sequential_windows = acc.sequential_windows;
            sequential_iterations = acc.sequential_iterations;
            unsafe_windows = acc.unsafe_windows;
            unsafe_iterations = acc.unsafe_iterations;
        }

        bool application_work_started = false;
        bool correct = true;
        bool has_correctness_result = false;
        double sequential_ms = 0.0, whole_loop_parallel_ms = 0.0, execution_ms = 0.0;
        double nm_staging_ms = 0.0, nm_merge_ms = 0.0;
        double nm_allocation_ms = 0.0, nm_accumulation_ms = 0.0;

        if (!rejected_region) {
            if (!malformed_input) {
                const auto s0 = Clock::now();
                if (req.delta_kind ==
                    SemanticRequirements::DeltaKind::Array) {
                    throw std::runtime_error(
                        "array-delta contracts need a delta array input "
                        "(not available in CLI run mode; use the C API "
                        "or experiments)");
                }
                // Sequential oracle honours the contract's delta
                // source and reduction op (Stage-15 generalization;
                // legacy work/add contracts are unchanged).
                for (std::size_t i = 0; i < index.size(); ++i) {
                    auto& slot =
                        sequential_result[static_cast<std::size_t>(index[i])];
                    slot = sl_apply_op(
                        slot, sl_iteration_delta(req, nullptr,
                                                 static_cast<long long>(i), 0),
                        req.reduction_op, req.saturating,
                        sl_width_mask(req.value_width_bits));
                }
                const auto s1 = Clock::now();
                sequential_ms = milliseconds(s0, s1);

                if (pattern == "unique" &&
                    req.delta_kind ==
                        SemanticRequirements::DeltaKind::Work &&
                    req.reduction_op ==
                        SemanticRequirements::ReductionOp::Add) {
                    const auto p0 = Clock::now();
                    run_parallel_conflictfree_baseline(index, parallel_result,
                                                 req.work_scale);
                    const auto p1 = Clock::now();
                    whole_loop_parallel_ms = milliseconds(p0, p1);
                }
            }

            NearMemoryStats main_nm_stats;
            AcceleratorStats accelerator_stats;
            const auto e0 = Clock::now();
            execute_region_v5(
                req, index, contract_result, pipeline.certs,
                pipeline.schedules, pipeline.leases, generations,
                application_work_started, nullptr, &main_nm_stats, true,
                use_metal ? &metal_backends
                          : (use_nvptx ? &nvptx_backends : nullptr),
                ((use_metal && !force_metal) ||
                 (use_nvptx && !force_nvptx))
                    ? &cost_model
                    : nullptr,
                (use_metal || use_nvptx) ? &accelerator_stats : nullptr);
            if (use_metal || use_nvptx) {
                std::cout << "Accelerator windows ("
                          << (use_metal ? "Metal" : "NVPTX") << "): "
                          << accelerator_stats.windows << " ("
                          << accelerator_stats.iterations
                          << " iterations)\n";
            }
            nm_staging_ms = main_nm_stats.staging_ms;
            nm_merge_ms = main_nm_stats.merge_ms;
            nm_allocation_ms = main_nm_stats.allocation_ms;
            nm_accumulation_ms = main_nm_stats.accumulation_ms;
            const auto e1 = Clock::now();
            execution_ms = milliseconds(e0, e1);

            if (!malformed_input) {
                correct = (contract_result == sequential_result);
                has_correctness_result = true;
            }
        }

        const double total_ms = validation_ms + execution_ms;

        std::cout << "\nContract-guided execution (V5 leases)\n";
        std::cout << "Sequential execution time: " << sequential_ms << " ms\n";
        if (pattern == "unique" && !rejected_region && !malformed_input) {
            std::cout << "OpenMP whole-loop time: " << whole_loop_parallel_ms << " ms\n";
            std::cout << "OpenMP whole-loop correct: "
                      << (parallel_result == sequential_result ? "YES" : "NO") << "\n";
        } else if (pattern != "unique") {
            std::cout << "OpenMP whole-loop baseline: skipped "
                         "(input contains cross-iteration conflicts)\n";
        }

        std::cout << "\nPhase separation\n";
        std::cout << "Evidence + validation + lease time: " << validation_ms << " ms\n";
        std::cout << "  Evidence evaluation: "
                  << pipeline.evidence_ms << " ms\n";
        std::cout << "  Independent certificate validation: "
                  << pipeline.certificate_validation_ms << " ms\n";
        std::cout << "  Permission + lease issuance: "
                  << pipeline.permission_and_scheduling_ms << " ms\n";
        std::cout << "Execution time: " << execution_ms << " ms\n";
        std::cout << "Total time: " << total_ms << " ms\n";
        std::cout << "Inspection time: " << validation_ms << " ms\n";
        std::cout << "Lease execution time: " << total_ms << " ms\n";
        std::cout << "Near-memory staging time: " << nm_staging_ms << " ms\n";
        std::cout << "Near-memory allocation time: " << nm_allocation_ms << " ms\n";
        std::cout << "Near-memory accumulation time: " << nm_accumulation_ms << " ms\n";
        std::cout << "Near-memory merge time: " << nm_merge_ms << " ms\n";

        const double overhead_ms = total_ms - sequential_ms;
        const double overhead_pct = sequential_ms > 0.0
            ? (overhead_ms / sequential_ms) * 100.0 : 0.0;
        std::cout << "Validation time per iteration: "
                  << (N > 0 ? (validation_ms * 1000.0) / static_cast<double>(N) : 0.0) << " us\n";
        std::cout << "Execution time per iteration: "
                  << (N > 0 ? (execution_ms * 1000.0) / static_cast<double>(N) : 0.0) << " us\n";
        std::cout << "Total contract time per iteration: "
                  << (N > 0 ? (total_ms * 1000.0) / static_cast<double>(N) : 0.0) << " us\n";
        std::cout << "Total contract overhead relative to sequential: " << overhead_ms << " ms\n";
        std::cout << "Total contract overhead relative to sequential: " << overhead_pct << "%\n";

        std::cout << "\nEvidence accounting\n";
        std::cout << "Total windows: " << total_windows << "\n";
        std::cout << "Bounds proved/disproved/unknown: " << bounds_proved << "/"
                  << bounds_disproved << "/" << bounds_unknown << "\n";
        std::cout << "Distinct proved/disproved/unknown: " << distinct_proved << "/"
                  << distinct_disproved << "/" << distinct_unknown << "\n";
        std::cout << "Certificates valid: "
                  << (pipeline.certificates_valid ? "YES" : "NO") << "\n";
        if (total_windows > 0) {
            std::cout << "Serialised certificate bytes (avg/max): "
                      << cert_bytes_total / static_cast<double>(total_windows)
                      << "/" << cert_bytes_max << "\n";
            std::cout << "Example serialised certificate (window 0):\n  "
                      << serialize_certificate(pipeline.certs[0]) << "\n";
        }

        std::cout << "\nLease accounting\n";
        std::cout << "Leases issued: " << pipeline.leases.issued << "\n";
        std::cout << "Leases expired: " << pipeline.leases.expired << "\n";
        std::cout << "Leases revoked: " << pipeline.leases.revoked << "\n";
        std::cout << "Leases submitted/completed/failed: "
                  << pipeline.leases.submitted << "/"
                  << pipeline.leases.completed << "/"
                  << pipeline.leases.failed << "\n";
        std::cout << "Near-memory eligible windows (capability matching): "
                  << pipeline.near_memory_eligible_windows << "\n";

        std::cout << "\nExecution decisions (after scheduling)\n";
        std::cout << "Conflict-free parallel windows: " << conflict_free_windows << "\n";
        std::cout << "Atomic reduction windows: " << atomic_windows << "\n";
        std::cout << "Near-memory staged windows: " << near_memory_windows << "\n";
        std::cout << "Sequential windows: " << sequential_windows << "\n";
        std::cout << "Unsafe windows: " << unsafe_windows << "\n";
        std::cout << "Conflict-free iterations: " << conflict_free_iterations << "\n";
        std::cout << "Atomic reduction iterations: " << atomic_iterations << "\n";
        std::cout << "Near-memory staged iterations: " << near_memory_iterations << "\n";
        std::cout << "Sequential iterations: " << sequential_iterations << "\n";
        std::cout << "Unsafe iterations: " << unsafe_iterations << "\n";
        if (total_windows > 0) {
            std::cout << "Conflict-free percentage: "
                      << 100.0 * static_cast<double>(conflict_free_windows) /
                         static_cast<double>(total_windows) << "%\n";
        }
        if (N > 0) {
            std::cout << "Conflict-free iterations percentage: "
                      << 100.0 * static_cast<double>(conflict_free_iterations) /
                         static_cast<double>(N) << "%\n";
            std::cout << "Atomic iterations percentage: "
                      << 100.0 * static_cast<double>(atomic_iterations) /
                         static_cast<double>(N) << "%\n";
            std::cout << "Near-memory iterations percentage: "
                      << 100.0 * static_cast<double>(near_memory_iterations) /
                         static_cast<double>(N) << "%\n";
            std::cout << "Sequential iterations percentage: "
                      << 100.0 * static_cast<double>(sequential_iterations) /
                         static_cast<double>(N) << "%\n";
        }

        std::cout << "\nRejection status\n";
        std::cout << "Rejected region: " << (rejected_region ? "YES" : "NO") << "\n";
        std::cout << "Application work started: "
                  << (application_work_started ? "YES" : "NO") << "\n";
        std::cout << "application_work_started = "
                  << (application_work_started ? "true" : "false") << "\n";
        std::cout << "Rejected-region status: "
                  << (rejected_region ? "REJECTED" : "ACCEPTED") << "\n";

        if (rejected_region) {
            std::cout << "Execution rejected safely before application computation.\n";
            std::cout << "\nExperiment completed (safe rejection).\n";
            return 0;
        }
        if (malformed_input && !rejected_region) {
            std::cerr << "ERROR: malformed input was not rejected.\n";
            return 2;
        }

        std::cout << "\nCorrectness\n";
        std::cout << "Result correct: "
                  << (has_correctness_result && correct ? "YES" : "NO") << "\n";
        if (!has_correctness_result || !correct) {
            std::cerr << "\nERROR: Results do not match!\n";
            return 2;
        }
        std::cout << "\nExperiment completed successfully.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
