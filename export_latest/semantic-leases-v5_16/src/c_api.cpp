// Semantic Leases C ABI implementation (see semantic_leases_c.h).

#include "semantic_leases_c.h"
#include "semantic_leases.hpp"
#include "profile_timers.hpp"

#include <cstring>
#include <string>

#if defined(SL_SHARED_LIB_NO_METADATA)
// Shared-library builds exclude src/metadata.cpp (its Mach-O reader
// references the executable header); embedded records simply do not
// exist inside a .dylib/.so, matching the PE/COFF behaviour.
std::vector<std::string> read_embedded_requirements_records() {
    return {};
}
#endif

struct SlContext {
    SemanticRequirements req;
    CostModel model;
    NearMemoryStats last_stats;
    // FP stream-budget credit (per destination), persistent
    // across sl_run_fp_workload_* calls; resized (zero-filled)
    // by execute_region_fp when the destination count changes.
    std::vector<double> fp_credits;
};

namespace {
thread_local std::string sl_error_storage;
int set_error(const std::string& message) {
    sl_error_storage = message;
    return -1;
}
}  // namespace

extern "C" {

SlContext* sl_create_context(const char* contract_path) {
    if (!contract_path) {
        sl_error_storage = "contract_path is null";
        return nullptr;
    }
    try {
        SlContext* ctx = new SlContext();
        ctx->req = load_requirements(contract_path);
        sl_error_storage.clear();
        return ctx;
    } catch (const std::exception& e) {
        sl_error_storage = e.what();
        return nullptr;
    }
}

namespace {

int run_workload_impl(SlContext* ctx, const int* index, size_t n,
                      uint64_t* output, size_t output_capacity,
                      int accelerator, bool zero_init) {
    if (!ctx || !index || !output) {
        return set_error("sl_run_workload: null argument");
    }
    try {
        const auto prof_t0 = Clock::now();
        // Zero-copy validation scan directly on the caller's
        // index stream (P4): no internal index copy.
        long long max_dest = -1;
        for (size_t i = 0; i < n; ++i) {
            const int dest = index[i];
            if (dest < 0) {
                return set_error("sl_run_workload: negative index");
            }
            max_dest = std::max(max_dest, static_cast<long long>(dest));
        }
        const std::size_t needed =
            n == 0 ? 0 : static_cast<std::size_t>(max_dest + 1);
        if (needed > output_capacity) {
            return set_error("sl_run_workload: output buffer too small");
        }
        // Legacy semantics zero the accumulator in place; the
        // inplace entry point preserves caller initial values.
        // Either way the pipeline/executor run directly on the
        // caller's buffer (span cores) -- no allocation, no
        // copy-in/copy-out passes.
        if (zero_init && needed > 0) {
            std::memset(output, 0, needed * sizeof(std::uint64_t));
        }
        const ObjectGenerations generations{1, 1};
        if (slprof::enabled()) {
            std::fprintf(stderr, "[SL_PROFILE] c_api prep=%.2fms\n",
                         milliseconds(prof_t0, Clock::now()));
        }
        V5RunResult pipeline = run_v5_pipeline(ctx->req, index, n, output,
                                               needed, generations,
                                               ctx->model);
        if (slprof::enabled()) {
            std::fprintf(stderr,
                         "[SL_PROFILE] pipeline evidence=%.2fms "
                         "validation=%.2fms scheduling=%.2fms\n",
                         pipeline.evidence_ms,
                         pipeline.certificate_validation_ms,
                         pipeline.permission_and_scheduling_ms);
        }
        if (pipeline.rejected_region) {
            sl_error_storage = "region rejected by contract evidence";
            return -2;
        }

        std::unique_ptr<ExecutionBackend> metal;
        std::unique_ptr<ExecutionBackend> metal_staged;
        std::unique_ptr<ExecutionBackend> nvptx;
        std::unique_ptr<ExecutionBackend> nvptx_staged;
        ExecutionBackendSet backends;
        if (accelerator == 1 || accelerator == 2) {
            std::string why;
            metal = make_metal_backend(why);
            metal_staged = make_metal_staged_backend(why);
            if (!metal || !metal_staged) {
                return set_error("Metal unavailable: " + why);
            }
            backends.conflict_free = metal.get();
            backends.atomic = metal.get();
            backends.staged = metal_staged.get();
        } else if (accelerator == 3 || accelerator == 4) {
            std::string why;
            nvptx = make_nvptx_backend(why);
            nvptx_staged = make_nvptx_staged_backend(why);
            if (!nvptx || !nvptx_staged) {
                return set_error("NVPTX unavailable: " + why);
            }
            backends.conflict_free = nvptx.get();
            backends.atomic = nvptx.get();
            backends.staged = nvptx_staged.get();
            backends.accelerator_kind = AcceleratorKind::Nvptx;
        }

        ctx->last_stats = NearMemoryStats{};
        bool started = false;
        execute_region_v5(ctx->req, index, n, output, needed, pipeline.certs,
                          pipeline.schedules, pipeline.leases, generations,
                          started, nullptr, &ctx->last_stats, true,
                          accelerator != 0 ? &backends : nullptr,
                          (accelerator == 2 || accelerator == 4)
                              ? &ctx->model
                              : nullptr);
        if (!started) {
            return set_error("execution did not start (lease/backend check)");
        }
        if (slprof::enabled()) {
            std::fprintf(stderr, "[SL_PROFILE] c_api total=%.2fms\n",
                         milliseconds(prof_t0, Clock::now()));
        }
        sl_error_storage.clear();
        return 0;
    } catch (const std::exception& e) {
        return set_error(e.what());
    }
}

int run_fp_workload_impl(SlContext* ctx, const int* index, size_t n,
                         const float* deltas, float* output,
                         size_t output_capacity, int accelerator,
                         bool zero_init) {
    if (!ctx || !index || !deltas || !output) {
        return set_error("sl_run_fp_workload: null argument");
    }
    if (n == 0) {
        sl_error_storage.clear();
        return 0;
    }
    try {
        long long max_dest = -1;
        for (size_t i = 0; i < n; ++i) {
            const int dest = index[i];
            if (dest < 0) {
                return set_error("sl_run_fp_workload: negative index");
            }
            max_dest = std::max(max_dest, static_cast<long long>(dest));
        }
        const std::size_t needed =
            static_cast<std::size_t>(max_dest + 1);
        if (needed > output_capacity) {
            return set_error("sl_run_fp_workload: output buffer too small");
        }
        if (zero_init) {
            std::memset(output, 0, needed * sizeof(float));
        }
        // Executor core takes vectors (dispatcher precedent): copy
        // the needed prefix + index/deltas, commit back only on
        // success, so failures leave the caller buffer untouched
        // (beyond the _ex zeroing above).
        std::vector<int> idx(index, index + n);
        std::vector<float> delta_vec(deltas, deltas + n);
        std::vector<float> work(output, output + needed);
        Data dummy(needed, 0);
        const ObjectGenerations generations{1, 1};
        // Dispatcher pattern: FP execution needs relaxed
        // semantics post-load (JSON parser forbids relaxed+strict
        // in one document); absent tolerances default to the
        // dispatcher's 1e-4 / 4 ulps so the certified path runs.
        SemanticRequirements req = ctx->req;
        req.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
        req.numerical_mode = "relaxed";
        if (req.fp_error_tolerance_rel == 0.0 &&
            req.fp_error_tolerance_abs_ulps == 0.0) {
            req.fp_error_tolerance_rel = 1e-4;
            req.fp_error_tolerance_abs_ulps = 4.0;
        }
        V5RunResult pipeline = run_v5_pipeline(
            req, idx.data(), idx.size(), dummy.data(), dummy.size(),
            generations, ctx->model);
        if (pipeline.rejected_region) {
            sl_error_storage = "region rejected by contract evidence";
            return -2;
        }
        std::unique_ptr<FloatExecutionBackend> backend;
        std::string why;
        if (accelerator == 0) {
            backend = make_cpu_fp_backend();
        } else if (accelerator == 1 || accelerator == 2) {
            backend = make_metal_fp_backend(why);
        } else if (accelerator == 3 || accelerator == 4) {
            backend = make_nvptx_fp_backend(why);
        } else {
            return set_error("sl_run_fp_workload: bad accelerator mode");
        }
        if (!backend) {
            return set_error(std::string("FP backend unavailable: ") +
                             (why.empty() ? "unknown" : why));
        }
        LeaseManager leases;
        bool started = false;
        const bool ok = execute_region_fp(
            req, idx, work, pipeline.certs, pipeline.schedules, leases,
            generations, started, backend.get(), true, &delta_vec,
            &ctx->fp_credits);
        if (!ok || !started) {
            return set_error(
                "FP certified execution failed preflight/backend check");
        }
        std::memcpy(output, work.data(), needed * sizeof(float));
        sl_error_storage.clear();
        return 0;
    } catch (const std::exception& e) {
        return set_error(e.what());
    }
}

}  // namespace

int sl_run_fp_workload_ex(SlContext* ctx, const int* index, size_t n,
                          const float* deltas, float* output,
                          size_t output_capacity, int accelerator) {
    return run_fp_workload_impl(ctx, index, n, deltas, output,
                                output_capacity, accelerator,
                                /*zero_init=*/true);
}

int sl_run_fp_workload_inplace(SlContext* ctx, const int* index, size_t n,
                               const float* deltas, float* output,
                               size_t output_capacity, int accelerator) {
    return run_fp_workload_impl(ctx, index, n, deltas, output,
                                output_capacity, accelerator,
                                /*zero_init=*/false);
}

int sl_run_workload_ex(SlContext* ctx, const int* index, size_t n,
                       uint64_t* output, size_t output_capacity,
                       int accelerator) {
    return run_workload_impl(ctx, index, n, output, output_capacity,
                             accelerator, /*zero_init=*/true);
}

int sl_run_workload_inplace(SlContext* ctx, const int* index, size_t n,
                            uint64_t* output, size_t output_capacity,
                            int accelerator) {
    return run_workload_impl(ctx, index, n, output, output_capacity,
                             accelerator, /*zero_init=*/false);
}

int sl_run_workload(SlContext* ctx, const int* index, size_t n,
                    uint64_t* output, size_t output_capacity,
                    int use_metal) {
    // Legacy entry point: preserve the original mapping exactly
    // (0 = CPU, 1 = Metal forced, 2 = Metal cost-aware, any other
    // non-zero value = Metal forced).
    const int accelerator = use_metal == 2 ? 2 : (use_metal > 0 ? 1 : 0);
    return sl_run_workload_ex(ctx, index, n, output, output_capacity,
                              accelerator);
}

const char* sl_last_error(void) {
    return sl_error_storage.c_str();
}

void sl_destroy_context(SlContext* ctx) {
    delete ctx;
}

}  // extern "C"
