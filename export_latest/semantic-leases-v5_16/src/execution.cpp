#include "semantic_leases.hpp"
#include "profile_timers.hpp"

#include <unordered_set>

// Tier-4 observability: os_signpost intervals (Apple) around region
// execution and backend submit/wait, visible in Instruments. No-op
// on other platforms. RAII so every return path ends its intervals.
#if defined(__APPLE__)
#include <os/signpost.h>
namespace {
os_log_t sl_signpost_log() {
    static os_log_t log =
        os_log_create("com.semantic-leases.runtime", "execute");
    return log;
}
enum class SignpostKind { Region, Submit, Wait };
// Interval names must be string literals at the callsite macro, so
// the RAII guard switches on kind (names: execute_region/submit/wait).
struct SignpostInterval {
    explicit SignpostInterval(SignpostKind interval_kind)
        : kind(interval_kind),
          id(os_signpost_id_make_with_pointer(sl_signpost_log(), this)) {
        switch (kind) {
            case SignpostKind::Region:
                os_signpost_interval_begin(sl_signpost_log(), id,
                                           "execute_region");
                break;
            case SignpostKind::Submit:
                os_signpost_interval_begin(sl_signpost_log(), id, "submit");
                break;
            case SignpostKind::Wait:
                os_signpost_interval_begin(sl_signpost_log(), id, "wait");
                break;
        }
    }
    ~SignpostInterval() {
        switch (kind) {
            case SignpostKind::Region:
                os_signpost_interval_end(sl_signpost_log(), id,
                                         "execute_region");
                break;
            case SignpostKind::Submit:
                os_signpost_interval_end(sl_signpost_log(), id, "submit");
                break;
            case SignpostKind::Wait:
                os_signpost_interval_end(sl_signpost_log(), id, "wait");
                break;
        }
    }
    SignpostInterval(const SignpostInterval&) = delete;
    SignpostInterval& operator=(const SignpostInterval&) = delete;
    SignpostKind kind;
    os_signpost_id_t id;
};
}  // namespace
#else
enum class SignpostKind { Region, Submit, Wait };
struct SignpostInterval {
    explicit SignpostInterval(SignpostKind) {}
};
#endif

std::uint64_t work(long long i, int work_scale) {
    std::uint64_t x = static_cast<std::uint64_t>(i + 1);

    for (int k = 0; k < 20 * work_scale; ++k) {
        x = x * 1664525ULL + 1013904223ULL;
        x ^= (x >> 13);
    }

    return x & 1023ULL;
}

std::uint64_t sl_iteration_delta(const SemanticRequirements& req,
                                 const Data* delta_array, long long iter,
                                 int lane) {
    switch (req.delta_kind) {
        case SemanticRequirements::DeltaKind::Constant:
            return req.delta_constant;
        case SemanticRequirements::DeltaKind::Array:
            return (*delta_array)[static_cast<std::size_t>(
                iter * req.row_width + lane)];
        case SemanticRequirements::DeltaKind::Work:
        default:
            return work(iter, req.work_scale);
    }
}

double milliseconds(
    Clock::time_point a,
    Clock::time_point b
) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Single source of truth for the dense-vs-hash staging decision.
// Used by the near-memory backend, the cost estimator and the
// benchmark feature extraction so they cannot classify the same
// window differently (V5.6 correction).
bool use_dense_staging(long long span, long long iterations) {
    return span > 0 &&
           span <= std::max<long long>(4096, 4 * iterations);
}

void run_sequential(
    const int* index,
    std::size_t index_n,
    uint64_t* A,
    int work_scale
) {
    for (long long i = 0;
         i < static_cast<long long>(index_n);
         ++i) {

        A[static_cast<std::size_t>(index[i])] += work(i, work_scale);
    }
}

// Conventional whole-loop OpenMP baseline. Correct ONLY when all
// indices are known distinct (unique pattern); it has no atomics
// and must never be used on conflicting input.
void run_parallel_conflictfree_baseline(
    const int* index,
    std::size_t index_n,
    uint64_t* A,
    int work_scale
) {
    #pragma omp parallel for schedule(static)
    for (long long i = 0;
         i < static_cast<long long>(index_n);
         ++i) {

        A[static_cast<std::size_t>(index[i])] += work(i, work_scale);
    }
}

// V5.5 staged backend with two strategies:
//  * dense: direct-addressed local buffer over [dest_min, +span),
//    modelling SRAM-indexed staging (chosen when the certificate's
//    destination span is bounded);
//  * hash: unordered_map staging (fallback for wide spans).
// Both sub-measure allocation / accumulation / merge separately.
// Unsigned addition is associative/commutative, so both are exact.
void execute_near_memory_window(
    const int* index,
    long long begin,
    long long end,
    uint64_t* A,
    NearMemoryStats* stats,
    long long dest_min_hint,
    long long dest_span_hint,
    int work_scale,
    const Data* delta_array,
    const unsigned char* predicate,
    SemanticRequirements::ReductionOp op,
    SemanticRequirements::DeltaKind delta_kind,
    std::uint64_t delta_constant,
    int value_width_bits,
    bool saturating,
    bool own_object
) {
    const std::uint64_t width_mask = sl_width_mask(value_width_bits);
    const std::uint64_t staged_identity =
        op == SemanticRequirements::ReductionOp::Min ? ~0ULL : 0ULL;
    auto delta_of = [&](long long i) -> std::uint64_t {
        switch (delta_kind) {
            case SemanticRequirements::DeltaKind::Constant:
                return delta_constant;
            case SemanticRequirements::DeltaKind::Array:
                return (*delta_array)[static_cast<std::size_t>(i)];
            default:
                return work(i, work_scale);
        }
    };
    auto combine = [&](std::uint64_t staged, std::uint64_t delta) {
        switch (op) {
            case SemanticRequirements::ReductionOp::Sub:
                return staged + delta;  // merged by subtraction
            case SemanticRequirements::ReductionOp::Xor:
                return staged ^ delta;
            case SemanticRequirements::ReductionOp::Min:
                return std::min(staged, delta);
            case SemanticRequirements::ReductionOp::Max:
                return std::max(staged, delta);
            case SemanticRequirements::ReductionOp::Overwrite:
                return delta;
            default:
                return staged + delta;
        }
    };
    auto merge_apply = [&](std::uint64_t cur, std::uint64_t staged) {
        return sl_apply_op(cur, staged, op, saturating, width_mask);
    };
    auto active = [&](long long i) {
        return predicate == nullptr || predicate[static_cast<std::size_t>(i)] != 0;
    };
    const long long iters = std::max<long long>(0, end - begin);
    bool dense_requested =
        dest_min_hint >= 0 && use_dense_staging(dest_span_hint, iters);

    // Defensive range check before any staging: a destination outside
    // the hinted [dest_min, dest_min+span) range means the hint cannot
    // be trusted, so dense staging is abandoned.
    if (dense_requested) {
        for (long long i = begin; i < end; ++i) {
            const long long dest =
                static_cast<long long>(index[static_cast<std::size_t>(i)]);
            if (dest < dest_min_hint ||
                dest >= dest_min_hint + dest_span_hint) {
                dense_requested = false;
                break;
            }
        }
    }

    // V5.9: parallel staging with per-thread private buffers, merged
    // once at commit. work() is pure and unsigned addition is
    // associative/commutative, so the result is exact regardless of
    // partitioning or merge order.
    // Parallel staging only pays off when the window carries enough
    // work to amortise a parallel-region fork/join. At window 1024 it
    // was measured to be slower than serial staging, so the threshold
    // is 4096 iteration-units of work (scaled by the work knob).
    const int thread_count = std::max(1, omp_get_max_threads());
    const bool parallel_staging =
        thread_count > 1 && iters * work_scale >= 4096;

    const bool parallel_dense =
        parallel_staging && dense_requested &&
        static_cast<long long>(thread_count) *
                static_cast<long long>(dest_span_hint) * 8
            <= (16LL << 20);

    enum class Strategy {
        SerialDense,
        SerialHash,
        ParallelDense,
        ParallelHash
    };

    Strategy strategy = Strategy::SerialHash;
    if (parallel_dense) strategy = Strategy::ParallelDense;
    else if (parallel_staging) strategy = Strategy::ParallelHash;
    else if (dense_requested) strategy = Strategy::SerialDense;
    // OwnObject action: the backend owns the staging buffer for this
    // window -- prefer the single-owner serial dense strategy when
    // the dense rule allows it.
    if (own_object && dense_requested) strategy = Strategy::SerialDense;

    const auto alloc_start = Clock::now();

    std::vector<std::vector<std::uint64_t>> dense_buffers;
    std::vector<std::unordered_map<int, std::uint64_t>> hash_buffers;
    std::vector<std::uint64_t> dense_buffer;
    std::unordered_map<int, std::uint64_t> hash_staging;

    switch (strategy) {
        case Strategy::ParallelDense:
            dense_buffers.assign(
                static_cast<std::size_t>(thread_count),
                std::vector<std::uint64_t>(
                    static_cast<std::size_t>(dest_span_hint),
                    staged_identity));
            break;
        case Strategy::ParallelHash:
            hash_buffers.resize(static_cast<std::size_t>(thread_count));
            break;
        case Strategy::SerialDense:
            dense_buffer.assign(
                static_cast<std::size_t>(dest_span_hint), staged_identity);
            break;
        case Strategy::SerialHash:
            hash_staging.reserve(static_cast<std::size_t>(iters));
            break;
    }
    const auto accum_start = Clock::now();

    switch (strategy) {
        case Strategy::ParallelDense:
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                auto& buffer = dense_buffers[static_cast<std::size_t>(tid)];
                #pragma omp for schedule(static)
                for (long long i = begin; i < end; ++i) {
                    if (!active(i)) continue;
                    auto& slot = buffer[static_cast<std::size_t>(
                        static_cast<long long>(
                            index[static_cast<std::size_t>(i)]) -
                        dest_min_hint)];
                    slot = combine(slot, delta_of(i));
                }
            }
            break;

        case Strategy::ParallelHash:
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                auto& local = hash_buffers[static_cast<std::size_t>(tid)];
                #pragma omp for schedule(static)
                for (long long i = begin; i < end; ++i) {
                    if (!active(i)) continue;
                    auto [it, inserted] = local.try_emplace(
                        index[static_cast<std::size_t>(i)], staged_identity);
                    (void)inserted;
                    it->second = combine(it->second, delta_of(i));
                }
            }
            break;

        case Strategy::SerialDense:
            for (long long i = begin; i < end; ++i) {
                if (!active(i)) continue;
                auto& slot = dense_buffer[static_cast<std::size_t>(
                    static_cast<long long>(
                        index[static_cast<std::size_t>(i)]) -
                    dest_min_hint)];
                slot = combine(slot, delta_of(i));
            }
            break;

        case Strategy::SerialHash:
            for (long long i = begin; i < end; ++i) {
                if (!active(i)) continue;
                auto [it, inserted] = hash_staging.try_emplace(
                    index[static_cast<std::size_t>(i)], staged_identity);
                (void)inserted;
                it->second = combine(it->second, delta_of(i));
            }
            break;
    }
    const auto merge_start = Clock::now();
    long long merged_entries = 0;

    switch (strategy) {
        case Strategy::ParallelDense:
            for (long long off = 0; off < dest_span_hint; ++off) {
                std::uint64_t staged = staged_identity;
                for (int t = 0; t < thread_count; ++t) {
                    staged = combine(
                        staged,
                        dense_buffers[static_cast<std::size_t>(t)]
                                     [static_cast<std::size_t>(off)]);
                }
                if (staged != staged_identity) {
                    auto& target = A[static_cast<std::size_t>(dest_min_hint + off)];
                    target = merge_apply(target, staged);
                    ++merged_entries;
                }
            }
            break;

        case Strategy::ParallelHash:
            for (auto& local : hash_buffers) {
                for (const auto& entry : local) {
                    auto& target = A[static_cast<std::size_t>(entry.first)];
                    target = merge_apply(target, entry.second);
                    ++merged_entries;
                }
            }
            break;

        case Strategy::SerialDense:
            for (long long off = 0; off < dest_span_hint; ++off) {
                const std::uint64_t value =
                    dense_buffer[static_cast<std::size_t>(off)];
                if (value != staged_identity) {
                    auto& target = A[static_cast<std::size_t>(dest_min_hint + off)];
                    target = merge_apply(target, value);
                    ++merged_entries;
                }
            }
            break;

        case Strategy::SerialHash:
            for (const auto& entry : hash_staging) {
                auto& target = A[static_cast<std::size_t>(entry.first)];
                target = merge_apply(target, entry.second);
                ++merged_entries;
            }
            break;
    }
    const auto merge_end = Clock::now();

    if (stats) {
        const double alloc_ms = milliseconds(alloc_start, accum_start);
        const double accum_ms = milliseconds(accum_start, merge_start);
        stats->allocation_ms += alloc_ms;
        stats->accumulation_ms += accum_ms;
        stats->staging_ms += alloc_ms + accum_ms;
        stats->merge_ms += milliseconds(merge_start, merge_end);
        ++stats->staged_windows;
        if (strategy == Strategy::ParallelDense ||
            strategy == Strategy::SerialDense) {
            ++stats->dense_staged_windows;
        }
        else {
            ++stats->hash_staged_windows;
        }

        // V5.14 activity accounting.
        long long staging_bytes = 0;
        switch (strategy) {
            case Strategy::ParallelDense:
                staging_bytes = static_cast<long long>(thread_count) *
                                static_cast<long long>(dest_span_hint) * 8;
                break;
            case Strategy::SerialDense:
                staging_bytes =
                    static_cast<long long>(dest_span_hint) * 8;
                break;
            case Strategy::ParallelHash:
                for (const auto& local : hash_buffers) {
                    staging_bytes +=
                        static_cast<long long>(local.size()) * 8;
                }
                break;
            case Strategy::SerialHash:
                staging_bytes =
                    static_cast<long long>(hash_staging.size()) * 8;
                break;
        }
        stats->staged_bytes += iters * 8;
        stats->merged_bytes += merged_entries * 8;
        stats->peak_staging_bytes =
            std::max(stats->peak_staging_bytes, staging_bytes);
    }
}

namespace {

ExecutionBackend* backend_for_mode(const ExecutionBackendSet& backends,
                                   ScheduleMode mode) {
    if (mode == ScheduleMode::NearMemoryStaged) {
        return backends.staged ? backends.staged : backends.near_memory;
    }
    if (mode == ScheduleMode::Sequential) return backends.sequential;
    if (mode == ScheduleMode::ConflictFreeParallel &&
        backends.conflict_free) {
        return backends.conflict_free;
    }
    if (mode == ScheduleMode::AtomicParallel && backends.atomic) {
        return backends.atomic;
    }
    return backends.cpu;
}

// V7.0: mechanism-level profitability. Legality and the scheduled
// mode are already fixed by the pipeline; this only chooses *which*
// authorised backend executes one batch/window. A null cost model
// means "forced accelerator" (legacy --metal behaviour): a supplied
// accelerator slot is used unconditionally.
bool accelerator_is_profitable(long long iterations,
                               long long destination_span, int work_scale,
                               AcceleratorKind kind,
                               const CostModel* model) {
    if (!model) return true;
    const int threads = omp_get_max_threads();
    const double cpu_ms =
        estimate_cpu_parallel_ms(iterations, threads, work_scale, *model);
    const long long bytes =
        accelerator_transfer_bytes(iterations, destination_span);
    const double accelerator_ms =
        kind == AcceleratorKind::Nvptx
            ? estimate_nvptx_ms(iterations, bytes, work_scale, *model)
            : estimate_metal_ms(iterations, bytes, work_scale, *model);
    return accelerator_ms < cpu_ms;
}

int component_id_for_mode(ScheduleMode mode) {
    return mode == ScheduleMode::NearMemoryStaged ? 1 : 0;
}

unsigned actions_for_mode(ScheduleMode mode) {
    return mode == ScheduleMode::NearMemoryStaged
               ? (LeaseCompute | LeaseStageData)
               : LeaseCompute;
}

bool supports_leased_execution(ScheduleMode mode) {
    return mode == ScheduleMode::ConflictFreeParallel ||
           mode == ScheduleMode::AtomicParallel ||
           mode == ScheduleMode::NearMemoryStaged ||
           mode == ScheduleMode::WavefrontParallel;
}

bool backend_matches(ExecutionBackend* backend, ScheduleMode mode,
                     int component_id) {
    return backend != nullptr &&
           backend->component().id == component_id &&
           backend->supports(mode);
}

bool submit_leases(LeaseManager& manager,
                   const std::vector<Certificate>& certs,
                   std::size_t begin, std::size_t end,
                   int component_id,
                   const ObjectGenerations& generations,
                   unsigned actions,
                   const std::string& requirements_hash,
                   std::vector<std::size_t>& submitted) {
    slprof::Scoped _prof(&slprof::counters().lease_ms);
    if (slprof::enabled()) ++slprof::counters().lease_calls;
    submitted.clear();
    for (std::size_t k = begin; k < end; ++k) {
        if (!manager.submit(certs[k].region_id, static_cast<int>(k),
                            component_id, generations, actions,
                            requirements_hash)) {
            return false;
        }
        submitted.push_back(k);
    }
    return true;
}

void fail_submitted_leases(LeaseManager& manager,
                           const std::vector<Certificate>& certs,
                           const std::vector<std::size_t>& submitted,
                           int component_id,
                                                const std::string& why) {
    slprof::Scoped _prof(&slprof::counters().lease_ms);
    if (slprof::enabled()) ++slprof::counters().lease_calls;
    for (std::size_t k : submitted) {
        manager.fail(certs[k].region_id, static_cast<int>(k),
                     component_id, why);
    }
}

void complete_submitted_leases(LeaseManager& manager,
                               const std::vector<Certificate>& certs,
                               const std::vector<std::size_t>& submitted,
                               int component_id,
                               bool retire,
                                                            bool& all_completed) {
    slprof::Scoped _prof(&slprof::counters().lease_ms);
    if (slprof::enabled()) ++slprof::counters().lease_calls;
    all_completed = true;
    for (std::size_t k : submitted) {
        if (!manager.complete(certs[k].region_id, static_cast<int>(k),
                              component_id, retire)) {
            all_completed = false;
            return;
        }
    }
}

}  // namespace

void execute_region_v5(
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    uint64_t* A,
    std::size_t A_size,
    const std::vector<Certificate>& certs,
    const std::vector<ScheduleDecision>& schedules,
    LeaseManager& lease_manager,
    const ObjectGenerations& generations,
    bool& application_work_started,
    const std::function<void()>* inside_execution_hook,
    NearMemoryStats* near_memory_stats,
    bool expire_after_use,
    const ExecutionBackendSet* backends,
    const CostModel* accelerator_cost_model,
    AcceleratorStats* accelerator_stats,
    const Data* delta_array,
    const unsigned char* predicate
) {
    application_work_started = false;
    // Ranked destinations (schema v2): same materialisation as
    // the pipeline (row*row_stride+idx) so execution addresses
    // match the certificates' evidence.
    std::vector<int> ranked_owned;
    if (req.row_stride_elems > 0) {
        if (req.trip_count <= 0) return;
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
    struct ProfileDump {
        ~ProfileDump() { slprof::dump("execute_region_v5"); }
    } profile_dump;
    slprof::Scoped profile_total(&slprof::counters().executor_ms);
    SignpostInterval region_interval(SignpostKind::Region);
    // Stage-15 lease deadline (0 = none): wall-clock budget for the
    // whole region execution; checked before every batch/window
    // submission. In-flight pipelined batches drain through the
    // normal failure path (leases fail terminally, never retried).
    const auto deadline_start = Clock::now();
    auto past_deadline = [&]() {
        if (req.lease_deadline_ms <= 0) return false;
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(Clock::now() -
                                                      deadline_start)
                .count();
        return elapsed_ms > static_cast<double>(req.lease_deadline_ms);
    };
    auto actions_for_batch = [&](ScheduleMode batch_mode) {
        unsigned actions = actions_for_mode(batch_mode);
        if (req.prefetch_hint) actions |= LeasePrefetch;
        if (batch_mode == ScheduleMode::NearMemoryStaged &&
            req.own_object_hint) {
            actions |= LeaseOwnObject;
        }
        return actions;
    };

    // TOCTOU model (V5.1): hold lease ownership for the whole
    // execution. Generation re-checks happen under this lock, so a
    // mutation/invalidation synchronised through the same mutex
    // cannot slip between checking and use. (A real system needs
    // hardware/runtime synchronisation; this models the contract.)
    std::lock_guard<std::mutex> ownership_lock(*lease_manager.ownership_mutex);
    lease_manager.revoke_stale(generations);

    if (schedules.size() != certs.size()) {
        return;  // defensive: caller must supply one decision per window
    }
    if (slprof::enabled()) {
        long long hist[5] = {0, 0, 0, 0, 0};
        for (const auto& d : schedules) {
            const int m = static_cast<int>(d.mode);
            if (m >= 0 && m < 5) ++hist[m];
        }
        std::fprintf(stderr,
                     "[SL_PROFILE] modes CF=%lld Atomic=%lld "
                     "NearMem=%lld Seq=%lld Wave=%lld (of %zu)\n",
                     hist[0], hist[1], hist[2], hist[3], hist[4],
                     schedules.size());
    }

    const int cpu_component_id = 0;

    // V6.0: resolve the execution backends once. Missing entries fall
    // back to the built-in adapters, so existing callers keep the
    // exact previous CPU/near-memory behaviour.
    std::unique_ptr<ExecutionBackend> owned_cpu;
    std::unique_ptr<ExecutionBackend> owned_near_memory;
    ExecutionBackendSet effective;
    if (backends) effective = *backends;
    if (!effective.cpu) {
        owned_cpu = make_cpu_execution_backend();
        effective.cpu = owned_cpu.get();
    }
    if (!effective.near_memory) {
        owned_near_memory = make_near_memory_execution_backend();
        effective.near_memory = owned_near_memory.get();
    }
    if (!effective.sequential) effective.sequential = effective.cpu;

    // Stage-15 online recalibration: a mutable copy of the caller's
    // cost model whose Metal per-iteration term adapts (EMA) to
    // measured submit+wait times as batches complete. Only the
    // mechanism choice reads it; scheduling/permissions untouched.
    CostModel adaptive_model;
    const CostModel* effective_accel_model = accelerator_cost_model;
    if (accelerator_cost_model && effective.online_recalibration) {
        adaptive_model = *accelerator_cost_model;
        effective_accel_model = &adaptive_model;
    }

    // No leased execution if any window lacks a usable lease where
    // one is required, is unsafe, or has no backend that matches the
    // planned component and mode. Caller checks rejection first;
    // this is the defensive second check using lease state only.
    for (std::size_t w = 0; w < certs.size(); ++w) {
        if (certs[w].bounds_status != EvidenceStatus::Proved) return;

        const ScheduleMode mode = schedules[w].mode;
        const int component_id = component_id_for_mode(mode);
        if (!backend_matches(backend_for_mode(effective, mode), mode,
                             component_id)) {
            return;
        }

        // V7.0: with a cost-aware accelerator the executor may fall
        // back to the CPU backend per batch, so both candidates must
        // match the plan before any work starts. A mismatched
        // accelerator still aborts the whole region (fail-closed);
        // it is never silently ignored.
        if (accelerator_cost_model) {
            ExecutionBackend* accelerator = nullptr;
            if (mode == ScheduleMode::ConflictFreeParallel) {
                accelerator = effective.conflict_free;
            } else if (mode == ScheduleMode::AtomicParallel) {
                accelerator = effective.atomic;
            } else if (mode == ScheduleMode::NearMemoryStaged) {
                accelerator = effective.staged;
            }
            if (accelerator &&
                (!backend_matches(accelerator, mode, component_id) ||
                 !backend_matches(mode == ScheduleMode::NearMemoryStaged
                                      ? effective.near_memory
                                      : effective.cpu,
                                  mode, component_id))) {
                return;
            }
        }

        // A lease is required only for parallel-scheduled windows.
        // Sequentially scheduled windows (profitability, required
        // conflict-free, or no eligible component) use the
        // conventional fallback and need no lease (V5.1 fix).
        if (supports_leased_execution(mode)) {
            if (!lease_manager.is_usable(certs[w].region_id,
                                         static_cast<int>(w),
                                         component_id, generations,
                                         actions_for_mode(mode),
                                         req.requirements_hash)) return;
        }
    }

    // Test hook invoked while ownership is held (concurrency tests).
    if (inside_execution_hook && *inside_execution_hook) {
        (*inside_execution_hook)();
    }

    const long long N = static_cast<long long>(index_n);
    const long long window = static_cast<long long>(req.window_size);

    std::size_t w = 0;
    while (w < certs.size()) {
        const long long s = static_cast<long long>(w) * window;
        const long long e = std::min(s + window, N);
        const ScheduleMode mode = schedules[w].mode;
        const int component_id = component_id_for_mode(mode);

        // Per-window re-check under ownership immediately before use.
        {
            const Permission perm = determine_permission(certs[w], req);

            // Mode/permission consistency: a schedule mode must not
            // exceed the permission the certificate supports.
            const bool mode_exceeds_permission =
                (mode == ScheduleMode::ConflictFreeParallel &&
                 perm != Permission::ConflictFreeParallel) ||
                ((mode == ScheduleMode::AtomicParallel ||
                  mode == ScheduleMode::NearMemoryStaged) &&
                 perm != Permission::AtomicReduction) ||
                (mode == ScheduleMode::WavefrontParallel &&
                 perm != Permission::WavefrontParallel);
            if (mode_exceeds_permission) {
                lease_manager.expire_all();
                return;
            }

            if (supports_leased_execution(mode) &&
                (perm == Permission::ConflictFreeParallel ||
                 perm == Permission::AtomicReduction ||
                 perm == Permission::WavefrontParallel) &&
                !lease_manager.is_usable(certs[w].region_id,
                                         static_cast<int>(w),
                                         component_id, generations,
                                         actions_for_mode(mode),
                                         req.requirements_hash)) {
                lease_manager.expire_all();
                return;
            }
        }

        // A window that reached this point has passed the per-window
        // legality re-check. Application work is marked as started
        // only once the backend submission is about to be attempted,
        // because a rejected lease submission performs no work.

        if (mode == ScheduleMode::ConflictFreeParallel) {
            // V5.9: batch consecutive conflict-free windows into one
            // parallel region. Safe only because each window is
            // certified internally distinct AND the certificate
            // destination ranges are pairwise disjoint; both are
            // checked here before extending the batch.
            struct CfBatchInfo {
                std::size_t run_end = 0;
                long long batch_begin = 0;
                long long batch_end = 0;
                long long run_min = 0;
                long long run_max = 0;
            };
            auto compute_cf_batch = [&](std::size_t first) {
                CfBatchInfo info;
                info.run_end = first + 1;
                info.run_min = certs[first].destination_min;
                info.run_max = certs[first].destination_min +
                               certs[first].destination_span - 1;
                long long run_iterations =
                    certs[first].window_end - certs[first].window_begin;
                // V5.9 cap for CPU batches. V7.0: with an accelerator
                // slot present the cap rises, because GPU launch
                // latency is only amortised over large batches (the
                // measured break-even is ~10^5-10^6 iterations); the
                // cost-aware choice below still falls back to the
                // CPU for batches where the estimate says so.
                // Without an accelerator the historical 64K cap is
                // unchanged.
                const long long batch_iteration_limit =
                    effective.conflict_free ? (1LL << 20) : 65536;
                while (info.run_end < certs.size() &&
                       run_iterations <= batch_iteration_limit) {
                    if (schedules[info.run_end].mode !=
                        ScheduleMode::ConflictFreeParallel) {
                        break;
                    }
                    if (!lease_manager.is_usable(
                            certs[info.run_end].region_id,
                            static_cast<int>(info.run_end), cpu_component_id,
                            generations, LeaseCompute,
                            req.requirements_hash)) {
                        break;
                    }
                    const long long next_min =
                        certs[info.run_end].destination_min;
                    const long long next_max =
                        next_min + certs[info.run_end].destination_span - 1;
                    if (!(next_max < info.run_min ||
                          next_min > info.run_max)) {
                        break;  // ranges overlap: separate batch
                    }
                    info.run_min = std::min(info.run_min, next_min);
                    info.run_max = std::max(info.run_max, next_max);
                    run_iterations += certs[info.run_end].window_end -
                                      certs[info.run_end].window_begin;
                    ++info.run_end;
                }
                info.batch_begin =
                    static_cast<long long>(first) * window;
                info.batch_end = std::min(
                    static_cast<long long>(info.run_end) * window, N);
                return info;
            };

            // Tier-4/5 multi-queue pipelining: when a pipeline depth
            // is configured and an accelerator slot is present,
            // submit up to `pipeline_depth` consecutive batches with
            // pairwise-disjoint destination spans before waiting on
            // any of them (the backend round-robins command queues).
            // Lease lifecycle is unchanged: leases are marked
            // Submitted up front, and completion -- only after every
            // wait -- retires them. Any failure fails every in-flight
            // batch terminally; nothing is retried.
            if (effective.pipeline_depth > 1 && effective.conflict_free) {
                struct PendingBatch {
                    std::vector<std::size_t> leases;
                    CompletionToken token;
                    long long iterations = 0;
                    std::size_t first_window = 0;
                    std::size_t run_end = 0;
                    long long span_min = 0;
                    long long span_max = 0;
                };
                std::vector<PendingBatch> pending;
                std::vector<std::size_t> failed_leases;
                std::string failure_why;
                bool failed = false;
                bool any_submitted = false;
                std::size_t cur = w;
                while (static_cast<int>(pending.size()) <
                           effective.pipeline_depth &&
                       cur < certs.size() &&
                       schedules[cur].mode ==
                           ScheduleMode::ConflictFreeParallel) {
                    if (past_deadline()) {
                        failure_why = "lease deadline exceeded";
                        failed = true;
                        break;
                    }
                    CfBatchInfo batch = compute_cf_batch(cur);
                    const long long batch_span =
                        batch.run_max - batch.run_min + 1;
                    const long long batch_iterations =
                        batch.batch_end - batch.batch_begin;
                    if (!accelerator_is_profitable(
                            batch_iterations, batch_span, req.work_scale,
                            effective.accelerator_kind,
                            effective_accel_model)) {
                        break;
                    }
                    bool overlaps = false;
                    for (const PendingBatch& pb : pending) {
                        if (!(batch.run_max < pb.span_min ||
                              batch.run_min > pb.span_max)) {
                            overlaps = true;
                            break;
                        }
                    }
                    if (overlaps) break;

                    std::vector<std::size_t> submitted;
                    if (!submit_leases(lease_manager, certs, cur,
                                       batch.run_end, cpu_component_id,
                                       generations, LeaseCompute,
                                       req.requirements_hash, submitted)) {
                        failed_leases = submitted;
                        failure_why = "lease submission rejected";
                        failed = true;
                        break;
                    }
                    ExecutionRequest request;
                    request.requirements = &req;
                    request.index = {index, index_n};
                    request.output = {A, A_size};
                    request.begin = batch.batch_begin;
                    request.end = batch.batch_end;
                    request.mode = mode;
                    request.destination_min =
                        batch.run_min * req.row_width;
                    request.destination_span = batch_span * req.row_width;
                    request.near_memory_stats = near_memory_stats;
                    request.delta_array = delta_array;
                    request.predicate = predicate;
                    request.row_width = req.row_width;
                    request.actions = actions_for_batch(mode);
                    application_work_started = true;
                    any_submitted = true;
                    CompletionToken token;
                    std::string why;
                    bool submit_ok;
                    {
                        SignpostInterval interval(SignpostKind::Submit);
                        submit_ok =
                            effective.conflict_free->submit(request, token,
                                                            why);
                    }
                    if (!submit_ok) {
                        failed_leases = submitted;
                        failure_why = why;
                        failed = true;
                        break;
                    }
                    if (token.state == ExecutionCompletion::Completed) {
                        bool all_completed = false;
                        complete_submitted_leases(lease_manager, certs,
                                                  submitted, cpu_component_id,
                                                  expire_after_use,
                                                  all_completed);
                        if (!all_completed) {
                            failed_leases = submitted;
                            failure_why = "completion transition rejected";
                            failed = true;
                            break;
                        }
                        if (accelerator_stats) {
                            accelerator_stats->windows +=
                                static_cast<long long>(batch.run_end - cur);
                            accelerator_stats->iterations +=
                                batch_iterations;
                        }
                        cur = batch.run_end;
                        continue;
                    }
                    if (token.state != ExecutionCompletion::Pending) {
                        failed_leases = submitted;
                        failure_why = why.empty()
                                          ? "asynchronous execution failed"
                                          : why;
                        failed = true;
                        break;
                    }
                    pending.push_back(PendingBatch{submitted, token,
                                                   batch_iterations, cur,
                                                   batch.run_end,
                                                   batch.run_min,
                                                   batch.run_max});
                    cur = batch.run_end;
                }
                // Single drain path: wait for every in-flight batch
                // (discarding results) and fail its leases terminally.
                auto drain_pending = [&](const std::string& why_for_fail) {
                    for (PendingBatch& pb : pending) {
                        std::string wait_why;
                        {
                            SignpostInterval interval(SignpostKind::Wait);
                            effective.conflict_free->wait(pb.token, wait_why);
                        }
                        fail_submitted_leases(lease_manager, certs, pb.leases,
                                              cpu_component_id, why_for_fail);
                    }
                };
                if (failed) {
                    fail_submitted_leases(lease_manager, certs, failed_leases,
                                          cpu_component_id, failure_why);
                    drain_pending(failure_why);
                    lease_manager.expire_all();
                    return;
                }
                if (!pending.empty()) {
                    bool any_fail = false;
                    for (PendingBatch& pb : pending) {
                        std::string why;
                        bool ok = true;
                        if (pb.token.state == ExecutionCompletion::Pending) {
                            SignpostInterval interval(SignpostKind::Wait);
                            if (!effective.conflict_free->wait(pb.token,
                                                                why)) {
                                ok = false;
                            }
                        }
                        if (pb.token.state !=
                            ExecutionCompletion::Completed) {
                            ok = false;
                        }
                        if (ok) {
                            bool all_completed = false;
                            complete_submitted_leases(
                                lease_manager, certs, pb.leases,
                                cpu_component_id, expire_after_use,
                                all_completed);
                            if (!all_completed) ok = false;
                        }
                        if (ok) {
                            if (accelerator_stats) {
                                accelerator_stats->windows +=
                                    static_cast<long long>(pb.run_end -
                                                           pb.first_window);
                                accelerator_stats->iterations +=
                                    pb.iterations;
                            }
                        } else {
                            any_fail = true;
                            fail_submitted_leases(
                                lease_manager, certs, pb.leases,
                                cpu_component_id,
                                why.empty() ? "asynchronous execution failed"
                                            : why);
                        }
                    }
                    if (any_fail) {
                        lease_manager.expire_all();
                        return;
                    }
                    w = cur;
                    continue;
                }
                if (any_submitted) {
                    w = cur;
                    continue;
                }
                // Nothing pipelined (first batch not profitable):
                // fall through to the sequential path below.
            }

            CfBatchInfo cf_batch = compute_cf_batch(w);
            const std::size_t run_end = cf_batch.run_end;
            const long long run_min = cf_batch.run_min;
            const long long run_max = cf_batch.run_max;
            const long long batch_begin = cf_batch.batch_begin;
            const long long batch_end = cf_batch.batch_end;

            // V6.0: mark every covered lease in flight before
            // submitting the batch. No lease can be reused while the
            // component owns it.
            if (past_deadline()) {
                lease_manager.expire_all();
                return;
            }
            std::vector<std::size_t> submitted;
            bool submitted_ok = submit_leases(
                lease_manager, certs, w, run_end, cpu_component_id,
                generations, LeaseCompute, req.requirements_hash,
                submitted);
            if (!submitted_ok) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      cpu_component_id,
                                      "lease submission rejected");
                lease_manager.expire_all();
                return;
            }

            ExecutionRequest request;
            request.requirements = &req;
            request.index = {index, index_n};
            request.output = {A, A_size};
            request.begin = batch_begin;
            request.end = batch_end;
            request.mode = mode;
            // V7.0: report the batch's union destination span (the
            // windows are pairwise disjoint), so an accelerator can
            // transfer only the touched span instead of all of A.
            // The CPU backend ignores these fields for this mode.
            request.destination_min = run_min * req.row_width;
            request.destination_span =
                (run_max - run_min + 1) * req.row_width;
            // Ranked contract: publish the tensor shape when the
            // authorised span is a whole number of aligned rows
            // (enables the NVPTX staged TMA tile path).
            if (req.row_stride_elems > 0 && req.trip_count > 0 &&
                req.row_width == 1 &&
                request.destination_min % req.row_stride_elems == 0 &&
                request.destination_span % req.row_stride_elems == 0) {
                request.tensor_cols = req.row_stride_elems;
                request.tensor_rows =
                    request.destination_span / req.row_stride_elems;
            }
            request.near_memory_stats = near_memory_stats;
            request.delta_array = delta_array;
            request.predicate = predicate;
            request.row_width = req.row_width;
            request.actions = actions_for_batch(mode);

            application_work_started = true;
            const auto batch_submit_start = Clock::now();
            const long long batch_span = run_max - run_min + 1;
            const long long batch_iterations = batch_end - batch_begin;
            ExecutionBackend* accelerator = effective.conflict_free;
            const bool use_accelerator =
                accelerator != nullptr &&
                accelerator_is_profitable(batch_iterations, batch_span,
                                          req.work_scale,
                                          effective.accelerator_kind,
                                          effective_accel_model);
            ExecutionBackend* backend =
                use_accelerator ? accelerator : effective.cpu;
            CompletionToken token;
            std::string why;
            bool submit_ok;
            {
                SignpostInterval interval(SignpostKind::Submit);
                submit_ok = backend->submit(request, token, why);
            }
            if (!submit_ok) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      cpu_component_id, why);
                lease_manager.expire_all();
                return;
            }
            if (token.state == ExecutionCompletion::Pending) {
                SignpostInterval interval(SignpostKind::Wait);
                if (!backend->wait(token, why)) {
                    token.state = ExecutionCompletion::Failed;
                }
            }
            if (token.state != ExecutionCompletion::Completed) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      cpu_component_id,
                                      why.empty()
                                          ? "asynchronous execution failed"
                                          : why);
                lease_manager.expire_all();
                return;
            }

            if (use_accelerator && effective_accel_model == &adaptive_model &&
                batch_iterations > 0) {
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(
                        Clock::now() - batch_submit_start)
                        .count();
                const double observed_ns_per_iter =
                    elapsed_ms * 1e6 / static_cast<double>(batch_iterations);
                adaptive_model.metal_ns_per_iter =
                    0.8 * adaptive_model.metal_ns_per_iter +
                    0.2 * observed_ns_per_iter;
                if (accelerator_stats) {
                    ++accelerator_stats->recalibration_samples;
                    accelerator_stats->adapted_metal_ns_per_iter =
                        adaptive_model.metal_ns_per_iter;
                }
            }

            // Completion (not submission) is what retires the leases.
            bool all_completed = false;
            complete_submitted_leases(lease_manager, certs, submitted,
                                      cpu_component_id, expire_after_use,
                                      all_completed);
            if (!all_completed) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      cpu_component_id,
                                      "completion transition rejected");
                lease_manager.expire_all();
                return;
            }
            // Plan N: modelled RFO elision on certified-coverage
            // staged windows (accounting only; values unchanged).
            if (mode == ScheduleMode::NearMemoryStaged &&
                near_memory_stats &&
                certs[w].coverage_status == EvidenceStatus::Proved) {
                near_memory_stats->coverage_saved_bytes +=
                    certs[w].covered_elements *
                    static_cast<long long>(req.row_width) * 8;
            }
            if (use_accelerator && accelerator != effective.cpu &&
                accelerator_stats) {
                accelerator_stats->windows +=
                    static_cast<long long>(run_end - w);
                accelerator_stats->iterations += batch_iterations;
            }
            w = run_end;
            continue;
        }

        bool completed = false;
        if (mode == ScheduleMode::AtomicParallel ||
            mode == ScheduleMode::NearMemoryStaged) {
            if (past_deadline()) {
                lease_manager.expire_all();
                return;
            }
            std::vector<std::size_t> submitted;
            if (!submit_leases(lease_manager, certs, w, w + 1,
                               component_id, generations,
                               actions_for_mode(mode),
                               req.requirements_hash, submitted)) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id,
                                      "lease submission rejected");
                lease_manager.expire_all();
                return;
            }

            ExecutionRequest request;
            request.requirements = &req;
            request.index = {index, index_n};
            request.output = {A, A_size};
            request.begin = s;
            request.end = e;
            request.mode = mode;
            request.destination_min =
                certs[w].destination_min * req.row_width;
            request.destination_span =
                certs[w].destination_span * req.row_width;
            request.near_memory_stats = near_memory_stats;
            request.delta_array = delta_array;
            request.predicate = predicate;
            request.row_width = req.row_width;
            request.actions = actions_for_batch(mode);

            application_work_started = true;
            // V7.0: atomic windows may use the atomic accelerator
            // slot and staged windows the staged slot, subject to
            // the same mechanism-level profitability choice as
            // conflict-free batches. The staged backend selects its
            // dense or sparse staging internally by span width.
            // Metal slots honour only add/sub/xor (atomic) and
            // add/sub/xor (staged); other ops stay on CPU backends.
            // (Per-backend capability extension point for CUDA etc.)
            auto metal_op_ok = [&](ScheduleMode m) {
                const auto op = req.reduction_op;
                const bool add_sub_xor =
                    op == SemanticRequirements::ReductionOp::Add ||
                    op == SemanticRequirements::ReductionOp::Sub ||
                    op == SemanticRequirements::ReductionOp::Xor;
                if (m == ScheduleMode::AtomicParallel) {
                    return add_sub_xor && req.value_width_bits == 64 &&
                           !req.saturating;
                }
                if (m == ScheduleMode::NearMemoryStaged) {
                    return add_sub_xor && req.row_width == 1;
                }
                return true;  // conflict-free: Metal applies all ops
            };
            ExecutionBackend* accelerator =
                mode == ScheduleMode::AtomicParallel
                    ? effective.atomic
                : mode == ScheduleMode::NearMemoryStaged
                    ? effective.staged
                    : nullptr;
            if (accelerator && !metal_op_ok(mode)) {
                accelerator = nullptr;
            }
            const bool use_accelerator =
                accelerator != nullptr &&
                accelerator_is_profitable(e - s, certs[w].destination_span,
                                          req.work_scale,
                                          effective.accelerator_kind,
                                          effective_accel_model);
            ExecutionBackend* backend =
                use_accelerator ? accelerator
                : mode == ScheduleMode::AtomicParallel
                    ? effective.cpu
                    : effective.near_memory;
            CompletionToken token;
            std::string why;
            bool submit_ok;
            {
                SignpostInterval interval(SignpostKind::Submit);
                submit_ok = backend->submit(request, token, why);
            }
            if (!submit_ok) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id, why);
                lease_manager.expire_all();
                return;
            }
            if (token.state == ExecutionCompletion::Pending) {
                SignpostInterval interval(SignpostKind::Wait);
                if (!backend->wait(token, why)) {
                    token.state = ExecutionCompletion::Failed;
                }
            }
            if (token.state != ExecutionCompletion::Completed) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id,
                                      why.empty()
                                          ? "asynchronous execution failed"
                                          : why);
                lease_manager.expire_all();
                return;
            }

            bool all_completed = false;
            complete_submitted_leases(lease_manager, certs, submitted,
                                      component_id, expire_after_use,
                                      all_completed);
            if (!all_completed) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id,
                                      "completion transition rejected");
                lease_manager.expire_all();
                return;
            }
            if (use_accelerator && accelerator != effective.cpu &&
                accelerator_stats) {
                accelerator_stats->windows += 1;
                accelerator_stats->iterations += (e - s);
            }
            completed = true;
        }

        if (!completed && mode == ScheduleMode::WavefrontParallel &&
            req.row_width == 1) {
            // Plan B Phase 1: level-ordered execution. Levels run
            // sequentially; iterations within a level are pairwise
            // independent (distance evidence) and run in parallel.
            // Lease lifecycle mirrors the FP executor: submit,
            // execute levels, complete only after all levels done.
            std::vector<std::size_t> submitted;
            if (!submit_leases(lease_manager, certs, w, w + 1, component_id,
                               generations, actions_for_mode(mode),
                               req.requirements_hash, submitted)) {
                lease_manager.expire_all();
                return;
            }
            application_work_started = true;
            if (past_deadline()) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id, "deadline exceeded");
                lease_manager.expire_all();
                return;
            }
            const std::uint64_t width_mask =
                sl_width_mask(req.value_width_bits);
            const auto levels = wavefront_partition(
                s, e, wavefront_effective_width(req, A_size),
                req.wavefront_min_distance);
            for (const auto& level : levels) {
#pragma omp parallel for schedule(static)
                for (long long li = 0;
                     li < static_cast<long long>(level.size()); ++li) {
                    const long long i =
                        level[static_cast<std::size_t>(li)];
                    if (predicate &&
                        predicate[static_cast<std::size_t>(i)] == 0) {
                        continue;
                    }
                    auto& target = A[static_cast<std::size_t>(
                        index[static_cast<std::size_t>(i)])];
                    target = sl_apply_op(
                        target,
                        sl_iteration_delta(req, delta_array, i, 0),
                        req.reduction_op, req.saturating, width_mask);
                }
            }
            bool all_completed = false;
            complete_submitted_leases(lease_manager, certs, submitted,
                                      component_id, expire_after_use,
                                      all_completed);
            if (!all_completed) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id,
                                      "completion transition rejected");
                lease_manager.expire_all();
                return;
            }
            completed = true;
        }

        if (!completed && mode == ScheduleMode::Sequential &&
            req.density_requested && delta_array && req.row_width == 1) {
            // Plan E completion: density compaction in the main
            // executor. Build the nonzero-delta list for this
            // window; above theta, fall through to the dense
            // sequential submit below (list discarded).
            std::vector<long long> compact_list;
            compact_list.reserve(static_cast<std::size_t>(e - s));
            for (long long i = s; i < e; ++i)
                if (sl_iteration_delta(req, delta_array, i, 0) != 0)
                    compact_list.push_back(i);
            const double density =
                static_cast<double>(compact_list.size()) /
                static_cast<double>(std::max(1LL, e - s));
            if (density <= req.density_theta) {
                const std::uint64_t width_mask =
                    sl_width_mask(req.value_width_bits);
                application_work_started = true;
                for (long long i : compact_list) {
                    if (past_deadline()) {
                        lease_manager.expire_all();
                        return;
                    }
                    if (predicate &&
                        predicate[static_cast<std::size_t>(i)] == 0) {
                        continue;
                    }
                    auto& target = A[static_cast<std::size_t>(
                        index[static_cast<std::size_t>(i)])];
                    target = sl_apply_op(
                        target,
                        sl_iteration_delta(req, delta_array, i, 0),
                        req.reduction_op, req.saturating, width_mask);
                }
                completed = true;
            }
        }

        if (!completed) {
            // Stage-15 LRPD-style speculation: sequentially-scheduled
            // windows execute segment-by-segment optimistically as
            // conflict-free; a distinctness validation over the
            // segment decides commit vs snapshot-rollback + sequential
            // re-execution. Result is the sequential one either way.
            bool speculative_done = false;
            if (effective.speculative_segments && req.row_width == 1) {
                ExecutionBackend* spec_backend =
                    effective.conflict_free ? effective.conflict_free
                                            : effective.cpu;
                if (spec_backend &&
                    spec_backend->supports(
                        ScheduleMode::ConflictFreeParallel)) {
                    speculative_done = true;
                    const long long span_begin = certs[w].destination_min;
                    const long long span_len = certs[w].destination_span;
                    const bool span_ok =
                        span_begin >= 0 && span_len > 0 &&
                        span_begin + span_len <=
                            static_cast<long long>(A_size);
                    if (!span_ok) {
                        lease_manager.expire_all();
                        return;
                    }
                    // Segment granularity bounds rollback waste:
                    // CPU speculation uses small segments (cheap
                    // launches), accelerator speculation larger ones
                    // (launch latency dominates). Full LRPD prefix
                    // commit within a segment is a refinement over
                    // this segment-granularity rollback.
                    // LRPD-style segment commit (pre-validated):
                    // scan the segment in order for the first
                    // duplicate destination; execute the distinct
                    // prefix conflict-free, the duplicate iteration
                    // sequentially, then continue with the remainder.
                    // No speculative work is wasted (the scan touches
                    // only the index array), and no snapshot/undo log
                    // is needed -- unlike classic LRPD's in-flight
                    // detection, this fits black-box backend submits.
                    // Pointer-chasing the first duplicate also bounds
                    // the sequential fallback to single iterations.
                    const long long kSegmentSize =
                        spec_backend == effective.cpu ? 8192 : 4096;
                    auto submit_range = [&](long long range_begin,
                                            long long range_end,
                                            ScheduleMode range_mode) {
                        ExecutionRequest request;
                        request.requirements = &req;
                        request.index = {index, index_n};
                        request.output = {A, A_size};
                        request.begin = range_begin;
                        request.end = range_end;
                        request.mode = range_mode;
                        request.destination_min = span_begin;
                        request.destination_span = span_len;
                        request.near_memory_stats = near_memory_stats;
                        request.delta_array = delta_array;
                        request.predicate = predicate;
                        request.row_width = 1;
                        request.actions = actions_for_batch(range_mode);
                        application_work_started = true;
                        CompletionToken token;
                        std::string why;
                        bool ok;
                        {
                            SignpostInterval interval(SignpostKind::Submit);
                            ok = spec_backend->submit(request, token, why);
                        }
                        if (ok && token.state ==
                                      ExecutionCompletion::Pending) {
                            SignpostInterval interval(SignpostKind::Wait);
                            ok = spec_backend->wait(token, why);
                            if (!ok) {
                                token.state = ExecutionCompletion::Failed;
                            }
                        }
                        return ok && token.state ==
                                         ExecutionCompletion::Completed;
                    };
                    for (long long seg = s;
                         seg < e && speculative_done; seg += kSegmentSize) {
                        const long long seg_end =
                            std::min(seg + kSegmentSize, e);
                        long long cur = seg;
                        while (cur < seg_end) {
                            if (past_deadline()) {
                                lease_manager.expire_all();
                                return;
                            }
                            // Find first duplicate in [cur, seg_end).
                            long long first_dup = -1;
                            if (span_len <= std::max(65536LL,
                                                     4 * (seg_end - cur))) {
                                std::vector<unsigned char> seen(
                                    static_cast<std::size_t>(span_len), 0);
                                for (long long i = cur;
                                     i < seg_end && first_dup < 0; ++i) {
                                    if (predicate &&
                                        predicate[static_cast<std::size_t>(i)] ==
                                            0) {
                                        continue;
                                    }
                                    const long long dest =
                                        static_cast<long long>(
                                            index[static_cast<std::size_t>(i)]) -
                                        span_begin;
                                    if (dest < 0 || dest >= span_len ||
                                        seen[static_cast<std::size_t>(dest)]) {
                                        first_dup = i;
                                    } else {
                                        seen[static_cast<std::size_t>(dest)] = 1;
                                    }
                                }
                            } else {
                                std::unordered_set<long long> seen;
                                seen.reserve(static_cast<std::size_t>(seg_end - cur));
                                for (long long i = cur;
                                     i < seg_end && first_dup < 0; ++i) {
                                    if (predicate &&
                                        predicate[static_cast<std::size_t>(i)] ==
                                            0) {
                                        continue;
                                    }
                                    if (!seen.insert(static_cast<long long>(
                                                         index[static_cast<std::size_t>(i)]))
                                             .second) {
                                        first_dup = i;
                                    }
                                }
                            }
                            const long long run_end =
                                first_dup < 0 ? seg_end : first_dup;
                            if (run_end > cur) {
                                if (accelerator_stats) {
                                    ++accelerator_stats->speculative_segments;
                                }
                                if (!submit_range(
                                        cur, run_end,
                                        ScheduleMode::ConflictFreeParallel)) {
                                    lease_manager.expire_all();
                                    return;
                                }
                                cur = run_end;
                            }
                            if (first_dup >= 0) {
                                if (accelerator_stats) {
                                    ++accelerator_stats
                                          ->speculative_rollbacks;
                                }
                                if (!submit_range(
                                        first_dup, first_dup + 1,
                                        ScheduleMode::Sequential)) {
                                    lease_manager.expire_all();
                                    return;
                                }
                                cur = first_dup + 1;
                            }
                        }
                    }
                }
            }
            if (!speculative_done) {
            ExecutionRequest request;
            request.requirements = &req;
            request.index = {index, index_n};
            request.output = {A, A_size};
            request.begin = s;
            request.end = e;
            request.mode = ScheduleMode::Sequential;
            request.destination_min =
                certs[w].destination_min * req.row_width;
            request.destination_span =
                certs[w].destination_span * req.row_width;
            request.near_memory_stats = near_memory_stats;
            request.delta_array = delta_array;
            request.predicate = predicate;
            request.row_width = req.row_width;
            request.actions = actions_for_batch(request.mode);

            application_work_started = true;
            if (past_deadline()) {
                lease_manager.expire_all();
                return;
            }
            ExecutionBackend* backend = backend_for_mode(effective,
                                                         request.mode);
            CompletionToken token;
            std::string why;
            bool submit_ok;
            {
                SignpostInterval interval(SignpostKind::Submit);
                submit_ok = backend->submit(request, token, why);
            }
            bool wait_ok = true;
            if (submit_ok &&
                token.state == ExecutionCompletion::Pending) {
                SignpostInterval interval(SignpostKind::Wait);
                wait_ok = backend->wait(token, why);
            }
            if (!submit_ok || !wait_ok ||
                token.state != ExecutionCompletion::Completed) {
                lease_manager.expire_all();
                return;
            }
            if (expire_after_use) {
                lease_manager.expire_any_component(
                    certs[w].region_id, static_cast<int>(w));
            }
            }  // if (!speculative_done)
        }
        ++w;
    }
    if (expire_after_use) {
        // Invocation-scoped leases end here; process-scoped leases
        // deliberately survive.
        lease_manager.expire_invocation_scoped();
    }
}

// Inspector-executor baseline (V3-style): validate one window,
// execute it immediately, then move on. No whole-region rejection
// guarantee: earlier windows may already have executed when a
// later window proves unsafe. Returns false if stopped early.
// Stage-15 FP executor slot: leased execution over float arrays.
// Issues leases itself (FP pipelines are experiment-constructed),
// submits per window through the float backend, and retires leases
// only after wait — the same lifecycle discipline as the uint64
// executor. Association is the fixed tree (see fp_tree_apply_range
// / sl_fp_tree_round), identical across backends.
// Structural plan validation (cheap): well-formedness only.
// Used when the plan came from the F2 cache (key equality already
// proves identical inputs) - the full validate_fp_certification
// rebuild would be a tautological cache hit in that case. Fresh
// plans still get the full deep validation in preflight.
bool fp_plan_structurally_sound(const FpSegmentPlan& plan,
                                long long count, std::size_t array_size) {
    if (plan.seg_starts.size() != plan.seg_dest.size() + 1 ||
        plan.seg_mode.size() != plan.seg_dest.size() ||
        plan.seg_bound_abs.size() != plan.seg_dest.size() ||
        plan.seg_scale.size() != plan.seg_dest.size() ||
        plan.seg_exact_abs.size() != plan.seg_dest.size())
        return false;
    if (static_cast<long long>(plan.order.size()) != count) return false;
    std::vector<unsigned char> seen(static_cast<std::size_t>(count), 0);
    for (std::uint32_t off : plan.order) {
        if (off >= static_cast<std::uint32_t>(count) || seen[off]) return false;
        seen[off] = 1;
    }
    std::uint32_t prev = 0;
    for (std::size_t s = 0; s < plan.seg_dest.size(); ++s) {
        if (plan.seg_dest[s] < 0 ||
            static_cast<std::size_t>(plan.seg_dest[s]) >= array_size)
            return false;
        if (!std::isfinite(plan.seg_bound_abs[s]) ||
            plan.seg_bound_abs[s] < 0.0 ||
            !std::isfinite(plan.seg_scale[s]) || plan.seg_scale[s] < 0.0)
            return false;
        if (plan.seg_starts[s] != prev ||
            plan.seg_starts[s] > plan.seg_starts[s + 1])
            return false;
        prev = plan.seg_starts[s + 1];
    }
    return prev == plan.order.size();
}

bool execute_region_fp(const SemanticRequirements& req,
                       const std::vector<int>& index,
                       std::vector<float>& A,
                       const std::vector<Certificate>& certs,
                       const std::vector<ScheduleDecision>& schedules,
                       LeaseManager& lease_manager,
                       const ObjectGenerations& generations,
                       bool& application_work_started,
                       FloatExecutionBackend* backend,
                       bool expire_after_use,
                       const std::vector<float>* deltas,
                       std::vector<double>* fp_budget_credits) {
    std::vector<Certificate> certs_owned = certs;
    // Stream-budget credit state (see build_fp_segment_plan):
    // per-destination vector seeded from caller state (resized
    // to the destination count, zero-filled), written back on
    // success. Threaded across windows of this call and across
    // calls when the caller supplies persistent state.
    std::vector<double> local_credits;
    if (fp_budget_credits) local_credits = *fp_budget_credits;
    local_credits.resize(A.size(), 0.0);
    // SL_PROFILE breakdown (preflight vs submit loop) for FP cost
    // attribution; zero-cost when disabled.
    double prof_preflight_ms = 0.0;
    double prof_submit_ms = 0.0;
    const std::vector<Certificate>& certs_ref = certs_owned;
    application_work_started = false;
    if (!backend || schedules.size() != certs_ref.size()) return false;
    SignpostInterval region_interval(SignpostKind::Region);
    std::lock_guard<std::mutex> ownership_lock(*lease_manager.ownership_mutex);
    lease_manager.revoke_stale(generations);
    const Component& component = backend->component();
    const int component_id = component.id;

    // Preflight: bounds proved + backend component matches entries
    // are only checked via issue eligibility below; bounds here.
    for (const Certificate& cert : certs) {
        if (cert.bounds_status != EvidenceStatus::Proved) return false;
    }
    // Plan D Phase 3 preflight: when tolerances are set, build and
    // deeply validate a certified segment plan for EVERY window
    // before any lease is issued (fail-closed: nothing executed,
    // application_work_started stays false). Plans are built and
    // simulated against a scratch copy (simA below) so each
    // window is planned from its true starting values; A itself
    // stays untouched until execution.
    std::vector<FpSegmentPlan> plans;
    const bool fp_certified_req =
        req.fp_error_tolerance_rel > 0.0 ||
        req.fp_error_tolerance_abs_ulps > 0.0;
    // Fail closed: the legacy (uncertified) tree kernels recompute
    // work() deltas and would silently ignore caller deltas.
    // Array-delta workloads must go through the certified planner.
    if (!fp_certified_req && deltas != nullptr) return false;
    if (fp_certified_req) {
        slprof::Scoped prof_preflight(&prof_preflight_ms);
        if (req.fp_deterministic_cross_device &&
            !backend->fp_bitwise_deterministic()) {
            return false;  // cannot certify bitwise determinism here
        }
        plans.resize(certs_owned.size());
        // deterministic_cross_device forces the common-denominator
        // ladder (no Fp64Accum) so CPU and Metal plans - and hence
        // bitwise results - agree whenever the contract asks for it.
        const bool fp64_ok = backend->supports_fp64_accum() &&
                             !req.fp_deterministic_cross_device;
        const bool p4_ok = backend->supports_fp_partial4() &&
                           !req.fp_deterministic_cross_device;
        const bool tree_ok = backend->supports_fp_tree();
        // Simulate execution on a scratch copy so each window is
        // planned against its true starting values. Planning all
        // windows against the untouched initial state underestimates
        // segment scales when a destination accumulates across
        // windows (found by the Plan P Phase 0 harness: planned
        // bounds violated on zipf dests); the simulated plans are
        // the ones executed below, preserving the fail-closed
        // preflight property (nothing executed on any failure).
        std::vector<float> simA = A;
        // Digest memo scoped to this call: index/deltas are
        // immutable while simA evolves between windows.
        FpDigestMemo digest_memo;
        for (std::size_t w = 0; w < certs_owned.size(); ++w) {
            std::string pwhy;
            const std::vector<double> credits_in = local_credits;
            bool cache_hit = false;
            if (!build_fp_segment_plan(
                    req, index, deltas, simA, certs_owned[w].window_begin,
                    certs_owned[w].window_end, fp64_ok, plans[w], pwhy,
                    p4_ok, tree_ok, &local_credits, &cache_hit,
                    &digest_memo)) {
                return false;
            }
            Certificate& c = certs_owned[w];
            c.fp_certified = true;
            c.fp_segments = plans[w].segment_count;
            c.fp_promoted_iterations = plans[w].promoted_iterations;
            c.fp_max_bound_abs = 0.0;
            for (double b : plans[w].seg_bound_abs)
                c.fp_max_bound_abs = std::max(c.fp_max_bound_abs, b);
            c.fp_mode_summary = fp_mode_summary_of(plans[w]);
            c.claims.push_back("fp_error_bound_certified");
            c.certificate_bytes = measure_certificate_bytes(c);
            std::string vwhy;
            if (cache_hit) {
                // Cache key equality already proves identical inputs;
                // a rebuild+compare would be tautological. Structural
                // well-formedness is the meaningful residual check.
                if (!fp_plan_structurally_sound(
                        plans[w],
                        certs_owned[w].window_end -
                            certs_owned[w].window_begin,
                        simA.size())) {
                    return false;
                }
            } else if (!validate_fp_certification(
                           c, req, index, deltas, simA, c.window_begin,
                           c.window_end, fp64_ok, plans[w], vwhy, p4_ok,
                           tree_ok, &credits_in, &digest_memo)) {
                return false;
            }
            std::string swhy;
            if (!fp_apply_segment_plan(plans[w], deltas,
                                       certs_owned[w].window_begin,
                                       simA.data(), req.work_scale, swhy)) {
                return false;
            }
            // simA evolved: initial-digest memo entries for the
            // previous version are now stale.
            ++digest_memo.initial_version;
        }
    }

    // Issue all leases before any work (fail before starting).
    for (std::size_t w = 0; w < certs_ref.size(); ++w) {
        if (schedules[w].mode == ScheduleMode::Sequential) continue;
        const Permission perm = determine_permission(certs_ref[w], req);
        if (!lease_manager.issue(certs_ref[w], component, perm, generations, req,
                                 LeaseScope::Window, LeaseCompute,
                                 schedules[w].mode)) {
            lease_manager.expire_all();
            return false;
        }
    }

    const auto deadline_start = Clock::now();
    auto past_deadline = [&]() {
        if (req.lease_deadline_ms <= 0) return false;
        return std::chrono::duration<double, std::milli>(Clock::now() -
                                                         deadline_start)
                   .count() > static_cast<double>(req.lease_deadline_ms);
    };

    for (std::size_t w = 0; w < certs_ref.size(); ++w) {
        slprof::Scoped prof_submit(&prof_submit_ms);
        const long long begin = certs_ref[w].window_begin;
        const long long end = certs_ref[w].window_end;
        const bool leased = schedules[w].mode != ScheduleMode::Sequential;
        std::vector<std::size_t> submitted;
        if (past_deadline()) {
            lease_manager.expire_all();
            return false;
        }
        if (leased) {
            if (!submit_leases(lease_manager, certs, w, w + 1, component_id,
                               generations, LeaseCompute,
                               req.requirements_hash, submitted)) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id,
                                      "FP lease submission rejected");
                lease_manager.expire_all();
                return false;
            }
        }
        FpExecutionRequest request;
        request.requirements = &req;
        request.index = {index.data(), index.size()};
        request.output = {A.data(), A.size()};
        request.begin = begin;
        request.end = end;
        request.deltas = deltas;
        if (fp_certified_req) request.plan = &plans[w];
        application_work_started = true;
        CompletionToken token;
        std::string why;
        bool ok;
        {
            SignpostInterval interval(SignpostKind::Submit);
            ok = backend->submit_fp(request, token, why);
        }
        if (ok && token.state == ExecutionCompletion::Pending) {
            SignpostInterval interval(SignpostKind::Wait);
            ok = backend->wait_fp(token, why);
            if (!ok) token.state = ExecutionCompletion::Failed;
        }
        if (!ok || token.state != ExecutionCompletion::Completed) {
            if (leased) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id,
                                      why.empty()
                                          ? "FP execution failed"
                                          : why);
            }
            lease_manager.expire_all();
            return false;
        }
        if (leased) {
            bool all_completed = false;
            complete_submitted_leases(lease_manager, certs, submitted,
                                      component_id, expire_after_use,
                                      all_completed);
            if (!all_completed) {
                fail_submitted_leases(lease_manager, certs, submitted,
                                      component_id,
                                      "completion transition rejected");
                lease_manager.expire_all();
                return false;
            }
        } else if (expire_after_use) {
            lease_manager.expire_any_component(
                certs_ref[w].region_id, static_cast<int>(w));
        }
    }
    if (expire_after_use) {
        lease_manager.expire_invocation_scoped();
    }
    if (fp_budget_credits) *fp_budget_credits = local_credits;
    if (slprof::enabled()) {
        std::fprintf(stderr,
                     "[SL_PROFILE] fp_execute preflight=%.2fms "
                     "submit=%.2fms windows=%zu certified=%d\n",
                     prof_preflight_ms, prof_submit_ms, certs_ref.size(),
                     fp_certified_req ? 1 : 0);
    }
    return true;
}

bool run_inspector_executor(
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    uint64_t* A,
    std::size_t A_size,
    const Data* delta_array
) {
    const int work_scale = req.work_scale;
    (void)work_scale;
    // The inspector baseline has no predicate/row inputs; array
    // deltas require the caller-supplied delta_array (Plan E).
    if ((req.delta_kind == SemanticRequirements::DeltaKind::Array &&
         !delta_array) ||
        req.masked || req.row_width > 1) {
        return false;
    }
    const std::uint64_t width_mask = sl_width_mask(req.value_width_bits);
    auto delta_of = [&](long long i) {
        return sl_iteration_delta(req, delta_array, i, 0);
    };
    const ObjectGenerations generations{1, 1};
    std::vector<int> ranked_owned;
    if (req.row_stride_elems > 0) {
        if (req.trip_count <= 0) return false;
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
    const long long N = static_cast<long long>(index_n);
    const long long window = static_cast<long long>(req.window_size);

    for (long long s = 0; s < N; s += window) {
        const long long e = std::min(s + window, N);
        const Certificate cert = evaluate_window(
            req, index, index_n, A_size,
            static_cast<int>(s / window), s, e, generations);

        if (cert.bounds_status != EvidenceStatus::Proved) {
            return false;  // stop; prior windows already executed
        }

        const Permission perm = determine_permission(cert, req);
        const ScheduleDecision decision =
            schedule_window(perm, e - s, req);

        // Plan E: density compaction. Build the nonzero-delta list
        // once per window; if measured density exceeds theta, fall
        // through to the dense loops untouched (list discarded).
        std::vector<long long> compact_list;
        bool use_compact = false;
        if (req.density_requested) {
            compact_list.reserve(static_cast<std::size_t>(e - s));
            for (long long i = s; i < e; ++i)
                if (delta_of(i) != 0) compact_list.push_back(i);
            const double density =
                static_cast<double>(compact_list.size()) /
                static_cast<double>(std::max(1LL, e - s));
            use_compact = density <= req.density_theta;
            if (!use_compact) compact_list.clear();
        }
        auto apply_at = [&](long long i) {
            auto& target = A[static_cast<std::size_t>(
                index[static_cast<std::size_t>(i)])];
            target = sl_apply_op(target, delta_of(i), req.reduction_op,
                                 req.saturating, width_mask);
        };

        if (decision.mode == ScheduleMode::ConflictFreeParallel) {
            if (use_compact) {
#pragma omp parallel for schedule(static)
                for (long long li = 0;
                     li < static_cast<long long>(compact_list.size()); ++li)
                    apply_at(compact_list[static_cast<std::size_t>(li)]);
            } else {
            #pragma omp parallel for schedule(static)
            for (long long i = s; i < e; ++i) {
                auto& target = A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])];
                target = sl_apply_op(target, delta_of(i), req.reduction_op,
                                     req.saturating, width_mask);
            }
            }
        }
        else if (decision.mode == ScheduleMode::AtomicParallel) {
            // Permitted ops here are add/sub/xor/min/max (pipeline
            // downgrades overwrite/saturating/sub-64 to sequential).
            #pragma omp critical
            {
                for (long long i = s; i < e; ++i) {
                    auto& target = A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])];
                    target = sl_apply_op(target, delta_of(i),
                                         req.reduction_op, req.saturating,
                                         width_mask);
                }
            }
        }
        else if (use_compact) {
            for (long long i : compact_list) apply_at(i);
        }
        else {
            for (long long i = s; i < e; ++i) {
                auto& target = A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])];
                target = sl_apply_op(target, delta_of(i), req.reduction_op,
                                     req.saturating, width_mask);
            }
        }
    }
    return true;
}

// V5.6 shared workload generation.
// distribution controls the destination span for colliding windows:
//   compact: destinations packed in the first half of the window
//   medium:  destinations spread across the window
//   wide:    destinations spread across the whole array A
// Patterns additionally support graph_scatter (irregular scatter
// across A). Windows still execute sequentially, so cross-window
// destinations remain correct by construction.
std::vector<int> generate_workload(
    long long N,
    int window_size,
    const std::string& pattern,
    const std::string& distribution
) {
    std::vector<int> index(static_cast<std::size_t>(N));

    for (long long i = 0; i < N; ++i) {
        const long long window = i / window_size;
        const long long local = i % window_size;

        if (pattern == "graph_scatter") {
            // Graph-like scatter: pairs of edges share a vertex and
            // vertices are spread across the whole array, so windows
            // contain duplicates over a wide destination span.
            index[static_cast<std::size_t>(i)] = static_cast<int>(
                ((i / 2) * 2654435761LL) % N);
            continue;
        }

        if (pattern == "csr_spmv" || pattern == "bfs_frontier") {
            // V5.13 sparse/graph index streams.
            //  csr_spmv: destination rows follow a skewed degree
            //    distribution (min-of-two uniforms) with a few hub
            //    rows hit often, as in sparse assembly y[row[j]] += ...
            //  bfs_frontier: vertices of one BFS level per window,
            //    each level spanning a bounded slice of the vertex
            //    set, as in frontier scatter.
            // These are synthetic index streams with sparse/graph
            // characteristics, not full kernel implementations.
            std::uint64_t state =
                pattern == "csr_spmv"
                    ? 0x243f6a8885a308d3ULL
                    : 0x13198a2e03707344ULL;
            state ^= static_cast<std::uint64_t>(i) *
                     0x9e3779b97f4a7c15ULL;
            auto next = [&state]() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                return state;
            };

            const long long vertices = std::max<long long>(1, N / 2);
            long long dest = 0;

            if (pattern == "csr_spmv") {
                if ((next() & 31u) == 0) {
                    dest = static_cast<long long>(next() % 8);  // hub rows
                }
                else {
                    const long long u1 =
                        static_cast<long long>(next() % vertices);
                    const long long u2 =
                        static_cast<long long>(next() % vertices);
                    dest = std::min(u1, u2);  // triangular skew
                }
            }
            else {
                const long long level_width = std::max<long long>(
                    1, static_cast<long long>(window_size) / 2);
                const long long levels =
                    std::max<long long>(1, vertices / level_width);
                const long long level = window % levels;
                dest = (level * level_width +
                        static_cast<long long>(next() % level_width)) %
                       vertices;
            }

            index[static_cast<std::size_t>(i)] = static_cast<int>(dest);
            continue;
        }

        if (pattern == "scaled_index") {
            // Mirrors the compiler-side scaled-index family:
            // A[(index[i] * 2) % N] += ...
            index[static_cast<std::size_t>(i)] = static_cast<int>(
                (i * 2) % N);
            continue;
        }

        const bool collision =
            pattern == "collide" ||
            (pattern == "mixed" && window % 4 == 0);

        if (collision) {
            long long dest = 0;
            if (distribution == "wide") {
                dest = ((window * window_size + local / 2) * 7919) % N;
            }
            else if (distribution == "medium") {
                // Spread within the window; wrap to stay in bounds
                // for the final partial window.
                dest = (window * window_size +
                        ((local / 2) * 4) % window_size) % N;
            }
            else {
                dest = window * window_size + local / 2;
            }
            index[static_cast<std::size_t>(i)] = static_cast<int>(dest);
        }
        else {
            index[static_cast<std::size_t>(i)] = static_cast<int>(i);
        }
    }

    if (pattern == "boundary_collision" && window_size > 0) {
        // Collision at EVERY window boundary (V5.1).
        for (long long boundary = window_size; boundary < N;
             boundary += window_size) {
            index[static_cast<std::size_t>(boundary - 1)] =
                static_cast<int>(boundary - 1);
            index[static_cast<std::size_t>(boundary)] =
                static_cast<int>(boundary - 1);
        }
    }
    if (pattern == "repeated_indices" && N > 0) {
        const long long repeated = std::min<long long>(3, N);
        for (long long i = 0; i < repeated; ++i) {
            index[static_cast<std::size_t>(i)] = 0;
        }
    }
    if (pattern == "out_of_bounds" && N > 0) {
        index[static_cast<std::size_t>(N / 2)] = static_cast<int>(N);
    }

    return index;
}
