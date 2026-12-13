// V6.0 backend-independent execution adapters.
//
// These adapters deliberately contain no policy: they execute exactly
// the request they are given. Legality, component eligibility and
// profitability remain in the runtime pipeline, and lease retirement
// remains in execute_region_v5() after completion.

#include "semantic_leases.hpp"
#include "profile_timers.hpp"

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

// V7.0: on AArch64 the conflict-free kernel evaluates work() for two
// iterations at a time with NEON uint64x2 lanes. work() is a pure
// per-iteration function, so the lanes are independent; the gather
// into A stays scalar (destinations are data-dependent). All other
// targets keep the scalar loop.
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
#include <arm_neon.h>
#define SL_HAS_NEON_WORK 1
#endif

namespace {

bool valid_request(const ExecutionRequest& request, std::string& why) {
    if (!request.requirements || !request.index || !request.output) {
        why = "invalid execution request";
        return false;
    }
    if (request.begin < 0 ||
        request.end < request.begin ||
        request.end > static_cast<long long>(request.index.size)) {
        why = "execution range outside the index buffer";
        return false;
    }
    return true;
}

// Execute one conflict-free iteration range serially (one pool
// chunk or the small-range inline path). Destinations are certified
// distinct by the caller, so chunks never write the same element.
// Stage-15 broadening parameters shared by CF/atomic range runners.
struct BroadParams {
    SemanticRequirements::DeltaKind delta_kind =
        SemanticRequirements::DeltaKind::Work;
    std::uint64_t delta_constant = 0;
    const Data* delta_array = nullptr;
    const unsigned char* predicate = nullptr;
    SemanticRequirements::ReductionOp op =
        SemanticRequirements::ReductionOp::Add;
    int value_width_bits = 64;
    bool saturating = false;
    int row_width = 1;
    bool reorder = false;
    bool guided = false;

    bool active(long long i) const {
        return predicate == nullptr ||
               predicate[static_cast<std::size_t>(i)] != 0;
    }
    std::uint64_t delta_at(long long i, int lane, int work_scale) const {
        switch (delta_kind) {
            case SemanticRequirements::DeltaKind::Constant:
                return delta_constant;
            case SemanticRequirements::DeltaKind::Array:
                return (*delta_array)[static_cast<std::size_t>(
                    i * row_width + lane)];
            default:
                return work(i, work_scale);
        }
    }
    std::uint64_t apply(std::uint64_t cur, std::uint64_t delta) const {
        return sl_apply_op(cur, delta, op, saturating,
                           sl_width_mask(value_width_bits));
    }
    bool simple_work_add() const {
        return delta_kind == SemanticRequirements::DeltaKind::Work &&
               op == SemanticRequirements::ReductionOp::Add &&
               value_width_bits == 64 && !saturating &&
               predicate == nullptr && row_width == 1;
    }
};

#if defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
// x86 AVX2 mirror of the NEON work() vectorisation below: the LCG
// compute is vectorised 4 lanes wide (32-bit-half multiplies,
// exact same integer arithmetic), stores stay scalar scatter.
// Runtime-dispatched via CPUID; the function itself carries the
// target attribute so surrounding TUs need no -mavx2.
__attribute__((target("avx2")))
inline void run_cf_work_avx2(long long begin, long long end,
                             const SlIntSpan& index, SlDataSpan& A,
                             int work_scale) {
    const long long count = end - begin;
    const long long quads = count / 4;
    const int steps = 20 * work_scale;
    const __m256i mult64 = _mm256_set1_epi64x(1664525LL);
    const __m256i inc = _mm256_set1_epi64x(1013904223LL);
    const __m256i mask1023 = _mm256_set1_epi64x(1023);
    for (long long q = 0; q < quads; ++q) {
        const long long i = begin + 4 * q;
        __m256i x = _mm256_set_epi64x(i + 4, i + 3, i + 2, i + 1);
        for (int k = 0; k < steps; ++k) {
            // PMULUDQ multiplies even 32-bit lanes: x already holds
            // [lo,hi] 32-bit halves per 64-bit lane, so lo halves
            // are even lanes as-is; shuffle brings hi halves even.
            const __m256i hi =
                _mm256_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1));
            __m256i prod = _mm256_add_epi64(
                _mm256_mul_epu32(x, mult64),
                _mm256_slli_epi64(_mm256_mul_epu32(hi, mult64), 32));
            x = _mm256_add_epi64(prod, inc);
            x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 13));
        }
        const __m256i delta = _mm256_and_si256(x, mask1023);
        alignas(32) std::uint64_t lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), delta);
        for (int l = 0; l < 4; ++l) {
            A[static_cast<std::size_t>(
                index[static_cast<std::size_t>(i + l)])] += lanes[l];
        }
    }
    for (long long i = begin + 4 * quads; i < end; ++i) {
        A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            work(i, work_scale);
    }
}

inline bool sl_cpu_supports_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
}
#endif

inline void run_cf_range(long long begin, long long end,
                         const SlIntSpan& index, SlDataSpan& A,
                         int work_scale, const BroadParams& params) {
    if (params.reorder && end - begin > 1) {
        // Destination-sorted iteration order for locality. CF
        // destinations are globally distinct, so any order is exact.
        std::vector<std::pair<long long, long long>> order;
        order.reserve(static_cast<std::size_t>(end - begin));
        for (long long i = begin; i < end; ++i) {
            if (!params.active(i)) continue;
            order.emplace_back(index[static_cast<std::size_t>(i)], i);
        }
        std::sort(order.begin(), order.end());
        for (const auto& [dest_row, i] : order) {
            for (int lane = 0; lane < params.row_width; ++lane) {
                const std::size_t dest = static_cast<std::size_t>(
                    dest_row * params.row_width + lane);
                A[dest] = params.apply(A[dest],
                                       params.delta_at(i, lane, work_scale));
            }
        }
        return;
    }
    if (!params.simple_work_add()) {
        for (long long i = begin; i < end; ++i) {
            if (!params.active(i)) continue;
            for (int lane = 0; lane < params.row_width; ++lane) {
                const std::size_t dest = static_cast<std::size_t>(
                    static_cast<long long>(
                        index[static_cast<std::size_t>(i)]) *
                    params.row_width + lane);
                A[dest] = params.apply(A[dest],
                                       params.delta_at(i, lane, work_scale));
            }
        }
        return;
    }
#if defined(SL_HAS_NEON_WORK)
    const long long count = end - begin;
    const long long pairs = count / 2;
    const long long steps = 20LL * static_cast<long long>(work_scale);
    const uint64x2_t mask1023 = vdupq_n_u64(1023);
    // AArch64 NEON has no 64-bit lane multiply. The LCG multiplier
    // fits in 21 bits, so x*C is computed exactly from 32-bit
    // halves: widen lo/hi, multiply, recombine.
    const uint32x2_t multiplier32 = vdup_n_u32(1664525u);
    const uint64x2_t increment = vdupq_n_u64(1013904223ULL);
    for (long long p = 0; p < pairs; ++p) {
        const long long i = begin + 2 * p;
        uint64x2_t x = {static_cast<std::uint64_t>(i + 1),
                        static_cast<std::uint64_t>(i + 2)};
        for (long long k = 0; k < steps; ++k) {
            const uint64x2_t lo_part =
                vmull_u32(vmovn_u64(x), multiplier32);
            const uint64x2_t hi_part =
                vmull_u32(vmovn_u64(vshrq_n_u64(x, 32)), multiplier32);
            x = vaddq_u64(lo_part, vshlq_n_u64(hi_part, 32));
            x = vaddq_u64(x, increment);
            x = veorq_u64(x, vshrq_n_u64(x, 13));
        }
        const uint64x2_t delta = vandq_u64(x, mask1023);
        A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            static_cast<std::uint64_t>(vgetq_lane_u64(delta, 0));
        A[static_cast<std::size_t>(
            index[static_cast<std::size_t>(i + 1)])] +=
            static_cast<std::uint64_t>(vgetq_lane_u64(delta, 1));
    }
    for (long long i = begin + 2 * pairs; i < end; ++i) {
        A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            work(i, work_scale);
    }
#elif defined(__x86_64__) && !defined(_MSC_VER)
    if (sl_cpu_supports_avx2()) {
        run_cf_work_avx2(begin, end, index, A, work_scale);
    } else {
        for (long long i = begin; i < end; ++i) {
            A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
                work(i, work_scale);
        }
    }
#else
    for (long long i = begin; i < end; ++i) {
        A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] +=
            work(i, work_scale);
    }
#endif
}

// Serial atomic chunk (one pool worker / the small-range path).
// Relaxed atomics: the executor's ownership lock plus the pool's
// completion barrier provide the ordering (same as the OpenMP
// atomic path this replaces at scale).
inline void run_atomic_range(long long begin, long long end,
                             const SlIntSpan& index, SlDataSpan& A,
                             int work_scale, NearMemoryStats* stats,
                             const BroadParams& params) {
    if (params.reorder && end - begin > 1) {
        // Sorted atomic order: every atomic-eligible op here is
        // commutative/associative (add/sub/xor/min/max), so the
        // result is order-independent; locality improves cache use.
        std::vector<std::pair<long long, long long>> order;
        order.reserve(static_cast<std::size_t>(end - begin));
        for (long long i = begin; i < end; ++i) {
            if (!params.active(i)) continue;
            order.emplace_back(index[static_cast<std::size_t>(i)], i);
        }
        std::sort(order.begin(), order.end());
        for (const auto& [dest_row, i] : order) {
            for (int lane = 0; lane < params.row_width; ++lane) {
                const std::size_t target = static_cast<std::size_t>(
                    dest_row * params.row_width + lane);
                const std::uint64_t delta =
                    params.delta_at(i, lane, work_scale);
                if (params.op == SemanticRequirements::ReductionOp::Min ||
                    params.op == SemanticRequirements::ReductionOp::Max ||
                    params.op == SemanticRequirements::ReductionOp::Overwrite) {
                    for (;;) {
#if defined(_MSC_VER)
                        const std::int64_t cur = static_cast<std::int64_t>(
                            *reinterpret_cast<volatile std::uint64_t*>(&A[target]));
                        const std::uint64_t desired =
                            static_cast<std::uint64_t>(params.apply(
                                static_cast<std::uint64_t>(cur), delta));
                        if (_InterlockedCompareExchange64(
                                reinterpret_cast<volatile std::int64_t*>(&A[target]),
                                static_cast<std::int64_t>(desired), cur) == cur) {
                            break;
                        }
#else
                        std::uint64_t cur =
                            __atomic_load_n(&A[target], __ATOMIC_RELAXED);
                        const std::uint64_t desired = params.apply(cur, delta);
                        if (__atomic_compare_exchange_n(
                                &A[target], &cur, desired, false,
                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                            break;
                        }
#endif
                    }
                } else if (params.op ==
                           SemanticRequirements::ReductionOp::Xor) {
#if defined(_MSC_VER)
                    _InterlockedXor64(
                        reinterpret_cast<volatile std::int64_t*>(&A[target]),
                        static_cast<std::int64_t>(delta));
#else
                    __atomic_fetch_xor(&A[target], delta, __ATOMIC_RELAXED);
#endif
                } else {
                    const std::uint64_t transformed =
                        params.op == SemanticRequirements::ReductionOp::Sub
                            ? (0ULL - delta)
                            : delta;
#if defined(_MSC_VER)
                    _InterlockedAdd64(
                        reinterpret_cast<volatile std::int64_t*>(&A[target]),
                        static_cast<std::int64_t>(transformed));
#else
                    __atomic_fetch_add(&A[target], transformed,
                                       __ATOMIC_RELAXED);
#endif
                }
                if (stats) {
#if defined(_MSC_VER)
                    _InterlockedAdd64(
                        reinterpret_cast<volatile std::int64_t*>(
                            &stats->atomic_updates),
                        1);
#else
                    __atomic_fetch_add(&stats->atomic_updates, 1LL,
                                       __ATOMIC_RELAXED);
#endif
                }
            }
        }
        return;
    }
    const bool use_cas =
        params.op == SemanticRequirements::ReductionOp::Min ||
        params.op == SemanticRequirements::ReductionOp::Max ||
        params.op == SemanticRequirements::ReductionOp::Overwrite;
    for (long long i = begin; i < end; ++i) {
        if (!params.active(i)) continue;
        for (int lane = 0; lane < params.row_width; ++lane) {
            const std::size_t target = static_cast<std::size_t>(
                static_cast<long long>(index[static_cast<std::size_t>(i)]) *
                params.row_width + lane);
            const std::uint64_t delta =
                params.delta_at(i, lane, work_scale);
            if (use_cas) {
                // Min/max/overwrite via CAS loop (64-bit atomic
                // min/max do not decompose into 32-bit halves).
                for (;;) {
#if defined(_MSC_VER)
                    const std::int64_t cur = static_cast<std::int64_t>(
                        *reinterpret_cast<volatile std::uint64_t*>(&A[target]));
                    const std::uint64_t desired = static_cast<std::uint64_t>(
                        params.apply(static_cast<std::uint64_t>(cur), delta));
                    if (_InterlockedCompareExchange64(
                            reinterpret_cast<volatile std::int64_t*>(&A[target]),
                            static_cast<std::int64_t>(desired), cur) == cur) {
                        break;
                    }
#else
                    std::uint64_t cur =
                        __atomic_load_n(&A[target], __ATOMIC_RELAXED);
                    const std::uint64_t desired = params.apply(cur, delta);
                    if (__atomic_compare_exchange_n(
                            &A[target], &cur, desired, false,
                            __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                        break;
                    }
#endif
                }
            } else {
                const std::uint64_t transformed =
                    params.op == SemanticRequirements::ReductionOp::Sub
                        ? (0ULL - delta)
                        : delta;
#if defined(_MSC_VER)
                // MSVC atomic add / xor (add path also covers sub
                // via the negated delta transformed above).
                if (params.op == SemanticRequirements::ReductionOp::Xor) {
                    _InterlockedXor64(
                        reinterpret_cast<volatile std::int64_t*>(&A[target]),
                        static_cast<std::int64_t>(transformed));
                } else {
                    _InterlockedAdd64(
                        reinterpret_cast<volatile std::int64_t*>(&A[target]),
                        static_cast<std::int64_t>(transformed));
                }
                if (stats) {
                    _InterlockedAdd64(
                        reinterpret_cast<volatile std::int64_t*>(
                            &stats->atomic_updates),
                        1);
                }
#else
                if (params.op == SemanticRequirements::ReductionOp::Xor) {
                    __atomic_fetch_xor(&A[target], transformed,
                                       __ATOMIC_RELAXED);
                } else {
                    __atomic_fetch_add(&A[target], transformed,
                                       __ATOMIC_RELAXED);
                }
                if (stats) {
                    __atomic_fetch_add(&stats->atomic_updates, 1LL,
                                       __ATOMIC_RELAXED);
                }
#endif
            }
            if (use_cas && stats) {
#if defined(_MSC_VER)
                _InterlockedAdd64(
                    reinterpret_cast<volatile std::int64_t*>(
                        &stats->atomic_updates),
                    1);
#else
                __atomic_fetch_add(&stats->atomic_updates, 1LL,
                                   __ATOMIC_RELAXED);
#endif
            }
        }
    }
}

// V7.0 Tier-2 loose end: persistent thread poolool for conflict-free
// submissions. OpenMP forms a team per parallel region (the fitted
// ~8 us window overhead); a backend-lifetime pool keeps workers
// warm across the many batches of one region. The submitter is
// worker 0; ranges are partitioned statically. All job state moves
// under one mutex, completion is counted under the same mutex, so
// the pool is TSan-clean by construction. Serial executor contract:
// run_cf is never called concurrently on one pool.
class CfThreadPool {
public:
    explicit CfThreadPool(int threads)
        : threads_(std::max(1, threads)) {
#if defined(__APPLE__)
        // Loose-end P/E hint (opt-in): workers beyond the perf-core
        // count run at BACKGROUND QoS, the rest at USER_INTERACTIVE.
        // macOS exposes no pinning API and placement is the
        // scheduler's choice -- this is a hint only, never a
        // correctness input. Enabled by SEMANTIC_LEASES_PE_QOS=1.
        const char* pe_env = std::getenv("SEMANTIC_LEASES_PE_QOS");
        pe_qos_enabled_ = pe_env != nullptr && pe_env[0] != '\0' &&
                          std::strcmp(pe_env, "0") != 0;
        if (pe_qos_enabled_) {
            int perf = -1;
            std::size_t size = sizeof(perf);
            if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &size,
                             nullptr, 0) == 0 && perf > 0) {
                perf_cores_ = perf;
            }
        }
#endif
        for (int id = 1; id < threads_; ++id) {
            workers_.emplace_back([this, id] { worker_loop(id); });
        }
    }
    ~CfThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }
    CfThreadPool(const CfThreadPool&) = delete;
    CfThreadPool& operator=(const CfThreadPool&) = delete;

    int threads() const { return threads_; }

    void run_cf(long long begin, long long end,
                const SlIntSpan& index, SlDataSpan& A, int work_scale,
                const BroadParams& params) {
        run_job(JobKind::ConflictFree, begin, end, index, A, work_scale,
                nullptr, params);
    }

    void run_atomic(long long begin, long long end,
                    const SlIntSpan& index, SlDataSpan& A, int work_scale,
                    NearMemoryStats* stats, const BroadParams& params) {
        run_job(JobKind::Atomic, begin, end, index, A, work_scale, stats,
                params);
    }

private:
    enum class JobKind { ConflictFree, Atomic };

    void execute_chunk(JobKind kind, long long lo, long long hi,
                       const SlIntSpan& index, SlDataSpan& A,
                       int work_scale, NearMemoryStats* stats,
                       const BroadParams& params) const {
        if (kind == JobKind::Atomic) {
            run_atomic_range(lo, hi, index, A, work_scale, stats, params);
        } else {
            run_cf_range(lo, hi, index, A, work_scale, params);
        }
    }

    void run_job(JobKind kind, long long begin, long long end,
                 const SlIntSpan& index, SlDataSpan& A, int work_scale,
                 NearMemoryStats* stats, const BroadParams& params) {
        const long long count = end - begin;
        if (threads_ <= 1 || count < 8192) {
            execute_chunk(kind, begin, end, index, A, work_scale, stats,
                          params);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_kind_ = kind;
            job_begin_ = begin;
            job_end_ = end;
            job_index_ = index;
            job_output_ = A;
            job_work_scale_ = work_scale;
            job_stats_ = stats;
            job_params_ = params;
            remaining_ = threads_;
            ++generation_;
        }
        cv_.notify_all();
        long long chunk_begin = 0, chunk_end = 0;
        chunk_bounds(0, begin, end, chunk_begin, chunk_end);
        execute_chunk(kind, chunk_begin, chunk_end, index, A, work_scale,
                      stats, params);
        {
            std::unique_lock<std::mutex> lock(mutex_);
            --remaining_;
            if (remaining_ == 0) done_cv_.notify_one();
            done_cv_.wait(lock, [this] { return remaining_ == 0; });
        }
    }

    void chunk_bounds(int id, long long begin, long long end,
                      long long& lo, long long& hi) const {
        const long long total = end - begin;
        const long long base = total / threads_;
        const long long rem = total % threads_;
        lo = begin + id * base + std::min<long long>(id, rem);
        hi = lo + base + (id < rem ? 1 : 0);
    }

    void worker_loop(int id) {
#if defined(__APPLE__)
        if (pe_qos_enabled_) {
            pthread_set_qos_class_self_np(
                id > perf_cores_ ? QOS_CLASS_BACKGROUND
                                 : QOS_CLASS_USER_INTERACTIVE,
                0);
        }
#endif
        std::uint64_t seen_generation = 0;
        for (;;) {
            long long begin = 0, end = 0, chunk_begin = 0, chunk_end = 0;
            SlIntSpan index;
            SlDataSpan output;
            int work_scale = 1;
            JobKind kind = JobKind::ConflictFree;
            NearMemoryStats* stats = nullptr;
            BroadParams params;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this, &seen_generation] {
                    return stop_ || generation_ != seen_generation;
                });
                if (stop_) return;
                seen_generation = generation_;
                kind = job_kind_;
                begin = job_begin_;
                end = job_end_;
                index = job_index_;
                output = job_output_;
                work_scale = job_work_scale_;
                stats = job_stats_;
                params = job_params_;
            }
            chunk_bounds(id, begin, end, chunk_begin, chunk_end);
            execute_chunk(kind, chunk_begin, chunk_end, index, output,
                          work_scale, stats, params);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (--remaining_ == 0) done_cv_.notify_one();
            }
        }
    }

    const int threads_;
#if defined(__APPLE__)
    bool pe_qos_enabled_ = false;
    int perf_cores_ = 0;
#endif
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    std::uint64_t generation_ = 0;
    int remaining_ = 0;
    JobKind job_kind_ = JobKind::ConflictFree;
    long long job_begin_ = 0;
    long long job_end_ = 0;
    SlIntSpan job_index_;
    SlDataSpan job_output_;
    int job_work_scale_ = 1;
    NearMemoryStats* job_stats_ = nullptr;
    BroadParams job_params_;
};

// Reference backend: the original CPU/OpenMP execution path.
class CpuExecutionBackend final : public ExecutionBackend {
public:
    ~CpuExecutionBackend() override = default;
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
                std::string& why) override {
        slprof::Scoped _prof(&slprof::counters().backend_ms);
        if (slprof::enabled()) ++slprof::counters().backend_calls;
        token = CompletionToken{};
        if (!supports(request.mode) || !valid_request(request, why)) {
            if (why.empty()) {
                why = "CPU backend cannot execute this schedule mode";
            }
            token.state = ExecutionCompletion::Failed;
            return false;
        }

        const SlIntSpan& index = request.index;
        SlDataSpan A = request.output;
        const int work_scale = request.requirements->work_scale;
        const SemanticRequirements& req = *request.requirements;

        BroadParams params;
        params.delta_kind = req.delta_kind;
        params.delta_constant = req.delta_constant;
        params.delta_array = request.delta_array;
        params.predicate = request.predicate;
        params.op = req.reduction_op;
        params.value_width_bits = req.value_width_bits;
        params.saturating = req.saturating;
        params.row_width = request.row_width;
        params.reorder = req.reorder_hint;
        params.guided = req.guided_hint;
        if (params.row_width < 1 ||
            (params.delta_kind == SemanticRequirements::DeltaKind::Array &&
             (params.delta_array == nullptr ||
              params.delta_array->size() <
                  static_cast<std::size_t>(
                      (request.end - request.begin) * params.row_width)))) {
            why = "CPU submission delta/row configuration is invalid";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        if (request.mode == ScheduleMode::AtomicParallel &&
            (params.op == SemanticRequirements::ReductionOp::Overwrite ||
             params.saturating || params.value_width_bits < 64)) {
            why = "CPU atomic backend rejects overwrite/saturating/sub-64-bit";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        // Prefetch action: touch destinations ahead of the main loop.
#if defined(__clang__) || defined(__GNUC__)
        if (request.actions & LeasePrefetch) {
            for (long long i = request.begin; i < request.end; ++i) {
                if (!params.active(i)) continue;
                for (int lane = 0; lane < params.row_width; ++lane) {
                    const std::size_t dest = static_cast<std::size_t>(
                        static_cast<long long>(
                            index[static_cast<std::size_t>(i)]) *
                            params.row_width +
                        lane);
                    if (dest < A.size) {
                        __builtin_prefetch(&A[dest], 1, 3);
                    }
                }
            }
        }
#endif

        if (request.mode == ScheduleMode::ConflictFreeParallel) {
            const int threads = omp_get_max_threads();
            const long long count = request.end - request.begin;
            bool pooled = false;
            if (threads > 1 && count >= 8192) {
                try {
                    pool_for(threads).run_cf(request.begin, request.end,
                                             index, A, work_scale, params);
                    pooled = true;
                } catch (...) {
                    pool_.reset();
                    pool_threads_ = 0;
                }
            }
            if (!pooled) {
                run_cf_range(request.begin, request.end, index, A,
                             work_scale, params);
            }
        }
        else if (request.mode == ScheduleMode::AtomicParallel) {
            // Tier-4 polish: large atomic ranges use the persistent
            // pool (relaxed __atomic adds; the pool barrier orders
            // completion before the caller reads A).
            const int threads = omp_get_max_threads();
            const long long count = request.end - request.begin;
            bool pooled = false;
            if (threads > 1 && count >= 8192) {
                try {
                    pool_for(threads).run_atomic(
                        request.begin, request.end, index, A, work_scale,
                        request.near_memory_stats, params);
                    pooled = true;
                } catch (...) {
                    pool_.reset();
                    pool_threads_ = 0;
                }
            }
            if (!pooled) {
                auto atomic_apply_one = [&](std::size_t target,
                                            std::uint64_t delta) {
                    if (params.op ==
                        SemanticRequirements::ReductionOp::Xor) {
                        #pragma omp atomic update
                        A[target] ^= delta;
                    } else if (params.op ==
                               SemanticRequirements::ReductionOp::Sub) {
                        #pragma omp atomic update
                        A[target] -= delta;
                    } else {
                        #pragma omp atomic update
                        A[target] += delta;
                    }
                    if (request.near_memory_stats) {
                        #pragma omp atomic
                        ++request.near_memory_stats->atomic_updates;
                    }
                };
                if (params.op == SemanticRequirements::ReductionOp::Min ||
                    params.op == SemanticRequirements::ReductionOp::Max) {
                    #pragma omp critical
                    {
                        for (long long i = request.begin; i < request.end;
                             ++i) {
                            if (!params.active(i)) continue;
                            for (int lane = 0; lane < params.row_width;
                                 ++lane) {
                                const std::size_t target =
                                    static_cast<std::size_t>(
                                        static_cast<long long>(
                                            index[static_cast<std::size_t>(i)]) *
                                            params.row_width +
                                        lane);
                                A[target] = params.apply(
                                    A[target],
                                    params.delta_at(i, lane, work_scale));
                                if (request.near_memory_stats) {
                                    ++request.near_memory_stats->
                                         atomic_updates;
                                }
                            }
                        }
                    }
                } else if (params.guided) {
                    // Guided scheduling for irregular mixes.
                    #pragma omp parallel for schedule(guided)
                    for (long long i = request.begin; i < request.end; ++i) {
                        if (!params.active(i)) continue;
                        for (int lane = 0; lane < params.row_width; ++lane) {
                            const std::size_t target =
                                static_cast<std::size_t>(
                                    static_cast<long long>(
                                        index[static_cast<std::size_t>(i)]) *
                                        params.row_width +
                                    lane);
                            atomic_apply_one(
                                target, params.delta_at(i, lane, work_scale));
                        }
                    }
                } else {
                    #pragma omp parallel for schedule(static)
                    for (long long i = request.begin; i < request.end; ++i) {
                        if (!params.active(i)) continue;
                        for (int lane = 0; lane < params.row_width; ++lane) {
                            const std::size_t target =
                                static_cast<std::size_t>(
                                    static_cast<long long>(
                                        index[static_cast<std::size_t>(i)]) *
                                        params.row_width +
                                    lane);
                            atomic_apply_one(
                                target, params.delta_at(i, lane, work_scale));
                        }
                    }
                }
            }
        }
        else {
            for (long long i = request.begin; i < request.end; ++i) {
                if (!params.active(i)) continue;
                for (int lane = 0; lane < params.row_width; ++lane) {
                    const std::size_t dest = static_cast<std::size_t>(
                        static_cast<long long>(
                            index[static_cast<std::size_t>(i)]) *
                            params.row_width +
                        lane);
                    A[dest] = params.apply(
                        A[dest], params.delta_at(i, lane, work_scale));
                }
            }
        }

        token.state = ExecutionCompletion::Completed;
        return true;
    }

    ExecutionCompletion poll(CompletionToken& token,
                             std::string&) override {
        return token.state;
    }

    bool wait(CompletionToken& token, std::string& why) override {
        if (token.state != ExecutionCompletion::Completed) {
            why = "synchronous CPU request did not complete";
            return false;
        }
        return true;
    }

private:
    CfThreadPool& pool_for(int threads) {
        if (!pool_ || pool_threads_ != threads) {
            pool_.reset(new CfThreadPool(threads));
            pool_threads_ = threads;
        }
        return *pool_;
    }
    std::unique_ptr<CfThreadPool> pool_;
    int pool_threads_ = 0;
};

// Stage-15 FP tree association (host mirror of the Metal kernel):
// gather partials in (destination, iteration) order, apply fixed
// pairwise rounds within each segment, add segment totals into the
// initial values. Association depends only on segment lengths.
inline void fp_tree_apply_range(const int* index,
                                long long begin, long long end,
                                float* A, int work_scale) {
    std::vector<std::pair<int, long long>> pairs;
    pairs.reserve(static_cast<std::size_t>(end - begin));
    for (long long i = begin; i < end; ++i) {
        pairs.emplace_back(index[static_cast<std::size_t>(i)], i);
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<float> sorted_partials(pairs.size());
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        sorted_partials[k] =
            static_cast<float>(work(pairs[k].second, work_scale)) *
            0.0009765625f;
    }
    for (std::size_t start = 0; start < pairs.size();) {
        std::size_t seg_end = start + 1;
        while (seg_end < pairs.size() &&
               pairs[seg_end].first == pairs[start].first) {
            ++seg_end;
        }
        const std::size_t len = seg_end - start;
        for (std::size_t offset = 1; offset < len; offset <<= 1) {
            for (std::size_t pos = 0; pos + offset < len;
                 pos += 2 * offset) {
                sorted_partials[start + pos] +=
                    sorted_partials[start + pos + offset];
            }
        }
        auto& slot = A[static_cast<std::size_t>(pairs[start].first)];
        slot += sorted_partials[start];
        start = seg_end;
    }
}

// Plan D Phase 2: execute a certified segment plan on CPU.
// Modes follow THEORY_B_D D.2 exactly (pure adds/subs/selects;
// no FP contraction possible in the certified kernels).
// plan.order holds window-relative offsets in segment order.
inline bool fp_apply_plan_range(const std::vector<float>* deltas,
                                long long begin,
                                float* A,
                                int work_scale,
                                const FpSegmentPlan& plan,
                                std::string& why) {
    if (plan.seg_starts.size() != plan.seg_dest.size() + 1 ||
        plan.seg_mode.size() != plan.seg_dest.size()) {
        why = "malformed FP segment plan";
        return false;
    }
    auto delta_at = [&](std::uint32_t off) {
        const long long i = begin + off;
        return deltas ? (*deltas)[static_cast<std::size_t>(i)]
                      : static_cast<float>(work(i, work_scale)) *
                            0.0009765625f;
    };
    for (std::size_t s = 0; s < plan.seg_dest.size(); ++s) {
        const std::size_t dest =
            static_cast<std::size_t>(plan.seg_dest[s]);
        const std::uint32_t b = plan.seg_starts[s];
        const std::uint32_t e = plan.seg_starts[s + 1];
        const float x0 = A[dest];
        float result = x0;
        switch (plan.seg_mode[s]) {
            case FpMode::Sequential: {
                float acc = x0;
                for (std::uint32_t k = b; k < e; ++k)
                    acc += delta_at(plan.order[k]);
                result = acc;
                break;
            }
            case FpMode::Tree: {
                std::vector<float> w;
                w.reserve(e - b);
                for (std::uint32_t k = b; k < e; ++k)
                    w.push_back(delta_at(plan.order[k]));
                for (std::size_t off = 1; off < w.size(); off <<= 1)
                    for (std::size_t p = 0; p + off < w.size(); p += 2 * off)
                        w[p] += w[p + off];
                result = w.empty() ? x0 : x0 + w[0];
                break;
            }
            case FpMode::Partial4: {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (std::uint32_t k = b; k < e; ++k) {
                    const float d = delta_at(plan.order[k]);
                    switch ((k - b) & 3u) {
                        case 0: a0 += d; break;
                        case 1: a1 += d; break;
                        case 2: a2 += d; break;
                        default: a3 += d; break;
                    }
                }
                result = x0 + ((a0 + a1) + (a2 + a3));
                break;
            }
            case FpMode::Neumaier: {
                float sum = 0, c = 0;
                for (std::uint32_t k = b; k < e; ++k) {
                    const float d = delta_at(plan.order[k]);
                    const float t = sum + d;
                    if (std::fabs(sum) >= std::fabs(d)) c += (sum - t) + d;
                    else c += (d - t) + sum;
                    sum = t;
                }
                result = x0 + (sum + c);
                break;
            }
            case FpMode::Fp64Accum: {
                double t = 0;
                for (std::uint32_t k = b; k < e; ++k)
                    t += static_cast<double>(delta_at(plan.order[k]));
                result = static_cast<float>(static_cast<double>(x0) + t);
                break;
            }
        }
        A[dest] = result;
    }
    return true;
}

}  // namespace

bool run_cpu_fp_reproducible(const std::vector<int>& index,
                             const std::vector<float>& initial,
                             std::vector<float>& result, int work_scale,
                             std::string& why) {
    for (int dest : index) {
        if (dest < 0 || dest >= static_cast<long long>(initial.size())) {
            why = "CPU FP reproducible destination outside the output";
            return false;
        }
    }
    result = initial;
    fp_tree_apply_range(index.data(), 0, static_cast<long long>(index.size()),
                        result.data(), work_scale);
    why.clear();
    return true;
}

class CpuFpBackend final : public FloatExecutionBackend {
public:
    const Component& component() const override {
        static Component relaxed = [] {
            Component cpu = make_cpu_component();
            cpu.name = "cpu_fp";
            cpu.numerical_mode = "relaxed";
            cpu.reduction_semantics =
                SemanticRequirements::ReductionSemantics::
                    FloatingPointRelaxed;
            cpu.guaranteed = RequiresBounds | RequiresReductionAddition |
                             RequiresFloatingPointRelaxed;
            return cpu;
        }();
        return relaxed;
    }
    bool submit_fp(const FpExecutionRequest& request, CompletionToken& token,
                   std::string& why) override {
        token = CompletionToken{};
        if (!request.requirements || !request.index || !request.output ||
            request.begin < 0 || request.end < request.begin ||
            request.end > static_cast<long long>(request.index.size)) {
            why = "invalid FP execution request";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        for (long long i = request.begin; i < request.end; ++i) {
            const int dest = request.index[static_cast<std::size_t>(i)];
            if (dest < 0 ||
                dest >= static_cast<long long>(request.output.size)) {
                why = "FP destination outside the output";
                token.state = ExecutionCompletion::Failed;
                return false;
            }
        }
        if (request.plan) {
            // Plan D Phase 2 (CPU): certified per-segment modes.
            // Metal honours plans in its Phase 4; until then a
            // planned request routed here is a hard failure on
            // backends that do not implement it (handled by the
            // caller failing closed, never a silent downgrade).
            if (!fp_apply_plan_range(
                    request.deltas, request.begin, request.output.data,
                    request.requirements->work_scale, *request.plan,
                    why)) {
                token.state = ExecutionCompletion::Failed;
                return false;
            }
        } else {
            fp_tree_apply_range(request.index.data, request.begin, request.end,
                                request.output.data,
                                request.requirements->work_scale);
        }
        token.state = ExecutionCompletion::Completed;
        return true;
    }
    ExecutionCompletion poll_fp(CompletionToken& token,
                                std::string&) override {
        return token.state;
    }
    bool supports_fp64_accum() const override { return true; }
    bool wait_fp(CompletionToken& token, std::string& why) override {
        if (token.state != ExecutionCompletion::Completed) {
            why = "synchronous CPU FP request did not complete";
            return false;
        }
        return true;
    }
};

std::unique_ptr<FloatExecutionBackend> make_cpu_fp_backend() {
    return std::unique_ptr<FloatExecutionBackend>(new CpuFpBackend());
}

namespace {

// Software near-memory model: staging plus a final commit. It is
// synchronous, but still reports completion explicitly.
class NearMemoryExecutionBackend final : public ExecutionBackend {
public:
    const Component& component() const override {
        static const Component near_memory = make_near_memory_component();
        return near_memory;
    }

    bool supports(ScheduleMode mode) const override {
        return mode == ScheduleMode::NearMemoryStaged;
    }

    bool submit(const ExecutionRequest& request, CompletionToken& token,
                std::string& why) override {
        token = CompletionToken{};
        if (!supports(request.mode) || !valid_request(request, why)) {
            if (why.empty()) {
                why = "near-memory backend cannot execute this schedule mode";
            }
            token.state = ExecutionCompletion::Failed;
            return false;
        }

        if (request.row_width > 1) {
            why = "near-memory backend does not support row-vector updates";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        if (request.requirements->reduction_op ==
            SemanticRequirements::ReductionOp::Overwrite) {
            why = "near-memory backend rejects overwrite staging";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        if (request.requirements->delta_kind ==
                SemanticRequirements::DeltaKind::Array &&
            (request.delta_array == nullptr ||
             request.delta_array->size() <
                 static_cast<std::size_t>(request.end - request.begin))) {
            why = "near-memory submission delta array is missing or short";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        execute_near_memory_window(
            request.index.data, request.begin, request.end, request.output.data,
            request.near_memory_stats, request.destination_min,
            request.destination_span, request.requirements->work_scale,
            request.delta_array, request.predicate,
            request.requirements->reduction_op,
            request.requirements->delta_kind,
            request.requirements->delta_constant,
            request.requirements->value_width_bits,
            request.requirements->saturating,
            (request.actions & LeaseOwnObject) != 0);

        token.state = ExecutionCompletion::Completed;
        return true;
    }

    ExecutionCompletion poll(CompletionToken& token,
                             std::string&) override {
        return token.state;
    }

    bool wait(CompletionToken& token, std::string& why) override {
        if (token.state != ExecutionCompletion::Completed) {
            why = "near-memory request did not complete";
            return false;
        }
        return true;
    }
};

}  // namespace

// Stage-15 hybrid CPU+GPU backend (conflict-free only): submits
// the second half of the range to the accelerator first (async),
// executes the CPU half on the host concurrently, then waits and
// merges the accelerator half destination-by-destination from a
// snapshot buffer. CF destinations are globally distinct, so the
// merge is exact for every reduction op; no shared-buffer race
// because the halves use separate output storage until the merge.
class HybridBackend final : public ExecutionBackend {
public:
    HybridBackend(std::unique_ptr<ExecutionBackend> cpu,
                  std::unique_ptr<ExecutionBackend> metal)
        : cpu_(std::move(cpu)), metal_(std::move(metal)) {}

    const Component& component() const override {
        return cpu_->component();
    }
    bool supports(ScheduleMode mode) const override {
        return mode == ScheduleMode::ConflictFreeParallel &&
               cpu_->supports(mode) && metal_->supports(mode);
    }
    bool submit(const ExecutionRequest& request, CompletionToken& token,
                std::string& why) override {
        token = CompletionToken{};
        if (request.mode != ScheduleMode::ConflictFreeParallel ||
            !supports(request.mode)) {
            why = "hybrid backend only executes conflict-free windows";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        const long long count = request.end - request.begin;
        const long long mid = request.begin + count / 2;
        Data temp(request.output.data,
                  request.output.data + request.output.size);
        ExecutionRequest metal_request = request;
        metal_request.output = {temp.data(), temp.size()};
        metal_request.begin = mid;
        CompletionToken metal_token;
        if (!metal_->submit(metal_request, metal_token, why)) {
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        ExecutionRequest cpu_request = request;
        cpu_request.end = mid;
        CompletionToken cpu_token;
        if (!cpu_->submit(cpu_request, cpu_token, why)) {
            std::string discard;
            if (metal_token.state == ExecutionCompletion::Pending) {
                metal_->wait(metal_token, discard);
            }
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        if (metal_token.state == ExecutionCompletion::Pending &&
            !metal_->wait(metal_token, why)) {
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        if (metal_token.state != ExecutionCompletion::Completed) {
            why = "hybrid accelerator half did not complete";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        const int row = request.row_width;
        for (long long i = mid; i < request.end; ++i) {
            if (request.predicate &&
                request.predicate[static_cast<std::size_t>(i)] == 0) {
                continue;
            }
            for (int lane = 0; lane < row; ++lane) {
                const std::size_t dest = static_cast<std::size_t>(
                    static_cast<long long>(
                        request.index[static_cast<std::size_t>(i)]) *
                    row + lane);
                request.output[dest] = temp[dest];
            }
        }
        token.state = ExecutionCompletion::Completed;
        return true;
    }
    ExecutionCompletion poll(CompletionToken& token,
                             std::string&) override {
        return token.state;
    }
    bool wait(CompletionToken& token, std::string& why) override {
        if (token.state != ExecutionCompletion::Completed) {
            why = "hybrid request did not complete";
            return false;
        }
        return true;
    }

private:
    std::unique_ptr<ExecutionBackend> cpu_;
    std::unique_ptr<ExecutionBackend> metal_;
};

std::unique_ptr<ExecutionBackend> make_hybrid_backend(
    std::unique_ptr<ExecutionBackend> cpu,
    std::unique_ptr<ExecutionBackend> metal) {
    return std::unique_ptr<ExecutionBackend>(
        new HybridBackend(std::move(cpu), std::move(metal)));
}

std::unique_ptr<ExecutionBackend> make_cpu_execution_backend() {
    return std::unique_ptr<ExecutionBackend>(new CpuExecutionBackend());
}

std::unique_ptr<ExecutionBackend> make_near_memory_execution_backend() {
    return std::unique_ptr<ExecutionBackend>(
        new NearMemoryExecutionBackend());
}
