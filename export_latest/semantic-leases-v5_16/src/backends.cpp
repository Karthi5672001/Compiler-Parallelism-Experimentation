// V6.0 backend-independent execution adapters.
//
// These adapters deliberately contain no policy: they execute exactly
// the request they are given. Legality, component eligibility and
// profitability remain in the runtime pipeline, and lease retirement
// remains in execute_region_v5() after completion.

#include "semantic_leases.hpp"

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
        request.end > static_cast<long long>(request.index->size())) {
        why = "execution range outside the index buffer";
        return false;
    }
    return true;
}

// Execute one conflict-free iteration range serially (one pool
// chunk or the small-range inline path). Destinations are certified
// distinct by the caller, so chunks never write the same element.
inline void run_cf_range(long long begin, long long end,
                         const std::vector<int>& index, Data& A,
                         int work_scale) {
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
                             const std::vector<int>& index, Data& A,
                             int work_scale, NearMemoryStats* stats) {
    for (long long i = begin; i < end; ++i) {
        const std::size_t target =
            static_cast<std::size_t>(index[static_cast<std::size_t>(i)]);
        const std::uint64_t delta = work(i, work_scale);
#if defined(_MSC_VER)
        // MSVC has no __atomic builtins; InterlockedAdd64 wraps
        // modulo 2^64 exactly like the relaxed atomic add.
        _InterlockedAdd64(reinterpret_cast<volatile std::int64_t*>(&A[target]),
                          static_cast<std::int64_t>(delta));
        if (stats) {
            _InterlockedAdd64(
                reinterpret_cast<volatile std::int64_t*>(
                    &stats->atomic_updates),
                1);
        }
#else
        __atomic_fetch_add(&A[target], delta, __ATOMIC_RELAXED);
        if (stats) {
            __atomic_fetch_add(&stats->atomic_updates, 1LL,
                               __ATOMIC_RELAXED);
        }
#endif
    }
}

// V7.0 Tier-2 loose end: persistent thread pool for conflict-free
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
                const std::vector<int>& index, Data& A, int work_scale) {
        run_job(JobKind::ConflictFree, begin, end, index, A, work_scale,
                nullptr);
    }

    void run_atomic(long long begin, long long end,
                    const std::vector<int>& index, Data& A, int work_scale,
                    NearMemoryStats* stats) {
        run_job(JobKind::Atomic, begin, end, index, A, work_scale, stats);
    }

private:
    enum class JobKind { ConflictFree, Atomic };

    void execute_chunk(JobKind kind, long long lo, long long hi,
                       const std::vector<int>& index, Data& A,
                       int work_scale, NearMemoryStats* stats) const {
        if (kind == JobKind::Atomic) {
            run_atomic_range(lo, hi, index, A, work_scale, stats);
        } else {
            run_cf_range(lo, hi, index, A, work_scale);
        }
    }

    void run_job(JobKind kind, long long begin, long long end,
                 const std::vector<int>& index, Data& A, int work_scale,
                 NearMemoryStats* stats) {
        const long long count = end - begin;
        if (threads_ <= 1 || count < 8192) {
            execute_chunk(kind, begin, end, index, A, work_scale, stats);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_kind_ = kind;
            job_begin_ = begin;
            job_end_ = end;
            job_index_ = &index;
            job_output_ = &A;
            job_work_scale_ = work_scale;
            job_stats_ = stats;
            remaining_ = threads_;
            ++generation_;
        }
        cv_.notify_all();
        long long chunk_begin = 0, chunk_end = 0;
        chunk_bounds(0, begin, end, chunk_begin, chunk_end);
        execute_chunk(kind, chunk_begin, chunk_end, index, A, work_scale,
                      stats);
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
            const std::vector<int>* index = nullptr;
            Data* output = nullptr;
            int work_scale = 1;
            JobKind kind = JobKind::ConflictFree;
            NearMemoryStats* stats = nullptr;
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
            }
            chunk_bounds(id, begin, end, chunk_begin, chunk_end);
            execute_chunk(kind, chunk_begin, chunk_end, *index, *output,
                          work_scale, stats);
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
    const std::vector<int>* job_index_ = nullptr;
    Data* job_output_ = nullptr;
    int job_work_scale_ = 1;
    NearMemoryStats* job_stats_ = nullptr;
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
        token = CompletionToken{};
        if (!supports(request.mode) || !valid_request(request, why)) {
            if (why.empty()) {
                why = "CPU backend cannot execute this schedule mode";
            }
            token.state = ExecutionCompletion::Failed;
            return false;
        }

        const std::vector<int>& index = *request.index;
        Data& A = *request.output;
        const int work_scale = request.requirements->work_scale;

        if (request.mode == ScheduleMode::ConflictFreeParallel) {
            const int threads = omp_get_max_threads();
            const long long count = request.end - request.begin;
            bool pooled = false;
            if (threads > 1 && count >= 8192) {
                try {
                    pool_for(threads).run_cf(request.begin, request.end,
                                             index, A, work_scale);
                    pooled = true;
                } catch (...) {
                    pool_.reset();
                    pool_threads_ = 0;
                }
            }
            if (!pooled) {
                run_cf_range(request.begin, request.end, index, A,
                             work_scale);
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
                        request.near_memory_stats);
                    pooled = true;
                } catch (...) {
                    pool_.reset();
                    pool_threads_ = 0;
                }
            }
            if (!pooled) {
                #pragma omp parallel for schedule(static)
                for (long long i = request.begin; i < request.end; ++i) {
                    const std::size_t target = static_cast<std::size_t>(
                        index[static_cast<std::size_t>(i)]);
                    const std::uint64_t delta = work(i, work_scale);
                    #pragma omp atomic update
                    A[target] += delta;
                    if (request.near_memory_stats) {
                        #pragma omp atomic
                        ++request.near_memory_stats->atomic_updates;
                    }
                }
            }
        }
        else {
            for (long long i = request.begin; i < request.end; ++i) {
                A[static_cast<std::size_t>(
                    index[static_cast<std::size_t>(i)])] +=
                    work(i, work_scale);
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

        execute_near_memory_window(
            *request.index, request.begin, request.end, *request.output,
            request.near_memory_stats, request.destination_min,
            request.destination_span, request.requirements->work_scale);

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

std::unique_ptr<ExecutionBackend> make_cpu_execution_backend() {
    return std::unique_ptr<ExecutionBackend>(new CpuExecutionBackend());
}

std::unique_ptr<ExecutionBackend> make_near_memory_execution_backend() {
    return std::unique_ptr<ExecutionBackend>(
        new NearMemoryExecutionBackend());
}
