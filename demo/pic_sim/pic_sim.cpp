// PIC deposition simulation: particles random-walk on a 2-D grid
// and deposit their weights into a density grid each step:
//
//   rho[idx[p]] += w[p]
//
// This is the canonical indirect-update kernel of particle-in-cell
// codes (and the shape the Semantic Leases pass recognises). The
// deposit phase is executed five ways for comparison:
//
//   seq          plain sequential loop (oracle + baseline)
//   atomic       OpenMP atomic update
//   priv         privatisation-and-merge (thread-private grids)
//   leased       Semantic Leases pipeline (CPU backends)
//   leased-nvptx Semantic Leases pipeline on NVPTX (int weights)
//
// Conflict structure is tunable: lambda = mean particles per cell
// controls duplicate destinations; cluster = fraction of particles
// in a central Gaussian beam controls hot spots. Weights are
// uint64 fixed-point (exact oracle) or float (FP-relaxed path via
// the certified-plan executor; see run_leased_fp).
//
// Build (repository root, Linux/WSL2):
//   bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
//       --semantic-leases-out=pic_contract.json \
//       -I semantic-leases-v5_16/include -O2 -fopenmp \
//       -o pic_sim demo/pic_sim/pic_sim.cpp
// Run:
//   ./pic_sim pic_contract.json --grid 256 --lambda 10 \
//       --cluster 0.9 --steps 10 --weights int --mode all

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "semantic_leases.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

// ------------------------------------------------------------------
// Recognised deposit kernels (contract-generating; the pass emits
// one region per kernel: 0 = deposit_int, 1 = deposit_fp).
// ------------------------------------------------------------------
extern "C" void deposit_int(const int *idx, const std::uint64_t *w,
                            std::uint64_t *rho, long long n) {
    for (long long p = 0; p < n; ++p) {
        rho[static_cast<std::size_t>(idx[p])] += w[p];
    }
}

extern "C" void deposit_fp(const int *idx, const float *w, float *rho,
                           long long n) {
    for (long long p = 0; p < n; ++p) {
        rho[static_cast<std::size_t>(idx[p])] += w[p];
    }
}

// ------------------------------------------------------------------
// Deterministic PRNG (splitmix64) + Gaussian via Box-Muller.
// ------------------------------------------------------------------
struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        s += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        static thread_local bool spare_valid = false;
        static thread_local double spare = 0.0;
        if (spare_valid) {
            spare_valid = false;
            return spare;
        }
        double u = 0.0, v = 0.0, r = 0.0;
        do {
            u = uni() * 2.0 - 1.0;
            v = uni() * 2.0 - 1.0;
            r = u * u + v * v;
        } while (r >= 1.0 || r == 0.0);
        const double m = std::sqrt(-2.0 * std::log(r) / r);
        spare = v * m;
        spare_valid = true;
        return u * m;
    }
};

static double now_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

// Reflect x into [0, G) with triangle folding.
static double fold(double x, double G) {
    const double period = 2.0 * G;
    double y = std::fmod(x, period);
    if (y < 0.0) y += period;
    if (y >= G) y = period - y;
    return y;
}

struct Config {
    int grid = 256;
    double lambda = 10.0;    // mean particles per cell
    double cluster = 0.0;    // fraction in central Gaussian beam
    int steps = 10;
    bool fp_weights = false;
    bool freeze = false;         // repeated identical kernel (index + zeroed rho)
    bool reuse = false;          // F3: pipeline RegionCache + persistent leases (implies freeze)
    bool stream_budget = false;  // FP leased: carry unused error tolerance as per-destination credit across steps
    int scheme = 1;              // 1 = point deposit, 4 = CIC bilinear
    std::uint64_t seed = 42;
};

struct Sim {
    Config cfg;
    long long P = 0;                 // particles
    long long SN = 0;                // deposit stream length (P or 4P)
    long long cells = 0;             // G*G
    std::vector<double> x, y;        // positions in [0,G)
    std::vector<int> idx;            // binned cell index per stream item
    std::vector<std::uint64_t> w_int;   // stream weights (cic1: = bw)
    std::vector<float> w_fp;
    std::vector<std::uint64_t> bw_int;  // per-particle base weights
    std::vector<float> bw_fp;

    void init() {
        cells = 1LL * cfg.grid * cfg.grid;
        P = static_cast<long long>(cfg.lambda * static_cast<double>(cells) + 0.5);
        SN = (cfg.scheme == 4) ? 4 * P : P;
        x.assign(P, 0.0);
        y.assign(P, 0.0);
        idx.assign(SN, 0);
        w_int.assign(SN, 0);
        w_fp.assign(SN, 0.0f);
        bw_int.assign(P, 0);
        bw_fp.assign(P, 0.0f);
        Rng rng(cfg.seed);
        const double G = cfg.grid;
        const double sigma = G / 8.0;
        for (long long p = 0; p < P; ++p) {
            if (rng.uni() < cfg.cluster) {
                x[p] = fold(G / 2.0 + sigma * rng.gauss(), G);
                y[p] = fold(G / 2.0 + sigma * rng.gauss(), G);
            } else {
                x[p] = rng.uni() * G;
                y[p] = rng.uni() * G;
            }
            bw_int[p] = 1000 + static_cast<std::uint64_t>(p % 7);
            bw_fp[p] = 0.5f + 0.25f * static_cast<float>(p % 13);
        }
        if (cfg.scheme == 1) {
            w_int = bw_int;
            w_fp = bw_fp;
        }
    }

    void reset_positions() { init(); }

    // With --freeze, steps after the first replay the identical
    // kernel on a zeroed output (repeated-kernel regime that makes
    // plan/certificate reuse measurable; see PIC_FOLLOWUPS F2/F3).
    template <typename T>
    void reset_if_frozen(std::vector<T>& rho, int step) {
        if (cfg.freeze && step > 0) std::fill(rho.begin(), rho.end(), T{});
    }

    void move_and_bin() {
        if (cfg.freeze && step_no_ > 0) return;
        Rng rng(cfg.seed + 0x100000001b3ULL + static_cast<std::uint64_t>(step_no_));
        const double G = cfg.grid;
        // Per-step displacement uses a per-step stream derived from
        // the seed only (not from method), so every method replays
        // the identical trajectory.
        for (long long p = 0; p < P; ++p) {
            x[p] = fold(x[p] + (rng.uni() - 0.5), G);
            y[p] = fold(y[p] + (rng.uni() - 0.5), G);
            long long ix = static_cast<long long>(x[p]);
            long long iy = static_cast<long long>(y[p]);
            ix = std::min(ix, static_cast<long long>(cfg.grid) - 1);
            iy = std::min(iy, static_cast<long long>(cfg.grid) - 1);
            if (cfg.scheme == 4) {
                // Cloud-in-cell: split the particle weight over the
                // four nearest cells with bilinear weights in fixed
                // point (sums exactly to the base weight).
                const long long G = cfg.grid;
                long long fx = llround((x[p] - static_cast<double>(ix)) * 256.0);
                long long fy = llround((y[p] - static_cast<double>(iy)) * 256.0);
                fx = std::min(std::max(fx, 0LL), 256LL);
                fy = std::min(std::max(fy, 0LL), 256LL);
                const long long aw[4] = {(256 - fx) * (256 - fy), fx * (256 - fy),
                                         (256 - fx) * fy, fx * fy};
                const long long cx[4] = {ix, (ix + 1) % G, ix, (ix + 1) % G};
                const long long cy[4] = {iy, iy, (iy + 1) % G, (iy + 1) % G};
                long long ws[4];
                const long long bw = static_cast<long long>(bw_int[p]);
                int kmax = 0;
                for (int k = 0; k < 4; ++k) {
                    ws[k] = (bw * aw[k] + 32768) >> 16;
                    if (aw[k] > aw[kmax]) kmax = k;
                }
                ws[kmax] += bw - (ws[0] + ws[1] + ws[2] + ws[3]);
                for (int k = 0; k < 4; ++k) {
                    idx[4 * p + k] = static_cast<int>(cy[k] * G + cx[k]);
                    w_int[4 * p + k] = static_cast<std::uint64_t>(ws[k]);
                    w_fp[4 * p + k] = static_cast<float>(
                        static_cast<double>(bw_fp[p]) *
                        (static_cast<double>(aw[k]) / 65536.0));
                }
            } else {
                idx[p] = static_cast<int>(iy * cfg.grid + ix);
            }
        }
    }
    int step_no_ = 0;
};

// ------------------------------------------------------------------
// Deposit implementations. Each returns deposit-phase milliseconds
// accumulated over all steps (motion/binning excluded).
// ------------------------------------------------------------------
struct Result {
    double deposit_ms = 0.0;
    std::string note;
};

static Result run_seq_int(Sim& sim, std::vector<std::uint64_t>& rho) {
    Result r;
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < sim.cfg.steps; ++s) {
        sim.step_no_ = s;
        sim.move_and_bin();
        sim.reset_if_frozen(rho, s);
        deposit_int(sim.idx.data(), sim.w_int.data(), rho.data(), sim.SN);
    }
    r.deposit_ms = now_ms(t0);
    return r;
}

static Result run_atomic_int(Sim& sim, std::vector<std::uint64_t>& rho) {
    Result r;
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < sim.cfg.steps; ++s) {
        sim.step_no_ = s;
        sim.move_and_bin();
        sim.reset_if_frozen(rho, s);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long p = 0; p < sim.SN; ++p) {
#pragma omp atomic update
            rho[static_cast<std::size_t>(sim.idx[p])] += sim.w_int[p];
        }
    }
    r.deposit_ms = now_ms(t0);
    return r;
}

static Result run_priv_int(Sim& sim, std::vector<std::uint64_t>& rho) {
    Result r;
#ifdef _OPENMP
    const int T = std::max(1, omp_get_max_threads());
#else
    const int T = 1;
#endif
    std::vector<std::vector<std::uint64_t>> priv(
        T, std::vector<std::uint64_t>(static_cast<std::size_t>(sim.cells), 0));
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < sim.cfg.steps; ++s) {
        sim.step_no_ = s;
        sim.move_and_bin();
        sim.reset_if_frozen(rho, s);
#ifdef _OPENMP
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
#pragma omp for schedule(static)
            for (long long p = 0; p < sim.SN; ++p) {
                priv[tid][static_cast<std::size_t>(sim.idx[p])] += sim.w_int[p];
            }
        }
#else
        for (long long p = 0; p < sim.P; ++p)
            priv[0][static_cast<std::size_t>(sim.idx[p])] += sim.w_int[p];
#endif
        for (int t = 0; t < T; ++t) {
            const auto& g = priv[t];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long long c = 0; c < sim.cells; ++c) rho[c] += g[c];
        }
        for (auto& g : priv) std::fill(g.begin(), g.end(), 0);
    }
    r.deposit_ms = now_ms(t0);
    r.note = "threads=" + std::to_string(T);
    return r;
}

static Result run_seq_fp(Sim& sim, std::vector<float>& rho) {
    Result r;
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < sim.cfg.steps; ++s) {
        sim.step_no_ = s;
        sim.move_and_bin();
        sim.reset_if_frozen(rho, s);
        deposit_fp(sim.idx.data(), sim.w_fp.data(), rho.data(), sim.SN);
    }
    r.deposit_ms = now_ms(t0);
    return r;
}

static Result run_atomic_fp(Sim& sim, std::vector<float>& rho) {
    Result r;
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < sim.cfg.steps; ++s) {
        sim.step_no_ = s;
        sim.move_and_bin();
        sim.reset_if_frozen(rho, s);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long p = 0; p < sim.SN; ++p) {
#pragma omp atomic update
            rho[static_cast<std::size_t>(sim.idx[p])] += sim.w_fp[p];
        }
    }
    r.deposit_ms = now_ms(t0);
    return r;
}

static Result run_priv_fp(Sim& sim, std::vector<float>& rho) {
    Result r;
#ifdef _OPENMP
    const int T = std::max(1, omp_get_max_threads());
#else
    const int T = 1;
#endif
    std::vector<std::vector<float>> priv(
        T, std::vector<float>(static_cast<std::size_t>(sim.cells), 0.0f));
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < sim.cfg.steps; ++s) {
        sim.step_no_ = s;
        sim.move_and_bin();
        sim.reset_if_frozen(rho, s);
#ifdef _OPENMP
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
#pragma omp for schedule(static)
            for (long long p = 0; p < sim.SN; ++p) {
                priv[tid][static_cast<std::size_t>(sim.idx[p])] += sim.w_fp[p];
            }
        }
#else
        for (long long p = 0; p < sim.P; ++p)
            priv[0][static_cast<std::size_t>(sim.idx[p])] += sim.w_fp[p];
#endif
        for (int t = 0; t < T; ++t) {
            const auto& g = priv[t];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long long c = 0; c < sim.cells; ++c) rho[c] += g[c];
        }
        for (auto& g : priv) std::fill(g.begin(), g.end(), 0.0);
    }
    r.deposit_ms = now_ms(t0);
    r.note = "threads=" + std::to_string(T);
    return r;
}

// Leased execution through the C++ pipeline API. For int weights
// rho_bits is the uint64 grid itself; for double weights rho_bits
// holds IEEE bit patterns and delta_bits the weight bit patterns
// (the executor's FP backend reinterprets at the contract width).
static Result run_leased(Sim& sim, const char* contract_path, int region,
                         std::vector<std::uint64_t>& rho_bits,
                         const std::vector<std::uint64_t>& delta_bits,
                         bool nvptx, std::string& fail_why) {
    Result r;
    SemanticRequirements req;
    try {
        req = load_requirements(contract_path, region);
    } catch (const std::exception& e) {
        fail_why = e.what();
        return r;
    }
    const ObjectGenerations gens{1, 1};
    const CostModel model;
    std::unique_ptr<ExecutionBackend> nv_b, nv_s;
    ExecutionBackendSet backends;
    const ExecutionBackendSet* bp = nullptr;
    AcceleratorStats stats;
    if (nvptx) {
        std::string why;
        // SL_NVPTX_RESIDENT=1 selects the resident backend
        // (skips copy-ins for unchanged buffers; freeze benches).
        const char* res_env = std::getenv("SL_NVPTX_RESIDENT");
        const bool resident = res_env && res_env[0] && res_env[0] != '0';
        nv_b = resident ? make_nvptx_resident_backend(why)
                        : make_nvptx_backend(why);
        nv_s = make_nvptx_staged_backend(why);
        if (!nv_b || !nv_s) {
            fail_why = "NVPTX unavailable: " + why;
            return r;
        }
        backends.conflict_free = nv_b.get();
        backends.atomic = nv_b.get();
        backends.staged = nv_s.get();
        backends.pipeline_depth = 2;
        backends.accelerator_kind = AcceleratorKind::Nvptx;
        bp = &backends;
    }
    long long cf = 0, at = 0, nm = 0, sq = 0;
    RegionCache cache;
    LeaseManager persistent;
    bool have_persistent = false;
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < sim.cfg.steps; ++s) {
        sim.step_no_ = s;
        sim.move_and_bin();
        sim.reset_if_frozen(rho_bits, s);
        V5RunResult pipe = sim.cfg.reuse
            ? run_v5_pipeline_cached(req, sim.idx, rho_bits, gens, cache,
                                     model)
            : run_v5_pipeline(req, sim.idx, rho_bits, gens, model);
        if (sim.cfg.reuse && !have_persistent) {
            persistent = pipe.leases;
            have_persistent = true;
        }
        if (pipe.rejected_region) {
            fail_why = "region rejected by contract evidence";
            return r;
        }
        for (const auto& d : pipe.schedules) {
            switch (d.mode) {
                case ScheduleMode::ConflictFreeParallel: ++cf; break;
                case ScheduleMode::AtomicParallel: ++at; break;
                case ScheduleMode::NearMemoryStaged: ++nm; break;
                case ScheduleMode::Sequential: ++sq; break;
                default: break;
            }
        }
        bool started = false;
        execute_region_v5(req, sim.idx, rho_bits, pipe.certs, pipe.schedules,
                          sim.cfg.reuse ? persistent : pipe.leases, gens,
                          started, nullptr, nullptr, !sim.cfg.reuse,
                          bp, nullptr, nvptx ? &stats : nullptr, &delta_bits,
                          nullptr);
        if (!started) {
            fail_why = "execution did not start (lease/backend check)";
            return r;
        }
    }
    r.deposit_ms = now_ms(t0);
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "windows CF=%lld Atomic=%lld NearMem=%lld Seq=%lld", cf, at,
                  nm, sq);
    r.note = buf;
    if (nvptx) {
        char b2[96];
        std::snprintf(b2, sizeof(b2), " nvptx_windows=%lld",
                      static_cast<long long>(stats.windows));
        r.note += b2;
    }
    return r;
}

// Leased FP execution via the certified-plan executor entry point
// (execute_region_fp, stage6 pattern): tolerances set post-load so
// the SEG-CERT preflight certifies segments before any lease is
// issued (fail-closed). Pipeline still produces certs/schedules.
static Result run_leased_fp(Sim& sim, const char* contract_path,
                            std::vector<float>& rho, std::string& fail_why) {
    Result r;
    SemanticRequirements req;
    try {
        req = load_requirements(contract_path, 1);
    } catch (const std::exception& e) {
        fail_why = e.what();
        return r;
    }
    req.fp_error_tolerance_rel = 1e-4;
    req.fp_error_tolerance_abs_ulps = 4.0;
    req.fp_error_stream_budget = sim.cfg.stream_budget;
    const ObjectGenerations gens{1, 1};
    const CostModel model;
    auto backend = make_cpu_fp_backend();
    if (!backend) {
        fail_why = "CPU FP backend unavailable";
        return r;
    }
    std::vector<std::uint64_t> dummy_A(static_cast<std::size_t>(sim.cells), 0);
    long long cf = 0, at = 0, nm = 0, sq = 0;
    RegionCache cache;
    LeaseManager persistent;
    bool have_persistent = false;
    // Stream-budget credit (per destination), threaded across
    // steps through execute_region_fp. With --freeze the same
    // segments replay every step; the arithmetic invariant
    // sum(bounds) <= sum(allowed) + credit_0 holds per
    // destination across steps regardless.
    std::vector<double> fp_credits(static_cast<std::size_t>(sim.cells), 0.0);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < sim.cfg.steps; ++s) {
        sim.step_no_ = s;
        sim.move_and_bin();
        sim.reset_if_frozen(rho, s);
        V5RunResult pipe = sim.cfg.reuse
            ? run_v5_pipeline_cached(req, sim.idx, dummy_A, gens, cache,
                                     model)
            : run_v5_pipeline(req, sim.idx, dummy_A, gens, model);
        if (sim.cfg.reuse && !have_persistent) {
            persistent = pipe.leases;
            have_persistent = true;
        }
        if (pipe.rejected_region) {
            if (sim.cfg.reuse) {
                std::fprintf(stderr,
                             "[pic] FP reuse rejected step=%d hits=%lld "
                             "misses=%lld certs=%zu plans=%zu\n",
                             s, cache.hits, cache.misses, pipe.certs.size(),
                             pipe.plans.size());
            }
            fail_why = "region rejected by contract evidence";
            return r;
        }
        for (const auto& d : pipe.schedules) {
            switch (d.mode) {
                case ScheduleMode::ConflictFreeParallel: ++cf; break;
                case ScheduleMode::AtomicParallel: ++at; break;
                case ScheduleMode::NearMemoryStaged: ++nm; break;
                case ScheduleMode::Sequential: ++sq; break;
                default: break;
            }
        }
        bool started = false;
        const bool ok = execute_region_fp(
            req, sim.idx, rho, pipe.certs, pipe.schedules,
            sim.cfg.reuse ? persistent : pipe.leases, gens, started,
            backend.get(), !sim.cfg.reuse, &sim.w_fp,
            sim.cfg.stream_budget ? &fp_credits : nullptr);
        if (!ok || !started) {
            fail_why = "certified FP execution failed preflight";
            return r;
        }
    }
    r.deposit_ms = now_ms(t0);
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "windows CF=%lld Atomic=%lld NearMem=%lld Seq=%lld", cf, at,
                  nm, sq);
    r.note = buf;
    if (sim.cfg.stream_budget) {
        double sum = 0.0;
        for (double c : fp_credits) sum += c;
        char b2[96];
        std::snprintf(b2, sizeof(b2), " stream_credit_sum=%.6g", sum);
        r.note += b2;
    }
    return r;
}

int main(int argc, char** argv) {
    const char* contract_path = argc > 1 ? argv[1] : "pic_contract.json";
    Config cfg;
    std::string mode = "all";
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&](const char* name) -> std::string {
            return (i + 1 < argc) ? argv[++i] : "";
        };
        if (a == "--grid") cfg.grid = std::stoi(val("--grid"));
        else if (a == "--lambda") cfg.lambda = std::stod(val("--lambda"));
        else if (a == "--cluster") cfg.cluster = std::stod(val("--cluster"));
        else if (a == "--steps") cfg.steps = std::stoi(val("--steps"));
        else if (a == "--seed") cfg.seed = std::stoull(val("--seed"));
        else if (a == "--weights") { const std::string wv = val("--weights"); cfg.fp_weights = (wv == "double" || wv == "float"); }
        else if (a == "--scheme") { const std::string sv = val("--scheme"); cfg.scheme = (sv == "cic4") ? 4 : 1; }
        else if (a == "--freeze") cfg.freeze = true;
        else if (a == "--reuse") cfg.reuse = true;
        else if (a == "--stream-budget") cfg.stream_budget = true;
        else if (a == "--mode") mode = val("--mode");
        else if (a == "--help") {
            std::printf("usage: pic_sim <contract.json> [--grid N] [--lambda f] "
                        "[--cluster f] [--steps N] [--weights int|double] "
                        "[--scheme cic1|cic4] [--freeze] [--reuse] [--stream-budget] [--mode seq|atomic|priv|leased|leased-nvptx|all]\n");
            return 0;
        }
    }

    if (cfg.reuse) cfg.freeze = true;  // reuse needs identical kernels
    Sim sim;
    sim.cfg = cfg;
    sim.init();
    std::printf("config grid=%d lambda=%g cluster=%g steps=%d weights=%s "
                "scheme=cic%d freeze=%d reuse=%d particles=%lld cells=%lld\n",
                cfg.grid, cfg.lambda, cfg.cluster, cfg.steps,
                cfg.fp_weights ? "float" : "int", cfg.scheme,
                cfg.freeze ? 1 : 0, cfg.reuse ? 1 : 0, sim.P, sim.cells);

    auto want = [&](const char* m) {
        return mode == "all" || mode == m;
    };

    if (!cfg.fp_weights) {
        std::vector<std::uint64_t> oracle(static_cast<std::size_t>(sim.cells), 0);
        std::uint64_t wsum = 0;
        for (auto w : sim.bw_int) wsum += w;
        auto finish = [&](const char* name, const Result& r,
                          const std::vector<std::uint64_t>& rho, bool exact) {
            const bool match = exact && (rho == oracle);
            std::uint64_t charge = 0;
            for (auto v : rho) charge += v;
            const bool conserved =
                charge == wsum * static_cast<std::uint64_t>(
                                     cfg.freeze ? 1 : cfg.steps);
            std::printf("method=%s deposit_ms=%.2f match=%s charge=%s %s\n",
                        name, r.deposit_ms, match ? "exact" : "MISMATCH",
                        conserved ? "conserved" : "VIOLATED", r.note.c_str());
            return match && conserved;
        };
        bool ok = true;
        if (want("seq")) {
            sim.reset_positions();
            ok &= finish("seq", run_seq_int(sim, oracle), oracle, true);
        } else {
            sim.reset_positions();
            run_seq_int(sim, oracle);
        }
        if (want("atomic")) {
            sim.reset_positions();
            std::vector<std::uint64_t> rho(static_cast<std::size_t>(sim.cells), 0);
            ok &= finish("atomic", run_atomic_int(sim, rho), rho, rho == oracle);
        }
        if (want("priv")) {
            sim.reset_positions();
            std::vector<std::uint64_t> rho(static_cast<std::size_t>(sim.cells), 0);
            ok &= finish("priv", run_priv_int(sim, rho), rho, rho == oracle);
        }
        auto run_leased_named = [&](const char* name, bool nv) {
            sim.reset_positions();
            std::string why;
            std::vector<std::uint64_t> rho(static_cast<std::size_t>(sim.cells), 0);
            Result r = run_leased(sim, contract_path, 0, rho, sim.w_int, nv, why);
            if (!why.empty()) {
                std::printf("method=%s FAIL: %s\n", name, why.c_str());
                ok = false;
            } else {
                ok &= finish(name, r, rho, rho == oracle);
            }
        };
        if (want("leased") || mode == "all") run_leased_named("leased", false);
        if (want("leased-nvptx")) run_leased_named("leased-nvptx", true);
        return ok ? 0 : 1;
    }

    // Float weights: leased = FP-relaxed contract (region 1) via
    // the certified-plan executor (tolerances in run_leased_fp).
    std::vector<float> oracle(static_cast<std::size_t>(sim.cells), 0.0f);
    double wsum = 0.0;
    for (auto w : sim.bw_fp) wsum += w;
    auto finish_fp = [&](const char* name, const Result& r,
                         const std::vector<float>& rho, bool have_oracle) {
        double maxdiff = 0.0, maxv = 0.0, charge = 0.0;
        for (long long c = 0; c < sim.cells; ++c) {
            charge += rho[c];
            maxv = std::max(maxv, static_cast<double>(std::fabs(rho[c])));
            if (have_oracle)
                maxdiff = std::max(maxdiff, static_cast<double>(
                                                std::fabs(rho[c] - oracle[c])));
        }
        const double expected =
            wsum * (cfg.freeze ? 1.0 : static_cast<double>(cfg.steps));
        // f32 accumulation rounding: certified-plan bound is the
        // semantic guarantee; oracle comparison uses 1e-3 relative.
        const bool conserved =
            std::fabs(charge - expected) <= 1e-3 * std::max(1.0, expected);
        const bool match = !have_oracle || maxdiff <= 1e-3 * std::max(1.0, maxv);
        std::printf("method=%s deposit_ms=%.2f match=%s(maxdiff=%.3g) "
                    "charge=%s %s\n",
                    name, r.deposit_ms, match ? "ok" : "MISMATCH", maxdiff,
                    conserved ? "conserved" : "VIOLATED", r.note.c_str());
        return match && conserved;
    };
    bool ok = true;
    if (want("seq")) {
        sim.reset_positions();
        ok &= finish_fp("seq", run_seq_fp(sim, oracle), oracle, true);
    } else {
        sim.reset_positions();
        run_seq_fp(sim, oracle);
    }
    if (want("atomic")) {
        sim.reset_positions();
        std::vector<float> rho(static_cast<std::size_t>(sim.cells), 0.0f);
        ok &= finish_fp("atomic", run_atomic_fp(sim, rho), rho, true);
    }
    if (want("priv")) {
        sim.reset_positions();
        std::vector<float> rho(static_cast<std::size_t>(sim.cells), 0.0f);
        ok &= finish_fp("priv", run_priv_fp(sim, rho), rho, true);
    }
    if (want("leased") || want("leased-nvptx")) {
        if (mode == "leased-nvptx") {
            std::printf("method=leased-nvptx SKIP: FP NVPTX leased path not "
                        "wired in this demo (use int weights)\n");
        } else {
            sim.reset_positions();
            std::vector<float> rho(static_cast<std::size_t>(sim.cells), 0.0f);
            std::string why;
            Result r = run_leased_fp(sim, contract_path, rho, why);
            if (!why.empty()) {
                std::printf("method=leased FAIL: %s\n", why.c_str());
                ok = false;
            } else {
                ok &= finish_fp("leased", r, rho, true);
            }
        }
    }
    return ok ? 0 : 1;
}
