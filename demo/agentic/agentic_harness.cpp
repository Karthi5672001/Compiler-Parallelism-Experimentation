// Plan P Phase 0: verified-agentic-optimisation offline harness.
//
// Drives the real Semantic Leases pipeline/executors with
// agent-style transform proposals and records a verdict per
// proposal (accepted / refuted:<reason> / invalid /
// legal-but-unprofitable), oracle-checking every accepted
// execution. Proposals are untrusted JSON (closed schema);
// the verifier is the existing evidence machinery - the
// harness adds no trust of its own. See
// docs/plans/PLAN_P_VERIFIED_AGENTIC.md.
//
// Build (repository root, Linux/WSL2):
//   bash scripts/semantic-leases-clang.sh --semantic-leases-link-runtime \
//       --semantic-leases-out=/tmp/agentic_contract.json \
//       -I semantic-leases-v5_16/include -O2 -fopenmp \
//       -o /tmp/agentic_harness demo/agentic/agentic_harness.cpp
// Run: see demo/agentic/run_phase0.sh.

#include "semantic_leases.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

double now_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

std::string arg_value(int argc, char** argv, const char* name,
                      const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == name) return argv[i + 1];
    }
    return fallback;
}

struct Workload {
    std::string kind;  // fp_uniform/fp_zipf/fp_cancel/int_cf/int_dup/dual_fp
    std::vector<int> index;
    std::vector<float> deltas;       // FP workloads only
    std::vector<float> initial_f;    // FP workloads only
    std::vector<float> deltas2;      // dual_fp second output
    std::vector<float> initial_f2;   // dual_fp second output
    std::vector<std::uint64_t> initial_i;  // int workloads only
    long long span = 0;
};

Workload make_workload(const std::string& kind, long long n,
                       long long span_arg, std::uint64_t seed) {
    Workload w;
    w.kind = kind;
    std::uint64_t rs = seed | 1;
    auto nu32 = [&]() {
        rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(rs >> 32);
    };
    if (kind == "dual_fp") {
        // Two FP outputs sharing one index stream (fusion target):
        // A[idx]+=d1, B[idx]+=d2 per iteration.
        w.span = span_arg > 0 ? span_arg : 8192;
        w.index.resize(static_cast<std::size_t>(n));
        w.deltas.resize(static_cast<std::size_t>(n));
        w.deltas2.resize(static_cast<std::size_t>(n));
        auto next_delta = [&]() {
            const double e = static_cast<int>(nu32() % 13) - 6;
            return static_cast<float>(
                (nu32() & 1 ? -1.0 : 1.0) * std::pow(2.0, e) *
                (0.5 + nu32() / 4294967296.0));
        };
        for (long long i = 0; i < n; ++i) {
            w.index[static_cast<std::size_t>(i)] = static_cast<int>(
                nu32() % static_cast<std::uint32_t>(w.span));
            w.deltas[static_cast<std::size_t>(i)] = next_delta();
            w.deltas2[static_cast<std::size_t>(i)] = next_delta();
        }
        w.initial_f.resize(static_cast<std::size_t>(w.span));
        w.initial_f2.resize(static_cast<std::size_t>(w.span));
        for (long long d = 0; d < w.span; ++d) {
            w.initial_f[static_cast<std::size_t>(d)] = static_cast<float>(
                (nu32() / 4294967296.0 - 0.5) * 2000.0);
            w.initial_f2[static_cast<std::size_t>(d)] = static_cast<float>(
                (nu32() / 4294967296.0 - 0.5) * 2000.0);
        }
        return w;
    }
    if (kind == "fp_cancel") {
        w.span = 64;
        w.index.resize(static_cast<std::size_t>(n));
        w.deltas.resize(static_cast<std::size_t>(n));
        for (long long i = 0; i < n; ++i) {
            w.index[static_cast<std::size_t>(i)] =
                static_cast<int>(i % w.span);
            const long long block = i / w.span;
            w.deltas[static_cast<std::size_t>(i)] =
                block == 0 ? -95000.0f
                           : ((block % 2) ? -5000.0f : 5000.0f);
        }
        w.initial_f.assign(static_cast<std::size_t>(w.span), 100000.0f);
        return w;
    }
    w.span = span_arg > 0 ? span_arg : 8192;
    w.index.resize(static_cast<std::size_t>(n));
    if (kind == "int_cf") {
        for (long long i = 0; i < n; ++i) {
            w.index[static_cast<std::size_t>(i)] =
                static_cast<int>((i * 7) % w.span);
        }
        w.initial_i.assign(static_cast<std::size_t>(w.span), 0);
        return w;
    }
    if (kind == "int_dup") {
        for (long long i = 0; i < n; ++i) {
            w.index[static_cast<std::size_t>(i)] =
                static_cast<int>(nu32() % static_cast<std::uint32_t>(w.span));
        }
        w.initial_i.assign(static_cast<std::size_t>(w.span), 0);
        return w;
    }
    // FP uniform / zipf (fp-certified generator shape).
    w.deltas.resize(static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) {
        const double u = nu32() / 4294967296.0;
        w.index[static_cast<std::size_t>(i)] =
            kind == "fp_zipf"
                ? static_cast<int>(w.span * u * u)
                : static_cast<int>(
                      nu32() % static_cast<std::uint32_t>(w.span));
        const double e = static_cast<int>(nu32() % 13) - 6;
        w.deltas[static_cast<std::size_t>(i)] = static_cast<float>(
            (nu32() & 1 ? -1.0 : 1.0) * std::pow(2.0, e) *
            (0.5 + nu32() / 4294967296.0));
    }
    w.initial_f.resize(static_cast<std::size_t>(w.span));
    for (auto& v : w.initial_f) {
        v = static_cast<float>((nu32() / 4294967296.0 - 0.5) * 2000.0);
    }
    return w;
}

// Sequential baselines + oracles (computed once per workload).
struct Baseline {
    double seq_ms = 0.0;
    std::vector<double> exact_f;          // FP double-double oracle
    std::vector<double> exact_f2;         // dual_fp second output
    std::vector<std::uint64_t> exact_i;   // int exact oracle
    std::vector<double> scale_f;          // FP per-dest S = |x0|+sum|d|
    std::vector<long long> count_f;       // FP per-dest segment length
};

Baseline compute_baseline(const Workload& w, int work_scale) {
    Baseline b;
    const long long n = static_cast<long long>(w.index.size());
    if (!w.initial_f.empty()) {
        auto compute_exact = [&](const std::vector<float>& deltas,
                                 const std::vector<float>& initial,
                                 std::vector<double>& exact,
                                 std::vector<double>* scale,
                                 std::vector<long long>* count) {
            std::vector<std::vector<float>> segs(
                static_cast<std::size_t>(w.span));
            for (long long i = 0; i < n; ++i) {
                segs[static_cast<std::size_t>(
                         w.index[static_cast<std::size_t>(i)])]
                    .push_back(deltas[static_cast<std::size_t>(i)]);
            }
            exact.resize(static_cast<std::size_t>(w.span));
            if (scale) scale->resize(static_cast<std::size_t>(w.span));
            if (count) count->resize(static_cast<std::size_t>(w.span));
            for (long long d = 0; d < w.span; ++d) {
                const std::size_t dd = static_cast<std::size_t>(d);
                double hi = initial[dd], lo = 0.0;
                double S = std::fabs(hi);
                for (float fv : segs[dd]) {
                    const double xv = fv;
                    S += std::fabs(xv);
                    const double t = hi + xv;
                    const double bb = t - hi;
                    lo += (hi - (t - bb)) + (xv - bb);
                    hi = t;
                }
                exact[dd] = hi + lo;
                if (scale) (*scale)[dd] = S;
                if (count) (*count)[dd] =
                    static_cast<long long>(segs[dd].size());
            }
        };
        compute_exact(w.deltas, w.initial_f, b.exact_f, &b.scale_f,
                      &b.count_f);
        const bool dual = !w.initial_f2.empty();
        if (dual) {
            compute_exact(w.deltas2, w.initial_f2, b.exact_f2, nullptr,
                          nullptr);
        }
        // Median-of-3 timings: single sub-ms runs on a shared
        // host are noise-dominated (Phase 4 diagnosis).
        std::vector<double> reps;
        for (int rep = 0; rep < 5; ++rep) {
            std::vector<float> A = w.initial_f;
            std::vector<float> B = w.initial_f2;
            const auto t0 = std::chrono::steady_clock::now();
            if (dual) {
                for (long long i = 0; i < n; ++i) {
                    const std::size_t dest = static_cast<std::size_t>(
                        w.index[static_cast<std::size_t>(i)]);
                    A[dest] += w.deltas[static_cast<std::size_t>(i)];
                    B[dest] += w.deltas2[static_cast<std::size_t>(i)];
                }
            } else {
                for (long long i = 0; i < n; ++i) {
                    A[static_cast<std::size_t>(
                          w.index[static_cast<std::size_t>(i)])] +=
                        w.deltas[static_cast<std::size_t>(i)];
                }
            }
            reps.push_back(now_ms(t0));
        }
        std::sort(reps.begin(), reps.end());
        b.seq_ms = reps[2];
    } else {
        b.exact_i = w.initial_i;
        for (long long i = 0; i < n; ++i) {
            b.exact_i[static_cast<std::size_t>(w.index[static_cast<std::size_t>(i)])] +=
                work(i, work_scale);
        }
        std::vector<double> reps;
        for (int rep = 0; rep < 5; ++rep) {
            Data tmp = w.initial_i;
            const auto t0 = std::chrono::steady_clock::now();
            for (long long i = 0; i < n; ++i) {
                tmp[static_cast<std::size_t>(
                        w.index[static_cast<std::size_t>(i)])] +=
                    work(i, work_scale);
            }
            reps.push_back(now_ms(t0));
        }
        std::sort(reps.begin(), reps.end());
        b.seq_ms = reps[2];
    }
    return b;
}

bool closed_keys(const json& obj, std::initializer_list<const char*> allowed) {
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        bool ok = false;
        for (const char* k : allowed) ok = ok || it.key() == k;
        if (!ok) return false;
    }
    return true;
}

std::string slug(const std::string& why) {
    std::string s = why;
    for (char& c : s) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) c = '_';
    }
    if (s.size() > 80) s.resize(80);
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string contract_path = arg_value(argc, argv, "--contract");
    const std::string proposals_path = arg_value(argc, argv, "--proposals");
    const std::string out_path = arg_value(argc, argv, "--out");
    const std::string kind = arg_value(argc, argv, "--workload", "fp_uniform");
    const long long n = std::stoll(arg_value(argc, argv, "--n", "200000"));
    const long long span_arg = std::stoll(arg_value(argc, argv, "--span", "8192"));
    const std::uint64_t seed =
        std::stoull(arg_value(argc, argv, "--seed", "424242"));
    if (contract_path.empty() || proposals_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: agentic_harness --contract C --proposals P "
                     "--out O --workload KIND [--n N --span S --seed S]\n");
        return 2;
    }
    const bool is_dual = kind == "dual_fp";
    const bool is_fp = is_dual || kind.rfind("fp_", 0) == 0;
    Workload w = make_workload(kind, n, span_arg, seed);

    SemanticRequirements base_req;
    try {
        base_req = load_requirements(contract_path, 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "contract load failed: %s\n", e.what());
        return 2;
    }
    const Baseline base = compute_baseline(w, base_req.work_scale);

    std::ifstream pin(proposals_path);
    json proposals;
    try {
        pin >> proposals;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "proposals parse failed: %s\n", e.what());
        return 2;
    }
    if (!proposals.is_array()) {
        std::fprintf(stderr, "proposals must be a JSON array\n");
        return 2;
    }

    std::ofstream out(out_path);
    std::map<std::string, long long> verdict_counts;
    long long oracle_violations = 0;

    for (std::size_t pi = 0; pi < proposals.size(); ++pi) {
        const json& prop = proposals[pi];
        json verdict;
        verdict["workload"] = kind;
        verdict["proposal_index"] = pi;
        auto emit = [&](const std::string& v, const std::string& reason) {
            verdict["verdict"] = v;
            verdict["reason"] = reason;
            verdict_counts[v]++;
            out << verdict.dump() << "\n";
            out.flush();
        };
        try {
        // ---- Gate 1: schema ----
        std::string invalid;
        if (!prop.is_object()) invalid = "not_an_object";
        else if (!closed_keys(prop, {"proposal_version", "target",
                                     "transforms", "rationale"}))
            invalid = "unknown_top_level_key";
        else if (!prop.contains("proposal_version") ||
                 !prop["proposal_version"].is_number_integer() ||
                 prop["proposal_version"].get<int>() != 1)
            invalid = "bad_proposal_version";
        else if (!prop.contains("transforms") ||
                 !prop["transforms"].is_array() || prop["transforms"].empty())
            invalid = "bad_transforms";
        if (!invalid.empty()) {
            verdict["oracle_ok"] = false;
            emit("INVALID", invalid);
            continue;
        }
        SemanticRequirements req = base_req;
        std::string backend_pref = "cpu";
        std::string mode_hint = "auto";
        bool fuse = false;
        bool clamped = false;
        bool bad_param = false;
        for (const json& tr : prop["transforms"]) {
            if (!tr.is_object() || !tr.contains("kind") ||
                !tr["kind"].is_string()) {
                invalid = "transform_missing_kind";
                break;
            }
            const std::string tk = tr["kind"].get<std::string>();
            if (tk == "fp_plan") {
                if (!closed_keys(tr, {"kind", "rel_tol", "abs_ulps",
                                      "stream_budget",
                                      "deterministic_cross_device"})) {
                    invalid = "fp_plan_unknown_key";
                    break;
                }
                auto try_tol = [&](const char* key, double& dst) {
                    if (!tr.contains(key)) return;
                    if (!tr[key].is_number()) {
                        bad_param = true;
                        return;
                    }
                    double v = tr[key].get<double>();
                    if (!(v >= 0.0) || v > 0.1 || !std::isfinite(v)) {
                        bad_param = true;
                        return;
                    }
                    dst = v;
                };
                double rel = base_req.fp_error_tolerance_rel;
                double absu = base_req.fp_error_tolerance_abs_ulps;
                try_tol("rel_tol", rel);
                // abs_ulps range differs; validate separately.
                if (tr.contains("abs_ulps")) {
                    if (!tr["abs_ulps"].is_number()) {
                        bad_param = true;
                    }
                    double v = bad_param ? 0.0 : tr["abs_ulps"].get<double>();
                    if (!(v >= 0.0) || v > 1e6 || !std::isfinite(v)) {
                        bad_param = true;
                    } else {
                        absu = v;
                    }
                }
                if (bad_param) { invalid = "fp_plan_bad_value"; break; }
                if (base_req.fp_error_tolerance_rel > 0.0 &&
                    rel > base_req.fp_error_tolerance_rel) {
                    rel = base_req.fp_error_tolerance_rel;
                    clamped = true;
                }
                if (base_req.fp_error_tolerance_abs_ulps > 0.0 &&
                    absu > base_req.fp_error_tolerance_abs_ulps) {
                    absu = base_req.fp_error_tolerance_abs_ulps;
                    clamped = true;
                }
                req.fp_error_tolerance_rel = rel;
                req.fp_error_tolerance_abs_ulps = absu;
                if (tr.contains("stream_budget")) {
                    if (!tr["stream_budget"].is_boolean()) {
                        invalid = "fp_plan_bad_value";
                        break;
                    }
                    req.fp_error_stream_budget =
                        tr["stream_budget"].get<bool>();
                }
                if (tr.contains("deterministic_cross_device")) {
                    if (!tr["deterministic_cross_device"].is_boolean()) {
                        invalid = "fp_plan_bad_value";
                        break;
                    }
                    req.fp_deterministic_cross_device =
                        tr["deterministic_cross_device"].get<bool>();
                }
            } else if (tk == "parallelise") {
                if (!closed_keys(tr, {"kind", "mode"})) {
                    invalid = "parallelise_unknown_key";
                    break;
                }
                if (tr.contains("mode") && !tr["mode"].is_string()) {
                    invalid = "parallelise_bad_mode";
                    break;
                }
                mode_hint = tr.value("mode", std::string("auto"));
                if (mode_hint != "auto" && mode_hint != "cf" &&
                    mode_hint != "atomic" && mode_hint != "staged" &&
                    mode_hint != "sequential") {
                    invalid = "parallelise_bad_mode";
                    break;
                }
            } else if (tk == "backend") {
                if (!closed_keys(tr, {"kind", "prefer"})) {
                    invalid = "backend_unknown_key";
                    break;
                }
                if (tr.contains("prefer") && !tr["prefer"].is_string()) {
                    invalid = "backend_bad_value";
                    break;
                }
                backend_pref = tr.value("prefer", std::string("cpu"));
                if (backend_pref != "cpu" && backend_pref != "metal" &&
                    backend_pref != "nvptx") {
                    invalid = "backend_bad_value";
                    break;
                }
            } else if (tk == "fuse") {
                if (!closed_keys(tr, {"kind"})) {
                    invalid = "fuse_unknown_key";
                    break;
                }
                fuse = true;
            } else if (tk == "window") {
                if (!closed_keys(tr, {"kind", "size"})) {
                    invalid = "window_unknown_key";
                    break;
                }
                if (tr.contains("size") && !tr["size"].is_number_integer()) {
                    invalid = "window_bad_value";
                    break;
                }
                long long sz = tr.value("size", 0LL);
                if (sz < 1 || sz > (1 << 22)) {
                    invalid = "window_bad_value";
                    break;
                }
                req.window_size = static_cast<int>(sz);
            } else {
                invalid = "unknown_transform_kind";
                break;
            }
        }
        if (!invalid.empty()) {
            verdict["oracle_ok"] = false;
            emit("INVALID", invalid);
            continue;
        }
        verdict["clamped"] = clamped;
        verdict["backend"] = backend_pref;
        verdict["mode_hint"] = mode_hint;
        verdict["fuse"] = fuse;

        if (is_fp &&
            req.reduction_semantics !=
                SemanticRequirements::ReductionSemantics::
                    FloatingPointRelaxed) {
            // Dispatcher pattern: relaxed post-load (JSON parser
            // forbids relaxed+strict in one document). Must
            // precede the pipeline/executor.
            req.reduction_semantics =
                SemanticRequirements::ReductionSemantics::
                    FloatingPointRelaxed;
            req.numerical_mode = "relaxed";
        }

        const ObjectGenerations gens{1, 1};
        const CostModel model;
        const long long needed = w.span;
        Data dummy(static_cast<std::size_t>(needed), 0);
        const auto t_pipe0 = std::chrono::steady_clock::now();
        V5RunResult pipe = run_v5_pipeline(
            req, w.index.data(), w.index.size(), dummy.data(), dummy.size(),
            gens, model);
        const double pipeline_ms = now_ms(t_pipe0);
        verdict["pipeline_ms"] = pipeline_ms;
        verdict["windows"] = static_cast<long long>(pipe.certs.size());
        if (pipe.rejected_region) {
            verdict["oracle_ok"] = false;
            emit("REFUTED_RUNTIME", "region_rejected");
            continue;
        }
        if (mode_hint != "auto") {
            const ScheduleMode m =
                mode_hint == "cf" ? ScheduleMode::ConflictFreeParallel
                : mode_hint == "atomic" ? ScheduleMode::AtomicParallel
                : mode_hint == "staged" ? ScheduleMode::NearMemoryStaged
                                        : ScheduleMode::Sequential;
            for (auto& s : pipe.schedules) s.mode = m;
        }

        if (is_dual) {
            // Phase 3 fusion: two FP outputs share one index
            // stream. Fused proposals share ONE pipeline pass
            // (evidence/validation/scheduling) across both
            // outputs; unfused proposals pay two pipelines.
            // Per-output bounds are still simulated and certified
            // separately by the executor preflight.
            std::unique_ptr<FloatExecutionBackend> backend;
            std::string why;
            if (backend_pref == "cpu") {
                backend = make_cpu_fp_backend();
            } else if (backend_pref == "metal") {
                backend = make_metal_fp_backend(why);
            } else {
                backend = std::getenv("SL_NVPTX_FP_RESIDENT")
                      ? make_nvptx_fp_resident_backend(why)
                      : make_nvptx_fp_backend(why);
            }
            if (!backend) {
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME",
                     "backend_unavailable:" + slug(why));
                continue;
            }
            const bool fp64_ok_d = backend->supports_fp64_accum() &&
                                   !req.fp_deterministic_cross_device;
            const bool p4_ok_d = backend->supports_fp_partial4() &&
                                 !req.fp_deterministic_cross_device;
            const bool tree_ok_d = backend->supports_fp_tree();
            const bool certified_d = req.fp_error_tolerance_rel > 0.0 ||
                                     req.fp_error_tolerance_abs_ulps > 0.0;
            if (!certified_d) {
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME",
                     "legacy_tree_ignores_caller_deltas");
                continue;
            }
            std::vector<Certificate> certs_b;
            std::vector<ScheduleDecision> schedules_b = pipe.schedules;
            double pipeline_total_ms = pipeline_ms;
            if (fuse) {
                for (std::size_t i = 0; i < pipe.certs.size(); ++i) {
                    certs_b.push_back(evaluate_window(
                        req, w.index.data(), w.index.size(),
                        static_cast<std::size_t>(needed), static_cast<int>(i),
                        pipe.certs[i].window_begin, pipe.certs[i].window_end,
                        gens));
                }
            } else {
                const auto tp0 = std::chrono::steady_clock::now();
                V5RunResult pipe_b = run_v5_pipeline(
                    req, w.index.data(), w.index.size(), dummy.data(),
                    dummy.size(), gens, model);
                pipeline_total_ms += now_ms(tp0);
                if (pipe_b.rejected_region) {
                    verdict["oracle_ok"] = false;
                    emit("REFUTED_RUNTIME", "region_rejected_b");
                    continue;
                }
                certs_b = pipe_b.certs;
                schedules_b = pipe_b.schedules;
                if (mode_hint != "auto") {
                    const ScheduleMode m =
                        mode_hint == "cf"
                            ? ScheduleMode::ConflictFreeParallel
                        : mode_hint == "atomic" ? ScheduleMode::AtomicParallel
                        : mode_hint == "staged"
                            ? ScheduleMode::NearMemoryStaged
                            : ScheduleMode::Sequential;
                    for (auto& s : schedules_b) s.mode = m;
                }
            }
            auto simulate = [&](const std::vector<float>& deltas_ref,
                                const std::vector<float>& init,
                                const std::vector<Certificate>& certs,
                                std::vector<double>& bound_sum,
                                std::vector<double>& credits,
                                std::string& fail_tok) {
                std::vector<float> sim = init;
                for (const auto& c : certs) {
                    FpSegmentPlan plan;
                    std::string pw;
                    if (!build_fp_segment_plan(
                            req, w.index, &deltas_ref, sim, c.window_begin,
                            c.window_end, fp64_ok_d, plan, pw, p4_ok_d,
                            tree_ok_d,
                            req.fp_error_stream_budget ? &credits : nullptr)) {
                        fail_tok = slug(pw);
                        return false;
                    }
                    for (std::size_t s = 0; s < plan.seg_dest.size(); ++s) {
                        bound_sum[static_cast<std::size_t>(plan.seg_dest[s])] +=
                            plan.seg_bound_abs[s];
                    }
                    std::string sw;
                    if (!fp_apply_segment_plan(plan, &deltas_ref,
                                               c.window_begin, sim.data(),
                                               req.work_scale, sw)) {
                        fail_tok = "apply:" + slug(sw);
                        return false;
                    }
                }
                return true;
            };
            std::vector<double> bound_a(static_cast<std::size_t>(needed), 0.0);
            std::vector<double> bound_b(static_cast<std::size_t>(needed), 0.0);
            std::vector<double> cred_a(static_cast<std::size_t>(needed), 0.0);
            std::vector<double> cred_b(static_cast<std::size_t>(needed), 0.0);
            std::string fail_tok;
            if (!simulate(w.deltas, w.initial_f, pipe.certs, bound_a, cred_a,
                          fail_tok) ||
                !simulate(w.deltas2, w.initial_f2, certs_b, bound_b, cred_b,
                          fail_tok)) {
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME", "plan:" + fail_tok);
                continue;
            }
            std::vector<float> A = w.initial_f, B = w.initial_f2;
            bool started_a = false, started_b = false;
            bool ok_a = false, ok_b = false;
            double ms_exec = 0.0;
            {
                std::vector<double> reps;
                for (int rep = 0; rep < 5; ++rep) {
                    A = w.initial_f;
                    B = w.initial_f2;
                    LeaseManager leases_a, leases_b;
                    started_a = started_b = false;
                    std::vector<double> exec_ca(
                        static_cast<std::size_t>(needed), 0.0);
                    std::vector<double> exec_cb(
                        static_cast<std::size_t>(needed), 0.0);
                    const auto t0 = std::chrono::steady_clock::now();
                    ok_a = execute_region_fp(
                               req, w.index, A, pipe.certs, pipe.schedules,
                               leases_a, gens, started_a, backend.get(),
                               true, &w.deltas,
                               req.fp_error_stream_budget ? &exec_ca
                                                          : nullptr) &&
                           started_a;
                    ok_b =
                        ok_a && execute_region_fp(
                                    req, w.index, B, certs_b, schedules_b,
                                    leases_b, gens, started_b, backend.get(),
                                    true, &w.deltas2,
                                    req.fp_error_stream_budget ? &exec_cb
                                                               : nullptr) &&
                        started_b;
                    reps.push_back(now_ms(t0));
                    if (!ok_a || !ok_b) break;
                }
                std::sort(reps.begin(), reps.end());
                if (!reps.empty()) ms_exec = reps[reps.size() / 2];
            }
            const double total_ms = pipeline_total_ms + ms_exec;
            verdict["ms"] = total_ms;
            verdict["pipeline_ms_total"] = pipeline_total_ms;
            verdict["seq_ms"] = base.seq_ms;
            verdict["speedup"] = total_ms > 0 ? base.seq_ms / total_ms : 0.0;
            if (!ok_a || !ok_b || !started_a || !started_b) {
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME", "executor_failed");
                continue;
            }
            long long bad = 0;
            for (long long d = 0; d < needed; ++d) {
                const std::size_t dd = static_cast<std::size_t>(d);
                const double ea =
                    std::fabs(static_cast<double>(A[dd]) - base.exact_f[dd]);
                const double eb = std::fabs(static_cast<double>(B[dd]) -
                                            base.exact_f2[dd]);
                if (!(ea <= bound_a[dd] * (1.0 + 1e-9) + 1e-300)) ++bad;
                if (!(eb <= bound_b[dd] * (1.0 + 1e-9) + 1e-300)) ++bad;
            }
            verdict["oracle_ok"] = bad == 0;
            if (bad != 0) {
                oracle_violations += bad;
                emit("ORACLE_VIOLATION", std::to_string(bad) + "_dests");
                continue;
            }
            const bool profitable = base.seq_ms / total_ms >= 0.95;
            verdict["profitable"] = profitable;
            emit("ACCEPTED", profitable ? "ok" : "legal_unprofitable");
            continue;
        }

        if (is_fp) {
            std::unique_ptr<FloatExecutionBackend> backend;
            std::string why;
            if (backend_pref == "cpu") {
                backend = make_cpu_fp_backend();
            } else if (backend_pref == "metal") {
                backend = make_metal_fp_backend(why);
            } else {
                backend = std::getenv("SL_NVPTX_FP_RESIDENT")
                      ? make_nvptx_fp_resident_backend(why)
                      : make_nvptx_fp_backend(why);
            }
            if (!backend) {
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME",
                     "backend_unavailable:" + slug(why));
                continue;
            }
            const bool fp64_ok = backend->supports_fp64_accum() &&
                                 !req.fp_deterministic_cross_device;
            const bool p4_ok = backend->supports_fp_partial4() &&
                               !req.fp_deterministic_cross_device;
            const bool tree_ok = backend->supports_fp_tree();
            // Simulated pre-plans (mirror the executor's fixed
            // preflight): plan each window against the evolved
            // scratch state and apply it, accumulating sound
            // per-destination bounds. Legacy (tol==0) goes through
            // the planner's Tree mirror so the same sound bound
            // accumulation applies.
            std::vector<double> credits(
                static_cast<std::size_t>(needed), 0.0);
            std::vector<double> bound_sum(
                static_cast<std::size_t>(needed), 0.0);
            std::string plan_fail;
            const bool certified = req.fp_error_tolerance_rel > 0.0 ||
                                   req.fp_error_tolerance_abs_ulps > 0.0;
            if (!certified) {
                // Legacy tree kernels recompute work() deltas and
                // ignore caller deltas (executor fails closed);
                // array-delta workloads need an fp_plan proposal.
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME",
                     "legacy_tree_ignores_caller_deltas");
                continue;
            }
            {
                SemanticRequirements plan_req = req;
                if (!certified) {
                    plan_req.fp_error_stream_budget = false;
                }
                std::vector<float> simA = w.initial_f;
                for (const auto& c : pipe.certs) {
                    FpSegmentPlan plan;
                    std::string pwhy;
                    if (!build_fp_segment_plan(
                            plan_req, w.index, &w.deltas, simA,
                            c.window_begin, c.window_end, fp64_ok, plan,
                            pwhy, p4_ok, tree_ok,
                            (certified && req.fp_error_stream_budget)
                                ? &credits
                                : nullptr)) {
                        plan_fail = slug(pwhy);
                        break;
                    }
                    for (std::size_t s = 0; s < plan.seg_dest.size(); ++s) {
                        bound_sum[static_cast<std::size_t>(plan.seg_dest[s])] +=
                            plan.seg_bound_abs[s];
                    }
                    std::string swhy;
                    if (!fp_apply_segment_plan(plan, &w.deltas,
                                               c.window_begin, simA.data(),
                                               req.work_scale, swhy)) {
                        plan_fail = "apply:" + slug(swhy);
                        break;
                    }
                }
            }
            if (!plan_fail.empty()) {
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME", "plan:" + plan_fail);
                continue;
            }
            std::vector<float> A = w.initial_f;
            bool started = false;
            bool ok = true;
            double ms = 0.0;
            {
                std::vector<double> reps;
                for (int rep = 0; rep < 5; ++rep) {
                    A = w.initial_f;
                    LeaseManager leases;
                    started = false;
                    std::vector<double> exec_credits(
                        static_cast<std::size_t>(needed), 0.0);
                    const auto t0 = std::chrono::steady_clock::now();
                    ok = execute_region_fp(
                               req, w.index, A, pipe.certs, pipe.schedules,
                               leases, gens, started, backend.get(), true,
                               &w.deltas,
                               req.fp_error_stream_budget ? &exec_credits
                                                          : nullptr) &&
                         started;
                    reps.push_back(now_ms(t0));
                    if (!ok) break;
                }
                std::sort(reps.begin(), reps.end());
                if (!reps.empty()) ms = reps[reps.size() / 2];
            }
            verdict["ms"] = ms;
            verdict["seq_ms"] = base.seq_ms;
            verdict["speedup"] = ms > 0 ? base.seq_ms / ms : 0.0;
            if (!ok || !started) {
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME", "executor_failed");
                continue;
            }
            // Oracle: actual error vs the accumulated sound
            // per-window bounds from the simulated pre-plans.
            long long bad = 0;
            for (long long d = 0; d < needed; ++d) {
                const std::size_t dd = static_cast<std::size_t>(d);
                const double err = std::fabs(
                    static_cast<double>(A[dd]) - base.exact_f[dd]);
                if (!(err <= bound_sum[dd] * (1.0 + 1e-9) + 1e-300)) ++bad;
            }
            verdict["oracle_ok"] = bad == 0;
            if (bad != 0) {
                oracle_violations += bad;
                emit("ORACLE_VIOLATION", std::to_string(bad) + "_dests");
                continue;
            }
            const bool profitable = base.seq_ms / ms >= 0.95;
            verdict["profitable"] = profitable;
            emit("ACCEPTED", profitable ? "ok" : "legal_unprofitable");
        } else {
            // Integer path (execute_region_v5).
            std::unique_ptr<ExecutionBackend> nvptx_backend;
            ExecutionBackendSet backends;
            const ExecutionBackendSet* backends_ptr = nullptr;
            if (backend_pref == "nvptx") {
                std::string why;
                nvptx_backend = make_nvptx_backend(why);
                if (!nvptx_backend) {
                    verdict["oracle_ok"] = false;
                    emit("REFUTED_RUNTIME",
                         "backend_unavailable:" + slug(why));
                    continue;
                }
                backends.conflict_free = nvptx_backend.get();
                backends.atomic = nvptx_backend.get();
                backends.accelerator_kind = AcceleratorKind::Nvptx;
                backends_ptr = &backends;
            } else if (backend_pref == "metal") {
                std::string why;
                nvptx_backend = make_metal_backend(why);
                if (!nvptx_backend) {
                    verdict["oracle_ok"] = false;
                    emit("REFUTED_RUNTIME",
                         "backend_unavailable:" + slug(why));
                    continue;
                }
                backends.conflict_free = nvptx_backend.get();
                backends.atomic = nvptx_backend.get();
                backends_ptr = &backends;
            }
            Data A = w.initial_i;
            bool started = false;
            double ms = 0.0;
            {
                std::vector<double> reps;
                for (int rep = 0; rep < 5; ++rep) {
                    A = w.initial_i;
                    started = false;
                    // Integer executor consumes pipeline-issued
                    // leases (a fresh LeaseManager has none issued
                    // -> fail-closed); copy per rep (pic pattern).
                    LeaseManager leases_rep = pipe.leases;
                    const auto t0 = std::chrono::steady_clock::now();
                    execute_region_v5(req, w.index.data(), w.index.size(),
                                      A.data(), A.size(), pipe.certs,
                                      pipe.schedules, leases_rep, gens,
                                      started, nullptr, nullptr, true,
                                      backends_ptr, nullptr);
                    reps.push_back(now_ms(t0));
                    if (!started) break;
                }
                std::sort(reps.begin(), reps.end());
                if (!reps.empty()) ms = reps[reps.size() / 2];
            }
            verdict["ms"] = ms;
            verdict["seq_ms"] = base.seq_ms;
            verdict["speedup"] = ms > 0 ? base.seq_ms / ms : 0.0;
            if (!started) {
                verdict["oracle_ok"] = false;
                emit("REFUTED_RUNTIME", "executor_not_started");
                continue;
            }
            const bool exact_ok = (A == base.exact_i);
            verdict["oracle_ok"] = exact_ok;
            if (!exact_ok) {
                oracle_violations += 1;
                emit("ORACLE_VIOLATION", "int_mismatch");
                continue;
            }
            const bool profitable = base.seq_ms / ms >= 0.95;
            verdict["profitable"] = profitable;
            emit("ACCEPTED", profitable ? "ok" : "legal_unprofitable");
        }
        } catch (const std::exception& e) {
            verdict["oracle_ok"] = false;
            emit("INVALID", std::string("exception:") + slug(e.what()));
        }
    }

    std::printf("workload=%s proposals=%zu oracle_violations=%lld\n",
                kind.c_str(), proposals.size(), oracle_violations);
    for (const auto& [v, c] : verdict_counts) {
        std::printf("  %s: %lld\n", v.c_str(), c);
    }
    return oracle_violations > 0 ? 1 : 0;
}
