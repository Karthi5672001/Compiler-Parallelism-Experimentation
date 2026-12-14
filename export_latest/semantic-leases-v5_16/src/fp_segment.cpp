// Plan D (SEG-CERT) Phase 1: segment plan + error-bound selection.
//
// Builds, in ONE sort, the per-destination segments of a window
// together with per-segment statistics (n, scale S, compensated
// fp64 exact estimate) and chooses, per segment, the cheapest
// mode whose proven bound meets the contract tolerance:
//
//   allowed_abs = rel_tol * |exact| + abs_ulps * u32 * S
//
// Bounds (standard model, docs/THEORY_B_D.md Part II):
//   Sequential : gamma_n(u32) * S
//   Tree       : gamma_{ceil(log2 n)+1}(u32) * S
//   Partial4   : gamma_{ceil(n/4)+2}(u32) * S
//   Neumaier   : [gamma_2(u32) + n*u32^2/(1-n*u32)] * S * 2 (safety;
//                published FPAN bounds have been wrong before -
//                Ogita-Rump-Oishi form + factor 2, empirically
//                validated by the randomized harness)
//   Fp64Accum  : u32*|exact| + gamma_n(u64) * S
// plus the estimator error gamma_n(u64)*S added to every claim
// (the exact value is itself estimated in compensated fp64).
//
// Ladder (measured CPU costs, INTEGRATION_PLANS Sec.0.4):
// Partial4 -> Fp64Accum -> Neumaier. Fp64Accum is filtered out
// when the backend cannot accumulate in fp64 (Metal/MSL has no
// double type - verified compile error). Fail-closed: any
// segment no mode can certify, any non-finite operand, or any
// out-of-range destination rejects the whole plan.

#include "semantic_leases.hpp"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

namespace {

constexpr double kU32 = 0x1p-24;   // 2^-24
constexpr double kU64 = 0x1p-53;   // 2^-53
constexpr double kNeumaierSafety = 2.0;

double gamma_bound(long long k, double u) {
    if (k <= 0) return 0.0;
    const double ku = static_cast<double>(k) * u;
    if (!(ku < 1.0)) return std::numeric_limits<double>::infinity();
    return ku / (1.0 - ku);
}

long long ceil_log2(long long n) {
    long long p = 0;
    long long v = 1;
    while (v < n) { v <<= 1; ++p; }
    return p;
}

}  // namespace

double fp_mode_bound(FpMode mode, long long n, double S, double exact_abs,
                     bool fp64_supported) {
    if (!std::isfinite(S) || !std::isfinite(exact_abs) || S < 0.0 ||
        exact_abs < 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    switch (mode) {
        case FpMode::Sequential:
            return gamma_bound(n, kU32) * S;
        case FpMode::Tree:
            return gamma_bound(ceil_log2(std::max<long long>(n, 1)) + 1,
                               kU32) * S;
        case FpMode::Partial4:
            return gamma_bound((n + 3) / 4 + 2, kU32) * S;
        case FpMode::Neumaier: {
            if (!(static_cast<double>(n) * kU32 < 1.0))
                return std::numeric_limits<double>::infinity();
            const double nu2 = static_cast<double>(n) * kU32 * kU32 /
                               (1.0 - static_cast<double>(n) * kU32);
            return (gamma_bound(2, kU32) + nu2) * S * kNeumaierSafety;
        }
        case FpMode::Fp64Accum:
            if (!fp64_supported)
                return std::numeric_limits<double>::infinity();
            return kU32 * exact_abs + gamma_bound(n, kU64) * S;
    }
    return std::numeric_limits<double>::infinity();
}


// F2 plan cache: memoise build_fp_segment_plan results keyed by
// every input the plan depends on (contract hash, window, index
// witness digest, delta digest, initial-values digest over the
// touched destinations, tolerances, work scale, backend mode
// flags). Digests make stale reuse impossible: identical key ==>
// identical inputs ==> identical plan. Validation still runs per
// call in execute_region_fp (validate_fp_certification rebuilds
// through this same cache and compares). Disable with
// SL_FP_PLAN_CACHE=0. Bounded FIFO (64 entries).
struct PlanCache {
    std::mutex mu;
    std::map<std::string, FpSegmentPlan> map;
    std::deque<std::string> order;
};

PlanCache& plan_cache() {
    static PlanCache c;
    return c;
}

bool plan_cache_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SL_FP_PLAN_CACHE");
        return !(v && v[0] && std::strcmp(v, "0") != 0);
    }();
    return on;
}

std::uint64_t fnv_bytes(std::uint64_t h, const void* ptr, std::size_t len) {
    const unsigned char* b = static_cast<const unsigned char*>(ptr);
    for (std::size_t i = 0; i < len; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex64_of(std::uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx",
                  static_cast<unsigned long long>(v));
    return buf;
}

std::string fp_plan_cache_key(const SemanticRequirements& req,
                              const std::vector<int>& index,
                              const std::vector<float>* deltas,
                              const std::vector<float>& initial,
                              long long begin, long long end,
                              bool fp64_supported, bool partial4_supported,
                              bool tree_supported, bool& usable,
                              FpDigestMemo* memo) {
    usable = true;
    // Witness/delta digests depend only on the index/delta buffers,
    // which are immutable during one execute_region_fp call, so a
    // caller-owned memo can reuse them across the preflight build
    // and the validation rebuild of the same window. A pointer
    // change invalidates the memo; mutation of a buffer in place
    // under a live memo is a caller contract violation.
    // The initial-values digest additionally depends on which
    // destinations the index touches and on the initial contents,
    // so it is memoised only within one (initial buffer, index
    // buffer, initial_version) triple; the executor bumps the
    // version after each simulated window application.
    if (memo) {
        const int* idx_ptr = index.data();
        const float* delta_ptr = deltas ? deltas->data() : nullptr;
        const float* initial_ptr = initial.data();
        if (memo->idx_ptr != idx_ptr || memo->delta_ptr != delta_ptr) {
            memo->witness_by_range.clear();
            memo->delta_by_range.clear();
            memo->initial_by_range.clear();
            memo->idx_ptr = idx_ptr;
            memo->delta_ptr = delta_ptr;
            memo->initial_ptr = initial_ptr;
            memo->initial_map_version = memo->initial_version;
        }
        if (memo->initial_ptr != initial_ptr ||
            memo->initial_map_version != memo->initial_version) {
            memo->initial_by_range.clear();
            memo->initial_ptr = initial_ptr;
            memo->initial_map_version = memo->initial_version;
        }
    }
    std::string witness_hex;
    if (memo) {
        auto it = memo->witness_by_range.find({begin, end});
        if (it != memo->witness_by_range.end()) witness_hex = it->second;
    }
    if (witness_hex.empty()) {
        witness_hex = witness_digest(index.data(), begin, end);
        if (memo) memo->witness_by_range[{begin, end}] = witness_hex;
    }
    std::string delta_hex;
    if (memo && deltas) {
        auto it = memo->delta_by_range.find({begin, end});
        if (it != memo->delta_by_range.end()) delta_hex = it->second;
    }
    if (delta_hex.empty()) {
        std::uint64_t dh = 1469598103934665603ULL;
        if (deltas) {
            for (long long i = begin; i < end; ++i) {
                std::uint32_t bits = 0;
                const float d = (*deltas)[static_cast<std::size_t>(i)];
                std::memcpy(&bits, &d, sizeof(bits));
                dh = fnv_bytes(dh, &bits, sizeof(bits));
            }
        } else {
            dh = fnv_bytes(dh, "work", 4);
        }
        delta_hex = hex64_of(dh);
        if (memo && deltas) memo->delta_by_range[{begin, end}] = delta_hex;
    }
    std::string initial_hex;
    if (memo) {
        auto it = memo->initial_by_range.find({begin, end});
        if (it != memo->initial_by_range.end()) initial_hex = it->second;
    }
    if (initial_hex.empty()) {
        std::uint64_t ih = 1469598103934665603ULL;
        for (long long i = begin; i < end; ++i) {
            const long long dest = index[static_cast<std::size_t>(i)];
            if (dest < 0 ||
                dest >= static_cast<long long>(initial.size())) {
                usable = false;
                return "";
            }
            std::uint32_t bits = 0;
            const float v = initial[static_cast<std::size_t>(dest)];
            std::memcpy(&bits, &v, sizeof(bits));
            ih = fnv_bytes(ih, &bits, sizeof(bits));
        }
        initial_hex = hex64_of(ih);
        if (memo) memo->initial_by_range[{begin, end}] = initial_hex;
    }
    auto tol_bits = [](double x) {
        std::uint64_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return u;
    };
    std::string key = req.requirements_hash;
    key += "|" + std::to_string(begin) + ":" + std::to_string(end);
    key += "|" + witness_hex;
    key += "|" + delta_hex + "|" + initial_hex;
    key += "|" + hex64_of(tol_bits(req.fp_error_tolerance_rel));
    key += "|" + hex64_of(tol_bits(req.fp_error_tolerance_abs_ulps));
    key += "|" + std::to_string(req.work_scale);
    key += fp64_supported ? "|6" : "|0";
    key += partial4_supported ? "|p" : "|-";
    key += tree_supported ? "|t" : "|-";
    return key;
}

bool build_fp_segment_plan(const SemanticRequirements& req,
                           const std::vector<int>& index,
                           const std::vector<float>* deltas,
                           const std::vector<float>& initial,
                           long long begin, long long end,
                           bool fp64_supported,
                           FpSegmentPlan& plan, std::string& why,
                           bool partial4_supported, bool tree_supported,
                           std::vector<double>* budget_credits,
                           bool* cache_hit_out,
                           FpDigestMemo* digest_memo) {
    if (cache_hit_out) *cache_hit_out = false;
    plan = FpSegmentPlan{};
    why.clear();
    if (begin < 0 || end < begin ||
        end > static_cast<long long>(index.size())) {
        why = "FP segment window outside index stream";
        return false;
    }
    if (deltas && deltas->size() != index.size()) {
        why = "FP delta array size does not match index stream";
        return false;
    }
    const double rel_tol = req.fp_error_tolerance_rel;
    const double abs_ulps = req.fp_error_tolerance_abs_ulps;
    if (!std::isfinite(rel_tol) || rel_tol < 0.0 ||
        !std::isfinite(abs_ulps) || abs_ulps < 0.0) {
        why = "FP error tolerances must be finite and >= 0";
        return false;
    }
    const bool legacy = (rel_tol == 0.0 && abs_ulps == 0.0);
    // Stream budget (opt-in): unused tolerance carries over as
    // PER-DESTINATION credit. Invariant per segment:
    // bound(dest) <= allowed(dest) + pool(dest),
    // pool(dest) += allowed(dest) - bound(dest) (>= 0 preserved),
    // so per destination over any window sequence
    // sum(bounds) <= sum(allowed) + credit_in(dest). Credit
    // never crosses destinations: each element's cumulative
    // error stays within its cumulative allowance.
    const bool use_pool =
        budget_credits != nullptr && req.fp_error_stream_budget && !legacy;
    std::vector<double> pool;
    if (use_pool) {
        if (budget_credits->size() != initial.size()) {
            why = "FP stream budget credit vector must match the "
                  "destination count";
            return false;
        }
        pool = *budget_credits;
        for (double c : pool) {
            if (!std::isfinite(c) || c < 0.0) {
                why = "FP stream budget credit must be finite and >= 0";
                return false;
            }
        }
    }

    // F2 cache lookup (after cheap validation): identical key ==
    // identical inputs, so the memoised plan is exact.
    std::string cache_key;
    bool use_cache = false;
    if (plan_cache_enabled() && !use_pool) {
        bool usable = false;
        cache_key = fp_plan_cache_key(req, index, deltas, initial, begin,
                                      end, fp64_supported, partial4_supported,
                                      tree_supported, usable, digest_memo);
        use_cache = usable;
    }
    if (use_cache) {
        PlanCache& cache = plan_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        auto hit = cache.map.find(cache_key);
        if (hit != cache.map.end()) {
            plan = hit->second;
            if (cache_hit_out) *cache_hit_out = true;
            return true;
        }
    }

    // Materialise window deltas (legacy: work() * 2^-10).
    const long long count = end - begin;
    std::vector<float> window_deltas(static_cast<std::size_t>(count));
    for (long long i = begin; i < end; ++i) {
        const float d = deltas
            ? (*deltas)[static_cast<std::size_t>(i)]
            : static_cast<float>(work(i, req.work_scale)) * 0.0009765625f;
        if (!std::isfinite(d)) {
            why = "non-finite FP delta in window";
            return false;
        }
        window_deltas[static_cast<std::size_t>(i - begin)] = d;
    }

    // One sort: (destination, iteration-offset) pairs.
    std::vector<std::pair<int, std::uint32_t>> pairs;
    pairs.reserve(static_cast<std::size_t>(count));
    for (long long i = begin; i < end; ++i) {
        const int dest = index[static_cast<std::size_t>(i)];
        if (dest < 0 ||
            dest >= static_cast<long long>(initial.size())) {
            why = "FP destination outside initial output";
            return false;
        }
        if (!std::isfinite(initial[static_cast<std::size_t>(dest)])) {
            why = "non-finite FP initial value";
            return false;
        }
        pairs.emplace_back(dest,
                           static_cast<std::uint32_t>(i - begin));
    }
    std::sort(pairs.begin(), pairs.end());

    // Ladder by measured CPU cost: Partial4 < Fp64Accum < Tree <
    // Neumaier. Tree rung added in completion pass: its log-depth
    // bound certifies long benign segments Partial4 cannot.
    FpMode ladder_buf[4];
    int ladder_n = 0;
    if (partial4_supported) ladder_buf[ladder_n++] = FpMode::Partial4;
    if (fp64_supported) ladder_buf[ladder_n++] = FpMode::Fp64Accum;
    if (tree_supported) ladder_buf[ladder_n++] = FpMode::Tree;
    ladder_buf[ladder_n++] = FpMode::Neumaier;
    const FpMode* ladder = ladder_buf;
    for (std::size_t start = 0; start < pairs.size();) {
        std::size_t seg_end = start + 1;
        const int dest = pairs[start].first;
        while (seg_end < pairs.size() && pairs[seg_end].first == dest)
            ++seg_end;
        const long long n = static_cast<long long>(seg_end - start);

        plan.seg_starts.push_back(
            static_cast<std::uint32_t>(plan.order.size()));
        double S = std::fabs(
            static_cast<double>(initial[static_cast<std::size_t>(dest)]));
        double acc_scale[4] = {0.0, 0.0, 0.0, 0.0};
        long long acc_len[4] = {0, 0, 0, 0};
        // Compensated (Neumaier) fp64 exact estimate.
        double sum = static_cast<double>(
            initial[static_cast<std::size_t>(dest)]);
        double comp = 0.0;
        for (std::size_t k = start; k < seg_end; ++k) {
            plan.order.push_back(pairs[k].second);
            const double d = static_cast<double>(
                window_deltas[pairs[k].second]);
            S += std::fabs(d);
            {
                const std::size_t pos =
                    static_cast<std::size_t>(k - start) & 3u;
                acc_scale[pos] += std::fabs(d);
                ++acc_len[pos];
            }
            const double t = sum + d;
            if (std::fabs(sum) >= std::fabs(d))
                comp += (sum - t) + d;
            else
                comp += (d - t) + sum;
            sum = t;
        }
        const double exact_est = sum + comp;
        if (!std::isfinite(S) || !std::isfinite(exact_est)) {
            why = "FP segment scale/exact estimate overflowed";
            return false;
        }
        const double exact_abs = std::fabs(exact_est);
        const double est_err = gamma_bound(n, kU64) * S;

        FpMode chosen = FpMode::Tree;
        double chosen_bound = 0.0;
        if (legacy) {
            chosen_bound = fp_mode_bound(FpMode::Tree, n, S, exact_abs,
                                         fp64_supported) + est_err;
        } else {
            const double allowed =
                rel_tol * exact_abs + abs_ulps * kU32 * S;
            const double limit =
                allowed + (use_pool ? pool[static_cast<std::size_t>(dest)]
                                    : 0.0);
            bool found = false;
            for (int li = 0; li < ladder_n; ++li) {
                const FpMode mode = ladder[li];
                double b = fp_mode_bound(mode, n, S, exact_abs,
                                         fp64_supported) + est_err;
                if (mode == FpMode::Partial4) {
                    // Tightened bound: per-accumulator gamma terms
                    // (+2 levels for combine+finish) instead of the
                    // global-scale bound. <= generic bound since
                    // len_a <= ceil(n/4) and sum(S_a) <= S.
                    double tight = gamma_bound(2, kU32) * S;
                    for (int ai = 0; ai < 4; ++ai)
                        tight += gamma_bound(acc_len[ai] + 2, kU32) *
                                 acc_scale[ai];
                    b = tight + est_err;
                }
                if (b <= limit) {
                    chosen = mode;
                    chosen_bound = b;
                    found = true;
                    break;
                }
            }
            if (!found) {
                why = use_pool
                          ? "FP stream budget exhausted for destination " +
                                std::to_string(dest)
                          : "no FP mode meets contract bound for destination " +
                                std::to_string(dest);
                return false;
            }
            if (use_pool)
                pool[static_cast<std::size_t>(dest)] +=
                    allowed - chosen_bound;
        }

        plan.seg_dest.push_back(dest);
        plan.seg_mode.push_back(chosen);
        plan.seg_scale.push_back(S);
        plan.seg_bound_abs.push_back(chosen_bound);
        plan.seg_exact_abs.push_back(exact_abs);
        plan.max_segment =
            std::max(plan.max_segment, static_cast<std::uint32_t>(n));
        if (chosen != FpMode::Partial4 && !legacy)
            plan.promoted_iterations += n;
        start = seg_end;
    }
    plan.seg_starts.push_back(static_cast<std::uint32_t>(plan.order.size()));
    plan.segment_count = static_cast<long long>(plan.seg_dest.size());
    plan.certified = !legacy;
    if (use_pool) *budget_credits = pool;
    if (use_cache) {
        PlanCache& cache = plan_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        if (cache.map.find(cache_key) == cache.map.end()) {
            if (cache.map.size() >= 64) {
                cache.map.erase(cache.order.front());
                cache.order.pop_front();
            }
            cache.map.emplace(cache_key, plan);
            cache.order.push_back(cache_key);
        }
    }
    return true;
}

// CPU plan application (reference semantics; moved from
// backends.cpp so the executor preflight can simulate execution
// on a scratch copy - see execute_region_fp).
bool fp_apply_segment_plan(const FpSegmentPlan& plan,
                           const std::vector<float>* deltas, long long begin,
                           float* A, int work_scale, std::string& why) {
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

std::string fp_mode_summary_of(const FpSegmentPlan& plan) {
    long long counts[5] = {0, 0, 0, 0, 0};
    for (FpMode m : plan.seg_mode) {
        switch (m) {
            case FpMode::Sequential: ++counts[0]; break;
            case FpMode::Tree: ++counts[1]; break;
            case FpMode::Partial4: ++counts[2]; break;
            case FpMode::Neumaier: ++counts[3]; break;
            case FpMode::Fp64Accum: ++counts[4]; break;
        }
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "S=%lld,T=%lld,P4=%lld,N=%lld,F64=%lld",
                  counts[0], counts[1], counts[2], counts[3], counts[4]);
    return buf;
}

bool validate_fp_certification(const Certificate& cert,
                               const SemanticRequirements& req,
                               const std::vector<int>& index,
                               const std::vector<float>* deltas,
                               const std::vector<float>& initial,
                               long long begin, long long end,
                               bool fp64_supported,
                               const FpSegmentPlan& plan,
                               std::string& why,
                               bool partial4_supported, bool tree_supported,
                               const std::vector<double>* budget_credits_in,
                                FpDigestMemo* digest_memo) {
    FpSegmentPlan rebuilt;
    std::string bwhy;
    std::vector<double> rebuild_credits =
        budget_credits_in ? *budget_credits_in : std::vector<double>{};
    if (!build_fp_segment_plan(req, index, deltas, initial, begin, end,
                               fp64_supported, rebuilt, bwhy,
                               partial4_supported, tree_supported,
                               &rebuild_credits, nullptr, digest_memo)) {
        why = "FP plan does not rebuild: " + bwhy;
        return false;
    }
    if (!cert.fp_certified || !rebuilt.certified) {
        why = "FP certification flag mismatch";
        return false;
    }
    double max_bound = 0.0;
    for (double b : rebuilt.seg_bound_abs) max_bound = std::max(max_bound, b);
    if (cert.fp_segments != rebuilt.segment_count ||
        cert.fp_promoted_iterations != rebuilt.promoted_iterations ||
        cert.fp_max_bound_abs != max_bound ||
        cert.fp_mode_summary != fp_mode_summary_of(rebuilt) ||
        rebuilt.seg_mode != plan.seg_mode ||
        rebuilt.seg_bound_abs != plan.seg_bound_abs) {
        why = "FP certification fields do not match re-derived plan";
        return false;
    }
    return true;
}
