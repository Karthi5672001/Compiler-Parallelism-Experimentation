// Automation A0 dispatcher: leased execution with conventional
// fallback, for call sites that should not manage contracts,
// contexts, or copies themselves.
//
// Semantics (the automation contract):
//   * The caller's output buffer holds the *initial* values; the
//     dispatcher copies the live range into an internal buffer,
//     runs the leased pipeline there, and copies back ONLY on
//     success. Caller buffers are therefore untouched until commit.
//   * On ANY failure before commit (missing/malformed contract,
//     out-of-bounds or negative indices, rejected region, backend
//     or lease preflight failure, SEMANTIC_LEASES_DISABLE=1), the
//     fallback (the original loop) runs on the caller's buffers
//     and false is returned. With no fallback, false is returned
//     and the caller's buffers are left as they were.
//   * contract_path == nullptr loads regions from the binary's
//     embedded SEML records (read_embedded_requirements_records).
//   * Threading: stateless per call except shared backend pools;
//     follow the same one-caller-at-a-time discipline as the C ABI
//     context (concurrent dispatch on disjoint buffers is fine,
//     overlapping buffers are the caller's race, as in plain code).
//
// A1 (compiler outlining) will call these functions from generated
// code; the fallback there is the original loop body.

#include "semantic_leases.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {

bool dispatch_disabled() {
    const char* v = std::getenv("SEMANTIC_LEASES_DISABLE");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

bool run_fallback(const DispatchFallback* fallback) {
    if (fallback && fallback->fn) fallback->fn(fallback->ctx);
    return false;
}

// Load one region's requirements from a sidecar document or, when
// path is null, from the embedded SEML records (flattened in
// record order). Throws on any parse/lookup failure (caller maps
// to fallback).
SemanticRequirements load_dispatch_req(const char* contract_path,
                                       int region) {
    if (contract_path) {
        return load_requirements(contract_path, region);
    }
    const auto records = read_embedded_requirements_records();
    std::vector<SemanticRequirements> all;
    for (const auto& rec : records) {
        auto reqs = parse_regions(json::parse(rec));
        for (auto& r : reqs) all.push_back(std::move(r));
    }
    if (region < 0 || static_cast<std::size_t>(region) >= all.size()) {
        throw std::runtime_error("dispatcher: embedded region out of range");
    }
    return all[static_cast<std::size_t>(region)];
}

// Scan indices: returns needed output size (max+1), or -1 when any
// index is negative / exceeds capacity (caller falls back).
long long dispatch_needed(const int* index, std::size_t n,
                          std::size_t capacity) {
    long long mx = -1;
    for (std::size_t i = 0; i < n; ++i) {
        if (index[i] < 0) return -1;
        mx = std::max(mx, static_cast<long long>(index[i]));
    }
    if (mx + 1 > static_cast<long long>(capacity)) return -1;
    return mx + 1;
}

}  // namespace

bool sl_dispatch_region_int(const char* contract_path, int region,
                            const int* index, std::size_t n,
                            std::uint64_t* output, std::size_t capacity,
                            const std::uint64_t* delta_array,
                            const DispatchFallback* fallback) {
    if (n == 0) return true;
    if (!index || !output || dispatch_disabled()) {
        return run_fallback(fallback);
    }
    const long long needed = dispatch_needed(index, n, capacity);
    if (needed < 0) return run_fallback(fallback);
    try {
        SemanticRequirements req = load_dispatch_req(contract_path, region);
        const bool array_delta =
            req.delta_kind == SemanticRequirements::DeltaKind::Array;
        if (array_delta && !delta_array) return run_fallback(fallback);
        std::vector<std::uint64_t> delta_vec;
        const Data* delta_ptr = nullptr;
        if (array_delta) {
            delta_vec.assign(delta_array, delta_array + n);
            delta_ptr = &delta_vec;
        }
        std::vector<int> idx(index, index + n);
        Data work(output, output + needed);
        const ObjectGenerations gens{1, 1};
        const CostModel model;
        V5RunResult pipe = run_v5_pipeline(req, idx, work, gens, model);
        if (pipe.rejected_region) return run_fallback(fallback);
        bool started = false;
        execute_region_v5(req, idx, work, pipe.certs, pipe.schedules,
                          pipe.leases, gens, started, nullptr, nullptr, true,
                          nullptr, nullptr, nullptr, delta_ptr, nullptr);
        if (!started) return run_fallback(fallback);
        std::memcpy(output, work.data(),
                    static_cast<std::size_t>(needed) * sizeof(std::uint64_t));
        return true;
    } catch (const std::exception&) {
        return run_fallback(fallback);
    }
}

bool sl_dispatch_region_fp(const char* contract_path, int region,
                           const int* index, std::size_t n, float* output,
                           std::size_t capacity, const float* delta_array,
                           const DispatchFallback* fallback) {
    if (n == 0) return true;
    if (!index || !output || dispatch_disabled()) {
        return run_fallback(fallback);
    }
    const long long needed = dispatch_needed(index, n, capacity);
    if (needed < 0) return run_fallback(fallback);
    try {
        SemanticRequirements req = load_dispatch_req(contract_path, region);
        req.fp_error_tolerance_rel = 1e-4;
        req.fp_error_tolerance_abs_ulps = 4.0;
        const bool array_delta =
            req.delta_kind == SemanticRequirements::DeltaKind::Array;
        if (array_delta && !delta_array) return run_fallback(fallback);
        std::vector<float> deltas;
        const std::vector<float>* deltas_ptr = nullptr;
        if (array_delta) {
            deltas.assign(delta_array, delta_array + n);
            deltas_ptr = &deltas;
        }
        std::vector<int> idx(index, index + n);
        std::vector<float> work(output, output + needed);
        Data dummy(static_cast<std::size_t>(needed), 0);
        const ObjectGenerations gens{1, 1};
        const CostModel model;
        V5RunResult pipe = run_v5_pipeline(req, idx, dummy, gens, model);
        if (pipe.rejected_region) return run_fallback(fallback);
        auto backend = make_cpu_fp_backend();
        if (!backend) return run_fallback(fallback);
        bool started = false;
        const bool ok = execute_region_fp(req, idx, work, pipe.certs,
                                          pipe.schedules, pipe.leases, gens,
                                          started, backend.get(), true,
                                          deltas_ptr);
        if (!ok || !started) return run_fallback(fallback);
        std::memcpy(output, work.data(),
                    static_cast<std::size_t>(needed) * sizeof(float));
        return true;
    } catch (const std::exception&) {
        return run_fallback(fallback);
    }
}
