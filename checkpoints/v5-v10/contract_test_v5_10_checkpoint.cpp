#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <omp.h>
#include <nlohmann/json.hpp>

using Clock = std::chrono::steady_clock;
using Data = std::vector<std::uint64_t>;
using json = nlohmann::json;

// ============================================================
// 1. EXECUTION CONTRACT
// ============================================================

enum class FallbackStrategy {
    Sequential
};

// ============================================================
// 1b. VERSION 5 SEMANTIC REQUIREMENTS MODEL
// ============================================================

// Requirements describe what must be true, not how to execute.
// (V4 contract conditions -> dynamic requirements; scheduling
//  threshold -> scheduling policy.)
struct SemanticRequirements {
    int region_id = 1;

    // Region description.
    std::string region_kind = "indirect_update";
    std::vector<std::string> inputs = {"index", "A"};
    std::vector<std::string> outputs = {"A"};

    // Requirements.
    std::string bounds = "required";              // required
    std::string access_mode = "read_write";
    std::string conflict_free = "preferred";      // preferred | required
    std::string reduction = "addition";           // addition
    // Explicit reduction semantics (V5.1): atomic eligibility must
    // match these exactly, not merely "addition" + "strict".
    enum class ReductionSemantics {
        IntegerModularAddition,
        FloatingPointStrict,
        FloatingPointRelaxed
    };
    ReductionSemantics reduction_semantics =
        ReductionSemantics::IntegerModularAddition;
    std::string numerical_mode = "strict";        // strict
    bool unknown_calls_allowed = false;

    // Bounded evidence budgets.
    int window_size = 4096;
    long long max_inspected_elements = 4096;
    long long max_certificate_bytes = 4096;

    // Scheduling policy (profitability, NOT legality).
    int minimum_parallel_iterations = 1024;
    FallbackStrategy fallback = FallbackStrategy::Sequential;

    // Internal experiment knob (not from JSON): repeats the
    // per-iteration computation (work-cost sensitivity).
    int work_scale = 1;

    // Internal experiment knob (not from JSON): when false, atomic
    // windows never select the near-memory model (CPU atomic path).
    // Used by the V5.4 conflict-density sweep for controlled
    // near-memory vs CPU-atomic comparison.
    bool use_near_memory_model = true;

    // V5.5 cost-aware component selection.
    enum class NearMemoryPolicy {
        CostAware,               // Legal AND profitable -> near-memory
        AlwaysWhenEligible,      // sweep baseline: always near-memory
        Never                    // sweep baseline: always CPU atomic
    };
    NearMemoryPolicy near_memory_policy = NearMemoryPolicy::CostAware;
    // Require estimated near-memory cost < margin * estimated CPU cost.
    double near_memory_margin = 0.9;
};

// Object generations: a certificate/lease is valid only for the
// generations it was issued against.
struct ObjectGenerations {
    std::uint64_t index_generation = 1;
    std::uint64_t data_generation = 1;
};

enum class EvidenceStatus {
    Proved,
    Disproved,
    Unknown   // e.g. budget exhausted: NOT a disproof
};

// Certificate: what was established about one window instance.
struct Certificate {
    int region_id = 0;
    int window_id = 0;
    long long window_begin = 0;
    long long window_end = 0;

    EvidenceStatus bounds_status = EvidenceStatus::Unknown;
    EvidenceStatus distinct_status = EvidenceStatus::Unknown;

    std::vector<std::uint64_t> object_generations;
    std::vector<std::string> claims;

    long long inspected_elements = 0;
    long long distinct_destinations = 0;
    // V5.5 footprint span evidence (used by the cost estimator and
    // the dense staging model): min destination and max-min+1.
    long long destination_min = -1;
    long long destination_span = 0;
    std::size_t certificate_bytes = 0;
    std::string reason;
};

const char* evidence_status_name(EvidenceStatus status) {
    switch (status) {
        case EvidenceStatus::Proved: return "proved";
        case EvidenceStatus::Disproved: return "disproved";
        case EvidenceStatus::Unknown: return "unknown";
    }
    return "unknown";
}

// V5.1: actual deterministic serialisation. The recorded
// certificate_bytes is the measured size of this serialised form
// (the size field itself is excluded to avoid circularity).
std::string serialize_certificate(const Certificate& cert) {
    std::string out = "certv1";
    out += "|region=" + std::to_string(cert.region_id);
    out += "|window=" + std::to_string(cert.window_id);
    out += "|begin=" + std::to_string(cert.window_begin);
    out += "|end=" + std::to_string(cert.window_end);
    out += "|bounds=";
    out += evidence_status_name(cert.bounds_status);
    out += "|distinct=";
    out += evidence_status_name(cert.distinct_status);
    out += "|gens=";
    for (std::size_t i = 0; i < cert.object_generations.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(cert.object_generations[i]);
    }
    out += "|inspected=" + std::to_string(cert.inspected_elements);
    out += "|destinations=" + std::to_string(cert.distinct_destinations);
    out += "|destmin=" + std::to_string(cert.destination_min);
    out += "|destspan=" + std::to_string(cert.destination_span);
    out += "|claims=";
    for (std::size_t i = 0; i < cert.claims.size(); ++i) {
        if (i) out += ",";
        out += cert.claims[i];
    }
    out += "|reason=" + cert.reason;
    return out;
}

std::size_t measure_certificate_bytes(const Certificate& cert) {
    return serialize_certificate(cert).size();
}

// Graded permissions.
enum class Permission {
    None,               // no leased execution (unsafe)
    ConflictFreeParallel,
    AtomicReduction,
    SequentialConventional
};

// Lease: what one component is authorised to do for one window,
// because of a certificate. Scoped, expirable, revocable.
struct Lease {
    int region_id = 0;
    int window_id = 0;
    int component_id = -1;
    Permission permission = Permission::None;
    std::vector<std::uint64_t> object_generations;
    bool active = false;
    bool revoked = false;
    std::string reason;
};

// Component guarantees (capability matching is independent of scheduling).
struct Component {
    int id = 0;
    std::string name;
    bool supports_conflict_free_parallel = false;
    bool supports_atomic_reduction = false;
    bool supports_sequential = false;
    long long max_window_iterations = 0;  // 0 = unlimited
    std::string numerical_mode;           // e.g. "strict"
    // Exact reduction semantics this component guarantees.
    SemanticRequirements::ReductionSemantics reduction_semantics =
        SemanticRequirements::ReductionSemantics::IntegerModularAddition;
};

Component make_cpu_component() {
    Component cpu;
    cpu.id = 0;
    cpu.name = "cpu";
    cpu.supports_conflict_free_parallel = true;
    cpu.supports_atomic_reduction = true;
    cpu.supports_sequential = true;
    cpu.max_window_iterations = 0;
    cpu.numerical_mode = "strict";
    // uint64_t data: integer modular addition only.
    cpu.reduction_semantics =
        SemanticRequirements::ReductionSemantics::IntegerModularAddition;
    return cpu;
}

// Simulated restricted near-memory component: eligibility only in V5.
Component make_near_memory_component() {
    Component nm;
    nm.id = 1;
    nm.name = "near_memory_model";
    nm.supports_conflict_free_parallel = false;
    nm.supports_atomic_reduction = true;
    nm.supports_sequential = true;
    // V5.2 modelled capacity: staged windows up to 4096 iterations.
    nm.max_window_iterations = 4096;
    nm.numerical_mode = "strict";
    nm.reduction_semantics =
        SemanticRequirements::ReductionSemantics::IntegerModularAddition;
    return nm;
}

bool component_eligible(const Component& component,
                        Permission permission,
                        long long window_iterations,
                        const SemanticRequirements& requirements) {
    if (permission == Permission::None) return false;
    if (component.numerical_mode != requirements.numerical_mode) return false;
    if (component.max_window_iterations > 0 &&
        window_iterations > component.max_window_iterations) return false;

    switch (permission) {
        case Permission::ConflictFreeParallel:
            return component.supports_conflict_free_parallel;
        case Permission::AtomicReduction:
            // Exact semantics match required (V5.1): a component
            // guaranteeing only integer modular addition is NOT
            // eligible for floating-point strict/relaxed reductions.
            return component.supports_atomic_reduction &&
                   requirements.reduction == "addition" &&
                   component.reduction_semantics ==
                       requirements.reduction_semantics;
        case Permission::SequentialConventional:
            return component.supports_sequential;
        case Permission::None:
            return false;
    }
    return false;
}

// Scheduling decision: profitability only. Never makes an illegal
// execution legal; only chooses among legal/eligible options.
enum class ScheduleMode {
    ConflictFreeParallel,
    AtomicParallel,
    NearMemoryStaged,   // V5.2: software-modelled near-memory backend
    Sequential
};

struct ScheduleDecision {
    ScheduleMode mode = ScheduleMode::Sequential;
    std::string reason;
};

// ============================================================
// 2. (V4 types removed in V5: see EvidenceStatus/Certificate above)
// ============================================================

// ============================================================
// 3. VERSION 4 WINDOW DECISIONS
// ============================================================

// (V4 WindowDecision/WindowResult replaced by Permission/Lease above.)

// ============================================================
// 4. LOAD CONTRACT FROM JSON
// ============================================================

SemanticRequirements load_requirements(const std::string& filename) {
    std::ifstream file(filename);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Could not open requirements file: " + filename
        );
    }

    json data;
    file >> data;

    SemanticRequirements req;

    req.region_id = data.at("region_id").get<int>();

    const json region = data.at("region");
    req.region_kind = region.at("kind").get<std::string>();
    req.inputs = region.at("inputs").get<std::vector<std::string>>();
    req.outputs = region.at("outputs").get<std::vector<std::string>>();

    if (req.region_kind != "indirect_update") {
        throw std::runtime_error("Unsupported region kind: " + req.region_kind);
    }

    const json requirements = data.at("requirements");
    const json memory = requirements.at("memory");
    req.bounds = memory.at("bounds").get<std::string>();
    req.access_mode = memory.at("access_mode").get<std::string>();

    const json dependence = requirements.at("dependence");
    req.conflict_free = dependence.at("conflict_free").get<std::string>();
    req.reduction = dependence.at("reduction").get<std::string>();

    const std::string semantics =
        dependence.at("semantics").get<std::string>();
    if (semantics == "integer_modular") {
        req.reduction_semantics =
            SemanticRequirements::ReductionSemantics::IntegerModularAddition;
    }
    else if (semantics == "floating_point_strict") {
        req.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointStrict;
    }
    else if (semantics == "floating_point_relaxed") {
        req.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
    }
    else {
        throw std::runtime_error(
            "Unknown requirements.dependence.semantics: " + semantics);
    }

    req.numerical_mode =
        requirements.at("numerical").at("mode").get<std::string>();
    req.unknown_calls_allowed =
        requirements.at("effects").at("unknown_calls").get<bool>();

    const json evidence = data.at("evidence");
    req.window_size = evidence.at("window_size").get<int>();
    req.max_inspected_elements =
        evidence.at("max_inspected_elements").get<long long>();
    req.max_certificate_bytes =
        evidence.at("max_certificate_bytes").get<long long>();

    const json policy = data.at("scheduling_policy");
    req.minimum_parallel_iterations =
        policy.at("minimum_parallel_iterations").get<int>();

    // V5.5 optional cost-aware scheduling fields.
    if (policy.contains("near_memory_policy")) {
        const std::string nm_policy =
            policy.at("near_memory_policy").get<std::string>();
        if (nm_policy == "cost_aware") {
            req.near_memory_policy =
                SemanticRequirements::NearMemoryPolicy::CostAware;
        }
        else if (nm_policy == "always_when_eligible") {
            req.near_memory_policy =
                SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible;
        }
        else if (nm_policy == "never") {
            req.near_memory_policy =
                SemanticRequirements::NearMemoryPolicy::Never;
        }
        else {
            throw std::runtime_error(
                "Unknown scheduling_policy.near_memory_policy: " + nm_policy);
        }
    }
    if (policy.contains("near_memory_margin")) {
        req.near_memory_margin =
            policy.at("near_memory_margin").get<double>();
    }

    const std::string fallback = policy.at("fallback").get<std::string>();
    if (fallback == "sequential") {
        req.fallback = FallbackStrategy::Sequential;
    }
    else {
        throw std::runtime_error("Unknown fallback strategy: " + fallback);
    }

    if (req.bounds != "required") {
        throw std::runtime_error("requirements.memory.bounds must be required");
    }
    if (req.access_mode != "read_write") {
        throw std::runtime_error("requirements.memory.access_mode must be read_write");
    }
    if (req.conflict_free != "preferred" && req.conflict_free != "required") {
        throw std::runtime_error("requirements.dependence.conflict_free must be preferred or required");
    }
    if (req.reduction != "addition") {
        throw std::runtime_error("requirements.dependence.reduction must be addition");
    }
    if (req.numerical_mode != "strict") {
        throw std::runtime_error("requirements.numerical.mode must be strict in V5");
    }
    if (req.reduction_semantics ==
            SemanticRequirements::ReductionSemantics::FloatingPointRelaxed &&
        req.numerical_mode == "strict") {
        throw std::runtime_error(
            "Relaxed floating-point reduction is incompatible with strict numerical mode");
    }
    if (req.unknown_calls_allowed) {
        throw std::runtime_error("requirements.effects.unknown_calls must be false in V5");
    }
    if (req.window_size <= 0) {
        throw std::runtime_error("evidence.window_size must be positive");
    }
    if (req.max_inspected_elements <= 0) {
        throw std::runtime_error("evidence.max_inspected_elements must be positive");
    }
    if (req.max_certificate_bytes <= 0) {
        throw std::runtime_error("evidence.max_certificate_bytes must be positive");
    }
    if (req.minimum_parallel_iterations < 0) {
        throw std::runtime_error("scheduling_policy.minimum_parallel_iterations cannot be negative");
    }
    if (req.near_memory_margin <= 0.0) {
        throw std::runtime_error("scheduling_policy.near_memory_margin must be positive");
    }
    if (req.region_id < 0) {
        throw std::runtime_error("region_id cannot be negative");
    }

    return req;
}

// ============================================================
// 5. GENERAL COMPUTATION
// ============================================================

std::uint64_t work(long long i, int work_scale) {
    std::uint64_t x = static_cast<std::uint64_t>(i + 1);

    for (int k = 0; k < 20 * work_scale; ++k) {
        x = x * 1664525ULL + 1013904223ULL;
        x ^= (x >> 13);
    }

    return x & 1023ULL;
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

// ============================================================
// 6. ORDINARY EXECUTION
// ============================================================

void run_sequential(
    const std::vector<int>& index,
    Data& A,
    int work_scale
) {
    for (long long i = 0;
         i < static_cast<long long>(index.size());
         ++i) {

        A[static_cast<std::size_t>(index[i])] += work(i, work_scale);
    }
}

// Conventional whole-loop OpenMP baseline. Correct ONLY when all
// indices are known distinct (unique pattern); it has no atomics
// and must never be used on conflicting input.
void run_parallel_conflictfree_baseline(
    const std::vector<int>& index,
    Data& A,
    int work_scale
) {
    #pragma omp parallel for schedule(static)
    for (long long i = 0;
         i < static_cast<long long>(index.size());
         ++i) {

        A[static_cast<std::size_t>(index[i])] += work(i, work_scale);
    }
}

// ============================================================
// 7. VERSION 5 BOUNDED EVIDENCE EVALUATOR
// ============================================================

// Evaluate one window WITHOUT modifying A or calling work().
// Budget exhaustion yields Unknown, never Disproved.
Certificate evaluate_window(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    std::size_t array_size,
    int window_id,
    long long begin,
    long long end,
    const ObjectGenerations& generations
) {
    Certificate cert;
    cert.region_id = req.region_id;
    cert.window_id = window_id;
    cert.window_begin = begin;
    cert.window_end = end;
    cert.object_generations = {
        generations.index_generation,
        generations.data_generation
    };

    const long long iterations = end - begin;

    if (iterations > req.max_inspected_elements) {
        cert.bounds_status = EvidenceStatus::Unknown;
        cert.distinct_status = EvidenceStatus::Unknown;
        cert.inspected_elements = req.max_inspected_elements;
        cert.reason = "Evidence budget exhausted; properties unknown";
        cert.claims = {"evidence_incomplete"};
        cert.certificate_bytes = measure_certificate_bytes(cert);
        return cert;
    }

    cert.inspected_elements = iterations;

    // Bounds evidence + destination span evidence.
    bool bounds_ok = true;
    long long dest_min = 0, dest_max = 0;
    bool first_dest = true;
    for (long long i = begin; i < end; ++i) {
        const long long target =
            static_cast<long long>(index[static_cast<std::size_t>(i)]);
        if (first_dest) {
            dest_min = dest_max = target;
            first_dest = false;
        }
        else {
            dest_min = std::min(dest_min, target);
            dest_max = std::max(dest_max, target);
        }
        if (target < 0 || static_cast<std::size_t>(target) >= array_size) {
            bounds_ok = false;
        }
    }
    if (iterations > 0) {
        cert.destination_min = dest_min;
        cert.destination_span = dest_max - dest_min + 1;
    }

    if (!bounds_ok) {
        cert.bounds_status = EvidenceStatus::Disproved;
        cert.distinct_status = EvidenceStatus::Unknown;
        cert.reason = "Out-of-bounds index detected";
        cert.claims = {"bounds_disproved"};
        cert.certificate_bytes = measure_certificate_bytes(cert);
        return cert;
    }

    cert.bounds_status = EvidenceStatus::Proved;
    cert.claims.push_back("bounded_indices_proved");

    // Distinct-write evidence + footprint. V5.9b: O(n) bitmap over the
    // (already established) destination span instead of a sort; wide
    // spans keep the sort path. The validator deliberately uses a
    // different structure (open addressing).
    const long long span = cert.destination_span;
    bool has_duplicate = false;

    if (iterations > 0 && use_dense_staging(span, iterations) &&
        cert.destination_min >= 0) {

        std::vector<unsigned char> seen(
            static_cast<std::size_t>(span), 0);

        for (long long i = begin; i < end; ++i) {
            const std::size_t off = static_cast<std::size_t>(
                static_cast<long long>(
                    index[static_cast<std::size_t>(i)]) -
                cert.destination_min);
            if (seen[off]) {
                has_duplicate = true;
            }
            else {
                seen[off] = 1;
                ++cert.distinct_destinations;
            }
        }
    }
    else {
        std::vector<int> window_indices(
            index.begin() + static_cast<std::ptrdiff_t>(begin),
            index.begin() + static_cast<std::ptrdiff_t>(end));
        std::sort(window_indices.begin(), window_indices.end());
        has_duplicate =
            std::adjacent_find(window_indices.begin(), window_indices.end()) !=
            window_indices.end();
        cert.distinct_destinations = static_cast<long long>(
            std::unique(window_indices.begin(), window_indices.end()) -
            window_indices.begin());
    }

    if (has_duplicate) {
        cert.distinct_status = EvidenceStatus::Disproved;
        cert.reason = "Duplicate write indices found";
        cert.claims.push_back("distinct_write_indices_disproved");
    } else {
        cert.distinct_status = EvidenceStatus::Proved;
        cert.reason = "All configured evidence established";
        cert.claims.push_back("distinct_write_indices_proved");
    }

    cert.certificate_bytes = measure_certificate_bytes(cert);

    if (static_cast<long long>(cert.certificate_bytes) > req.max_certificate_bytes) {
        cert.bounds_status = EvidenceStatus::Unknown;
        cert.distinct_status = EvidenceStatus::Unknown;
        cert.reason = "Certificate budget exhausted; properties unknown";
        cert.claims = {"evidence_incomplete"};
        // Re-measure the downgraded certificate (V5.1 fix): the
        // recorded size must describe the certificate actually issued.
        cert.certificate_bytes = measure_certificate_bytes(cert);
        if (static_cast<long long>(cert.certificate_bytes) > req.max_certificate_bytes) {
            cert.reason = "Certificate budget exhausted; minimal certificate exceeds budget";
            cert.certificate_bytes = measure_certificate_bytes(cert);
        }
    }

    return cert;
}

// Whole-region evidence: every window, before any application work.
std::vector<Certificate> evaluate_region(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    const Data& A,
    const ObjectGenerations& generations
) {
    const long long N = static_cast<long long>(index.size());
    const long long window = static_cast<long long>(req.window_size);

    const std::size_t window_count = N <= 0
        ? 0
        : static_cast<std::size_t>((N + window - 1) / window);

    std::vector<Certificate> certs(window_count);

    // V5.8: evidence evaluation is window-independent, so evaluate
    // windows across the OpenMP team. Each iteration writes only its
    // own slot: the result is deterministic and identical to the
    // serial loop (no reduction, no shared mutable state).
    #pragma omp parallel for schedule(static)
    for (long long w = 0; w < static_cast<long long>(window_count); ++w) {
        const long long s = w * window;
        const long long e = std::min(s + window, N);
        certs[static_cast<std::size_t>(w)] = evaluate_window(
            req, index, A.size(), static_cast<int>(w), s, e, generations);
    }

    return certs;
}

// ============================================================
// 8. INDEPENDENT CERTIFICATE VALIDATOR + LEASE MANAGER
// ============================================================

// Thread-local open-addressing set for the validator's independent
// distinctness check. It is deliberately a different structure from
// the evaluator's bitmap/sort, and avoids per-window allocation.
struct DistinctnessTable {
    std::vector<int> keys;
    std::vector<unsigned> stamps;
    unsigned epoch = 0;

    void reset(std::size_t elements) {
        std::size_t size = 16;
        while (size < elements * 2) size <<= 1;
        if (keys.size() != size) {
            keys.assign(size, 0);
            stamps.assign(size, 0);
            epoch = 0;
        }
        // Epoch stamping: O(1) reset instead of clearing the table.
        ++epoch;
        if (epoch == 0) {
            std::fill(stamps.begin(), stamps.end(), 0);
            epoch = 1;
        }
    }

    // Returns false if the key was already present.
    bool insert(int key) {
        const std::size_t mask = keys.size() - 1;
        std::size_t pos = static_cast<std::size_t>(
            static_cast<unsigned int>(key) * 2654435761u) & mask;
        while (stamps[pos] == epoch) {
            if (keys[pos] == key) return false;
            pos = (pos + 1) & mask;
        }
        stamps[pos] = epoch;
        keys[pos] = key;
        return true;
    }
};

// Independent validator (V5.1): re-checks scope, generations,
// budgets, serialised size, AND independently re-derives the
// bounds/distinctness claims from the underlying input data.
// A forged certificate whose labels lie about the data is rejected.
bool validate_certificate(
    const Certificate& cert,
    const SemanticRequirements& req,
    const std::vector<int>& index,
    std::size_t array_size,
    const ObjectGenerations& current,
    std::string& why
) {
    if (cert.region_id != req.region_id) { why = "region mismatch"; return false; }

    // Window scope must be a valid slice of the actual input.
    const long long n = static_cast<long long>(index.size());
    if (cert.window_begin < 0 || cert.window_end < cert.window_begin ||
        cert.window_end > n) {
        why = "window scope outside input";
        return false;
    }
    const long long iters = cert.window_end - cert.window_begin;
    if (cert.window_id < 0 ||
        cert.window_begin != static_cast<long long>(cert.window_id) *
                                static_cast<long long>(req.window_size)) {
        why = "window scope does not match window_id";
        return false;
    }

    if (cert.object_generations.size() != 2 ||
        cert.object_generations[0] != current.index_generation ||
        cert.object_generations[1] != current.data_generation) {
        why = "object generation mismatch (stale certificate)";
        return false;
    }
    if (cert.inspected_elements > req.max_inspected_elements) {
        why = "inspection budget exceeded"; return false;
    }

    // Serialised size must match the recorded size and fit budget
    // for any proved claim.
    if (cert.certificate_bytes != measure_certificate_bytes(cert)) {
        why = "certificate size mismatch (tampered or stale)";
        return false;
    }
    if (static_cast<long long>(cert.certificate_bytes) > req.max_certificate_bytes &&
        cert.bounds_status == EvidenceStatus::Proved) {
        why = "certificate budget exceeded for proved claim"; return false;
    }

    bool has_bounds_proved_claim = false;
    bool has_distinct_proved_claim = false;
    for (const auto& c : cert.claims) {
        if (c == "bounded_indices_proved") has_bounds_proved_claim = true;
        if (c == "distinct_write_indices_proved") has_distinct_proved_claim = true;
    }
    if (cert.bounds_status == EvidenceStatus::Proved && !has_bounds_proved_claim) {
        why = "proved bounds status without claim"; return false;
    }
    if (cert.bounds_status == EvidenceStatus::Disproved && has_bounds_proved_claim) {
        why = "disproved bounds status with proved claim"; return false;
    }
    if (cert.distinct_status == EvidenceStatus::Proved && !has_distinct_proved_claim) {
        why = "proved distinct status without claim"; return false;
    }
    if (cert.distinct_status == EvidenceStatus::Disproved && has_distinct_proved_claim) {
        why = "disproved distinct status with proved claim"; return false;
    }

    // Unknown is consistent only with: an incomplete inspection
    // (inspection budget exhausted), a downgraded certificate
    // (certificate budget), or distinctness unknown because bounds
    // were disproved. Anything else is a forged/inconsistent status.
    const bool incomplete_inspection =
        cert.inspected_elements < iters;
    const bool has_unknown =
        cert.bounds_status == EvidenceStatus::Unknown ||
        cert.distinct_status == EvidenceStatus::Unknown;
    if (has_unknown) {
        const bool downgraded =
            cert.claims.size() == 1 &&
            cert.claims[0] == "evidence_incomplete";
        const bool bounds_disproved_case =
            cert.bounds_status == EvidenceStatus::Disproved &&
            cert.distinct_status == EvidenceStatus::Unknown;
        if (!incomplete_inspection && !downgraded &&
            !bounds_disproved_case) {
            why = "unknown status inconsistent with complete inspection";
            return false;
        }
    }
    if (cert.bounds_status == EvidenceStatus::Proved &&
        cert.inspected_elements != iters) {
        why = "proved bounds without inspecting whole window"; return false;
    }

    // ---- Independent re-derivation from the actual data ----
    // One fused pass establishes both bounds and the destination span.
    bool actually_bounded = true;
    long long actual_min = 0;
    long long actual_max = 0;
    bool first_dest = true;
    for (long long i = cert.window_begin; i < cert.window_end; ++i) {
        const long long target =
            static_cast<long long>(index[static_cast<std::size_t>(i)]);
        if (first_dest) {
            actual_min = actual_max = target;
            first_dest = false;
        }
        else {
            actual_min = std::min(actual_min, target);
            actual_max = std::max(actual_max, target);
        }
        if (target < 0 || static_cast<std::size_t>(target) >= array_size) {
            actually_bounded = false;
        }
    }
    if (cert.bounds_status == EvidenceStatus::Proved && !actually_bounded) {
        why = "forged bounds claim: out-of-bounds index present";
        return false;
    }
    if (cert.bounds_status == EvidenceStatus::Disproved && actually_bounded) {
        why = "forged bounds claim: all indices actually in bounds";
        return false;
    }

    // Footprint span must match the fused scan when the whole window
    // was inspected.
    if (iters > 0 && cert.inspected_elements == iters) {
        if (cert.destination_min != actual_min ||
            cert.destination_span != actual_max - actual_min + 1) {
            why = "footprint span mismatch";
            return false;
        }
    }

    if (cert.distinct_status == EvidenceStatus::Proved ||
        cert.distinct_status == EvidenceStatus::Disproved) {
        if (cert.distinct_status == EvidenceStatus::Proved &&
            cert.inspected_elements != iters) {
            why = "proved distinctness without inspecting whole window";
            return false;
        }

        bool actually_distinct = true;
        long long actual_destinations = 0;

        // V5.9b: O(n) open-addressing re-derivation, deliberately a
        // different structure from the evaluator's bitmap (bounded) or
        // sort (wide). The table is thread-local, so the parallel
        // validation loop does not allocate per window.
        static thread_local DistinctnessTable table;
        table.reset(static_cast<std::size_t>(
            std::max<long long>(1, iters)));

        for (long long i = cert.window_begin; i < cert.window_end; ++i) {
            const int destination =
                index[static_cast<std::size_t>(i)];
            if (table.insert(destination)) {
                ++actual_destinations;
            }
            else {
                actually_distinct = false;
            }
        }

        if (cert.distinct_status == EvidenceStatus::Proved && !actually_distinct) {
            why = "forged distinctness claim: duplicate present";
            return false;
        }
        if (cert.distinct_status == EvidenceStatus::Disproved && actually_distinct) {
            why = "forged distinctness claim: indices actually distinct";
            return false;
        }
        if (cert.distinct_destinations != actual_destinations) {
            why = "footprint mismatch";
            return false;
        }
    }

    why = "valid";
    return true;
}

Permission determine_permission(const Certificate& cert,
                                const SemanticRequirements& req) {
    if (cert.bounds_status != EvidenceStatus::Proved) {
        return Permission::None;  // Disproved or Unknown: no lease.
    }
    if (cert.distinct_status == EvidenceStatus::Proved) {
        return Permission::ConflictFreeParallel;
    }
    // Distinct Disproved OR Unknown: a required conflict-free
    // property must never be silently replaced by a weaker atomic
    // permission (V5.1). Only "preferred" allows the weaker lease.
    if (req.conflict_free == "required") {
        return Permission::SequentialConventional;
    }
    return Permission::AtomicReduction;
}

// V5.9: O(1) lease identity lookup. (V5.8 scanned the lease vector per
// window, which is O(n^2) per region at small window sizes.)
struct LeaseKey {
    int region_id = 0;
    int window_id = 0;
    int component_id = -1;

    bool operator==(const LeaseKey& other) const {
        return region_id == other.region_id &&
               window_id == other.window_id &&
               component_id == other.component_id;
    }
};

struct LeaseKeyHash {
    std::size_t operator()(const LeaseKey& key) const {
        std::size_t h = static_cast<std::size_t>(key.region_id) * 1000003u;
        h ^= static_cast<std::size_t>(key.window_id) * 31u + 0x9e3779b9u;
        h ^= static_cast<std::size_t>(key.component_id + 1) * 2654435761u;
        return h;
    }
};

struct LeaseManager {
    std::unordered_map<LeaseKey, Lease, LeaseKeyHash> leases;
    long long issued = 0;
    long long expired = 0;
    long long revoked = 0;
    long long reused = 0;
    // Ownership mutex (V5.1 TOCTOU model): execution holds this
    // while checking generations and running leased windows;
    // invalidation (revoke_stale) is synchronised against it.
    std::shared_ptr<std::mutex> ownership_mutex =
        std::make_shared<std::mutex>();

    bool issue(const Certificate& cert, const Component& component,
               Permission permission, const ObjectGenerations& current,
               const SemanticRequirements& req) {
        const long long iters = cert.window_end - cert.window_begin;
        if (!component_eligible(component, permission, iters, req)) return false;
        if (cert.object_generations.size() != 2 ||
            cert.object_generations[0] != current.index_generation ||
            cert.object_generations[1] != current.data_generation) return false;

        Lease lease;
        lease.region_id = cert.region_id;
        lease.window_id = cert.window_id;
        lease.component_id = component.id;
        lease.permission = permission;
        lease.object_generations = cert.object_generations;
        lease.active = true;
        lease.revoked = false;
        lease.reason = cert.reason;
        leases[LeaseKey{cert.region_id, cert.window_id, component.id}] = lease;
        ++issued;
        return true;
    }

    // Lease identity is (region, window, component), not window alone.
    Lease* find(int region_id, int window_id, int component_id) {
        auto it = leases.find(LeaseKey{region_id, window_id, component_id});
        return it == leases.end() ? nullptr : &it->second;
    }

    bool is_usable(int region_id, int window_id, int component_id,
                   const ObjectGenerations& current) {
        Lease* l = find(region_id, window_id, component_id);
        if (!l || !l->active || l->revoked) return false;
        return l->object_generations.size() == 2 &&
               l->object_generations[0] == current.index_generation &&
               l->object_generations[1] == current.data_generation;
    }

    void expire_window(int region_id, int window_id, int component_id) {
        Lease* l = find(region_id, window_id, component_id);
        if (l && l->active) { l->active = false; ++expired; }
    }

    // Expire whichever component holds this window's lease.
    // (Sequentially scheduled windows may hold a lease issued to
    // either component; expiring by guessed component misses and
    // degenerates to a full-vector scan per window.)
    void expire_any_component(int region_id, int window_id) {
        for (int component_id : {0, 1}) {
            Lease* l = find(region_id, window_id, component_id);
            if (l && l->active) { l->active = false; ++expired; return; }
        }
    }

    void revoke_window(int region_id, int window_id, int component_id) {
        Lease* l = find(region_id, window_id, component_id);
        if (l && l->active && !l->revoked) {
            l->revoked = true; l->active = false; ++revoked;
        }
    }

    void expire_all() {
        for (auto& entry : leases) {
            Lease& l = entry.second;
            if (l.active) { l.active = false; ++expired; }
        }
    }

    void revoke_stale(const ObjectGenerations& current) {
        for (auto& entry : leases) {
            Lease& l = entry.second;
            if (l.active && (l.object_generations.size() != 2 ||
                l.object_generations[0] != current.index_generation ||
                l.object_generations[1] != current.data_generation)) {
                l.revoked = true; l.active = false; ++revoked;
            }
        }
    }
};

// Scheduler: profitability only (minimum_parallel_iterations).
ScheduleDecision schedule_window(Permission permission,
                                 long long window_iterations,
                                 const SemanticRequirements& req) {
    if (permission == Permission::ConflictFreeParallel ||
        permission == Permission::AtomicReduction) {
        if (window_iterations >= req.minimum_parallel_iterations) {
            return {permission == Permission::ConflictFreeParallel
                        ? ScheduleMode::ConflictFreeParallel
                        : ScheduleMode::AtomicParallel,
                    "Lease granted; profitability threshold met"};
        }
        return {ScheduleMode::Sequential,
                "Lease legal but below profitability threshold; sequential scheduled"};
    }
    return {ScheduleMode::Sequential, "Conventional sequential execution"};
}

// ============================================================
// 9. VERSION 5 EXECUTION USING LEASES + SCHEDULE DECISIONS
// ============================================================

// V5.2 software model of the restricted near-memory component:
// contributions are staged/reduced locally per destination first,
// and only committed to A afterwards (no visible writes during
// staging). This is a backend model, not real hardware execution.
struct NearMemoryStats {
    double staging_ms = 0.0;       // allocation + accumulation
    double allocation_ms = 0.0;    // V5.5: buffer/map allocation
    double accumulation_ms = 0.0;  // V5.5: local reduction loop
    double merge_ms = 0.0;         // commit staged sums into A
    long long staged_windows = 0;
    long long dense_staged_windows = 0;
    long long hash_staged_windows = 0;
};

// V5.5 staged backend with two strategies:
//  * dense: direct-addressed local buffer over [dest_min, +span),
//    modelling SRAM-indexed staging (chosen when the certificate's
//    destination span is bounded);
//  * hash: unordered_map staging (fallback for wide spans).
// Both sub-measure allocation / accumulation / merge separately.
// Unsigned addition is associative/commutative, so both are exact.
void execute_near_memory_window(
    const std::vector<int>& index,
    long long begin,
    long long end,
    Data& A,
    NearMemoryStats* stats = nullptr,
    long long dest_min_hint = -1,
    long long dest_span_hint = 0,
    int work_scale = 1
) {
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
                    static_cast<std::size_t>(dest_span_hint), 0));
            break;
        case Strategy::ParallelHash:
            hash_buffers.resize(static_cast<std::size_t>(thread_count));
            break;
        case Strategy::SerialDense:
            dense_buffer.assign(
                static_cast<std::size_t>(dest_span_hint), 0);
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
                    buffer[static_cast<std::size_t>(
                        static_cast<long long>(
                            index[static_cast<std::size_t>(i)]) -
                        dest_min_hint)] += work(i, work_scale);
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
                    local[index[static_cast<std::size_t>(i)]] += work(i, work_scale);
                }
            }
            break;

        case Strategy::SerialDense:
            for (long long i = begin; i < end; ++i) {
                dense_buffer[static_cast<std::size_t>(
                    static_cast<long long>(
                        index[static_cast<std::size_t>(i)]) -
                    dest_min_hint)] += work(i, work_scale);
            }
            break;

        case Strategy::SerialHash:
            for (long long i = begin; i < end; ++i) {
                hash_staging[index[static_cast<std::size_t>(i)]] += work(i, work_scale);
            }
            break;
    }
    const auto merge_start = Clock::now();

    switch (strategy) {
        case Strategy::ParallelDense:
            for (long long off = 0; off < dest_span_hint; ++off) {
                std::uint64_t sum = 0;
                for (int t = 0; t < thread_count; ++t) {
                    sum += dense_buffers[static_cast<std::size_t>(t)]
                                        [static_cast<std::size_t>(off)];
                }
                if (sum != 0) {
                    A[static_cast<std::size_t>(dest_min_hint + off)] += sum;
                }
            }
            break;

        case Strategy::ParallelHash:
            for (auto& local : hash_buffers) {
                for (const auto& entry : local) {
                    A[static_cast<std::size_t>(entry.first)] += entry.second;
                }
            }
            break;

        case Strategy::SerialDense:
            for (long long off = 0; off < dest_span_hint; ++off) {
                const std::uint64_t value =
                    dense_buffer[static_cast<std::size_t>(off)];
                if (value != 0) {
                    A[static_cast<std::size_t>(dest_min_hint + off)] += value;
                }
            }
            break;

        case Strategy::SerialHash:
            for (const auto& entry : hash_staging) {
                A[static_cast<std::size_t>(entry.first)] += entry.second;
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
    }
}

void execute_region_v5(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    Data& A,
    const std::vector<Certificate>& certs,
    const std::vector<ScheduleDecision>& schedules,
    LeaseManager& lease_manager,
    const ObjectGenerations& generations,
    bool& application_work_started,
    const std::function<void()>* inside_execution_hook = nullptr,
    NearMemoryStats* near_memory_stats = nullptr,
    bool expire_after_use = true
) {
    application_work_started = false;

    // TOCTOU model (V5.1): hold lease ownership for the whole
    // execution. Generation re-checks happen under this lock, so a
    // mutation/invalidation synchronised through the same mutex
    // cannot slip between checking and use. (A real system needs
    // hardware/runtime synchronisation; this models the contract.)
    std::lock_guard<std::mutex> ownership_lock(*lease_manager.ownership_mutex);
    lease_manager.revoke_stale(generations);

    const int work_scale = req.work_scale;

    if (schedules.size() != certs.size()) {
        return;  // defensive: caller must supply one decision per window
    }

    const int cpu_component_id = 0;

    // No leased execution if any window lacks a usable lease where
    // one is required, or is unsafe. Caller checks rejection first;
    // this is the defensive second check using lease state only.
    for (std::size_t w = 0; w < certs.size(); ++w) {
        if (certs[w].bounds_status != EvidenceStatus::Proved) return;
        // A lease is required only for parallel-scheduled windows.
        // Sequentially scheduled windows (profitability, required
        // conflict-free, or no eligible component) use the
        // conventional fallback and need no lease (V5.1 fix).
        if (schedules[w].mode == ScheduleMode::ConflictFreeParallel ||
            schedules[w].mode == ScheduleMode::AtomicParallel ||
            schedules[w].mode == ScheduleMode::NearMemoryStaged) {
            const int component_id =
                schedules[w].mode == ScheduleMode::NearMemoryStaged ? 1 : cpu_component_id;
            if (!lease_manager.is_usable(certs[w].region_id,
                                         static_cast<int>(w),
                                         component_id, generations)) return;
        }
    }

    // Test hook invoked while ownership is held (concurrency tests).
    if (inside_execution_hook && *inside_execution_hook) {
        (*inside_execution_hook)();
    }

    const long long N = static_cast<long long>(index.size());
    const long long window = static_cast<long long>(req.window_size);
    application_work_started = true;

    std::size_t w = 0;
    while (w < certs.size()) {
        const long long s = static_cast<long long>(w) * window;
        const long long e = std::min(s + window, N);
        const ScheduleMode mode = schedules[w].mode;

        // Per-window re-check under ownership immediately before use.
        {
            const Permission perm = determine_permission(certs[w], req);
            const int component_id =
                mode == ScheduleMode::NearMemoryStaged ? 1 : cpu_component_id;

            // Mode/permission consistency: a schedule mode must not
            // exceed the permission the certificate supports.
            const bool mode_exceeds_permission =
                (mode == ScheduleMode::ConflictFreeParallel &&
                 perm != Permission::ConflictFreeParallel) ||
                ((mode == ScheduleMode::AtomicParallel ||
                  mode == ScheduleMode::NearMemoryStaged) &&
                 perm != Permission::AtomicReduction);
            if (mode_exceeds_permission) {
                lease_manager.expire_all();
                return;
            }

            if ((mode == ScheduleMode::ConflictFreeParallel ||
                 mode == ScheduleMode::AtomicParallel ||
                 mode == ScheduleMode::NearMemoryStaged) &&
                (perm == Permission::ConflictFreeParallel ||
                 perm == Permission::AtomicReduction) &&
                !lease_manager.is_usable(certs[w].region_id,
                                         static_cast<int>(w),
                                         component_id, generations)) {
                lease_manager.expire_all();
                return;
            }
        }

        if (mode == ScheduleMode::ConflictFreeParallel) {
            // V5.9: batch consecutive conflict-free windows into one
            // parallel region. Safe only because each window is
            // certified internally distinct AND the certificate
            // destination ranges are pairwise disjoint; both are
            // checked here before extending the batch.
            std::size_t run_end = w + 1;
            long long run_min = certs[w].destination_min;
            long long run_max =
                certs[w].destination_min + certs[w].destination_span - 1;
            long long run_iterations =
                certs[w].window_end - certs[w].window_begin;

            constexpr long long batch_iteration_limit = 65536;

            while (run_end < certs.size() &&
                   run_iterations <= batch_iteration_limit) {

                if (schedules[run_end].mode !=
                    ScheduleMode::ConflictFreeParallel) {
                    break;
                }
                if (!lease_manager.is_usable(certs[run_end].region_id,
                                             static_cast<int>(run_end),
                                             cpu_component_id, generations)) {
                    break;
                }

                const long long next_min = certs[run_end].destination_min;
                const long long next_max =
                    next_min + certs[run_end].destination_span - 1;

                if (!(next_max < run_min || next_min > run_max)) {
                    break;  // ranges overlap: keep windows separate
                }

                run_min = std::min(run_min, next_min);
                run_max = std::max(run_max, next_max);
                run_iterations +=
                    certs[run_end].window_end - certs[run_end].window_begin;
                ++run_end;
            }

            const long long batch_begin = s;
            const long long batch_end = std::min(
                static_cast<long long>(run_end) * window, N);

            #pragma omp parallel for schedule(static)
            for (long long i = batch_begin; i < batch_end; ++i) {
                A[static_cast<std::size_t>(
                    index[static_cast<std::size_t>(i)])] += work(i, work_scale);
            }

            if (expire_after_use) {
                for (std::size_t k = w; k < run_end; ++k) {
                    lease_manager.expire_any_component(
                        certs[k].region_id, static_cast<int>(k));
                }
            }
            w = run_end;
            continue;
        }
        else if (mode == ScheduleMode::AtomicParallel) {
            #pragma omp parallel for schedule(static)
            for (long long i = s; i < e; ++i) {
                const std::size_t target =
                    static_cast<std::size_t>(index[static_cast<std::size_t>(i)]);
                const std::uint64_t delta = work(i, work_scale);
                #pragma omp atomic update
                A[target] += delta;
            }
        } else if (mode == ScheduleMode::NearMemoryStaged) {
            execute_near_memory_window(index, s, e, A, near_memory_stats,
                                       certs[w].destination_min,
                                       certs[w].destination_span,
                                       req.work_scale);
        } else {
            for (long long i = s; i < e; ++i) {
                A[static_cast<std::size_t>(
                    index[static_cast<std::size_t>(i)])] += work(i, work_scale);
            }
        }
        if (expire_after_use) {
            lease_manager.expire_any_component(certs[w].region_id,
                                               static_cast<int>(w));
        }
        ++w;
    }
    if (expire_after_use) {
        lease_manager.expire_all();
    }
}

// ============================================================
// 10. VERSION 5 TEST AND BENCHMARK SUPPORT
// ============================================================

// Inspector-executor baseline (V3-style): validate one window,
// execute it immediately, then move on. No whole-region rejection
// guarantee: earlier windows may already have executed when a
// later window proves unsafe. Returns false if stopped early.
bool run_inspector_executor(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    Data& A
) {
    const int work_scale = req.work_scale;
    const ObjectGenerations generations{1, 1};
    const long long N = static_cast<long long>(index.size());
    const long long window = static_cast<long long>(req.window_size);

    for (long long s = 0; s < N; s += window) {
        const long long e = std::min(s + window, N);
        const Certificate cert = evaluate_window(
            req, index, A.size(),
            static_cast<int>(s / window), s, e, generations);

        if (cert.bounds_status != EvidenceStatus::Proved) {
            return false;  // stop; prior windows already executed
        }

        const Permission perm = determine_permission(cert, req);
        const ScheduleDecision decision =
            schedule_window(perm, e - s, req);

        if (decision.mode == ScheduleMode::ConflictFreeParallel) {
            #pragma omp parallel for schedule(static)
            for (long long i = s; i < e; ++i) {
                A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] += work(i, work_scale);
            }
        }
        else if (decision.mode == ScheduleMode::AtomicParallel) {
            #pragma omp parallel for schedule(static)
            for (long long i = s; i < e; ++i) {
                const std::size_t target =
                    static_cast<std::size_t>(index[static_cast<std::size_t>(i)]);
                const std::uint64_t delta = work(i, work_scale);
                #pragma omp atomic update
                A[target] += delta;
            }
        }
        else {
            for (long long i = s; i < e; ++i) {
                A[static_cast<std::size_t>(index[static_cast<std::size_t>(i)])] += work(i, work_scale);
            }
        }
    }
    return true;
}

struct BenchmarkSample {
    double sequential_ms = 0.0;
    double openmp_ms = 0.0;
    double version5_10_ms = 0.0;
    double validation_ms = 0.0;
    double execution_ms = 0.0;
    double total_ms = 0.0;

    long long total_iterations = 0;
    long long total_windows = 0;
    long long conflict_free_windows = 0;
    long long atomic_windows = 0;
    long long near_memory_windows = 0;
    long long sequential_windows = 0;
    long long unsafe_windows = 0;
    long long conflict_free_iterations = 0;
    long long atomic_iterations = 0;
    long long near_memory_iterations = 0;
    long long sequential_iterations = 0;
    long long unsafe_iterations = 0;
    double avg_certificate_bytes = 0.0;
    double near_memory_staging_ms = 0.0;
    double near_memory_merge_ms = 0.0;
    double near_memory_allocation_ms = 0.0;
    double near_memory_accumulation_ms = 0.0;
    double inspector_ms = 0.0;
    bool inspector_applicable = false;
    bool inspector_correct = false;
    long long leases_issued = 0;
    long long leases_expired = 0;
    long long leases_revoked = 0;
    long long near_memory_eligible_windows = 0;
    long long staging_mismatches = 0;

    bool correct = false;
    bool has_correctness_result = false;
    bool rejected_region = false;
    bool application_work_started = false;
    bool openmp_applicable = false;
    bool openmp_correct = false;
};

// Shared V5 pipeline used by single-run main and benchmark trials.
// Returns leases issued etc. via sample counters in caller.
struct V5RunResult {
    std::vector<Certificate> certs;
    std::vector<Permission> permissions;
    std::vector<ScheduleDecision> schedules;
    LeaseManager leases;
    bool rejected_region = false;
    bool certificates_valid = false;
    long long near_memory_eligible_windows = 0;

    // V5.6 validation-stage profile.
    double evidence_ms = 0.0;
    double certificate_validation_ms = 0.0;
    double permission_and_scheduling_ms = 0.0;
};

// ============================================================
// V5.5 ANALYTICAL COST MODEL
// ============================================================
// Calibrated from V5.4/V5.5 measurements (N=1M sweeps):
//   CPU parallel execution: ~8.2 ns/iteration at 1 thread,
//     scaling as threads^-0.45 (measured: 8.2 / 6.4 / 4.4 ns at
//     1/2/4 threads for atomic windows), PLUS a per-window
//     parallel-for overhead of ~8 us (measured: execution at
//     window 1024 exceeds window 4096 by ~7 ms per 1M iterations
//     at 4 threads, ~730 extra windows).
//   Dense staging: sequential accumulation ~9 ns/iteration
//     (work() ~8 ns + buffer access); merge ~0.5 ns/distinct.
//   Hash staging: ~19 ns/iteration (V5.4 unordered_map model).
// These are explicit model parameters, not claimed constants of
// nature; the estimator's job is a defensible, inspectable choice.
// V5.6: explicit, refittable cost-model parameters. The deployed
// values are the V5.5 calibration; --estimator-holdout refits them
// on a calibration set and evaluates on held-out configurations.
struct CostModel {
    double cpu_ns_per_iter = 8.2;
    double thread_exponent = 0.45;
    double window_overhead_ns = 8000.0;
    // Parallel-for overhead grows with the team size; fitted in V5.8.
    double window_overhead_per_thread_ns = 0.0;
    double staging_ns_per_iter = 9.0;
    double merge_ns_per_dest = 0.5;
    // Hash staging is slower than dense staging; the ratio is now a
    // fitted parameter (V5.8) rather than a hard-coded 2.1.
    double hash_staging_ratio = 2.1;
    // Work-scale sensitivity: extra ns per iteration per extra
    // work-scale unit. A coarse prior (work is latency-bound), not
    // a fitted constant; it makes the estimator respond to
    // work scale instead of assuming scale 1.
    double work_ns_per_scale = 8.0;
};

void save_cost_model(const CostModel& model, const std::string& path,
                     const std::string& calibration) {
    json data;
    data["cpu_ns_per_iter"] = model.cpu_ns_per_iter;
    data["thread_exponent"] = model.thread_exponent;
    data["window_overhead_ns"] = model.window_overhead_ns;
    data["window_overhead_per_thread_ns"] =
        model.window_overhead_per_thread_ns;
    data["staging_ns_per_iter"] = model.staging_ns_per_iter;
    data["merge_ns_per_dest"] = model.merge_ns_per_dest;
    data["hash_staging_ratio"] = model.hash_staging_ratio;
    data["work_ns_per_scale"] = model.work_ns_per_scale;
    data["calibration"] = calibration;

    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("Could not write cost model: " + path);
    }
    out << data.dump(2) << "\n";
}

CostModel load_cost_model(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open cost model: " + path);
    }
    json data;
    file >> data;

    CostModel model;
    model.cpu_ns_per_iter = data.at("cpu_ns_per_iter").get<double>();
    model.thread_exponent = data.at("thread_exponent").get<double>();
    model.window_overhead_ns = data.at("window_overhead_ns").get<double>();
    model.window_overhead_per_thread_ns =
        data.contains("window_overhead_per_thread_ns")
            ? data.at("window_overhead_per_thread_ns").get<double>()
            : 0.0;
    model.staging_ns_per_iter = data.at("staging_ns_per_iter").get<double>();
    model.merge_ns_per_dest = data.at("merge_ns_per_dest").get<double>();
    model.hash_staging_ratio =
        data.contains("hash_staging_ratio")
            ? data.at("hash_staging_ratio").get<double>()
            : 2.1;
    model.work_ns_per_scale =
        data.contains("work_ns_per_scale")
            ? data.at("work_ns_per_scale").get<double>()
            : 8.0;
    return model;
}


// Per-iteration cost at the current work scale.
double per_iter_at_work_scale(double base_ns, const CostModel& model,
                              int work_scale) {
    return base_ns +
           model.work_ns_per_scale *
               static_cast<double>(work_scale - 1);
}

struct CostEstimates {
    double cpu_atomic_ms = 0.0;
    double near_memory_ms = 0.0;
    bool dense_staging = false;
};

CostEstimates estimate_costs(const Certificate& cert,
                             const SemanticRequirements& req,
                             int threads,
                             const CostModel& model) {
    const long long iters = std::max<long long>(0, cert.window_end - cert.window_begin);
    const long long footprint = cert.distinct_destinations > 0
        ? cert.distinct_destinations : iters;
    const long long span = cert.destination_span;
    const bool dense = use_dense_staging(span, iters);

    const double threads_d = threads > 0 ? static_cast<double>(threads) : 1.0;
    CostEstimates est;
    est.dense_staging = dense;
    const double cpu_ns_per_iter =
        per_iter_at_work_scale(model.cpu_ns_per_iter, model, req.work_scale) *
        std::pow(threads_d, -model.thread_exponent);
    const double window_overhead_ns =
        model.window_overhead_ns +
        model.window_overhead_per_thread_ns * threads_d;
    est.cpu_atomic_ms =
        (static_cast<double>(iters) * cpu_ns_per_iter +
         window_overhead_ns) / 1e6;
    const double staging_ns_per_iter =
        per_iter_at_work_scale(model.staging_ns_per_iter, model, req.work_scale);
    est.near_memory_ms =
        (static_cast<double>(iters) *
             (dense ? staging_ns_per_iter
                    : staging_ns_per_iter *
                          model.hash_staging_ratio) +
         static_cast<double>(footprint) * model.merge_ns_per_dest) / 1e6;
    (void)req;
    return est;
}

bool near_memory_profitable(const Certificate& cert,
                            const SemanticRequirements& req,
                            int threads,
                            const CostModel& model,
                            CostEstimates* out_est = nullptr) {
    const CostEstimates est = estimate_costs(cert, req, threads, model);
    if (out_est) *out_est = est;
    return est.near_memory_ms < req.near_memory_margin * est.cpu_atomic_ms;
}

V5RunResult run_v5_pipeline(const SemanticRequirements& req,
                            const std::vector<int>& index,
                            const Data& A,
                            const ObjectGenerations& generations,
                            const CostModel& model) {
    V5RunResult out;

    const auto evidence_start = Clock::now();
    out.certs = evaluate_region(req, index, A, generations);
    const auto evidence_end = Clock::now();
    out.evidence_ms = milliseconds(evidence_start, evidence_end);

    const Component cpu = make_cpu_component();
    const Component near_memory = make_near_memory_component();

    const auto validation_stage_start = Clock::now();

    // V5.7: windows are validated independently, so validate them
    // across the OpenMP team. The reduction is deterministic (count
    // of failures), so the decision is identical to the serial loop.
    int invalid_certificates = 0;
    const long long window_total =
        static_cast<long long>(out.certs.size());

    #pragma omp parallel for schedule(static) reduction(+:invalid_certificates)
    for (long long w = 0; w < window_total; ++w) {
        std::string why;
        if (!validate_certificate(out.certs[static_cast<std::size_t>(w)],
                                  req, index, A.size(), generations, why)) {
            ++invalid_certificates;
        }
    }

    out.certificates_valid = (invalid_certificates == 0);

    const auto validation_stage_end = Clock::now();
    out.certificate_validation_ms =
        milliseconds(validation_stage_start, validation_stage_end);

    const auto lease_stage_start = Clock::now();

    out.permissions.reserve(out.certs.size());
    out.schedules.reserve(out.certs.size());

    bool any_unsafe = !out.certificates_valid;
    for (const auto& cert : out.certs) {
        if (cert.bounds_status != EvidenceStatus::Proved) any_unsafe = true;
    }
    out.rejected_region = any_unsafe;

    if (!any_unsafe) {
        for (const auto& cert : out.certs) {
            const Permission perm = determine_permission(cert, req);
            out.permissions.push_back(perm);
            const long long iters = cert.window_end - cert.window_begin;
            const bool nm_eligible =
                component_eligible(near_memory, perm, iters, req);
            if (nm_eligible) {
                ++out.near_memory_eligible_windows;
            }

            // V5.5 cost-aware component selection:
            //   Schedule(NM) requires Legal (permission+eligibility)
            //   AND Profitable (estimated NM cost < margin * CPU).
            // Profitability never overrides legality; when the
            // estimate is unavailable/unprofitable, the CPU path
            // above remains the safe fallback.
            bool select_near_memory = false;
            CostEstimates cost_est;
            // Only consider the near-memory lease when the window
            // will actually execute staged (meets the scheduling
            // threshold); otherwise the CPU lease + sequential
            // schedule path is used uniformly.
            if (perm == Permission::AtomicReduction && nm_eligible &&
                req.use_near_memory_model &&
                iters >= req.minimum_parallel_iterations) {
                switch (req.near_memory_policy) {
                    case SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible:
                        select_near_memory = true;
                        break;
                    case SemanticRequirements::NearMemoryPolicy::Never:
                        select_near_memory = false;
                        break;
                    case SemanticRequirements::NearMemoryPolicy::CostAware:
                        select_near_memory = near_memory_profitable(
                            cert, req, omp_get_max_threads(), model,
                            &cost_est);
                        break;
                }
            }
            if (select_near_memory) {
                const bool issued_nm =
                    out.leases.issue(cert, near_memory, perm, generations, req);
                if (issued_nm) {
                    if (iters >= req.minimum_parallel_iterations) {
                        std::string reason =
                            "Near-memory lease; staged reduction (model)";
                        if (req.near_memory_policy ==
                            SemanticRequirements::NearMemoryPolicy::CostAware) {
                            reason += "; est_nm_ms=" +
                                std::to_string(cost_est.near_memory_ms) +
                                " est_cpu_ms=" +
                                std::to_string(cost_est.cpu_atomic_ms) +
                                (cost_est.dense_staging ? "; dense-staging" : "; hash-staging");
                        }
                        out.schedules.push_back(
                            {ScheduleMode::NearMemoryStaged, reason});
                    }
                    else {
                        out.schedules.push_back(
                            {ScheduleMode::Sequential,
                             "Near-memory lease legal; below profitability threshold; sequential scheduled"});
                    }
                    continue;
                }
            }

            const bool issued =
                out.leases.issue(cert, cpu, perm, generations, req);
            if (issued) {
                out.schedules.push_back(schedule_window(perm, iters, req));
            }
            else {
                // No eligible component for this permission: legal
                // evidence exists (bounds proved), so the safe
                // fallback is conventional sequential execution.
                out.schedules.push_back(
                    {ScheduleMode::Sequential,
                     "No eligible component for permission; sequential fallback"});
            }
        }
    } else {
        for (const auto& cert : out.certs) {
            out.permissions.push_back(determine_permission(cert, req));
            out.schedules.push_back({ScheduleMode::Sequential, "Region rejected"});
            (void)cert;
        }
    }

    const auto lease_stage_end = Clock::now();
    out.permission_and_scheduling_ms =
        milliseconds(lease_stage_start, lease_stage_end);

    return out;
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
    const std::string& distribution = "compact"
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

// Shared window accounting (V5.10): one source of truth for the
// execution-decision counters used by the single-run and trial paths.
struct DecisionAccounting {
    long long conflict_free_windows = 0;
    long long atomic_windows = 0;
    long long near_memory_windows = 0;
    long long sequential_windows = 0;
    long long unsafe_windows = 0;
    long long conflict_free_iterations = 0;
    long long atomic_iterations = 0;
    long long near_memory_iterations = 0;
    long long sequential_iterations = 0;
    long long unsafe_iterations = 0;
};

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
            case ScheduleMode::Sequential:
                ++acc.sequential_windows;
                acc.sequential_iterations += iters;
                break;
        }
    }
    return acc;
}

BenchmarkSample run_v5_trial_index(
    const std::vector<int>& index,
    const std::string& pattern,
    const SemanticRequirements& req,
    int threads,
    const CostModel& model
) {
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    const long long N = static_cast<long long>(index.size());

    BenchmarkSample sample;
    sample.total_iterations = N;
    const ObjectGenerations generations{1, 1};

    Data contract_result(static_cast<std::size_t>(N), 0);
    Data sequential_result(static_cast<std::size_t>(N), 0);
    Data parallel_result(static_cast<std::size_t>(N), 0);

    const bool malformed_input = (pattern == "out_of_bounds");

    const auto validation_start = Clock::now();
    V5RunResult pipeline = run_v5_pipeline(req, index, contract_result, generations, model);
    const auto validation_end = Clock::now();
    sample.validation_ms = milliseconds(validation_start, validation_end);

    sample.total_windows = static_cast<long long>(pipeline.certs.size());
    if (!pipeline.certs.empty()) {
        double cert_bytes_total = 0.0;
        for (const auto& c : pipeline.certs) cert_bytes_total += static_cast<double>(c.certificate_bytes);
        sample.avg_certificate_bytes =
            cert_bytes_total / static_cast<double>(pipeline.certs.size());
    }
    sample.rejected_region = pipeline.rejected_region;
    sample.near_memory_eligible_windows = pipeline.near_memory_eligible_windows;
    sample.leases_issued = pipeline.leases.issued;

    if (!sample.rejected_region) {
        const DecisionAccounting acc = account_decisions(
            pipeline.certs, pipeline.schedules, false);
        sample.conflict_free_windows = acc.conflict_free_windows;
        sample.conflict_free_iterations = acc.conflict_free_iterations;
        sample.atomic_windows = acc.atomic_windows;
        sample.atomic_iterations = acc.atomic_iterations;
        sample.near_memory_windows = acc.near_memory_windows;
        sample.near_memory_iterations = acc.near_memory_iterations;
        sample.sequential_windows = acc.sequential_windows;
        sample.sequential_iterations = acc.sequential_iterations;

        const auto sequential_start = Clock::now();
        run_sequential(index, sequential_result, req.work_scale);
        const auto sequential_end = Clock::now();
        sample.sequential_ms = milliseconds(sequential_start, sequential_end);

        if (pattern == "unique") {
            const auto parallel_start = Clock::now();
            run_parallel_conflictfree_baseline(index, parallel_result,
                                                 req.work_scale);
            const auto parallel_end = Clock::now();
            sample.openmp_ms = milliseconds(parallel_start, parallel_end);
            sample.openmp_applicable = true;
            sample.openmp_correct = (parallel_result == sequential_result);
        }

        if (!malformed_input) {
            Data inspector_result(static_cast<std::size_t>(N), 0);
            const auto inspector_start = Clock::now();
            const bool inspector_completed =
                run_inspector_executor(req, index, inspector_result);
            const auto inspector_end = Clock::now();
            sample.inspector_ms =
                milliseconds(inspector_start, inspector_end);
            sample.inspector_applicable = true;
            sample.inspector_correct =
                inspector_completed && (inspector_result == sequential_result);
        }

        NearMemoryStats nm_stats;
        const auto execution_start = Clock::now();
        execute_region_v5(req, index, contract_result, pipeline.certs,
                          pipeline.schedules, pipeline.leases, generations,
                          sample.application_work_started, nullptr, &nm_stats);
        sample.near_memory_staging_ms = nm_stats.staging_ms;
        sample.near_memory_merge_ms = nm_stats.merge_ms;
        sample.near_memory_allocation_ms = nm_stats.allocation_ms;
        sample.near_memory_accumulation_ms = nm_stats.accumulation_ms;

        // Direct assertion (V5.6 correction): the estimator's
        // predicted staging strategy must match the backend's
        // actual strategy for every staged window.
        long long expected_dense = 0;
        long long expected_hash = 0;
        for (std::size_t w = 0; w < pipeline.certs.size(); ++w) {
            if (pipeline.schedules[w].mode != ScheduleMode::NearMemoryStaged) {
                continue;
            }
            const long long iters =
                pipeline.certs[w].window_end - pipeline.certs[w].window_begin;
            if (use_dense_staging(pipeline.certs[w].destination_span, iters)) {
                ++expected_dense;
            }
            else {
                ++expected_hash;
            }
        }
        const long long dense_diff =
            expected_dense > nm_stats.dense_staged_windows
                ? expected_dense - nm_stats.dense_staged_windows
                : nm_stats.dense_staged_windows - expected_dense;
        const long long hash_diff =
            expected_hash > nm_stats.hash_staged_windows
                ? expected_hash - nm_stats.hash_staged_windows
                : nm_stats.hash_staged_windows - expected_hash;
        sample.staging_mismatches = dense_diff + hash_diff;
        const auto execution_end = Clock::now();
        sample.execution_ms = milliseconds(execution_start, execution_end);

        sample.leases_expired = pipeline.leases.expired;
        sample.leases_revoked = pipeline.leases.revoked;

        if (!malformed_input) {
            sample.correct = (contract_result == sequential_result);
            sample.has_correctness_result = true;
        }
    } else {
        const DecisionAccounting acc = account_decisions(
            pipeline.certs, pipeline.schedules, true);
        sample.unsafe_windows = acc.unsafe_windows;
        sample.unsafe_iterations = acc.unsafe_iterations;
        sample.correct = true;
        sample.has_correctness_result = true;
        sample.leases_issued = 0;
    }

    sample.total_ms = sample.validation_ms + sample.execution_ms;
    sample.version5_10_ms = sample.total_ms;
    return sample;
}

BenchmarkSample run_v5_trial(
    long long N,
    const std::string& pattern,
    const SemanticRequirements& req,
    int threads,
    const CostModel& model,
    const std::string& distribution = "compact"
) {
    return run_v5_trial_index(
        generate_workload(N, req.window_size, pattern, distribution),
        pattern, req, threads, model);
}

struct BenchmarkStats {
    double mean = 0.0;
    double median = 0.0;
    double stddev = 0.0;
    double min = 0.0;
    double max = 0.0;
};

BenchmarkStats summarize(std::vector<double> values) {
    BenchmarkStats stats;

    if (values.empty()) {
        return stats;
    }

    std::sort(values.begin(), values.end());

    stats.min = values.front();
    stats.max = values.back();

    const double sum =
        std::accumulate(values.begin(), values.end(), 0.0);

    stats.mean = sum / static_cast<double>(values.size());

    const std::size_t n = values.size();

    if (n % 2 == 0) {
        stats.median =
            (values[n / 2 - 1] + values[n / 2]) / 2.0;
    }
    else {
        stats.median = values[n / 2];
    }

    double squared_difference_sum = 0.0;

    for (double value : values) {
        const double difference = value - stats.mean;
        squared_difference_sum += difference * difference;
    }

    // Sample standard deviation.
    if (n > 1) {
        stats.stddev =
            std::sqrt(squared_difference_sum /
                      static_cast<double>(n - 1));
    }

    return stats;
}

void print_stats(
    const std::string& label,
    const std::vector<double>& values
) {
    const BenchmarkStats stats = summarize(values);

    std::cout
        << label
        << " mean_ms=" << stats.mean
        << " median_ms=" << stats.median
        << " stddev_ms=" << stats.stddev
        << "\\n";
}

// ============================================================
// V5.1 ADVERSARIAL TESTS
// ============================================================
// 1. Forged certificate (bounds + distinctness) must be rejected
//    by the independent validator even with a corrected size field.
// 2. Stale lease: mutate a generation after issuance; leases are
//    revoked, execution is prevented, sequential fallback correct.
// 3. Insufficient evidence: tiny budget -> Unknown (not Disproved),
//    no permission/lease.
// 4. conflict_free="required" never degrades to atomic.
// 5. Strict reduction semantics gate atomic eligibility.
// 6. Lease identity is (region, window, component).

int run_adversarial_tests(const SemanticRequirements& base_req) {
    int failures = 0;
    auto check = [&failures](bool ok, const std::string& name) {
        std::cout << (ok ? "PASS: " : "FAIL: ") << name << "\n";
        if (!ok) ++failures;
    };

    SemanticRequirements req = base_req;
    req.window_size = 4;
    req.max_inspected_elements = 4096;
    req.max_certificate_bytes = 4096;
    req.minimum_parallel_iterations = 1;
    const ObjectGenerations gen{1, 1};
    const Component cpu = make_cpu_component();

    // --- 1a. Forged bounds claim ---
    {
        const std::vector<int> idx = {0, 99, 1, 2};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        check(cert.bounds_status == EvidenceStatus::Disproved,
              "forged-bounds setup: evaluator disproves bounds");
        cert.bounds_status = EvidenceStatus::Proved;
        cert.distinct_status = EvidenceStatus::Proved;
        cert.claims = {"bounded_indices_proved", "distinct_write_indices_proved"};
        cert.inspected_elements = 4;
        cert.distinct_destinations = 4;
        cert.certificate_bytes = measure_certificate_bytes(cert);
        std::string why;
        check(!validate_certificate(cert, req, idx, 4, gen, why),
              "forged bounds certificate rejected (" + why + ")");
    }

    // --- 1b. Forged distinctness claim ---
    {
        const std::vector<int> idx = {0, 0, 1, 2};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        check(cert.distinct_status == EvidenceStatus::Disproved,
              "forged-distinct setup: evaluator disproves distinctness");
        cert.distinct_status = EvidenceStatus::Proved;
        cert.claims = {"bounded_indices_proved", "distinct_write_indices_proved"};
        cert.distinct_destinations = 4;
        cert.certificate_bytes = measure_certificate_bytes(cert);
        std::string why;
        check(!validate_certificate(cert, req, idx, 4, gen, why),
              "forged distinctness certificate rejected (" + why + ")");
    }

    // --- 1c. Genuine certificate accepted ---
    {
        const std::vector<int> idx = {0, 1, 2, 3};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        std::string why;
        check(validate_certificate(cert, req, idx, 4, gen, why),
              "genuine certificate accepted");
    }

    // --- 2. Stale lease / revocation + fallback ---
    {
        const std::vector<int> idx = {0, 1, 2, 3, 0, 1, 2, 3};
        Data A(4, 0), expected(4, 0);
        run_sequential(idx, expected, 1);

        auto certs = evaluate_region(req, idx, A, gen);
        LeaseManager manager;
        bool all_issued = true;
        for (const auto& c : certs) {
            const Permission perm = determine_permission(c, req);
            all_issued &= manager.issue(c, cpu, perm, gen, req);
        }
        check(all_issued && manager.issued == 2, "stale-lease setup: leases issued");

        ObjectGenerations mutated = gen;
        mutated.data_generation++;  // simulate object mutation
        manager.revoke_stale(mutated);
        check(manager.revoked == 2 &&
                  !manager.is_usable(1, 0, 0, mutated) &&
                  !manager.is_usable(1, 1, 0, mutated),
              "stale leases revoked after generation change");

        std::vector<ScheduleDecision> schedules(
            certs.size(), {ScheduleMode::ConflictFreeParallel, "test"});
        bool started = true;
        execute_region_v5(req, idx, A, certs, schedules, manager, mutated, started);
        check(!started, "execution prevented with revoked leases");
        check(A == Data(4, 0), "no application work performed with revoked leases");

        run_sequential(idx, A, 1);
        check(A == expected, "sequential fallback correct after revocation");
    }

    // --- 3. Insufficient evidence (budget) ---
    {
        SemanticRequirements tiny = req;
        tiny.max_inspected_elements = 2;
        const std::vector<int> idx(4, 0);
        Certificate cert = evaluate_window(tiny, idx, 4, 0, 0, 4, gen);
        check(cert.bounds_status == EvidenceStatus::Unknown &&
                  cert.distinct_status == EvidenceStatus::Unknown,
              "budget exhaustion yields Unknown, not Disproved");
        LeaseManager manager;
        const Permission perm = determine_permission(cert, tiny);
        check(perm == Permission::None &&
                  !manager.issue(cert, cpu, perm, gen, tiny) &&
                  manager.issued == 0,
              "no permission or lease from insufficient evidence");
    }

    // --- 4. conflict_free=required never degrades to atomic ---
    {
        SemanticRequirements required = req;
        required.conflict_free = "required";
        const std::vector<int> idx = {0, 0, 1, 2};
        Certificate cert = evaluate_window(required, idx, 4, 0, 0, 4, gen);
        check(cert.bounds_status == EvidenceStatus::Proved &&
                  cert.distinct_status == EvidenceStatus::Disproved &&
                  determine_permission(cert, required) ==
                      Permission::SequentialConventional,
              "required conflict-free -> sequential, never atomic");
    }

    // --- 5. Strict reduction semantics gate atomic eligibility ---
    {
        const std::vector<int> idx = {0, 0, 1, 2};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        const Permission perm = determine_permission(cert, req);
        check(perm == Permission::AtomicReduction &&
                  component_eligible(cpu, perm, 4, req),
              "integer modular addition: atomic eligible");

        SemanticRequirements relaxed = req;
        relaxed.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointRelaxed;
        relaxed.numerical_mode = "strict";
        check(!component_eligible(cpu, perm, 4, relaxed),
              "relaxed FP semantics: integer CPU not eligible");
    }

    // --- 6. Lease identity (region, window, component) ---
    {
        const std::vector<int> idx = {0, 1, 2, 3};
        Certificate c1 = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        Certificate c2 = c1;
        c2.region_id = 2;
        c2.certificate_bytes = measure_certificate_bytes(c2);
        LeaseManager manager;
        const Permission perm = Permission::ConflictFreeParallel;
        manager.issue(c1, cpu, perm, gen, req);
        SemanticRequirements req2 = req;
        req2.region_id = 2;
        manager.issue(c2, cpu, perm, gen, req2);
        check(manager.find(1, 0, 0) != nullptr &&
                  manager.find(2, 0, 0) != nullptr &&
                  manager.find(1, 0, 0) != manager.find(2, 0, 0) &&
                  manager.find(1, 0, 1) == nullptr,
              "leases distinguished by region/window/component");
        manager.revoke_window(1, 0, 0);
        check(!manager.is_usable(1, 0, 0, gen) &&
                  manager.is_usable(2, 0, 0, gen),
              "revoking one region's lease leaves the other usable");
    }

    // --- 7. Ineligible atomic permission -> sequential fallback ---
    {
        SemanticRequirements fp = req;
        fp.reduction_semantics =
            SemanticRequirements::ReductionSemantics::FloatingPointStrict;
        const BenchmarkSample sample =
            run_v5_trial(8, "collide", fp, 1, CostModel{});
        check(sample.correct && sample.application_work_started &&
                  sample.atomic_windows == 0 && sample.sequential_windows > 0,
              "ineligible atomic permission falls back to sequential, correct");
    }

    // --- 8. Concurrent mutation DURING leased execution ---
    // Mutator synchronises on the lease ownership mutex: while
    // execution holds it, mutation/invalidation cannot interleave
    // between generation check and use (TOCTOU model).
    {
        const std::vector<int> idx = {0, 1, 2, 3, 3, 2, 1, 0};
        Data A(4, 0), expected(4, 0);
        run_sequential(idx, expected, 1);

        auto certs = evaluate_region(req, idx, A, gen);
        LeaseManager manager;
        for (const auto& c : certs) {
            manager.issue(c, cpu, determine_permission(c, req), gen, req);
        }
        std::vector<ScheduleDecision> schedules(
            certs.size(), {ScheduleMode::ConflictFreeParallel, "test"});

        std::atomic<int> seq{0};
        std::atomic<bool> inside{false};
        std::atomic<bool> attempting{false};
        ObjectGenerations mutated = gen;

        std::function<void()> hook = [&]() {
            inside.store(true);
            seq.store(1);
            while (!attempting.load()) std::this_thread::yield();
        };

        bool started = false;
        std::thread worker([&]() {
            execute_region_v5(req, idx, A, certs, schedules, manager, gen,
                              started, &hook);
        });
        std::thread mutator([&]() {
            while (!inside.load()) std::this_thread::yield();
            attempting.store(true);
            std::lock_guard<std::mutex> lock(*manager.ownership_mutex);
            mutated.data_generation++;
            seq.store(2);
            manager.revoke_stale(mutated);
        });
        worker.join();
        mutator.join();

        check(started && A == expected,
              "concurrent mutation during execution: leased work completes correctly");
        check(seq.load() == 2,
              "concurrent mutation sequenced after in-lock execution point");
        check(manager.revoked == 0,
              "mutation after execution: leases already expired, none revoked mid-flight");
    }

    // --- 9. Concurrent mutation COMPLETED before execution ---
    {
        const std::vector<int> idx = {0, 1, 2, 3, 3, 2, 1, 0};
        Data A(4, 0), expected(4, 0);
        run_sequential(idx, expected, 1);

        auto certs = evaluate_region(req, idx, A, gen);
        LeaseManager manager;
        for (const auto& c : certs) {
            manager.issue(c, cpu, determine_permission(c, req), gen, req);
        }
        ObjectGenerations mutated = gen;
        std::thread mutator([&]() {
            std::lock_guard<std::mutex> lock(*manager.ownership_mutex);
            mutated.data_generation++;
            manager.revoke_stale(mutated);
        });
        mutator.join();

        std::vector<ScheduleDecision> schedules(
            certs.size(), {ScheduleMode::ConflictFreeParallel, "test"});
        bool started = true;
        execute_region_v5(req, idx, A, certs, schedules, manager, mutated, started);
        check(!started && A == Data(4, 0) &&
                  manager.revoked == static_cast<long long>(certs.size()),
              "mutation before execution: leases revoked, no work");

        run_sequential(idx, A, 1);
        check(A == expected,
              "mutation before execution: sequential fallback correct");
    }

    // --- 10. Near-memory staged execution correctness ---
    {
        const std::vector<int> idx = {0, 0, 1, 1, 2, 2};
        Data staged(3, 0), expected(3, 0);
        run_sequential(idx, expected, 1);
        NearMemoryStats stats;
        execute_near_memory_window(idx, 0, 6, staged, &stats, -1, 0, 1);
        check(staged == expected && stats.staged_windows == 1,
              "near-memory staged reduction correct on duplicates");
    }

    // --- 11. Cost estimator ordering (V5.5, recalibrated) ---
    {
        // 4096-iteration colliding window: footprint/span 2048.
        std::vector<int> idx(4096);
        for (int i = 0; i < 4096; ++i) idx[static_cast<std::size_t>(i)] = i / 2;
        SemanticRequirements big_req = req;
        big_req.window_size = 4096;
        Certificate cert = evaluate_window(big_req, idx, 4096, 0, 0, 4096, gen);
        const CostEstimates one_thread =
            estimate_costs(cert, req, 1, CostModel{});
        const CostEstimates many_threads =
            estimate_costs(cert, req, 16, CostModel{});
        check(cert.distinct_status == EvidenceStatus::Disproved &&
                  one_thread.near_memory_ms < one_thread.cpu_atomic_ms &&
                  many_threads.cpu_atomic_ms < many_threads.near_memory_ms,
              "cost estimator: near-memory wins at 1 thread, CPU at 16");
    }

    // --- 12. Forged footprint-span certificate rejected ---
    {
        const std::vector<int> idx = {0, 1, 2, 3};
        Certificate cert = evaluate_window(req, idx, 4, 0, 0, 4, gen);
        cert.destination_span += 10;
        cert.certificate_bytes = measure_certificate_bytes(cert);
        std::string why;
        check(!validate_certificate(cert, req, idx, 4, gen, why),
              "forged span certificate rejected (" + why + ")");
    }

    // --- 13. Dense hint mismatch falls back to hash staging ---
    {
        const std::vector<int> idx = {5, 6, 5};
        Data staged(8, 0), expected(8, 0);
        run_sequential(idx, expected, 1);
        NearMemoryStats stats;
        // Deliberately wrong hint range [0, 2): destinations 5,6 are
        // outside it, so dense staging must be abandoned safely.
        execute_near_memory_window(idx, 0, 3, staged, &stats, 0, 2, 1);
        check(staged == expected && stats.hash_staged_windows == 1 &&
                  stats.dense_staged_windows == 0,
              "dense hint mismatch falls back to hash staging, correct");
    }

    std::cout << (failures == 0 ? "ALL ADVERSARIAL TESTS PASSED\n"
                                : "ADVERSARIAL TESTS FAILED\n");
    return failures;
}

// ============================================================
// V5.4 CONFLICT-DENSITY SWEEP
// ============================================================
// Varies the fraction of colliding windows and compares the
// near-memory staged backend against CPU atomic execution for
// the same windows. This asks when staging beats atomics.

void run_conflict_sweep(
    const std::string& contract_filename,
    long long N,
    const CostModel& model
) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    SemanticRequirements base_req = load_requirements(contract_filename);
    const ObjectGenerations generations{1, 1};

    const std::vector<int> densities = {0, 1, 10, 25, 50, 75, 100};
    const std::vector<int> window_sizes = {256, 1024, 4096, 16384};
    const std::vector<int> thread_counts = {1, 2, 4};

    constexpr int warmup_trials = 3;
    constexpr int measured_trials = 10;

    std::cout << "conflict_sweep_warmup_trials=" << warmup_trials
              << " conflict_sweep_measured_trials=" << measured_trials
              << " N=" << N << "\n";
    std::cout << "density_percent,window_size,threads,implementation,"
                 "mean_ms,median_ms,stddev_ms,min_ms,max_ms,"
                 "evidence_validation_mean_ms,execution_mean_ms,"
                 "near_memory_staging_mean_ms,near_memory_merge_mean_ms,"
                 "correct_count\n";

    for (int density : densities) {
        for (int window_size : window_sizes) {
            SemanticRequirements req_base = base_req;
            req_base.window_size = window_size;
            if (req_base.max_inspected_elements < window_size) {
                req_base.max_inspected_elements = window_size;
            }

            // Controlled-conflict input: a deterministic subset of
            // windows collide (local/2), the rest are unique.
            std::vector<int> index(static_cast<std::size_t>(N));
            for (long long i = 0; i < N; ++i) {
                const long long w = i / window_size;
                const long long local = i % window_size;
                const bool colliding =
                    ((w * 37) % 100) < density;
                index[static_cast<std::size_t>(i)] = colliding
                    ? static_cast<int>(w * window_size + local / 2)
                    : static_cast<int>(i);
            }
            Data expected(static_cast<std::size_t>(N), 0);
            run_sequential(index, expected, 1);

            for (int threads : thread_counts) {
                // V5.5: always-near-memory vs always-CPU-atomic vs
                // cost-aware selection vs inspector-executor.
                struct SweepImpl {
                    const char* name;
                    SemanticRequirements::NearMemoryPolicy policy;
                    bool inspector_executor;
                };
                const std::vector<SweepImpl> impls = {
                    {"near_memory", SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible, false},
                    {"cpu_atomic", SemanticRequirements::NearMemoryPolicy::Never, false},
                    {"cost_aware", SemanticRequirements::NearMemoryPolicy::CostAware, false},
                    {"inspector_executor", SemanticRequirements::NearMemoryPolicy::CostAware, true},
                };
                for (const auto& impl : impls) {
                    SemanticRequirements req = req_base;
                    req.use_near_memory_model = true;
                    req.near_memory_policy = impl.policy;

                    omp_set_dynamic(0);
                    omp_set_num_threads(threads);

                    std::vector<double> totals, validations, executions,
                        stagings, merges;
                    int correct_count = 0;

                    auto one_trial = [&]() {
                        Data result(static_cast<std::size_t>(N), 0);
                        NearMemoryStats stats;
                        bool started = false;
                        if (impl.inspector_executor) {
                            const auto t0 = Clock::now();
                            const bool completed =
                                run_inspector_executor(req, index, result);
                            const auto t1 = Clock::now();
                            totals.push_back(milliseconds(t0, t1));
                            validations.push_back(0.0);
                            executions.push_back(milliseconds(t0, t1));
                            stagings.push_back(0.0);
                            merges.push_back(0.0);
                            if (completed && result == expected) ++correct_count;
                            return;
                        }
                        const auto t0 = Clock::now();
                        V5RunResult pipeline = run_v5_pipeline(
                            req, index, result, generations, model);
                        const auto t1 = Clock::now();
                        if (!pipeline.rejected_region) {
                            execute_region_v5(req, index, result,
                                              pipeline.certs,
                                              pipeline.schedules,
                                              pipeline.leases, generations,
                                              started, nullptr, &stats);
                        }
                        const auto t2 = Clock::now();
                        totals.push_back(milliseconds(t0, t2));
                        validations.push_back(milliseconds(t0, t1));
                        executions.push_back(milliseconds(t1, t2));
                        stagings.push_back(stats.staging_ms);
                        merges.push_back(stats.merge_ms);
                        if (started && result == expected) ++correct_count;
                    };

                    for (int w = 0; w < warmup_trials; ++w) one_trial();
                    totals.clear(); validations.clear(); executions.clear();
                    stagings.clear(); merges.clear();
                    correct_count = 0;
                    omp_set_num_threads(threads);
                    for (int t = 0; t < measured_trials; ++t) one_trial();

                    const auto total = summarize(totals);
                    const auto val = summarize(validations);
                    const auto exe = summarize(executions);
                    const auto stg = summarize(stagings);
                    const auto mrg = summarize(merges);
                    std::cout << density << "," << window_size << ","
                              << threads << ","
                              << impl.name
                              << "," << total.mean << "," << total.median
                              << "," << total.stddev << "," << total.min
                              << "," << total.max << "," << val.mean << ","
                              << exe.mean << "," << stg.mean << "," << mrg.mean
                              << "," << correct_count << "\n";
                }
            }
        }
    }
}

// ============================================================
// V5.6 ESTIMATOR HOLD-OUT EVALUATION
// ============================================================
// The cost model is refitted on a calibration set and evaluated on
// validation/test configurations that were not used for fitting.
// Metrics: prediction error per backend, strategy decision
// accuracy, and regret R = (T_selected - T_best) / T_best.

struct HoldoutConfig {
    int window_size = 4096;
    int duplicate_factor = 2;
    int threads = 4;
    std::string distribution = "compact";
    std::string split = "test";
    long long iterations = 0;  // 0 = use the command-line N
};

struct HoldoutMeasurement {
    HoldoutConfig config;
    long long iterations = 0;
    long long windows = 0;
    long long distinct_total = 0;
    // Iterations expected to use dense vs hash staging under the
    // deployed span rule, so the fitted model matches the estimator
    // actually used (hash staging is modelled at 2.1x dense).
    long long dense_iterations = 0;
    long long hash_iterations = 0;
    double cpu_ms = 0.0;
    double near_memory_ms = 0.0;
};

std::vector<int> generate_holdout_index(long long N, int window_size,
                                        int duplicate_factor,
                                        const std::string& distribution) {
    std::vector<int> index(static_cast<std::size_t>(N));
    const long long destinations_per_window =
        std::max<long long>(1, window_size / duplicate_factor);
    for (long long i = 0; i < N; ++i) {
        const long long window = i / window_size;
        const long long local = i % window_size;
        long long dest = window * window_size +
                         (local % destinations_per_window);
        if (distribution == "wide") {
            dest = (dest * 7919) % N;
        }
        else if (distribution == "graph") {
            // Workload-family holdout: graph-style paired edges.
            dest = ((i / 2) * 2654435761LL) % N;
        }
        index[static_cast<std::size_t>(i)] = static_cast<int>(dest);
    }
    return index;
}

bool solve2x2(double s11, double s12, double s22,
              double t1, double t2, double& x, double& y) {
    const double det = s11 * s22 - s12 * s12;
    if (std::fabs(det) < 1e-300) {
        return false;
    }
    x = (t1 * s22 - t2 * s12) / det;
    y = (s11 * t2 - s12 * t1) / det;
    return true;
}

bool solve_linear(int k, const std::vector<double>& m_in,
                  const std::vector<double>& t_in,
                  std::vector<double>& x) {
    std::vector<std::vector<double>> a(
        static_cast<std::size_t>(k),
        std::vector<double>(static_cast<std::size_t>(k + 1), 0.0));
    for (int r = 0; r < k; ++r) {
        for (int c = 0; c < k; ++c) {
            a[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
                m_in[static_cast<std::size_t>(r * k + c)];
        }
        a[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)] =
            t_in[static_cast<std::size_t>(r)];
    }
    for (int col = 0; col < k; ++col) {
        int pivot = col;
        for (int r = col + 1; r < k; ++r) {
            if (std::fabs(a[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)]) >
                std::fabs(a[static_cast<std::size_t>(pivot)][static_cast<std::size_t>(col)])) {
                pivot = r;
            }
        }
        if (std::fabs(a[static_cast<std::size_t>(pivot)][static_cast<std::size_t>(col)]) < 1e-300) {
            return false;
        }
        if (pivot != col) std::swap(a[static_cast<std::size_t>(col)], a[static_cast<std::size_t>(pivot)]);
        for (int r = 0; r < k; ++r) {
            if (r == col) continue;
            const double factor =
                a[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)] /
                a[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)];
            for (int c = col; c <= k; ++c) {
                a[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] -=
                    factor * a[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)];
            }
        }
    }
    x.assign(static_cast<std::size_t>(k), 0.0);
    for (int r = 0; r < k; ++r) {
        x[static_cast<std::size_t>(r)] =
            a[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)] /
            a[static_cast<std::size_t>(r)][static_cast<std::size_t>(r)];
    }
    return true;
}

bool solve3x3(double m[3][3], double t[3], double x[3]) {
    double a[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) a[r][c] = m[r][c];
        a[r][3] = t[r];
    }
    for (int col = 0; col < 3; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::fabs(a[r][col]) > std::fabs(a[pivot][col])) pivot = r;
        }
        if (std::fabs(a[pivot][col]) < 1e-300) return false;
        if (pivot != col) {
            for (int c = 0; c < 4; ++c) std::swap(a[col][c], a[pivot][c]);
        }
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double factor = a[r][col] / a[col][col];
            for (int c = col; c < 4; ++c) a[r][c] -= factor * a[col][c];
        }
    }
    for (int r = 0; r < 3; ++r) x[r] = a[r][3] / a[r][r];
    return true;
}

HoldoutMeasurement measure_holdout_config(
    long long default_N,
    const HoldoutConfig& config,
    const SemanticRequirements& base_req
) {
    const long long N =
        config.iterations > 0 ? config.iterations : default_N;

    HoldoutMeasurement m;
    m.config = config;
    m.iterations = N;

    const std::vector<int> index = generate_holdout_index(
        N, config.window_size, config.duplicate_factor,
        config.distribution);

    // Region features: window count and total distinct destinations.
    for (long long s = 0; s < N;
         s += static_cast<long long>(config.window_size)) {
        const long long e = std::min(
            s + static_cast<long long>(config.window_size), N);
        std::vector<int> w(
            index.begin() + static_cast<std::ptrdiff_t>(s),
            index.begin() + static_cast<std::ptrdiff_t>(e));
        std::sort(w.begin(), w.end());
        m.distinct_total += static_cast<long long>(
            std::unique(w.begin(), w.end()) - w.begin());

        const long long iters = e - s;
        const long long span = w.empty() ? 0 : (w.back() - w.front() + 1);
        if (use_dense_staging(span, iters)) {
            m.dense_iterations += iters;
        } else {
            m.hash_iterations += iters;
        }

        ++m.windows;
    }


    SemanticRequirements req = base_req;
    req.window_size = config.window_size;
    req.minimum_parallel_iterations = 0;  // exercise every window

    constexpr int warmup = 2;
    constexpr int trials = 8;

    auto measure = [&](SemanticRequirements::NearMemoryPolicy policy) {
        req.near_memory_policy = policy;
        for (int w = 0; w < warmup; ++w) {
            run_v5_trial_index(index, "collide", req, config.threads,
                               CostModel{});
        }
        std::vector<double> values;
        for (int t = 0; t < trials; ++t) {
            values.push_back(
                run_v5_trial_index(index, "collide", req, config.threads,
                                   CostModel{})
                    .execution_ms);
        }
        return summarize(values).mean;
    };

    m.cpu_ms = measure(
        SemanticRequirements::NearMemoryPolicy::Never);
    m.near_memory_ms = measure(
        SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible);

    return m;
}

void run_estimator_holdout(const std::string& contract_filename,
                           long long N) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    const SemanticRequirements base_req =
        load_requirements(contract_filename);

    // No (window, duplicate factor, distribution) triple repeats
    // across splits, so no workload instance is shared between
    // calibration and evaluation.
    // Expanded for V5.8. No (window, duplicate factor, distribution)
    // triple repeats across splits, so no workload instance is shared
    // between calibration and evaluation.
    const std::vector<HoldoutConfig> configs = {
        // Calibration set (7).
        {1024, 2, 1, "compact", "calibration"},
        {1024, 3, 4, "compact", "calibration"},
        {4096, 2, 1, "compact", "calibration"},
        {4096, 4, 4, "compact", "calibration"},
        {4096, 2, 4, "wide", "calibration"},
        {2048, 2, 4, "compact", "calibration"},
        {2048, 3, 1, "wide", "calibration"},
        // Validation set (4): unseen window sizes / distributions
        // and one unseen iteration count.
        {256, 2, 2, "compact", "validation"},
        {512, 2, 2, "compact", "validation"},
        {1024, 2, 2, "wide", "validation"},
        {4096, 3, 2, "compact", "validation", 400000},
        // Test set (7): unseen duplicate factors, distributions, a
        // workload-family holdout (graph), and unseen N.
        {1024, 4, 4, "compact", "test"},
        {1024, 4, 4, "wide", "test"},
        {4096, 4, 2, "wide", "test"},
        {4096, 2, 2, "graph", "test"},
        {1024, 2, 2, "graph", "test"},
        {2048, 3, 4, "compact", "test", 100000},
        {512, 3, 1, "wide", "test", 400000},
    };

    std::cout << "estimator_holdout N=" << N
              << " margin=" << base_req.near_memory_margin << "\n";
    std::cout << "config collection: 2 warm-up + 8 measured trials per backend\n";

    std::vector<HoldoutMeasurement> measurements;
    measurements.reserve(configs.size());

    for (const auto& config : configs) {
        measurements.push_back(
            measure_holdout_config(N, config, base_req));
    }

    // -------------------------
    // Fit on the calibration set.
    // -------------------------
    CostModel fitted;

    // CPU: t = a * (N * threads^-b) + c * windows. Grid-search b and
    // solve the linear parameters for each b.
    double best_b = 0.0;
    double best_a = 0.0;
    double best_c = 0.0;
    double best_thread_overhead = 0.0;
    double best_sse = std::numeric_limits<double>::max();

    // CPU: t = a*N*threads^-b + c*W + d*W*threads.
    // The last term lets per-window parallel-for overhead grow with
    // the team size instead of being fixed at its 4-thread value.
    for (int b_step = 0; b_step <= 100; ++b_step) {
        const double b = static_cast<double>(b_step) / 100.0;
        double mom[3][3] = {};
        double rhs[3] = {};

        for (const auto& m : measurements) {
            if (m.config.split != "calibration") continue;
            const double threads = static_cast<double>(m.config.threads);
            const double x[3] = {
                static_cast<double>(m.iterations) * std::pow(threads, -b),
                static_cast<double>(m.windows),
                static_cast<double>(m.windows) * threads
            };
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) mom[r][c] += x[r] * x[c];
                rhs[r] += x[r] * m.cpu_ms;
            }
        }

        double coef[3] = {};
        if (!solve3x3(mom, rhs, coef)) continue;

        double sse = 0;
        for (const auto& m : measurements) {
            if (m.config.split != "calibration") continue;
            const double threads = static_cast<double>(m.config.threads);
            const double pred =
                coef[0] * static_cast<double>(m.iterations) * std::pow(threads, -b) +
                coef[1] * static_cast<double>(m.windows) +
                coef[2] * static_cast<double>(m.windows) * threads;
            const double diff = pred - m.cpu_ms;
            sse += diff * diff;
        }

        if (sse < best_sse) {
            best_sse = sse;
            best_b = b;
            best_a = coef[0];
            best_c = coef[1];
            best_thread_overhead = coef[2];
        }
    }

    fitted.thread_exponent = best_b;
    // Convert ns-scale features to ms units: measurements are ms,
    // x1 ~ 1e6*threads, so a is in ms units. Degrees of freedom are
    // absorbed into the parameters (they are reported as fitted
    // ms-coefficients, not physical ns constants).
    fitted.cpu_ns_per_iter = best_a * 1e6;      // ms/iteration -> ns
    fitted.window_overhead_ns = best_c * 1e6;   // ms/window -> ns
    fitted.window_overhead_per_thread_ns =
        best_thread_overhead * 1e6;             // ms/window/thread -> ns

    // Near-memory (V5.8): t = d*dense_iters + h*hash_iters + e*distinct.
    // Fitting the hash coefficient separately (rather than assuming
    // 2.1x dense) removes the largest source of absolute prediction error.
    double mom[3][3] = {};
    double rhs[3] = {};
    for (const auto& m : measurements) {
        if (m.config.split != "calibration") continue;
        const double x[3] = {
            static_cast<double>(m.dense_iterations),
            static_cast<double>(m.hash_iterations),
            static_cast<double>(m.distinct_total)
        };
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) mom[r][c] += x[r] * x[c];
            rhs[r] += x[r] * m.near_memory_ms;
        }
    }
    double coef[3] = {};
    if (!solve3x3(mom, rhs, coef)) {
        throw std::runtime_error("Estimator fit failed (degenerate near-memory data)");
    }
    fitted.staging_ns_per_iter = coef[0] * 1e6;
    fitted.merge_ns_per_dest = coef[2] * 1e6;

    double hash_ratio = coef[0] > 0.0 ? coef[1] / coef[0] : 2.1;
    if (!(hash_ratio >= 1.0 && hash_ratio <= 8.0)) {
        std::cout << "  warning: fitted hash/dense ratio " << hash_ratio
                  << " outside [1, 8]; using 2.1\n";
        hash_ratio = 2.1;
    }
    fitted.hash_staging_ratio = hash_ratio;

    std::cout << "\nFitted model (calibration set only)\n";
    std::cout << "  cpu base coefficient: "
              << fitted.cpu_ns_per_iter << " ns/iter\n";
    std::cout << "  thread exponent: " << fitted.thread_exponent << "\n";
    std::cout << "  window overhead: "
              << fitted.window_overhead_ns << " ns/window\n";
    std::cout << "  window overhead per thread: "
              << fitted.window_overhead_per_thread_ns
              << " ns/window/thread\n";
    std::cout << "  staging: "
              << fitted.staging_ns_per_iter << " ns/iter\n";
    std::cout << "  merge: "
              << fitted.merge_ns_per_dest << " ns/distinct\n";
    std::cout << "  hash/dense staging ratio: "
              << fitted.hash_staging_ratio << "\n";

    // The fitted model is used explicitly for evaluation below and
    // exported so later runs can use exactly the evaluated model.

    const char* model_out_env = std::getenv("SEMANTIC_LEASES_COST_MODEL_OUT");
    const std::string model_path =
        model_out_env ? model_out_env : "cost_model_fitted.json";
    const std::string calibration =
        "estimator-holdout N=" + std::to_string(N) +
        " margin=" + std::to_string(base_req.near_memory_margin);

    save_cost_model(fitted, model_path, calibration);

    std::cout << "\nFitted model used for evaluation: YES\n";
    std::cout << "Fitted model exported to: " << model_path << "\n";
    std::cout << "Load with: SEMANTIC_LEASES_COST_MODEL=" << model_path << "\n";

    // -------------------------
    // Evaluate held-out sets.
    // -------------------------
    std::cout
        << "\nsplit,window,dup_factor,threads,distribution,"
        << "pred_cpu_ms,actual_cpu_ms,pred_nm_ms,actual_nm_ms,"
        << "selected,best,regret,cpu_rel_error,nm_rel_error\n";

    struct SplitSummary {
        int decisions = 0;
        int correct_decisions = 0;
        int near_memory_selected = 0;
        double regret_sum = 0.0;
        double regret_max = 0.0;
        int regret_over_5pct = 0;
        std::vector<double> regrets;
        double cpu_error_sum = 0.0;
        double nm_error_sum = 0.0;
    };
    std::map<std::string, SplitSummary> summaries;

    for (const auto& m : measurements) {
        if (m.config.split == "calibration") continue;

        const double threads_d =
            static_cast<double>(m.config.threads);
        const double x1 = static_cast<double>(m.iterations) *
            std::pow(threads_d, -fitted.thread_exponent);
        const double x2 = static_cast<double>(m.windows);
        const double pred_cpu =
            (fitted.cpu_ns_per_iter * x1 +
             fitted.window_overhead_ns * x2 +
             fitted.window_overhead_per_thread_ns * x2 * threads_d) / 1e6;
        const double pred_nm =
            (fitted.staging_ns_per_iter *
                 static_cast<double>(m.dense_iterations) +
             fitted.staging_ns_per_iter * fitted.hash_staging_ratio *
                 static_cast<double>(m.hash_iterations) +
             fitted.merge_ns_per_dest *
                 static_cast<double>(m.distinct_total)) / 1e6;

        const bool select_nm =
            pred_nm < base_req.near_memory_margin * pred_cpu;
        const bool actual_nm = m.near_memory_ms < m.cpu_ms;

        const double selected_ms =
            select_nm ? m.near_memory_ms : m.cpu_ms;
        const double best_ms =
            std::min(m.near_memory_ms, m.cpu_ms);
        const double regret =
            best_ms > 0.0 ? (selected_ms - best_ms) / best_ms : 0.0;

        const double cpu_rel_error =
            m.cpu_ms > 0.0 ? std::fabs(pred_cpu - m.cpu_ms) / m.cpu_ms : 0.0;
        const double nm_rel_error =
            m.near_memory_ms > 0.0
                ? std::fabs(pred_nm - m.near_memory_ms) / m.near_memory_ms
                : 0.0;

        std::cout << m.config.split << "," << m.config.window_size << ","
                  << m.config.duplicate_factor << ","
                  << m.config.threads << "," << m.config.distribution << ","
                  << pred_cpu << "," << m.cpu_ms << ","
                  << pred_nm << "," << m.near_memory_ms << ","
                  << (select_nm ? "near_memory" : "cpu_atomic") << ","
                  << (actual_nm ? "near_memory" : "cpu_atomic") << ","
                  << regret << "," << cpu_rel_error << ","
                  << nm_rel_error << "\n";

        auto& summary = summaries[m.config.split];
        ++summary.decisions;
        if (select_nm == actual_nm) ++summary.correct_decisions;
        if (select_nm) ++summary.near_memory_selected;
        summary.regret_sum += regret;
        summary.regret_max = std::max(summary.regret_max, regret);
        summary.regrets.push_back(regret);
        if (regret > 0.05) ++summary.regret_over_5pct;
        summary.cpu_error_sum += cpu_rel_error;
        summary.nm_error_sum += nm_rel_error;
    }

    std::cout << "\nHold-out summary (regret = (T_selected - T_best) / T_best)\n";
    std::cout
        << "split,decisions,decision_accuracy,near_memory_selected,"
        << "cpu_selected,mean_regret,p50_regret,p90_regret,max_regret,"
        << "decisions_regret_over_5pct,"
        << "mean_cpu_rel_error,mean_nm_rel_error\n";

    for (auto& entry : summaries) {
        SplitSummary& s = entry.second;
        const double n = static_cast<double>(s.decisions);
        std::sort(s.regrets.begin(), s.regrets.end());
        auto percentile = [&s](double q) {
            if (s.regrets.empty()) return 0.0;
            std::size_t idx = static_cast<std::size_t>(
                q * static_cast<double>(s.regrets.size() - 1));
            return s.regrets[idx];
        };
        std::cout << entry.first << "," << s.decisions << ","
                  << static_cast<double>(s.correct_decisions) / n << ","
                  << s.near_memory_selected << ","
                  << (s.decisions - s.near_memory_selected) << ","
                  << s.regret_sum / n << ","
                  << percentile(0.5) << ","
                  << percentile(0.9) << ","
                  << s.regret_max << ","
                  << s.regret_over_5pct << ","
                  << s.cpu_error_sum / n << ","
                  << s.nm_error_sum / n << "\n";
    }
}

// ============================================================
// V5.6 SPAN / DISTRIBUTION SENSITIVITY SWEEP
// ============================================================
// Tests whether the near-memory operating region survives changes
// in destination span, index distribution and per-iteration work.
// The dense staging decision depends on the certificate span, so
// "wide" destinations should push the backend to hash staging.

void run_span_sweep(const std::string& contract_filename, long long N,
                    const CostModel& model) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    SemanticRequirements base_req = load_requirements(contract_filename);

    const std::vector<std::string> distributions = {"compact", "medium", "wide"};
    const std::vector<int> window_sizes = {1024, 4096};
    const std::vector<int> work_scales = {1, 8};
    const std::vector<std::string> implementations = {
        "near_memory", "cpu_atomic", "cost_aware", "inspector_executor"
    };

    constexpr int warmup_trials = 2;
    constexpr int measured_trials = 8;

    std::cout << "span_sweep_warmup_trials=" << warmup_trials
              << " span_sweep_measured_trials=" << measured_trials
              << " N=" << N << "\n";
    std::cout << "work_scale,window_size,distribution,implementation,"
                 "mean_ms,median_ms,stddev_ms,execution_mean_ms,"
                 "staging_mean_ms,merge_mean_ms,correct_count\n";

    for (int work_scale : work_scales) {
        base_req.work_scale = work_scale;

        for (int window_size : window_sizes) {
            SemanticRequirements req = base_req;
            req.window_size = window_size;
            if (req.max_inspected_elements < window_size) {
                req.max_inspected_elements = window_size;
            }

            for (const std::string& distribution : distributions) {
                for (const std::string& implementation : implementations) {
                    if (implementation == "near_memory") {
                        req.near_memory_policy =
                            SemanticRequirements::NearMemoryPolicy::AlwaysWhenEligible;
                    }
                    else if (implementation == "cpu_atomic") {
                        req.near_memory_policy =
                            SemanticRequirements::NearMemoryPolicy::Never;
                    }
                    else {
                        req.near_memory_policy =
                            SemanticRequirements::NearMemoryPolicy::CostAware;
                    }
                    req.use_near_memory_model =
                        implementation != "cpu_atomic";
                    req.minimum_parallel_iterations =
                        base_req.minimum_parallel_iterations;

                    omp_set_dynamic(0);
                    omp_set_num_threads(4);

                    std::vector<double> totals, executions, stagings, merges;
                    int correct_count = 0;

                    auto one_trial = [&]() {
                        const std::vector<int> index = generate_workload(
                            N, window_size, "collide", distribution);

                        if (implementation == "inspector_executor") {
                            Data result(static_cast<std::size_t>(N), 0);
                            const auto t0 = Clock::now();
                            const bool completed =
                                run_inspector_executor(req, index, result);
                            const auto t1 = Clock::now();
                            totals.push_back(milliseconds(t0, t1));
                            executions.push_back(milliseconds(t0, t1));
                            stagings.push_back(0.0);
                            merges.push_back(0.0);
                            Data expected(static_cast<std::size_t>(N), 0);
                            run_sequential(index, expected, 1);
                            if (completed && result == expected) ++correct_count;
                            return;
                        }

                        const BenchmarkSample sample = run_v5_trial_index(
                            index, "collide", req, 4, model);
                        totals.push_back(sample.total_ms);
                        executions.push_back(sample.execution_ms);
                        stagings.push_back(sample.near_memory_staging_ms);
                        merges.push_back(sample.near_memory_merge_ms);
                        if (sample.correct && sample.has_correctness_result) {
                            ++correct_count;
                        }
                    };

                    for (int w = 0; w < warmup_trials; ++w) one_trial();
                    totals.clear();
                    executions.clear();
                    stagings.clear();
                    merges.clear();
                    correct_count = 0;
                    for (int t = 0; t < measured_trials; ++t) one_trial();

                    const auto total = summarize(totals);
                    const auto exe = summarize(executions);
                    const auto stg = summarize(stagings);
                    const auto mrg = summarize(merges);
                    std::cout << work_scale << "," << window_size << ","
                              << distribution << "," << implementation << ","
                              << total.mean << "," << total.median << ","
                              << total.stddev << "," << exe.mean << ","
                              << stg.mean << "," << mrg.mean << ","
                              << correct_count << "\n";
                }
            }
        }
    }

}

// ============================================================
// V5.6 VALIDATION STAGE PROFILE
// ============================================================
// Separates evidence evaluation, independent certificate
// validation, and permission/lease issuance to locate the
// remaining validation bottleneck.

void run_validation_profile(const std::string& contract_filename,
                            long long N,
                            const CostModel& model) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    const SemanticRequirements req = load_requirements(contract_filename);
    const ObjectGenerations generations{1, 1};

    const std::vector<std::string> patterns = {
        "unique", "mixed", "collide"
    };

    constexpr int trials = 10;

    std::cout << "validation_profile N=" << N
              << " window_size=" << req.window_size
              << " trials=" << trials << "\n";
    std::cout << "pattern,evidence_ms,certificate_validation_ms,"
                 "permission_and_scheduling_ms,validation_total_ms,execution_ms,"
                 "evidence_pct,certificate_pct,lease_pct\n";

    omp_set_dynamic(0);
    omp_set_num_threads(4);

    for (const std::string& pattern : patterns) {
        const std::vector<int> index =
            generate_workload(N, req.window_size, pattern);

        double evidence_total = 0.0;
        double certificate_total = 0.0;
        double lease_total = 0.0;
        double execution_total = 0.0;

        for (int t = 0; t < trials; ++t) {
            Data result(static_cast<std::size_t>(N), 0);
            V5RunResult pipeline =
                run_v5_pipeline(req, index, result, generations, model);
            evidence_total += pipeline.evidence_ms;
            certificate_total += pipeline.certificate_validation_ms;
            lease_total += pipeline.permission_and_scheduling_ms;

            bool started = false;
            NearMemoryStats stats;
            const auto e0 = Clock::now();
            if (!pipeline.rejected_region) {
                execute_region_v5(req, index, result, pipeline.certs,
                                  pipeline.schedules, pipeline.leases,
                                  generations, started, nullptr, &stats);
            }
            const auto e1 = Clock::now();
            execution_total += milliseconds(e0, e1);
        }

        const double n = static_cast<double>(trials);
        const double validation_total =
            (evidence_total + certificate_total + lease_total) / n;

        auto pct = [&](double part) {
            return validation_total > 0.0
                ? 100.0 * (part / n) / validation_total : 0.0;
        };

        std::cout << pattern << ","
                  << evidence_total / n << ","
                  << certificate_total / n << ","
                  << lease_total / n << ","
                  << validation_total << ","
                  << execution_total / n << ","
                  << pct(evidence_total) << ","
                  << pct(certificate_total) << ","
                  << pct(lease_total) << "\n";
    }
}

// ============================================================
// V5.9 CERTIFICATE CACHE + LEASE REUSE ACROSS INVOCATIONS
// ============================================================

// Certificates and schedule decisions for a region instance are
// reusable while the region identity, size, window size and object
// generations are unchanged. This extends reuse from leases alone
// to the whole evidence/validation pipeline.
struct RegionCache {
    bool valid = false;
    int region_id = 0;
    long long iterations = 0;
    int window_size = 0;
    ObjectGenerations generations;

    std::vector<Certificate> certs;
    std::vector<ScheduleDecision> schedules;

    long long hits = 0;
    long long misses = 0;
};

bool same_generations(const ObjectGenerations& a,
                      const ObjectGenerations& b) {
    return a.index_generation == b.index_generation &&
           a.data_generation == b.data_generation;
}

V5RunResult run_v5_pipeline_cached(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    const Data& A,
    const ObjectGenerations& generations,
    RegionCache& cache,
    const CostModel& model
) {
    const long long N = static_cast<long long>(index.size());

    if (cache.valid &&
        cache.region_id == req.region_id &&
        cache.iterations == N &&
        cache.window_size == req.window_size &&
        same_generations(cache.generations, generations)) {

        ++cache.hits;

        V5RunResult out;
        out.certs = cache.certs;
        out.schedules = cache.schedules;
        out.certificates_valid = true;
        out.rejected_region = false;
        return out;
    }

    ++cache.misses;

    V5RunResult out = run_v5_pipeline(req, index, A, generations, model);

    cache.valid = !out.rejected_region;
    cache.region_id = req.region_id;
    cache.iterations = N;
    cache.window_size = req.window_size;
    cache.generations = generations;
    cache.certs = out.certs;
    cache.schedules = out.schedules;

    return out;
}


// Leases can outlive one execution of a region: while the relevant
// object generations are unchanged, repeated invocations reuse the
// established permissions instead of re-running evidence,
// validation and issuance. Any generation change revokes them.

void run_lease_reuse(const std::string& contract_filename, long long N,
                     const CostModel& model) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    const SemanticRequirements req = load_requirements(contract_filename);
    const ObjectGenerations generations{1, 1};

    const std::vector<int> index =
        generate_workload(N, req.window_size, "mixed");

    Data expected(static_cast<std::size_t>(N), 0);
    run_sequential(index, expected, 1);

    RegionCache cache;
    LeaseManager persistent;
    bool leases_initialised = false;

    std::cout << "certificate_and_lease_reuse N=" << N << "\n";
    std::cout << "invocation,cache_hit,reusable_leases,correct,pipeline_ms,execution_ms\n";

    double cached_pipeline_total = 0.0;
    double cached_execution_total = 0.0;

    for (int invocation = 1; invocation <= 3; ++invocation) {
        Data out(static_cast<std::size_t>(N), 0);

        const auto t0 = Clock::now();
        V5RunResult pipeline = run_v5_pipeline_cached(
            req, index, out, generations, cache, model);
        const auto t1 = Clock::now();

        if (pipeline.rejected_region) {
            std::cout << "FAIL: region unexpectedly rejected\n";
            return;
        }

        if (!leases_initialised) {
            persistent = pipeline.leases;
            leases_initialised = true;
        }

        long long reusable = 0;
        for (std::size_t w = 0; w < pipeline.certs.size(); ++w) {
            for (int component : {0, 1}) {
                if (persistent.is_usable(pipeline.certs[w].region_id,
                                         static_cast<int>(w), component,
                                         generations)) {
                    ++reusable;
                    break;
                }
            }
        }

        bool started = false;
        const auto t2 = Clock::now();
        execute_region_v5(req, index, out, pipeline.certs,
                          pipeline.schedules, persistent, generations,
                          started, nullptr, nullptr,
                          /*expire_after_use=*/false);
        const auto t3 = Clock::now();

        const double pipeline_ms = milliseconds(t0, t1);
        const double execution_ms = milliseconds(t2, t3);
        cached_pipeline_total += pipeline_ms;
        cached_execution_total += execution_ms;

        const bool correct = started && (out == expected);
        std::cout << invocation << ","
                  << (invocation == 1 ? "NO" : "YES") << ","
                  << reusable << ","
                  << (correct ? "YES" : "NO") << ","
                  << pipeline_ms << "," << execution_ms << "\n";
        if (!correct) {
            std::cout << "FAIL: cached execution incorrect\n";
            return;
        }
    }

    // Baseline: no cache, fresh evidence/validation and leases.
    double uncached_total = 0.0;
    for (int invocation = 1; invocation <= 3; ++invocation) {
        Data out(static_cast<std::size_t>(N), 0);
        const auto t0 = Clock::now();
        V5RunResult fresh = run_v5_pipeline(req, index, out, generations, model);
        bool started = false;
        execute_region_v5(req, index, out, fresh.certs, fresh.schedules,
                          fresh.leases, generations, started);
        const auto t1 = Clock::now();
        uncached_total += milliseconds(t0, t1);
        if (fresh.rejected_region || !started || out != expected) {
            std::cout << "FAIL: uncached execution incorrect\n";
            return;
        }
    }

    const double cached_total = cached_pipeline_total + cached_execution_total;
    std::cout << "cache_hits=" << cache.hits
              << " cache_misses=" << cache.misses << "\n";
    std::cout << "cached_total_ms=" << cached_total
              << " uncached_total_ms=" << uncached_total
              << " speedup="
              << (cached_total > 0.0 ? uncached_total / cached_total : 0.0)
              << "\n";

    // Generation change: cached evidence and leases become unusable.
    ObjectGenerations mutated = generations;
    mutated.data_generation++;

    persistent.revoke_stale(mutated);

    Data out(static_cast<std::size_t>(N), 0);
    bool started = true;
    execute_region_v5(req, index, out, cache.certs, cache.schedules,
                      persistent, mutated, started, nullptr, nullptr,
                      /*expire_after_use=*/false);

    const bool all_zero =
        std::all_of(out.begin(), out.end(),
                    [](std::uint64_t v) { return v == 0; });

    std::cout << "after_generation_change: revoked="
              << persistent.revoked
              << " execution_started=" << (started ? "YES" : "NO")
              << " no_work=" << (all_zero ? "YES" : "NO") << "\n";

    if (started || !all_zero) {
        std::cout << "FAIL: stale leases executed after generation change\n";
        return;
    }

    std::cout << "Certificate and lease reuse demonstrated; "
                 "stale leases correctly unusable.\n";
}

void run_benchmark(
    const std::string& contract_filename,
    long long N,
    const CostModel& model
) {
    if (N <= 0 || N > std::numeric_limits<int>::max()) {
        throw std::runtime_error("N must be positive and fit in a 32-bit int.");
    }

    SemanticRequirements base_req = load_requirements(contract_filename);

    const std::vector<std::string> patterns = {
        "unique", "mixed", "collide", "out_of_bounds",
        "boundary_collision", "repeated_indices", "graph_scatter",
        "scaled_index"
    };
    const std::vector<int> thread_counts = {1, 2, 4};
    const std::vector<int> window_sizes = {256, 1024, 4096, 16384};

    // V5.2 methodology: 5 warm-up + 20 measured trials per
    // configuration; mean/median/stddev/min/max reported.
    constexpr int warmup_trials = 5;
    constexpr int measured_trials = 20;

    std::cout << "benchmark_warmup_trials=" << warmup_trials
              << " benchmark_measured_trials=" << measured_trials
              << " N=" << N << "\n";

    long long all_staging_mismatches = 0;

    std::cout
        << "pattern,window_size,threads,implementation,"
        << "mean_ms,median_ms,stddev_ms,min_ms,max_ms,"
        << "evidence_validation_mean_ms,execution_mean_ms,"
        << "near_memory_staging_mean_ms,near_memory_merge_mean_ms,"
        << "near_memory_allocation_mean_ms,near_memory_accumulation_mean_ms,"
        << "conflict_free_iterations_percentage,"
        << "atomic_iterations_percentage,"
        << "near_memory_iterations_percentage,"
        << "sequential_iterations_percentage,"
        << "correct_count,rejected_region_count,"
        << "application_work_started_count,"
        << "leases_issued_per_trial,leases_revoked_per_trial,"
        << "cert_bytes_mean_per_window\n";

    for (const std::string& pattern : patterns) {
        for (int window_size : window_sizes) {
            SemanticRequirements req = base_req;
            req.window_size = window_size;
            if (req.max_inspected_elements < window_size) {
                req.max_inspected_elements = window_size;
            }

            for (int threads : thread_counts) {
                for (int w = 0; w < warmup_trials; ++w) {
                    run_v5_trial(N, pattern, req, threads, model);
                }
                std::vector<BenchmarkSample> samples;
                samples.reserve(measured_trials);
                for (int t = 0; t < measured_trials; ++t) {
                    samples.push_back(run_v5_trial(N, pattern, req, threads, model));
                }

                std::vector<double> sequential_values, openmp_values,
                    version5_10_values, validation_values, execution_values,
                    inspector_values;
                int correct_count = 0, rejected_count = 0, work_started = 0;
                long long staging_mismatches_total = 0;
                int inspector_correct_count = 0;
                bool inspector_applicable = false;
                long long total_iters = 0, cf_iters = 0, atomic_iters = 0,
                          nm_iters = 0, seq_iters = 0,
                          leases_issued_total = 0, leases_revoked_total = 0;
                double cert_bytes_total = 0.0;
                double nm_staging_total = 0.0, nm_merge_total = 0.0;
                double nm_alloc_total = 0.0, nm_accum_total = 0.0;
                bool openmp_applicable = false;

                for (const auto& s : samples) {
                    sequential_values.push_back(s.sequential_ms);
                    version5_10_values.push_back(s.version5_10_ms);
                    validation_values.push_back(s.validation_ms);
                    execution_values.push_back(s.execution_ms);
                    cert_bytes_total += s.avg_certificate_bytes;
                    nm_staging_total += s.near_memory_staging_ms;
                    nm_merge_total += s.near_memory_merge_ms;
                    nm_alloc_total += s.near_memory_allocation_ms;
                    nm_accum_total += s.near_memory_accumulation_ms;
                    if (s.openmp_applicable) {
                        openmp_applicable = true;
                        openmp_values.push_back(s.openmp_ms);
                    }
                    if (s.inspector_applicable) {
                        inspector_applicable = true;
                        inspector_values.push_back(s.inspector_ms);
                        if (s.inspector_correct) ++inspector_correct_count;
                    }
                    if (s.correct && s.has_correctness_result) ++correct_count;
                    if (s.rejected_region) ++rejected_count;
                    if (s.application_work_started) ++work_started;
                    staging_mismatches_total += s.staging_mismatches;
                    total_iters += s.total_iterations;
                    cf_iters += s.conflict_free_iterations;
                    atomic_iters += s.atomic_iterations;
                    nm_iters += s.near_memory_iterations;
                    seq_iters += s.sequential_iterations;
                    leases_issued_total += s.leases_issued;
                    leases_revoked_total += s.leases_revoked;
                }

                auto pct = [](long long part, long long total) {
                    return total > 0 ? 100.0 * static_cast<double>(part) /
                                       static_cast<double>(total) : 0.0;
                };
                const double leases_per_trial = samples.empty() ? 0.0 :
                    static_cast<double>(leases_issued_total) / samples.size();
                const double revoked_per_trial = samples.empty() ? 0.0 :
                    static_cast<double>(leases_revoked_total) / samples.size();
                const double cert_bytes_mean = samples.empty() ? 0.0 :
                    cert_bytes_total / static_cast<double>(samples.size());
                const double nm_staging_mean = samples.empty() ? 0.0 :
                    nm_staging_total / static_cast<double>(samples.size());
                const double nm_merge_mean = samples.empty() ? 0.0 :
                    nm_merge_total / static_cast<double>(samples.size());
                const double nm_alloc_mean = samples.empty() ? 0.0 :
                    nm_alloc_total / static_cast<double>(samples.size());
                const double nm_accum_mean = samples.empty() ? 0.0 :
                    nm_accum_total / static_cast<double>(samples.size());

                const auto v52 = summarize(version5_10_values);
                const auto vs = summarize(validation_values);
                const auto es = summarize(execution_values);
                std::cout << pattern << "," << window_size << "," << threads
                          << ",version5_10," << v52.mean << "," << v52.median
                          << "," << v52.stddev << "," << v52.min << "," << v52.max
                          << "," << vs.mean << "," << es.mean << ","
                          << nm_staging_mean << "," << nm_merge_mean << ","
                          << nm_alloc_mean << "," << nm_accum_mean << ","
                          << pct(cf_iters, total_iters) << ","
                          << pct(atomic_iters, total_iters) << ","
                          << pct(nm_iters, total_iters) << ","
                          << pct(seq_iters, total_iters) << ","
                          << correct_count << "," << rejected_count << ","
                          << work_started << "," << leases_per_trial << ","
                          << revoked_per_trial << "," << cert_bytes_mean << "\n";

                const auto seq = summarize(sequential_values);
                std::cout << pattern << "," << window_size << "," << threads
                          << ",sequential," << seq.mean << "," << seq.median
                          << "," << seq.stddev << "," << seq.min << "," << seq.max
                          << ",0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n";

                if (openmp_applicable && !openmp_values.empty()) {
                    const auto omp = summarize(openmp_values);
                    std::cout << pattern << "," << window_size << "," << threads
                              << ",openmp," << omp.mean << "," << omp.median
                              << "," << omp.stddev << "," << omp.min << "," << omp.max
                              << ",0,0,0,0,0,0,100,0,0,0,0,0,0,0,0,0\n";
                }

                if (inspector_applicable && !inspector_values.empty()) {
                    const auto insp = summarize(inspector_values);
                    std::cout << pattern << "," << window_size << "," << threads
                              << ",inspector_executor," << insp.mean << ","
                              << insp.median << "," << insp.stddev << ","
                              << insp.min << "," << insp.max
                              << ",0,0,0,0,0,0,0,0,0,0,"
                              << inspector_correct_count << ",0,"
                              << static_cast<int>(inspector_values.size())
                              << ",0,0,0\n";
                }

                all_staging_mismatches += staging_mismatches_total;
            }
        }
    }

    // Direct assertion: estimator staging classification must match
    // the backend for every staged window in every trial.
    std::cout << "staging_classification_mismatches="
              << all_staging_mismatches << "\n";
}

// ============================================================
// 11. MAIN
// ============================================================

// Usage:
// ./contract_test_v5_10 [N] [pattern] [contract_from_llvm.json]
// ./contract_test_v5_10 --benchmark [N] [contract_from_llvm.json]
// ./contract_test_v5_10 --conflict-sweep [N] [contract_from_llvm.json]
// ./contract_test_v5_10 --estimator-holdout [N] [contract_from_llvm.json]
// ./contract_test_v5_10 --span-sweep [N] [contract_from_llvm.json]
// ./contract_test_v5_10 --validation-profile [N] [contract_from_llvm.json]
// ./contract_test_v5_10 --adversarial-tests [contract_from_llvm.json]
//
// Patterns:
// unique | mixed | collide | out_of_bounds |
// boundary_collision | repeated_indices | graph_scatter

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

        if (argc > 1 && std::string(argv[1]) == "--conflict-sweep") {
            const long long sweep_N = argc > 2 ? std::stoll(argv[2]) : N;
            const std::string sweep_contract =
                argc > 3 ? argv[3] : contract_filename;
            run_conflict_sweep(sweep_contract, sweep_N, cost_model);
            return 0;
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
            pattern != "scaled_index") {
            std::cerr << "Pattern must be unique, mixed, collide, "
                         "out_of_bounds, boundary_collision, repeated_indices, "
                         "graph_scatter or scaled_index.\n";
            return 1;
        }

        const SemanticRequirements req = load_requirements(contract_filename);
        const int window_size = req.window_size;
        const ObjectGenerations generations{1, 1};

        std::vector<int> index =
            generate_workload(N, window_size, pattern);

        Data contract_result(static_cast<std::size_t>(N), 0);
        Data sequential_result(static_cast<std::size_t>(N), 0);
        Data parallel_result(static_cast<std::size_t>(N), 0);

        std::cout << "\nSemantic Leases Test (Version 5.10)\n";
        std::cout << "---------------------------------------------\n";
        std::cout << "Requirements file: " << contract_filename << "\n";
        std::cout << "Region ID: " << req.region_id << "\n";
        std::cout << "Region kind: " << req.region_kind << "\n";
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

        // Phase 1+2+3+4: evidence, certificates, validation, leases, schedule.
        const auto validation_start = Clock::now();
        V5RunResult pipeline =
            run_v5_pipeline(req, index, contract_result, generations,
                            cost_model);
        const auto validation_end = Clock::now();
        const double validation_ms =
            milliseconds(validation_start, validation_end);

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
                run_sequential(index, sequential_result, req.work_scale);
                const auto s1 = Clock::now();
                sequential_ms = milliseconds(s0, s1);

                if (pattern == "unique") {
                    const auto p0 = Clock::now();
                    run_parallel_conflictfree_baseline(index, parallel_result,
                                                 req.work_scale);
                    const auto p1 = Clock::now();
                    whole_loop_parallel_ms = milliseconds(p0, p1);
                }
            }

            NearMemoryStats main_nm_stats;
            const auto e0 = Clock::now();
            execute_region_v5(req, index, contract_result, pipeline.certs,
                              pipeline.schedules, pipeline.leases, generations,
                              application_work_started, nullptr, &main_nm_stats);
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
