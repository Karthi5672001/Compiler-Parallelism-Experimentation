// Semantic Leases - shared declarations.
//
// Split from the single-file prototype (contract_test_v5_10.cpp) with
// no behaviour change. Include this header from every module; the
// build is defined in CMakeLists.txt / Makefile.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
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

enum class FallbackStrategy {
    Sequential
};

// Requirements describe what must be true, not how to execute.
// (V4 contract conditions -> dynamic requirements; scheduling
//  threshold -> scheduling policy.)
struct MemoryClassClaim {
    std::string object;
    std::string klass;  // closed grammar, see PLAN_J_MEMORY_SEMANTICS.md
    long long producer_window = -1;
    long long consumer_window = -1;
};

struct SemanticRequirements {
    int region_id = 1;

    // V5.17 canonical contract identity. Empty means legacy or
    // hand-built requirements: certificates and leases then skip the
    // binding check (all other obligation checks still apply).
    std::string requirements_hash;
    // "proved_disjoint" = static NoAlias established by the frontend;
    // "required" = the runtime must verify the actual index and output
    // buffers do not overlap before any lease is granted.
    std::string index_output_alias = "required";
    // Obligation tokens from the canonical contract. Unknown tokens
    // are rejected at parse time (fail closed).
    std::vector<std::string> semantic_requirements;
    std::vector<std::string> plan_requirements;
    // Canonical index-expression shape, validated at parse time.
    std::string index_expr_kind = "unknown";
    std::string index_expr_form;

    // Region description.
    std::string region_kind = "indirect_update";
    // Compiler-proven inner trip count (-1 = dynamic/unknown,
    // 0 = empty). Schema v2 additive: ranked destinations need
    // it to recover the row from a flat iteration position.
    long long trip_count = -1;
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

    // V5.13: independent certificate validation (the default,
    // smaller trusted base) or a trusted evaluator (skips the
    // second check, trading assurance for time).
    bool independent_validation = true;

    // V5.15: the region requires a reproducible reduction guarantee.
    bool requires_reproducible_reduction = false;

    // Plan D (SEG-CERT): FP error-tolerance contract. Both zero
    // (default) = legacy uncertified tree semantics, unchanged.
    double fp_error_tolerance_rel = 0.0;
    double fp_error_tolerance_abs_ulps = 0.0;
    bool fp_deterministic_cross_device = false;
    // Plan D stream budget: when true, unused per-window error
    // budget carries over as per-destination credit (see
    // build_fp_segment_plan). Per-destination, so each element's
    // cumulative bound stays within its cumulative allowance.
    bool fp_error_stream_budget = false;

    // Plan B (DISTANCE): wavefront request. width>0 = 2-D flattened
    // anti-diagonal levels (row=i/width, col=i%width); width==0 =
    // 1-D blocked mode with claimed min_distance between dependent
    // iterations. Absent/false = legacy scheduling unchanged.
    std::vector<MemoryClassClaim> memory_classes;
    // Plan E: density compaction request (inspector-executor).
    bool density_requested = false;
    double density_theta = 0.15;
    bool wavefront_requested = false;
    long long wavefront_width = 0;
    bool wavefront_dynamic_width = false;  // width = sqrt(array_size) if square
    long long wavefront_min_distance = 0;

    // Stage-15 broadening: reduction operation and delta source.
    // Defaults reproduce the legacy addition-of-work() semantics
    // exactly, so pre-broadening contracts behave identically.
    enum class ReductionOp { Add, Sub, Xor, Min, Max, Overwrite };
    enum class DeltaKind { Work, Constant, Array };
    ReductionOp reduction_op = ReductionOp::Add;
    DeltaKind delta_kind = DeltaKind::Work;
    std::uint64_t delta_constant = 0;
    // Value semantics: arithmetic wraps modulo 2^value_width_bits
    // (mask applied after each update), optionally saturating at
    // the width maximum for add/sub instead of wrapping.
    int value_width_bits = 64;
    bool saturating = false;
    // True when execution must consult a per-iteration predicate
    // (0 = skip iteration); supplied via ExecutionRequest.
    bool masked = false;
    // Stage-15 static conflict-free claim: the contract asserts
    // destinations are affine-injective in the iteration index
    // (scale != 0). Frontends do NOT emit this for indirect patterns
    // (destinations are loaded data, so subscript scale proves
    // nothing); it is for direct-affine contracts/callers that
    // materialise the affine destination stream as the index array.
    // The runtime still checks bounds over every iteration.
    bool static_conflict_free = false;
    long long index_expr_scale = 0;
    // Internal knobs (not from JSON unless noted): row-vector
    // electrobanding width, sampled-evidence budget (0 = full
    // inspection), lease deadline (0 = none), backend action hints.
    int row_width = 1;
    // Schema v2 additive fields (COMPILER_ABI): ranked (2-D)
    // destinations flat = row*row_stride_elems + idx with
    // row = iter / trip_count (0 = flat, legacy). Container
    // base offsets (in buffer-element units from the named
    // root) make field buffers exactly nameable; runtime
    // addressing uses caller pointers, offsets are metadata
    // for naming/alias reasoning.
    long long row_stride_elems = 0;
    long long index_base_offset_elems = 0;
    long long output_base_offset_elems = 0;
    long long sampled_evidence_limit = 0;
    long long lease_deadline_ms = 0;
    bool prefetch_hint = false;
    bool own_object_hint = false;
    // Stage-15 scheduling hints: destination-sorted iteration order
    // (locality) and guided OpenMP scheduling for irregular mixes.
    bool reorder_hint = false;
    bool guided_hint = false;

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
    // Focus-6 substrate (certv3): write-coverage evidence for
    // Plan N. Proved iff every position of the destination span
    // is written at least once in a fully inspected window
    // (distinct_destinations == destination_span); Disproved
    // when a hole exists; Unknown under budget/sampled paths.
    EvidenceStatus coverage_status = EvidenceStatus::Unknown;
    long long covered_elements = 0;
    // Plan N completion: sector-granular coverage (32B sectors =
    // 4 u64 elements). Proved iff every sector of the span has
    // at least one written element.
    EvidenceStatus sector_status = EvidenceStatus::Unknown;
    long long covered_sectors = 0;
    long long total_sectors = 0;
    // Plan B (DISTANCE): dependence-distance evidence. Proved iff
    // intra-level destinations are distinct and the declared
    // level arithmetic holds over the whole window.
    EvidenceStatus distance_status = EvidenceStatus::Unknown;
    long long measured_min_distance = -1;
    long long level_count = 0;
    long long max_level_width = 0;
    // Plan D (SEG-CERT): FP certification summary attached by the
    // executor preflight (deep-checked by validate_fp_certification).
    bool fp_certified = false;
    long long fp_segments = 0;
    long long fp_promoted_iterations = 0;
    double fp_max_bound_abs = 0.0;
    std::string fp_mode_summary;  // e.g. "S=0,T=0,P4=12,N=0,F64=3"
    // Plan J Phase 2: per-object class dispositions summary
    // ("obj:class=proved|disproved|pending|advisory" joined by ';').
    std::string memory_summary;
    // V5.17: runtime obligation evidence. Proved iff the actual index
    // input buffer and output buffer do not overlap.
    EvidenceStatus alias_status = EvidenceStatus::Unknown;

    // Canonical contract binding and witness evidence. The digest is
    // checked first by the validator, before re-derivation.
    std::string requirements_hash;
    std::string witness_digest;
    std::string alias_witness;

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

// Graded permissions.
// Permission lattice (V5.12, extended V5.15):
//   None < SequentialConventional < AtomicReduction <
//   ReproducibleReduction < ConflictFreeParallel
// A granted permission may be used for any requirement at or below
// its rank; the schedulable set is the join of what evidence and
// component guarantees permit. ReproducibleReduction is strictly
// stronger than AtomicReduction: it permits reduction work whose
// result is deterministic across runs and thread counts, though not
// necessarily identical to the strict sequential order.
enum class Permission {
    None,               // no leased execution (unsafe)
    SequentialConventional,
    WavefrontParallel,  // Plan B: distance-verified level execution.
                        // Rank sits below Atomic; incomparability with
                        // Atomic/Reproducible is enforced by an equality
                        // guard in verify_plan (total-order lattice).
    AtomicReduction,
    ReproducibleReduction,
    ConflictFreeParallel
};

// Permitted execution modes. Declared before Lease because a lease
// records the plan it authorises.
enum class ScheduleMode {
    ConflictFreeParallel,
    AtomicParallel,
    NearMemoryStaged,   // V5.2: software-modelled near-memory backend
    Sequential,
    WavefrontParallel   // Plan B: level-ordered execution
};

// Requirement / guarantee tokens matched by set inclusion:
//   Required(R, pi) subset of Guaranteed(H)
using RequirementMask = std::uint32_t;

enum RequirementToken : std::uint32_t {
    RequiresBounds = 1u << 0,
    RequiresConflictFree = 1u << 1,
    RequiresReductionAddition = 1u << 2,
    RequiresIntegerModular = 1u << 3,
    RequiresFloatingPointStrict = 1u << 4,
    RequiresFloatingPointRelaxed = 1u << 5,
    RequiresReproducibleReduction = 1u << 6
};

// V5.16: lease scope and authorised actions. Scope determines when a
// lease stops being usable; actions determine what it authorises.
enum class LeaseScope {
    Window,      // expires after its window executes
    Invocation,  // survives until the region invocation ends
    Process      // survives until revoked or explicitly released
};

enum LeaseAction : unsigned {
    LeaseCompute = 1u << 0,
    LeaseStageData = 1u << 1,
    LeasePrefetch = 1u << 2,
    LeaseOwnObject = 1u << 3
};

// V6.0 execution lifecycle for one authorised use of a lease.
//   Issued    -- granted, not yet handed to a component
//   Submitted -- handed to a component; work may be in flight
//   Completed -- the component signalled completion
//   Failed    -- the component reported failure (never retried
//                automatically, because work may have started)
// A submitted lease is never usable again and can never be retired
// by expiry; only complete()/fail() may end the in-flight period.
enum class LeaseState {
    Issued,
    Submitted,
    Completed,
    Failed
};

// Lease: what one component is authorised to do for one window,
// because of a certificate. Scoped, expirable, revocable.
struct Lease {
    int region_id = 0;
    int window_id = 0;
    int component_id = -1;
    Permission permission = Permission::None;
    // V5.17 binding: the contract region that authorised this lease
    // and the plan the lease was verified against.
    std::string requirements_hash;
    ScheduleMode plan_mode = ScheduleMode::Sequential;
    long long window_begin = 0;
    long long window_end = 0;
    // Optional wall-clock deadline; leases without one run until the
    // window completes.
    bool has_deadline = false;
    Clock::time_point deadline{};
    // Window-scoped leases are one-shot: a consumed lease is never
    // usable again even if it is still active in the table.
    bool consumed = false;
    std::vector<std::uint64_t> object_generations;
    bool active = false;
    bool revoked = false;
    // V6.0: execution lifecycle. `in_flight` is true exactly while
    // state == Submitted; it blocks reuse and retirement.
    LeaseState state = LeaseState::Issued;
    bool in_flight = false;
    long long submissions = 0;
    long long completions = 0;
    LeaseScope scope = LeaseScope::Window;
    unsigned actions = LeaseCompute;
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
    // Set-based guarantee matching (V5.12).
    RequirementMask guaranteed = 0;
    Permission max_permission = Permission::None;
};

// Permission lattice operations.
int permission_rank(Permission permission);
Permission permission_join(Permission a, Permission b);
Permission permission_meet(Permission a, Permission b);
bool permission_allows(Permission granted, Permission required);

// Requirement tokens implied by a requested permission (V5.17: no
// certificate argument; a fake certificate must not decide legality).
RequirementMask required_mask(const SemanticRequirements& req,
                              Permission permission);
bool guarantees_match(RequirementMask required, const Component& component);


bool component_eligible(const Component& component,
                        Permission permission,
                        long long window_iterations,
                        const SemanticRequirements& requirements);

// Scheduling decision: profitability only. Never makes an illegal
// execution legal; only chooses among legal/eligible options.
struct ScheduleDecision {
    ScheduleMode mode = ScheduleMode::Sequential;
    std::string reason;
};

// V5.17 explicit execution plan. Eligibility is decided by
// verify_plan() before any cost comparison; cost only ranks plans
// that already passed the legality/evidence checks.
struct ExecutionPlan {
    int region_id = 0;
    int window_id = 0;
    long long window_begin = 0;
    long long window_end = 0;
    ScheduleMode mode = ScheduleMode::Sequential;
    int component_id = -1;
    Permission permission = Permission::None;
    std::string requirements_hash;
    double estimated_cost_ms = 0.0;
    bool dense_staging = false;
    std::string reason;
};

bool verify_plan(const ExecutionPlan& plan, const Certificate& cert,
                 const SemanticRequirements& req, std::string& why);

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
    // V6.0 execution-lifecycle counters.
    long long submitted = 0;
    long long completed = 0;
    long long failed = 0;
    long long reused = 0;
    // V5.14 revocation causes.
    long long revoked_generation_change = 0;
    long long revoked_ownership_loss = 0;
    long long revoked_component_failure = 0;
    long long revoked_migration = 0;
    long long expired_window_scope = 0;
    long long expired_invocation_scope = 0;
    // Ownership mutex (V5.1 TOCTOU model): execution holds this
    // while checking generations and running leased windows;
    // invalidation (revoke_stale) is synchronised against it.
    std::shared_ptr<std::mutex> ownership_mutex =
        std::make_shared<std::mutex>();

    bool issue(const Certificate& cert, const Component& component,
               Permission permission, const ObjectGenerations& current,
               const SemanticRequirements& req,
               LeaseScope scope = LeaseScope::Window,
               unsigned actions = LeaseCompute,
               ScheduleMode plan_mode = ScheduleMode::Sequential,
               int deadline_ms = -1) {
        const long long iters = cert.window_end - cert.window_begin;
        if (!component_eligible(component, permission, iters, req)) return false;
        if (cert.object_generations.size() != 2 ||
            cert.object_generations[0] != current.index_generation ||
            cert.object_generations[1] != current.data_generation) return false;
        // V5.17: a lease may only be issued against the exact contract
        // region and certificate that were verified.
        if (!req.requirements_hash.empty() &&
            cert.requirements_hash != req.requirements_hash) return false;

        Lease lease;
        lease.region_id = cert.region_id;
        lease.window_id = cert.window_id;
        lease.component_id = component.id;
        lease.permission = permission;
        lease.requirements_hash = cert.requirements_hash;
        lease.plan_mode = plan_mode;
        lease.window_begin = cert.window_begin;
        lease.window_end = cert.window_end;
        if (deadline_ms >= 0) {
            lease.has_deadline = true;
            lease.deadline = Clock::now() +
                std::chrono::milliseconds(deadline_ms);
        }
        lease.object_generations = cert.object_generations;
        lease.active = true;
        lease.revoked = false;
        lease.state = LeaseState::Issued;
        lease.in_flight = false;
        lease.scope = scope;
        lease.actions = actions;
        lease.reason = cert.reason;
        const LeaseKey key{cert.region_id, cert.window_id, component.id};
        // Never overwrite an in-flight use: its completion would be
        // lost and the old owner would keep running without a record.
        auto existing = leases.find(key);
        if (existing != leases.end() && existing->second.in_flight) {
            return false;
        }
        leases[key] = lease;
        ++issued;
        return true;
    }

    // Lease identity is (region, window, component), not window alone.
    Lease* find(int region_id, int window_id, int component_id) {
        auto it = leases.find(LeaseKey{region_id, window_id, component_id});
        return it == leases.end() ? nullptr : &it->second;
    }

    bool is_usable(int region_id, int window_id, int component_id,
                   const ObjectGenerations& current,
                   unsigned required_action = LeaseCompute,
                   const std::string& expected_hash = std::string()) {
        Lease* l = find(region_id, window_id, component_id);
        if (!l || !l->active || l->revoked) return false;
        // A submitted lease is owned by the executing component until
        // completion; it cannot be reused or consumed concurrently.
        if (l->in_flight) return false;
        if (l->consumed) { ++reused; return false; }
        if ((l->actions & required_action) != required_action) return false;
        if (l->has_deadline && Clock::now() > l->deadline) {
            l->active = false;
            ++expired;
            return false;
        }
        if (!expected_hash.empty() &&
            l->requirements_hash != expected_hash) return false;
        return l->object_generations.size() == 2 &&
               l->object_generations[0] == current.index_generation &&
               l->object_generations[1] == current.data_generation;
    }

    // V6.0: hand a usable lease to a component. Submission does not
    // consume or retire the lease; it only makes the in-flight period
    // explicit so no other use can start before completion.
    bool submit(int region_id, int window_id, int component_id,
                const ObjectGenerations& current,
                unsigned required_action = LeaseCompute,
                const std::string& expected_hash = std::string()) {
        if (!is_usable(region_id, window_id, component_id, current,
                       required_action, expected_hash)) {
            return false;
        }
        Lease* l = find(region_id, window_id, component_id);
        if (!l) return false;
        l->state = LeaseState::Submitted;
        l->in_flight = true;
        ++l->submissions;
        ++submitted;
        return true;
    }

    // Completion is the only transition that may retire a submitted
    // window-scoped lease. `retire=false` preserves it for deliberate
    // reuse across invocations (the lease remains usable, not idle).
    bool complete(int region_id, int window_id, int component_id,
                  bool retire = true) {
        Lease* l = find(region_id, window_id, component_id);
        if (!l || l->state != LeaseState::Submitted || !l->in_flight) {
            return false;
        }
        l->state = LeaseState::Completed;
        l->in_flight = false;
        ++l->completions;
        ++completed;
        if (retire && l->scope == LeaseScope::Window && l->active) {
            l->active = false;
            l->consumed = true;
            ++expired;
            ++expired_window_scope;
        }
        return true;
    }

    // Failure is terminal for this use. The lease is revoked so it can
    // never be granted again; the caller must not retry automatically,
    // because a failed asynchronous submission may have executed work.
    bool fail(int region_id, int window_id, int component_id,
              const std::string& why = std::string()) {
        Lease* l = find(region_id, window_id, component_id);
        if (!l || l->state != LeaseState::Submitted || !l->in_flight) {
            return false;
        }
        l->state = LeaseState::Failed;
        l->in_flight = false;
        l->revoked = true;
        l->active = false;
        if (!why.empty()) l->reason = why;
        ++failed;
        ++revoked;
        ++revoked_component_failure;
        return true;
    }

    // Stage-15 cancellation token: an Issued (not yet submitted)
    // lease may be cancelled terminally. In-flight leases cannot be
    // cancelled -- they must complete or fail through wait().
    bool cancel(int region_id, int window_id, int component_id,
                const std::string& why = std::string()) {
        Lease* l = find(region_id, window_id, component_id);
        if (!l || l->state != LeaseState::Issued || l->in_flight) {
            return false;
        }
        l->state = LeaseState::Failed;
        l->revoked = true;
        l->active = false;
        l->reason = why.empty() ? "cancelled" : why;
        ++failed;
        ++revoked;
        return true;
    }

    // One-shot consumption for window-scoped leases. Returns true only
    // for a currently usable lease; afterwards it can never be used.
    bool consume(int region_id, int window_id, int component_id,
                 const ObjectGenerations& current,
                 unsigned required_action = LeaseCompute,
                 const std::string& expected_hash = std::string()) {
        if (!is_usable(region_id, window_id, component_id, current,
                       required_action, expected_hash)) {
            return false;
        }
        Lease* l = find(region_id, window_id, component_id);
        if (!l) return false;
        l->consumed = true;
        l->active = false;
        ++expired;
        ++expired_window_scope;
        return true;
    }

    void expire_window(int region_id, int window_id, int component_id) {
        Lease* l = find(region_id, window_id, component_id);
        if (l && l->active && !l->in_flight) {
            l->active = false;
            l->consumed = true;
            ++expired;
        }
    }

    // Expire whichever component holds this window's lease.
    // (Sequentially scheduled windows may hold a lease issued to
    // either component; expiring by guessed component misses and
    // degenerates to a full-vector scan per window.)
    // An in-flight lease is deliberately left active: retirement is
    // only legal after the component reports completion.
    void expire_any_component(int region_id, int window_id) {
        for (int component_id : {0, 1}) {
            Lease* l = find(region_id, window_id, component_id);
            // Only window-scoped leases expire at window completion.
            if (l && l->active && !l->in_flight &&
                l->scope == LeaseScope::Window) {
                l->active = false;
                l->consumed = true;
                ++expired;
                ++expired_window_scope;
                return;
            }
        }
    }

    // Invocation-scoped leases expire when the region invocation ends;
    // process-scoped leases deliberately survive it.
    void expire_invocation_scoped() {
        for (auto& entry : leases) {
            Lease& l = entry.second;
            if (l.active && !l.in_flight &&
                l.scope == LeaseScope::Invocation) {
                l.active = false;
                ++expired;
                ++expired_invocation_scope;
            }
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
            // In-flight work keeps its lease record until completion.
            if (l.active && !l.in_flight) { l.active = false; ++expired; }
        }
    }

    void revoke_stale(const ObjectGenerations& current) {
        for (auto& entry : leases) {
            Lease& l = entry.second;
            if (l.active && (l.object_generations.size() != 2 ||
                l.object_generations[0] != current.index_generation ||
                l.object_generations[1] != current.data_generation)) {
                l.revoked = true; l.active = false;
                ++revoked;
                ++revoked_generation_change;
            }
        }
    }

    // V5.14: additional revocation triggers from the proposal's
    // lease model (ownership loss, component failure, migration).
    void revoke_ownership_loss() {
        for (auto& entry : leases) {
            Lease& l = entry.second;
            if (l.active) {
                l.revoked = true; l.active = false;
                ++revoked; ++revoked_ownership_loss;
            }
        }
    }

    void revoke_component_failure(int component_id) {
        for (auto& entry : leases) {
            Lease& l = entry.second;
            if (l.active && l.component_id == component_id) {
                l.revoked = true; l.active = false;
                ++revoked; ++revoked_component_failure;
            }
        }
    }

    void revoke_migration() {
        for (auto& entry : leases) {
            Lease& l = entry.second;
            if (l.active) {
                l.revoked = true; l.active = false;
                ++revoked; ++revoked_migration;
            }
        }
    }
};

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
    // V5.14 data-movement / activity accounting (a proxy for energy
    // activity, not a measurement of joules).
    long long staged_bytes = 0;       // buffer updates during staging
    long long merged_bytes = 0;       // committed to A
    long long peak_staging_bytes = 0; // largest staging buffer
    long long atomic_updates = 0;     // CPU atomic RMW operations
    // Plan N: modelled read-for-ownership bytes elided on
    // coverage-certified staged windows (proxy, not measured).
    long long coverage_saved_bytes = 0;
};

// V6.0: backend-independent execution.
//
// The scheduler still decides *whether* a plan is legal and *which*
// component is eligible. A backend only executes a request that the
// lease layer already authorised, and it reports completion
// separately from submission.
enum class ExecutionCompletion {
    Completed,
    Pending,
    Failed
};

// Zero-copy spans (P4): requests reference caller buffers
// directly instead of owning vectors. Value semantics; empty
// span == null data. Vector-based public APIs wrap these.
struct SlIntSpan {
    const int* data = nullptr;
    std::size_t size = 0;
    bool empty() const { return size == 0; }
    int operator[](std::size_t i) const { return data[i]; }
    const int* begin() const { return data; }
    const int* end() const { return data ? data + size : data; }
    explicit operator bool() const { return data != nullptr; }
};
struct SlDataSpan {
    std::uint64_t* data = nullptr;
    std::size_t size = 0;
    bool empty() const { return size == 0; }
    std::uint64_t& operator[](std::size_t i) const { return data[i]; }
    std::uint64_t* begin() const { return data; }
    std::uint64_t* end() const { return data ? data + size : data; }
    explicit operator bool() const { return data != nullptr; }
};
struct SlFloatSpan {
    float* data = nullptr;
    std::size_t size = 0;
    bool empty() const { return size == 0; }
    float& operator[](std::size_t i) const { return data[i]; }
    float* begin() const { return data; }
    float* end() const { return data ? data + size : data; }
    explicit operator bool() const { return data != nullptr; }
};

struct ExecutionRequest {
    const SemanticRequirements* requirements = nullptr;
    SlIntSpan index;
    SlDataSpan output;
    long long begin = 0;
    long long end = 0;
    ScheduleMode mode = ScheduleMode::Sequential;
    long long destination_min = 0;
    long long destination_span = 0;
    NearMemoryStats* near_memory_stats = nullptr;
    // Stage-15 broadening inputs (all optional, legacy defaults):
    const Data* delta_array = nullptr;        // DeltaKind::Array source
    const unsigned char* predicate = nullptr; // masked: 0 = skip iter
    int row_width = 1;                        // embedding rows per iter
    unsigned actions = LeaseCompute;          // LeaseAction bits
    // Optional tensor shape of the authorised destination span
    // (Plan P TMA wiring): when >0, the span is a row-major
    // tensor_rows x tensor_cols tile union aligned to dest_min,
    // letting the NVPTX staged backend use TMA tile copies.
    // 0 = flat legacy path.
    long long tensor_cols = 0;
    long long tensor_rows = 0;
};

// Width mask for value_width_bits (64 -> all ones).
inline std::uint64_t sl_width_mask(int bits) {
    return bits >= 64 ? ~0ULL : ((1ULL << bits) - 1ULL);
}

// One update step: combine current element with a delta under the
// contract's reduction op, saturating (add/sub only, clamped to the
// width mask) or wrapping, then apply the width mask.
inline std::uint64_t sl_apply_op(std::uint64_t cur, std::uint64_t delta,
                                 SemanticRequirements::ReductionOp op,
                                 bool saturating, std::uint64_t mask) {
    std::uint64_t result = cur;
    switch (op) {
        case SemanticRequirements::ReductionOp::Add:
            result = saturating
                         ? (mask - cur < delta ? mask : cur + delta)
                         : cur + delta;
            break;
        case SemanticRequirements::ReductionOp::Sub:
            result = saturating ? (cur > delta ? cur - delta : 0)
                                : cur - delta;
            break;
        case SemanticRequirements::ReductionOp::Xor:
            result = cur ^ delta;
            break;
        case SemanticRequirements::ReductionOp::Min:
            result = std::min(cur, delta);
            break;
        case SemanticRequirements::ReductionOp::Max:
            result = std::max(cur, delta);
            break;
        case SemanticRequirements::ReductionOp::Overwrite:
            result = delta;
            break;
    }
    return result & mask;
}

// Delta for iteration `iter`, lane `lane` under the contract's
// delta source. Implemented in execution.cpp (uses work()).
std::uint64_t sl_iteration_delta(const SemanticRequirements& req,
                                 const Data* delta_array, long long iter,
                                 int lane);

struct CompletionToken {
    // Backend-private handle for asynchronous work.
    std::uint64_t id = 0;
    ExecutionCompletion state = ExecutionCompletion::Completed;
};

class ExecutionBackend {
public:
    virtual ~ExecutionBackend() = default;

    // Capability query. The executor checks this against the plan's
    // component id and mode before handing over any work.
    virtual const Component& component() const = 0;
    virtual bool supports(ScheduleMode mode) const = 0;

    // Enqueue (or synchronously run) one authorised request. This
    // must not retire leases; the caller owns the lease lifecycle.
    virtual bool submit(const ExecutionRequest& request,
                        CompletionToken& token,
                        std::string& why) = 0;

    // Non-blocking poll. A synchronous backend is always Completed.
    virtual ExecutionCompletion poll(CompletionToken& token,
                                     std::string& why) = 0;

    // Completion barrier. The caller may retire the lease only after
    // this returns true and the token is Completed.
    virtual bool wait(CompletionToken& token, std::string& why) = 0;
};

// Built-in adapters. The CPU adapter preserves the existing OpenMP
// loops; the near-memory adapter wraps execute_near_memory_window().
std::unique_ptr<ExecutionBackend> make_cpu_execution_backend();
std::unique_ptr<ExecutionBackend> make_near_memory_execution_backend();

// V6.1/V7.0: narrow Metal accelerator adapter. It is opt-in (null in
// the default backend set) and reports the CPU component class. It
// executes ConflictFreeParallel windows and integer AtomicParallel
// windows (device atomics; exact for integer-modular addition); every
// other mode is refused. Returns nullptr when Metal is unavailable;
// `why` explains the reason.
std::unique_ptr<ExecutionBackend> make_metal_backend(std::string& why);
// Backwards-compatible alias for make_metal_backend().
std::unique_ptr<ExecutionBackend> make_metal_conflict_free_backend(
    std::string& why);
// V7.0 Tier-2: staged variant reporting the near-memory component
// class (id 1). It executes NearMemoryStaged plans only, via a
// device-side dense staging buffer plus merge kernel. Same
// availability contract as make_metal_backend().
std::unique_ptr<ExecutionBackend> make_metal_staged_backend(
    std::string& why);
// Tier-4/5: multi-queue variant of the CPU-class adapter. Submissions
// round-robin across two command queues so independent batches can
// be in flight simultaneously (see ExecutionBackendSet::pipeline_depth).
std::unique_ptr<ExecutionBackend> make_metal_pipelined_backend(
    std::string& why);
// Backend cumulative counters (Tier-4 observability): submissions,
// iterations, and host<->device bytes transferred (index slices +
// output spans in both directions, sparse arrays included).
struct MetalBackendStats {
    long long submissions = 0;
    long long iterations = 0;
    long long bytes_transferred = 0;
};
// Returns false when `backend` is not a Metal backend (or on
// non-Apple builds); `out` is only written on success.
bool query_metal_backend_stats(ExecutionBackend* backend,
                               MetalBackendStats& out);
// Tier-4: reproducible floating-point indirect update on Metal.
// Computes A[dest] += float(work(i)) * 2^-10 with a fixed
// association order (per-destination fixed pairwise tree over
// iteration order), so results are bitwise
// reproducible across runs and thread counts -- unlike atomic float
// accumulation. Operates on float arrays directly (the executor's
// uint64 Data path cannot represent it); returns false with `why`
// when Metal is unavailable or the input is invalid.
bool run_metal_fp_reproducible(const std::vector<int>& index,
                               const std::vector<float>& initial,
                               std::vector<float>& result,
                               int work_scale, std::string& why);
// CPU counterpart with the identical fixed tree association (the
// two must agree bitwise; tested).
bool run_cpu_fp_reproducible(const std::vector<int>& index,
                             const std::vector<float>& initial,
                             std::vector<float>& result, int work_scale,
                             std::string& why);

// Stage-15: FP execution as a true backend slot (leases included),
// separate from the uint64 executor because Data cannot hold floats.
struct FpSegmentPlan;  // defined below (Plan D)

struct FpExecutionRequest {
    const SemanticRequirements* requirements = nullptr;
    SlIntSpan index;
    SlFloatSpan output;
    long long begin = 0;
    long long end = 0;
    // Plan D Phase 2: caller deltas (nullptr = legacy work()
    // deltas) and segment plan (nullptr = legacy tree kernel,
    // bitwise unchanged). Plan present => per-segment mode
    // kernels per FpSegmentPlan.
    const std::vector<float>* deltas = nullptr;
    const FpSegmentPlan* plan = nullptr;
};

class FloatExecutionBackend {
public:
    virtual ~FloatExecutionBackend() = default;
    virtual const Component& component() const = 0;
    virtual bool submit_fp(const FpExecutionRequest& request,
                           CompletionToken& token, std::string& why) = 0;
    virtual ExecutionCompletion poll_fp(CompletionToken& token,
                                        std::string& why) = 0;
    virtual bool wait_fp(CompletionToken& token, std::string& why) = 0;
    // Plan D: can this backend accumulate in fp64? (Metal/MSL: no
    // double type exists - verified compile error.)
    virtual bool supports_fp64_accum() const { return false; }
    // Plan D Phase 4 finding: the Apple Metal compiler reassociates
    // FP adds (observed (a0+a1)+(a2+a3) -> regrouped), so Partial4
    // is not bitwise-reproducible there. Neumaier (data-dependent
    // compensation) matched CPU bitwise in tests.
    virtual bool supports_fp_partial4() const { return true; }
    // Plan kernel supports Tree only where the backend implements
    // it (Metal's tree path is the separate legacy kernel).
    virtual bool supports_fp_tree() const { return true; }
    // Can this backend guarantee bitwise-identical FP accumulation
    // modes vs CPU? Apple Metal's compiler reassociates FP adds
    // (measured: Partial4 and Neumaier both regroup), so it cannot.
    virtual bool fp_bitwise_deterministic() const { return true; }
};

std::unique_ptr<FloatExecutionBackend> make_cpu_fp_backend();
std::unique_ptr<FloatExecutionBackend> make_metal_fp_backend(
    std::string& why);
// Stage-15 hybrid CPU+GPU backend: submits the second half of a
// conflict-free range to the accelerator (async) while the CPU
// half executes on the host, then merges by destination. Owns both
// sub-backends. Conflict-free only.
std::unique_ptr<ExecutionBackend> make_hybrid_backend(
    std::unique_ptr<ExecutionBackend> cpu,
    std::unique_ptr<ExecutionBackend> metal);
// Stage-15 resident Metal backend: sequential submissions with the
// same output/index slices skip the slice copy-in (caller must not
// modify the output between submits -- benchmark-loop pattern).
std::unique_ptr<ExecutionBackend> make_metal_resident_backend(
    std::string& why);

// Leased FP region execution: issues leases (component from the
// backend), submits per window, retires only after wait. Returns
// false on any eligibility/lease/backend failure (fail-closed).
bool execute_region_fp(const SemanticRequirements& req,
                       const std::vector<int>& index,
                       std::vector<float>& A,
                       const std::vector<Certificate>& certs,
                       const std::vector<ScheduleDecision>& schedules,
                       LeaseManager& lease_manager,
                       const ObjectGenerations& generations,
                       bool& application_work_started,
                       FloatExecutionBackend* backend,
                       bool expire_after_use = true,
                       const std::vector<float>* deltas = nullptr,
                       std::vector<double>* fp_budget_credits = nullptr);
std::string fp_mode_summary_of(const FpSegmentPlan& plan);

// Automation A0 dispatcher (src/dispatcher.cpp): leased execution
// with conventional fallback. The caller's output buffer holds
// initial values; execution happens on an internal copy and is
// committed back only on success -- any failure (missing/malformed
// contract, out-of-bounds indices, rejected region, preflight
// failure, SEMANTIC_LEASES_DISABLE=1) runs the fallback on the
// caller's buffers instead and returns false. contract_path may be
// nullptr to load regions from embedded SEML records.
struct DispatchFallback {
    void (*fn)(void* ctx) = nullptr;
    void* ctx = nullptr;
};
bool sl_dispatch_region_int(const char* contract_path, int region,
                            const int* index, std::size_t n,
                            std::uint64_t* output, std::size_t capacity,
                            const std::uint64_t* delta_array,
                            const DispatchFallback* fallback);
bool sl_dispatch_region_fp(const char* contract_path, int region,
                           const int* index, std::size_t n, float* output,
                           std::size_t capacity, const float* delta_array,
                           const DispatchFallback* fallback);
// A1-generated calls: select the region by requirements_hash.
// contract_path may be nullptr (embedded SEML records). capacity
// < 0 derives the live range from the index stream. No fallback
// parameter: generated code falls through to the original loop.
extern "C" bool sl_dispatch_region_int_by_hash(const char* contract_path,
                                               const char* hash,
                                               const int* index, std::size_t n,
                                               std::uint64_t* output,
                                               std::int64_t capacity,
                                               const std::uint64_t* delta_array);
extern "C" bool sl_dispatch_region_fp_by_hash(const char* contract_path,
                                              const char* hash,
                                              const int* index, std::size_t n,
                                              float* output,
                                              std::int64_t capacity,
                                              const float* delta_array);

struct FpDigestMemo;

// Plan D Phase 3: deep re-derivation of a certified plan against
// a certificate's FP fields (independent recomputation).
bool validate_fp_certification(const Certificate& cert,
                               const SemanticRequirements& req,
                               const std::vector<int>& index,
                               const std::vector<float>* deltas,
                               const std::vector<float>& initial,
                               long long begin, long long end,
                               bool fp64_supported,
                               const FpSegmentPlan& plan,
                               std::string& why,
                               bool partial4_supported = true,
                               bool tree_supported = true,
                               const std::vector<double>* budget_credits_in = nullptr,
                                FpDigestMemo* digest_memo = nullptr);

// Plan B Phase 1: level of a global iteration index.
// width>0: (i/width + i%width); width==0: blocked 1-D chunks of
// min_distance (min_distance<=0 treated as 1).
long long wavefront_effective_width(const SemanticRequirements& req,
                                      std::size_t array_size);
long long wavefront_level_of(long long global_i, long long width,
                             long long min_distance);
// Partition [begin,end) into levels (ascending level order).
std::vector<std::vector<long long>> wavefront_partition(
    long long begin, long long end, long long width,
    long long min_distance);

// Plan B evidence: evaluate_window + intra-level distinctness and
// level arithmetic for the declared wavefront shape.
Certificate evaluate_wavefront_window(
    const SemanticRequirements& req, const int* index,
    std::size_t index_n,
    std::size_t array_size, int window_id, long long begin, long long end,
    const ObjectGenerations& generations);
inline Certificate evaluate_wavefront_window(
    const SemanticRequirements& req, const std::vector<int>& index,
    std::size_t array_size, int window_id, long long begin, long long end,
    const ObjectGenerations& generations) {
    return evaluate_wavefront_window(req, index.data(), index.size(),
                                     array_size, window_id, begin, end,
                                     generations);
}

// Human-readable device name for test/report output (empty if none).
std::string metal_backend_description();

// Plan D (SEG-CERT) Phase 1: segment plan + error-bound selection.
// One sort builds segments; per segment the cheapest mode whose
// proven bound meets the contract tolerance is chosen. Bounds are
// standard-model (Higham gamma) engineering bounds, empirically
// validated; see docs/THEORY_B_D.md Part II. Certified execution
// (executor + backends) is Plan D Phase 2-4.
enum class FpMode { Sequential, Tree, Partial4, Neumaier, Fp64Accum };

struct FpSegmentPlan {
    std::vector<std::uint32_t> order;        // iter offsets, grouped by segment
    std::vector<std::uint32_t> seg_starts;   // size = segments+1
    std::vector<int> seg_dest;
    std::vector<FpMode> seg_mode;
    std::vector<double> seg_scale;           // S = |x0| + sum|xi|
    std::vector<double> seg_bound_abs;       // claimed absolute bound
    std::vector<double> seg_exact_abs;       // |exact| estimate (fp64 compensated)
    std::uint32_t max_segment = 0;
    long long segment_count = 0;
    long long promoted_iterations = 0;       // iterations not in Partial4 rung
    bool certified = false;
};

// Caller-owned digest memo for FpSegmentPlan cache keys.
// Witness/delta digests are keyed by (buffer pointer, range) and
// reused across windows within one execute_region_fp call (those
// buffers are immutable during the call). The initial-values
// digest depends on the initial buffer contents AND on which
// destinations the index touches, so it is memoised only within
// one initial_version: the caller must bump initial_version
// after mutating the initial buffer (the executor bumps it
// after each simulated window application). A pointer change
// of any of the three buffers invalidates the affected entries.
// Must not span caller mutation of the index/delta buffers, or
// mutation of the initial buffer without a version bump.
struct FpDigestMemo {
    const int* idx_ptr = nullptr;
    const float* delta_ptr = nullptr;
    const float* initial_ptr = nullptr;
    long long initial_version = 0;
    long long initial_map_version = -1;
    std::map<std::pair<long long, long long>, std::string> witness_by_range;
    std::map<std::pair<long long, long long>, std::string> delta_by_range;
    std::map<std::pair<long long, long long>, std::string> initial_by_range;
};

// Absolute error bound for `mode` on a segment of n deltas with
// scale S and |exact| estimate. +inf when the formula is invalid
// (k*u >= 1, non-finite inputs).
double fp_mode_bound(FpMode mode, long long n, double S, double exact_abs,
                     bool fp64_supported);

// Apply a certified segment plan to `A` in place (CPU association
// semantics; the reference every backend mirrors bitwise).
// `begin` is the window's iteration offset in the full stream.
bool fp_apply_segment_plan(const FpSegmentPlan& plan,
                           const std::vector<float>* deltas, long long begin,
                           float* A, int work_scale, std::string& why);

// Builds segments+stats+selection for [begin,end). deltas==nullptr
// materialises the legacy work() deltas. Tolerances both zero =>
// legacy mirror (all Tree, certified=false, returns true).
// Fail-closed (returns false, why set) on OOB destinations,
// non-finite operands, or any segment no mode can certify.
bool build_fp_segment_plan(const SemanticRequirements& req,
                           const std::vector<int>& index,
                           const std::vector<float>* deltas,
                           const std::vector<float>& initial,
                           long long begin, long long end,
                           bool fp64_supported,
                           FpSegmentPlan& plan, std::string& why,
                           bool partial4_supported = true,
                           bool tree_supported = true,
                           std::vector<double>* budget_credits = nullptr,
                           bool* cache_hit_out = nullptr,
                           FpDigestMemo* digest_memo = nullptr);

// V7.0: mechanism-choice accounting for accelerator dispatch. The
// executor increments this when an accelerator slot (conflict_free /
// atomic) actually executes a batch/window, whether by forced choice
// or by the cost-aware comparison.
// NVPTX (NVIDIA GPU) accelerator adapters (PC branch, Stages 18-20).
// Like the Metal adapters they are opt-in (null in the default
// backend set) and report the CPU component class (staged variant:
// near-memory class). Execute conflict-free / integer-atomic /
// staged windows via embedded PTX; the driver API is loaded with
// dlopen/LoadLibrary, so no CUDA toolkit is needed at build time and
// the factories return nullptr (with `why`) whenever libcuda or a
// suitable device (compute capability >= 8.0) is absent.
std::unique_ptr<ExecutionBackend> make_nvptx_backend(std::string& why);
// Resident variant: repeated submits with identical host buffers
// skip device copy-ins (caller must not modify the buffers
// between submits on the same instance; direct CF/atomic path).
std::unique_ptr<ExecutionBackend> make_nvptx_resident_backend(
    std::string& why);
// Multi-stream variant of the CPU-class adapter: submissions
// round-robin across two CUDA streams so independent batches can be
// in flight simultaneously (see ExecutionBackendSet::pipeline_depth).
std::unique_ptr<ExecutionBackend> make_nvptx_pipelined_backend(
    std::string& why);
// Staged variant reporting the near-memory component class (id 1).
// It executes NearMemoryStaged plans only (dense or sparse device
// staging by span width). Same availability contract as
// make_nvptx_backend().
std::unique_ptr<ExecutionBackend> make_nvptx_staged_backend(
    std::string& why);
struct NvptxBackendStats {
    long long submissions = 0;
    long long iterations = 0;
    long long bytes_transferred = 0;
};
// Returns false when `backend` is not an NVPTX backend; `out` is only
// written on success.
bool query_nvptx_backend_stats(ExecutionBackend* backend,
                               NvptxBackendStats& out);
// Human-readable device name for test/report output (empty if none).
std::string nvptx_backend_description();
// Reproducible floating-point indirect update on NVPTX (parity with
// run_metal_fp_reproducible): fixed association via segmented tree
// rounds, bitwise reproducible and oracle-equal. Availability
// failures prefix `why` with "NVPTX backend unavailable".
// TMA data-path probe: copies a 4x1024 UINT64 tile
// global -> shared (cp.async.bulk.tensor + mbarrier) -> global
// on the device and verifies the result. Returns false with
// `why` prefixed "NVPTX TMA unavailable" when this driver/
// device cannot do TMA (CC < 9, no encode API), so callers can
// distinguish skip from failure.
bool nvptx_tma_tile_copy_probe(std::string& why);
struct FpDeviceCache;
bool run_nvptx_fp_reproducible(const int* index_data,
                               std::size_t index_count,
                               float* output_data, std::size_t output_size,
                               int work_scale, std::string& why,
                               FpDeviceCache* cache = nullptr);
// Stage-15 FP executor slot on NVPTX (parity with
// make_metal_fp_backend): synchronous wrapper over
// run_nvptx_fp_reproducible, so execute_region_fp can lease and
// dispatch FP windows to the GPU. The factory probes full backend
// availability (driver, device, PTX JIT) and returns nullptr with
// `why` when NVPTX is unavailable.
std::unique_ptr<FloatExecutionBackend> make_nvptx_fp_backend(
    std::string& why);
// FP module/allocation cache: the FP backend caches the loaded
// module and device allocations across submits on one instance
// (all copy-ins still happen per submit, so host mutation stays
// sound). The resident factory is retained for API symmetry
// with make_nvptx_resident_backend; behaviour is identical.
std::unique_ptr<FloatExecutionBackend> make_nvptx_fp_resident_backend(
    std::string& why);

struct AcceleratorStats {
    long long windows = 0;
    long long iterations = 0;
    // Online recalibration report (valid when samples > 0).
    long long recalibration_samples = 0;
    double adapted_metal_ns_per_iter = -1.0;
    long long speculative_segments = 0;
    long long speculative_rollbacks = 0;
};

// Which accelerator family's cost terms the mechanism-level choice
// uses when an accelerator_cost_model is supplied to the executor.
// Defaults to Metal, preserving the pre-NVPTX behaviour for existing
// callers and tests that pass a cost model with Metal slots.
enum class AcceleratorKind { Metal, Nvptx };
struct ExecutionBackendSet {
    ExecutionBackend* cpu = nullptr;           // null -> built-in CPU
    ExecutionBackend* near_memory = nullptr;   // null -> built-in model
    ExecutionBackend* sequential = nullptr;    // null -> cpu
    // Optional accelerator for conflict-free plans; null -> cpu.
    ExecutionBackend* conflict_free = nullptr;
    // Optional accelerator for atomic plans; null -> cpu.
    ExecutionBackend* atomic = nullptr;
    // Optional accelerator for staged (near-memory) plans; the
    // adapter must report the near-memory component. Null -> the
    // near_memory slot above.
    ExecutionBackend* staged = nullptr;
    // Tier-4/5: >1 enables executor pipelining of consecutive
    // conflict-free batches with pairwise-disjoint destination
    // spans: up to this many batches are submitted (leases marked
    // in flight) before any is waited on. Completion still gates
    // lease retirement for every batch. 0/1 = sequential (default).
    int pipeline_depth = 0;
    // Accelerator family for cost estimates (see AcceleratorKind).
    AcceleratorKind accelerator_kind = AcceleratorKind::Metal;
    // Stage-15 online recalibration: when true (and an accelerator
    // cost model is supplied), measured submit+wait times adapt the
    // Metal estimate between batches of one region execution.
    bool online_recalibration = false;
    // Stage-15 LRPD-style speculation for sequentially-scheduled
    // windows: execute segments optimistically as conflict-free,
    // validate distinctness, roll back to a snapshot and re-execute
    // sequentially on violation. Correct result either way.
    bool speculative_segments = false;
};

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
    // V5.17: one verified plan per window (parallel to schedules).
    std::vector<ExecutionPlan> plans;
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
    // V7.0 Metal mechanism terms (Apple platforms only; calibrated
    // by --metal-sweep and refitted by --metal-holdout on an Apple
    // M4: held-out wide-span error 0.5% vs 35.6% for the sweep fit):
    //   metal_launch_overhead_ns: fixed cost per GPU submission
    //     (command-buffer encode + commit + completion latency;
    //     measured floor ~0.18-0.32 ms across runs);
    //   metal_ns_per_iter: device time per iteration at work_scale 1
    //     (the estimate scales it linearly with work_scale);
    //   metal_transfer_ns_per_byte: host<->device copy cost for the
    //     index slice and the touched output span (unified memory on
    //     Apple Silicon: both directions).
    double metal_launch_overhead_ns = 259982.0;
    double metal_ns_per_iter = 0.796841;
    double metal_transfer_ns_per_byte = 0.0281215;
    // NVPTX mechanism terms (calibrated by --nvptx-sweep on an RTX
    // 5090 in Docker, 2026-12-11: compact-shape intercept/slope fit
    // with the transfer term derived from the compact-vs-wide slope
    // difference; launch = driver/stream setup + kernel launch per
    // submission, per-iter = device time at work_scale 1, transfer =
    // effective host<->device cost per byte of index slice + span).
    double nvptx_launch_overhead_ns = 59472.4;
    double nvptx_ns_per_iter = 0.64366;
    double nvptx_transfer_ns_per_byte = 0.0362065;
};

struct CostEstimates {
    double cpu_atomic_ms = 0.0;
    double near_memory_ms = 0.0;
    // V7.0: estimated Metal mechanism cost for the same window
    // (launch + iterations + span/index transfers). Mechanism-level
    // only: it never changes the scheduled mode or permission.
    double metal_ms = 0.0;
    // NVPTX mechanism estimate, same shape as metal_ms.
    double nvptx_ms = 0.0;
    bool dense_staging = false;
};

// Shared window accounting (V5.10): one source of truth for the
// execution-decision counters used by the single-run and trial paths.
struct DecisionAccounting {
    long long conflict_free_windows = 0;
    long long atomic_windows = 0;
    long long near_memory_windows = 0;
    long long wavefront_windows = 0;
    long long sequential_windows = 0;
    long long unsafe_windows = 0;
    long long conflict_free_iterations = 0;
    long long atomic_iterations = 0;
    long long near_memory_iterations = 0;
    long long wavefront_iterations = 0;
    long long sequential_iterations = 0;
    long long unsafe_iterations = 0;
};

struct BenchmarkStats {
    double mean = 0.0;
    double median = 0.0;
    double stddev = 0.0;
    double min = 0.0;
    double max = 0.0;
};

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

// Certificates and schedule decisions for a region instance are
// reusable while the region identity, size, window size and object
// generations are unchanged. This extends reuse from leases alone
// to the whole evidence/validation pipeline.
struct RegionCache {
    bool valid = false;
    int region_id = 0;
    // V5.17: certificates/plans are bound to the contract region
    // identity, not just the region id and shape.
    std::string requirements_hash;
    long long iterations = 0;
    int window_size = 0;
    ObjectGenerations generations;

    std::vector<Certificate> certs;
    std::vector<ScheduleDecision> schedules;
    std::vector<ExecutionPlan> plans;
    std::vector<Permission> permissions;
    long long near_memory_eligible_windows = 0;

    long long hits = 0;
    long long misses = 0;
};


// ============================================================
// Function declarations
// ============================================================

const char* evidence_status_name(EvidenceStatus status);
std::string serialize_certificate(const Certificate& cert);
std::size_t measure_certificate_bytes(const Certificate& cert);
std::uint64_t fnv1a64(const std::string& text);
std::string hex64(std::uint64_t value);
// FNV-1a over the inspected window's index values; recomputed by the
// validator before any expensive re-derivation (digest-first).
std::string witness_digest(const int* index,
                           long long begin, long long end);
inline std::string witness_digest(const std::vector<int>& index,
                                  long long begin, long long end) {
    return witness_digest(index.data(), begin, end);
}
// FNV-1a over the two buffer ranges; audit evidence for alias checks.
std::string alias_witness(const void* index_data, std::size_t index_bytes,
                          const void* output_data, std::size_t output_bytes);
inline bool byte_ranges_disjoint(const void* a, std::size_t a_bytes,
                                 const void* b, std::size_t b_bytes) {
    if (a_bytes == 0 || b_bytes == 0) return true;
    const std::uintptr_t av = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t bv = reinterpret_cast<std::uintptr_t>(b);
    return av + a_bytes <= bv || bv + b_bytes <= av;
}
Component make_cpu_component();
Component make_near_memory_component();
Component make_reproducible_component();
bool component_eligible(const Component& component,
                        Permission permission,
                        long long window_iterations,
                        const SemanticRequirements& requirements);
SemanticRequirements load_requirements(const std::string& filename,
                                       int region_index = 0);
// Tier-3 signed contracts: optional HMAC-SHA256 over the canonical
// (sorted-key) JSON dump of the whole contract document, stored in
// the top-level "hmac_sha256" field. Verification is fail-closed:
// a present signature with no configured key, or any mismatch,
// throws; SEMANTIC_LEASES_REQUIRE_SIGNATURE=1 also rejects unsigned
// documents. The key comes from SEMANTIC_LEASES_CONTRACT_KEY.
std::string contract_hmac_sha256_hex(const std::string& data,
                                     const std::string& key);
json sign_contract_document(json doc, const std::string& key);
void verify_contract_signature(const json& doc);
SemanticRequirements parse_requirements(const json& data);
// Parse a canonical v2 document (or a single legacy region object)
// into one SemanticRequirements per region.
std::vector<SemanticRequirements> parse_regions(const json& data);

// Embedded metadata records emitted by the LLVM pass into the
// versioned __DATA,__sem_leases (Mach-O) / sem_leases (ELF) section.
std::vector<std::string> read_embedded_requirements_records();

// Exhaustive model checking of the abstract lease state machine.
int run_formal_model();

// V5.17 focused runtime tests (contract parsing, digest, alias,
// plans, lease binding/one-shot, cache binding).
int run_stage5_tests();

// V6.0 backend-independent execution and lease-lifecycle tests.
int run_stage6_tests();

// V6.1 narrow Metal conflict-free backend tests (hardware opt-in).
int run_metal_tests();
int run_metal_sweep();
int run_metal_fp_repro(long long N);
int run_nvptx_tests();
int run_nvptx_sweep();
int run_nvptx_holdout(const CostModel& model);
// NVML board-power energy probe for NVPTX execution (Linux only;
// SKIP + exit 0 without libnvidia-ml or a GPU).
int run_nvptx_energy();
int run_nvptx_fp_repro(long long N);
int run_autotune(const std::string& contract_filename, long long N,
                 const CostModel& model);
int run_energy_aware(const std::string& contract_filename, long long N,
                     const CostModel& model);
int run_hybrid_split(const std::string& contract_filename, long long N,
                     const CostModel& model);
int run_fused_regions(const std::string& contract_filename, long long N,
                      const CostModel& model);
int run_speculative(const std::string& contract_filename,
                      long long N, const CostModel& model);
int run_schedule_cache(const std::string& contract_filename,
                         long long N, long long iterations,
                         const CostModel& model);
int run_real_kernels(const std::string& contract_filename, long long N,
                     const CostModel& model);
int run_metal_holdout(const CostModel& model);
int run_pe_cores();
int run_wavefront(long long N);
int run_coverage_report(const std::string& contract_filename, long long N);
int run_memory_classes(const std::string& contract_filename, long long N);
int run_ard_reduce(long long N);
int run_density(long long N);
int run_fp_certified(const std::string& contract_filename, long long N);
int run_fp_stream(const std::string& contract_filename, long long N,
                  long long window_iters);
int run_write_coverage(const std::string& contract_filename, long long N);

// V5.13 experiments.
void run_validation_compare(const std::string& contract_filename, long long N);
void run_activity_report(const std::string& contract_filename, long long N);

// Differential fuzzing against a brute-force oracle.
int run_fuzz(const std::string& contract_filename, int cases,
             std::uint64_t seed);
int run_numerical_modes(const std::string& contract_filename, long long N);
std::uint64_t work(long long i, int work_scale);
double milliseconds(
    Clock::time_point a,
    Clock::time_point b
);
bool use_dense_staging(long long span, long long iterations);
void run_sequential(
    const int* index,
    std::size_t index_n,
    uint64_t* A,
    int work_scale
);
inline void run_sequential(
    const std::vector<int>& index,
    Data& A,
    int work_scale
) {
    run_sequential(index.data(), index.size(), A.data(), work_scale);
}
void run_parallel_conflictfree_baseline(
    const int* index,
    std::size_t index_n,
    uint64_t* A,
    int work_scale
);
inline void run_parallel_conflictfree_baseline(
    const std::vector<int>& index,
    Data& A,
    int work_scale
) {
    run_parallel_conflictfree_baseline(index.data(), index.size(), A.data(),
                                       work_scale);
}
Certificate evaluate_window(
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    std::size_t array_size,
    int window_id,
    long long begin,
    long long end,
    const ObjectGenerations& generations
);
inline Certificate evaluate_window(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    std::size_t array_size,
    int window_id,
    long long begin,
    long long end,
    const ObjectGenerations& generations
) {
    return evaluate_window(req, index.data(), index.size(), array_size,
                           window_id, begin, end, generations);
}
std::vector<Certificate> evaluate_region(
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    const uint64_t* A_data,
    std::size_t array_size,
    const ObjectGenerations& generations
);
inline std::vector<Certificate> evaluate_region(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    const Data& A,
    const ObjectGenerations& generations
) {
    return evaluate_region(req, index.data(), index.size(), A.data(), A.size(),
                           generations);
}
bool validate_certificate(
    const Certificate& cert,
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    std::size_t array_size,
    const ObjectGenerations& current,
    std::string& why,
    const uint64_t* output_data = nullptr,
    std::size_t output_size = 0
);
inline bool validate_certificate(
    const Certificate& cert,
    const SemanticRequirements& req,
    const std::vector<int>& index,
    std::size_t array_size,
    const ObjectGenerations& current,
    std::string& why,
    const Data* output = nullptr
) {
    return validate_certificate(cert, req, index.data(), index.size(),
                                array_size, current, why,
                                output ? output->data() : nullptr,
                                output ? output->size() : 0);
}
Permission determine_permission(const Certificate& cert,
                                const SemanticRequirements& req);
ScheduleDecision schedule_window(Permission permission,
                                 long long window_iterations,
                                 const SemanticRequirements& req);
void execute_near_memory_window(
    const int* index,
    long long begin,
    long long end,
    uint64_t* A,
    NearMemoryStats* stats = nullptr,
    long long dest_min_hint = -1,
    long long dest_span_hint = 0,
    int work_scale = 1,
    const Data* delta_array = nullptr,
    const unsigned char* predicate = nullptr,
    SemanticRequirements::ReductionOp op =
        SemanticRequirements::ReductionOp::Add,
    SemanticRequirements::DeltaKind delta_kind =
        SemanticRequirements::DeltaKind::Work,
    std::uint64_t delta_constant = 0,
    int value_width_bits = 64,
    bool saturating = false,
    bool own_object = false
);
inline void execute_near_memory_window(
    const std::vector<int>& index,
    long long begin,
    long long end,
    Data& A,
    NearMemoryStats* stats = nullptr,
    long long dest_min_hint = -1,
    long long dest_span_hint = 0,
    int work_scale = 1,
    const Data* delta_array = nullptr,
    const unsigned char* predicate = nullptr,
    SemanticRequirements::ReductionOp op =
        SemanticRequirements::ReductionOp::Add,
    SemanticRequirements::DeltaKind delta_kind =
        SemanticRequirements::DeltaKind::Work,
    std::uint64_t delta_constant = 0,
    int value_width_bits = 64,
    bool saturating = false,
    bool own_object = false
) {
    execute_near_memory_window(index.data(), begin, end, A.data(), stats,
                               dest_min_hint, dest_span_hint, work_scale,
                               delta_array, predicate, op, delta_kind,
                               delta_constant, value_width_bits, saturating,
                               own_object);
}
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
    const std::function<void()>* inside_execution_hook = nullptr,
    NearMemoryStats* near_memory_stats = nullptr,
    bool expire_after_use = true,
    const ExecutionBackendSet* backends = nullptr,
    // V7.0: when non-null, accelerator slots are used only where the
    // estimated Metal mechanism cost beats the CPU estimate for that
    // batch/window; when null, a supplied accelerator is used
    // unconditionally (forced). Scheduling/permissions are unaffected.
    const CostModel* accelerator_cost_model = nullptr,
    AcceleratorStats* accelerator_stats = nullptr,
    // Stage-15 broadening inputs (legacy defaults preserve behaviour):
    const Data* delta_array = nullptr,
    const unsigned char* predicate = nullptr
);
inline void execute_region_v5(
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
    bool expire_after_use = true,
    const ExecutionBackendSet* backends = nullptr,
    const CostModel* accelerator_cost_model = nullptr,
    AcceleratorStats* accelerator_stats = nullptr,
    const Data* delta_array = nullptr,
    const unsigned char* predicate = nullptr
) {
    execute_region_v5(req, index.data(), index.size(), A.data(), A.size(),
                      certs, schedules, lease_manager, generations,
                      application_work_started, inside_execution_hook,
                      near_memory_stats, expire_after_use, backends,
                      accelerator_cost_model, accelerator_stats, delta_array,
                      predicate);
}
bool run_inspector_executor(
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    uint64_t* A,
    std::size_t A_size,
    const Data* delta_array = nullptr
);
inline bool run_inspector_executor(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    Data& A,
    const Data* delta_array = nullptr
) {
    return run_inspector_executor(req, index.data(), index.size(), A.data(),
                                  A.size(), delta_array);
}
void save_cost_model(const CostModel& model, const std::string& path,
                     const std::string& calibration);
CostModel load_cost_model(const std::string& path);
double per_iter_at_work_scale(double base_ns, const CostModel& model,
                              int work_scale);
CostEstimates estimate_costs(const Certificate& cert,
                             const SemanticRequirements& req,
                             int threads,
                             const CostModel& model);
// V7.0 mechanism estimates (shared by the estimator and the
// executor's accelerator/CPU choice so the formulas cannot drift).
double estimate_cpu_parallel_ms(long long iterations, int threads,
                                int work_scale, const CostModel& model);
double estimate_metal_ms(long long iterations, long long transfer_bytes,
                         int work_scale, const CostModel& model);
// NVPTX mechanism estimate (same terms shape as estimate_metal_ms).
double estimate_nvptx_ms(long long iterations, long long transfer_bytes,
                         int work_scale, const CostModel& model);
// Transfer bytes for one accelerator submission: the index slice
// (4 B/iteration) plus the touched output span copied in and out
// (8 B/element each way).
long long accelerator_transfer_bytes(long long iterations,
                                     long long destination_span);
bool near_memory_profitable(const Certificate& cert,
                            const SemanticRequirements& req,
                            int threads,
                            const CostModel& model,
                            CostEstimates* out_est = nullptr);
V5RunResult run_v5_pipeline(const SemanticRequirements& req,
                            const int* index,
                            std::size_t index_n,
                            const uint64_t* A_data,
                            std::size_t array_size,
                            const ObjectGenerations& generations,
                            const CostModel& model);
inline V5RunResult run_v5_pipeline(const SemanticRequirements& req,
                            const std::vector<int>& index,
                            const Data& A,
                            const ObjectGenerations& generations,
                            const CostModel& model) {
    return run_v5_pipeline(req, index.data(), index.size(), A.data(),
                           A.size(), generations, model);
}
std::vector<int> generate_workload(
    long long N,
    int window_size,
    const std::string& pattern,
    const std::string& distribution = "compact"
);
DecisionAccounting account_decisions(
    const std::vector<Certificate>& certs,
    const std::vector<ScheduleDecision>& schedules,
    bool rejected_region
);
BenchmarkSample run_v5_trial_index(
    const std::vector<int>& index,
    const std::string& pattern,
    const SemanticRequirements& req,
    int threads,
    const CostModel& model
);
BenchmarkSample run_v5_trial(
    long long N,
    const std::string& pattern,
    const SemanticRequirements& req,
    int threads,
    const CostModel& model,
    const std::string& distribution = "compact"
);
BenchmarkStats summarize(std::vector<double> values);
void print_stats(
    const std::string& label,
    const std::vector<double>& values
);
int run_adversarial_tests(const SemanticRequirements& base_req);
void run_conflict_sweep(
    const std::string& contract_filename,
    long long N,
    const CostModel& model
);
std::vector<int> generate_holdout_index(long long N, int window_size,
                                        int duplicate_factor,
                                        const std::string& distribution);
bool solve2x2(double s11, double s12, double s22,
              double t1, double t2, double& x, double& y);
bool solve_linear(int k, const std::vector<double>& m_in,
                  const std::vector<double>& t_in,
                  std::vector<double>& x);
bool solve3x3(double m[3][3], double t[3], double x[3]);
HoldoutMeasurement measure_holdout_config(
    long long default_N,
    const HoldoutConfig& config,
    const SemanticRequirements& base_req
);
void run_estimator_holdout(const std::string& contract_filename,
                           long long N);
void run_span_sweep(const std::string& contract_filename, long long N,
                    const CostModel& model);
void run_validation_profile(const std::string& contract_filename,
                            long long N,
                            const CostModel& model);
bool same_generations(const ObjectGenerations& a,
                      const ObjectGenerations& b);
V5RunResult run_v5_pipeline_cached(
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    const uint64_t* A_data,
    std::size_t array_size,
    const ObjectGenerations& generations,
    RegionCache& cache,
    const CostModel& model
);
inline V5RunResult run_v5_pipeline_cached(
    const SemanticRequirements& req,
    const std::vector<int>& index,
    const Data& A,
    const ObjectGenerations& generations,
    RegionCache& cache,
    const CostModel& model
) {
    return run_v5_pipeline_cached(req, index.data(), index.size(), A.data(),
                                  A.size(), generations, cache, model);
}
void run_lease_reuse(const std::string& contract_filename, long long N,
                     const CostModel& model);
void run_benchmark(
    const std::string& contract_filename,
    long long N,
    const CostModel& model
);
