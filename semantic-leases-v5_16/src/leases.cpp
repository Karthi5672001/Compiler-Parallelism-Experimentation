#include "semantic_leases.hpp"

#include <set>

// ============================================================
// V5.12 PERMISSION LATTICE
// ============================================================

int permission_rank(Permission permission) {
    switch (permission) {
        case Permission::None: return 0;
        case Permission::SequentialConventional: return 1;
        case Permission::WavefrontParallel: return 2;
        case Permission::AtomicReduction: return 3;
        case Permission::ReproducibleReduction: return 4;
        case Permission::ConflictFreeParallel: return 5;
    }
    return 0;
}

Permission permission_join(Permission a, Permission b) {
    return permission_rank(a) >= permission_rank(b) ? a : b;
}

Permission permission_meet(Permission a, Permission b) {
    return permission_rank(a) <= permission_rank(b) ? a : b;
}

bool permission_allows(Permission granted, Permission required) {
    return permission_rank(granted) >= permission_rank(required);
}

RequirementMask required_mask(const SemanticRequirements& req,
                              Permission permission) {
    RequirementMask mask = 0;
    if (permission == Permission::None) {
        return mask;
    }
    mask |= RequiresBounds;
    if (permission == Permission::ConflictFreeParallel) {
        mask |= RequiresConflictFree;
    }
    if (permission == Permission::AtomicReduction ||
        permission == Permission::ReproducibleReduction) {
        mask |= RequiresReductionAddition;
        switch (req.reduction_semantics) {
            case SemanticRequirements::ReductionSemantics::IntegerModularAddition:
                mask |= RequiresIntegerModular;
                break;
            case SemanticRequirements::ReductionSemantics::FloatingPointStrict:
                mask |= RequiresFloatingPointStrict;
                break;
            case SemanticRequirements::ReductionSemantics::FloatingPointRelaxed:
                mask |= RequiresFloatingPointRelaxed;
                break;
        }
    }
    if (req.requires_reproducible_reduction &&
        (permission == Permission::AtomicReduction ||
         permission == Permission::ReproducibleReduction)) {
        mask |= RequiresReproducibleReduction;
    }
    return mask;
}

bool guarantees_match(RequirementMask required, const Component& component) {
    return (required & ~component.guaranteed) == 0;
}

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
    cpu.guaranteed = RequiresBounds | RequiresConflictFree |
                     RequiresReductionAddition | RequiresIntegerModular;
    cpu.max_permission = Permission::ConflictFreeParallel;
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
    // No conflict-free guarantee: staged reduction only.
    nm.guaranteed = RequiresBounds | RequiresReductionAddition |
                    RequiresIntegerModular;
    nm.max_permission = Permission::AtomicReduction;
    return nm;
}

// Simulated reproducible-reduction engine: guarantees a deterministic
// reduction result (fixed reduction tree) but not conflict-free
// execution.
Component make_reproducible_component() {
    Component reproducible;
    reproducible.id = 2;
    reproducible.name = "reproducible_engine";
    reproducible.supports_conflict_free_parallel = false;
    reproducible.supports_atomic_reduction = true;
    reproducible.supports_sequential = true;
    reproducible.max_window_iterations = 0;
    reproducible.numerical_mode = "strict";
    reproducible.reduction_semantics =
        SemanticRequirements::ReductionSemantics::FloatingPointStrict;
    reproducible.guaranteed = RequiresBounds | RequiresReductionAddition |
                              RequiresIntegerModular |
                              RequiresFloatingPointStrict |
                              RequiresReproducibleReduction;
    reproducible.max_permission = Permission::ReproducibleReduction;
    return reproducible;
}

bool component_eligible(const Component& component,
                        Permission permission,
                        long long window_iterations,
                        const SemanticRequirements& requirements) {
    if (permission == Permission::None) return false;

    // Lattice check: the component must guarantee at least the
    // requested permission.
    if (!permission_allows(component.max_permission, permission)) {
        return false;
    }
    if (component.numerical_mode != requirements.numerical_mode) return false;
    if (component.max_window_iterations > 0 &&
        window_iterations > component.max_window_iterations) return false;

    // Set-based matching: Required(R, pi) subset of Guaranteed(H).
    // Reduction semantics are exact: a component guaranteeing only
    // integer modular addition is not eligible for floating-point
    // strict/relaxed reductions.
    if (permission == Permission::AtomicReduction &&
        requirements.reduction_op == SemanticRequirements::ReductionOp::Overwrite) {
        return false;  // overwrite is never atomic/staged
    }
    return guarantees_match(required_mask(requirements, permission), component);
}

namespace {

const std::set<std::string> kSemanticTokens = {
    "preserve_integer_modular_addition",
    "preserve_integer_modular_subtraction",
    "preserve_xor",
    "preserve_min",
    "preserve_max",
    "preserve_overwrite",
    "preserve_observable_memory_behaviour",
};

const std::set<std::string> kPlanTokens = {
    "indices_in_bounds",
    "distinct_write_indices",
    "index_output_disjoint",
};

bool is_lower_hex16(const std::string& text) {
    if (text.size() != 16) return false;
    for (char c : text) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

std::string expected_index_form(const std::string& kind, long long scale,
                                long long offset) {
    if (kind == "offset") {
        return offset != 0
                   ? "iv" + std::string(offset > 0 ? "+" : "") +
                         std::to_string(offset)
                   : "iv";
    }
    if (kind == "scaled") {
        return std::to_string(scale) + "*iv";
    }
    if (kind == "affine") {
        return std::to_string(scale) + "*iv" +
               (offset >= 0 ? "+" : "") + std::to_string(offset);
    }
    return "";
}

void check_token_list(const json& value, const std::set<std::string>& allowed,
                      const std::string& where) {
    if (!value.is_array()) {
        throw std::runtime_error(where + " must be an array");
    }
    for (const auto& item : value) {
        if (!item.is_string()) {
            throw std::runtime_error(where + " entries must be strings");
        }
        const std::string token = item.get<std::string>();
        if (allowed.count(token) == 0) {
            throw std::runtime_error(where + ": unknown token " + token);
        }
    }
}

}  // namespace

std::uint64_t fnv1a64(const std::string& text) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (unsigned char byte : text) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string hex64(std::uint64_t value) {
    static const char digits[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<std::size_t>(i)] = digits[value & 0xf];
        value >>= 4;
    }
    return out;
}

SemanticRequirements parse_requirements(const json& data) {
    SemanticRequirements req;

    req.region_id = data.at("region_id").get<int>();

    // V5.17 identity. A present hash must be canonical 16-hex;
    // absence is allowed only for legacy V5.16 documents.
    if (data.contains("requirements_hash")) {
        const std::string hash =
            data.at("requirements_hash").get<std::string>();
        if (!is_lower_hex16(hash)) {
            throw std::runtime_error(
                "requirements_hash: expected 16 lowercase hex chars");
        }
        req.requirements_hash = hash;
    }

    const json region = data.at("region");
    req.region_kind = region.at("kind").get<std::string>();
    if (region.contains("trip_count")) {
        req.trip_count = region.at("trip_count").get<long long>();
        if (req.trip_count < -1) {
            throw std::runtime_error("region.trip_count must be >= -1");
        }
    }
    req.inputs = region.at("inputs").get<std::vector<std::string>>();
    req.outputs = region.at("outputs").get<std::vector<std::string>>();

    if (req.region_kind != "indirect_update" &&
        req.region_kind != "wavefront_direct") {
        throw std::runtime_error("Unsupported region kind: " + req.region_kind);
    }

    // Canonical index expression: `iv` + `form` are mandatory for any
    // recognised kind, and `form` must agree with kind/scale/offset.
    if (region.contains("index_expression")) {
        const json expr = region.at("index_expression");
        req.index_expr_kind = expr.at("kind").get<std::string>();
        if (req.index_expr_kind != "offset" &&
            req.index_expr_kind != "scaled" &&
            req.index_expr_kind != "affine" &&
            req.index_expr_kind != "unknown") {
            throw std::runtime_error(
                "Unknown index_expression.kind: " + req.index_expr_kind);
        }
        if (req.index_expr_kind != "unknown") {
            const std::string iv = expr.at("iv").get<std::string>();
            const std::string form = expr.at("form").get<std::string>();
            if (iv != "iv") {
                throw std::runtime_error(
                    "index_expression.iv must be the canonical \"iv\"");
            }
            const long long scale =
                req.index_expr_kind == "offset"
                    ? 0
                    : (expr.contains("scale")
                           ? expr.at("scale").get<long long>()
                           : 1);
            req.index_expr_scale = scale;
            const long long offset =
                expr.contains("offset")
                    ? expr.at("offset").get<long long>()
                    : 0;
            const std::string expected =
                expected_index_form(req.index_expr_kind, scale, offset);
            if (form != expected) {
                throw std::runtime_error(
                    "index_expression.form '" + form +
                    "' inconsistent with kind/scale/offset (expected '" +
                    expected + "')");
            }
            req.index_expr_form = form;
        }
    }

    const json requirements = data.at("requirements");
    const json memory = requirements.at("memory");
    req.bounds = memory.at("bounds").get<std::string>();
    req.access_mode = memory.at("access_mode").get<std::string>();

    // V5.17 alias policy. Missing means "required": older contracts
    // never proved disjointness, so the runtime must check.
    req.index_output_alias = memory.contains("index_output_alias")
        ? memory.at("index_output_alias").get<std::string>()
        : "required";
    if (req.index_output_alias != "proved_disjoint" &&
        req.index_output_alias != "required") {
        throw std::runtime_error(
            "requirements.memory.index_output_alias must be "
            "proved_disjoint or required");
    }

    // Plan J Phase 1: optional per-object memory classes.
    // Absent = legacy (empty). Closed grammar, fail-closed.
    if (memory.contains("memory_classes")) {
        static const std::set<std::string> kClasses = {
            "read_only_shared", "thread_private", "producer_consumer",
            "streaming", "persistent", "index_stream"};
        std::set<std::string> seen_objects;
        for (const auto& entry : memory.at("memory_classes")) {
            MemoryClassClaim claim;
            claim.object = entry.at("object").get<std::string>();
            claim.klass = entry.at("class").get<std::string>();
            if (claim.object.empty() ||
                !kClasses.count(claim.klass) ||
                !seen_objects.insert(claim.object).second) {
                throw std::runtime_error(
                    "requirements.memory.memory_classes: bad/duplicate entry");
            }
            if (claim.klass == "read_only_shared") {
                for (const auto& out : req.outputs)
                    if (out == claim.object)
                        throw std::runtime_error(
                            "read_only_shared class on a region output");
            }
            if (claim.klass == "producer_consumer") {
                claim.producer_window =
                    entry.at("producer_window").get<long long>();
                claim.consumer_window =
                    entry.at("consumer_window").get<long long>();
                if (claim.producer_window < 0 ||
                    claim.consumer_window <= claim.producer_window) {
                    throw std::runtime_error(
                        "producer_consumer requires 0 <= producer < consumer");
                }
            } else if (entry.contains("producer_window") ||
                       entry.contains("consumer_window")) {
                throw std::runtime_error(
                    "window fields only allowed for producer_consumer");
            }
            req.memory_classes.push_back(claim);
        }
    }

    if (data.contains("semantic_requirements")) {
        check_token_list(data.at("semantic_requirements"), kSemanticTokens,
                         "semantic_requirements");
        req.semantic_requirements =
            data.at("semantic_requirements").get<std::vector<std::string>>();
    }
    if (data.contains("plan_requirements")) {
        check_token_list(data.at("plan_requirements"), kPlanTokens,
                         "plan_requirements");
        req.plan_requirements =
            data.at("plan_requirements").get<std::vector<std::string>>();
    }
    else {
        // Legacy documents carry no obligation list; default to the
        // obligations required for a safe plan.
        req.plan_requirements = {"indices_in_bounds",
                                 "index_output_disjoint"};
    }

    const json dependence = requirements.at("dependence");
    req.conflict_free = dependence.at("conflict_free").get<std::string>();
    req.reduction = dependence.at("reduction").get<std::string>();
    // Stage-15 broadening: map the reduction string to the op enum
    // (validation of the allowed set happens below, fail-closed).
    if (req.reduction == "addition") {
        req.reduction_op = SemanticRequirements::ReductionOp::Add;
    } else if (req.reduction == "subtraction") {
        req.reduction_op = SemanticRequirements::ReductionOp::Sub;
    } else if (req.reduction == "xor") {
        req.reduction_op = SemanticRequirements::ReductionOp::Xor;
    } else if (req.reduction == "min") {
        req.reduction_op = SemanticRequirements::ReductionOp::Min;
    } else if (req.reduction == "max") {
        req.reduction_op = SemanticRequirements::ReductionOp::Max;
    } else if (req.reduction == "overwrite") {
        req.reduction_op = SemanticRequirements::ReductionOp::Overwrite;
    }
    if (dependence.contains("delta")) {
        const json delta = dependence.at("delta");
        const std::string delta_kind =
            delta.at("kind").get<std::string>();
        if (delta_kind == "work") {
            req.delta_kind = SemanticRequirements::DeltaKind::Work;
        } else if (delta_kind == "constant") {
            req.delta_kind = SemanticRequirements::DeltaKind::Constant;
            req.delta_constant = static_cast<std::uint64_t>(
                delta.at("constant").get<std::int64_t>());
        } else if (delta_kind == "array") {
            req.delta_kind = SemanticRequirements::DeltaKind::Array;
        } else {
            throw std::runtime_error(
                "Unknown requirements.dependence.delta.kind: " + delta_kind);
        }
    }
    if (dependence.contains("value_width_bits")) {
        req.value_width_bits =
            dependence.at("value_width_bits").get<int>();
    }
    if (dependence.contains("saturating")) {
        req.saturating = dependence.at("saturating").get<bool>();
    }
    if (dependence.contains("masked")) {
        req.masked = dependence.at("masked").get<bool>();
    }
    // Plan E: optional density compaction request.
    if (dependence.contains("density")) {
        const json dens = dependence.at("density");
        req.density_requested = dens.value("requested", false);
        req.density_theta = dens.value("theta", 0.15);
        if (!std::isfinite(req.density_theta) ||
            req.density_theta < 0.0 || req.density_theta > 1.0)
            throw std::runtime_error(
                "requirements.dependence.density.theta must be in [0,1]");
    }
    // Plan B: optional wavefront request. Absent = legacy.
    if (dependence.contains("wavefront")) {
        const json wf = dependence.at("wavefront");
        req.wavefront_requested = wf.value("requested", false);
        if (wf.contains("width") && wf.at("width").is_string() &&
            wf.at("width").get<std::string>() == "dynamic") {
            req.wavefront_dynamic_width = true;
            req.wavefront_width = 0;
        } else {
            req.wavefront_width = wf.value("width", 0LL);
        }
        req.wavefront_min_distance = wf.value("min_distance", 0LL);
        if (req.wavefront_width < 0 || req.wavefront_min_distance < 0)
            throw std::runtime_error(
                "requirements.dependence.wavefront values must be >= 0");
        if (req.wavefront_requested && !req.wavefront_dynamic_width &&
            req.wavefront_width == 0 &&
            req.wavefront_min_distance == 0)
            throw std::runtime_error(
                "wavefront requested but neither width nor min_distance set");
    }
    if (dependence.contains("static_conflict_free")) {
        req.static_conflict_free =
            dependence.at("static_conflict_free").get<bool>();
    }
    if (dependence.contains("row_width")) {
        req.row_width = dependence.at("row_width").get<int>();
    }
    // Schema v2 additive fields: ranked row stride + container
    // base offsets. Absent = legacy flat behaviour. Negative
    // values are malformed and reject fail-closed.
    if (dependence.contains("row_stride_elems")) {
        req.row_stride_elems =
            dependence.at("row_stride_elems").get<long long>();
        if (req.row_stride_elems < 0) {
            throw std::runtime_error(
                "requirements.dependence.row_stride_elems must be >= 0");
        }
    }
    if (dependence.contains("index_base_offset_elems")) {
        req.index_base_offset_elems =
            dependence.at("index_base_offset_elems").get<long long>();
        if (req.index_base_offset_elems < 0) {
            throw std::runtime_error(
                "requirements.dependence.index_base_offset_elems must be >= 0");
        }
    }
    if (dependence.contains("output_base_offset_elems")) {
        req.output_base_offset_elems =
            dependence.at("output_base_offset_elems").get<long long>();
        if (req.output_base_offset_elems < 0) {
            throw std::runtime_error(
                "requirements.dependence.output_base_offset_elems must be >= 0");
        }
    }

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
    // Plan D (SEG-CERT): optional FP error tolerances. Absent =
    // legacy uncertified semantics (both zero). Fail-closed on
    // negative/non-finite values, same style as other fields.
    {
        const json& numerical = requirements.at("numerical");
        auto read_tol = [&](const char* key, double& dst) {
            if (!numerical.contains(key)) return;
            dst = numerical.at(key).get<double>();
            if (!std::isfinite(dst) || dst < 0.0)
                throw std::runtime_error(
                    std::string("requirements.numerical.") + key +
                    " must be finite and >= 0");
        };
        read_tol("error_tolerance_rel", req.fp_error_tolerance_rel);
        // Stream-budget flag lives with the tolerances in
        // `numerical` (dependence accepted as fallback).
        if (numerical.contains("fp_error_stream_budget"))
            req.fp_error_stream_budget =
                numerical.at("fp_error_stream_budget").get<bool>();
        else if (dependence.contains("fp_error_stream_budget"))
            req.fp_error_stream_budget =
                dependence.at("fp_error_stream_budget").get<bool>();
        read_tol("error_tolerance_abs_ulps",
                 req.fp_error_tolerance_abs_ulps);
        if (numerical.contains("deterministic_cross_device"))
            req.fp_deterministic_cross_device =
                numerical.at("deterministic_cross_device").get<bool>();
    }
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
    if (policy.contains("prefetch_hint")) {
        req.prefetch_hint = policy.at("prefetch_hint").get<bool>();
    }
    if (policy.contains("own_object_hint")) {
        req.own_object_hint = policy.at("own_object_hint").get<bool>();
    }
    if (policy.contains("reorder_hint")) {
        req.reorder_hint = policy.at("reorder_hint").get<bool>();
    }
    if (policy.contains("guided_hint")) {
        req.guided_hint = policy.at("guided_hint").get<bool>();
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
    if (req.reduction_op == SemanticRequirements::ReductionOp::Overwrite) {
        if (req.access_mode != "write_only") {
            throw std::runtime_error(
                "overwrite reduction requires write_only access_mode");
        }
    } else if (req.access_mode != "read_write") {
        throw std::runtime_error("requirements.memory.access_mode must be read_write");
    }
    if (req.conflict_free != "preferred" && req.conflict_free != "required") {
        throw std::runtime_error("requirements.dependence.conflict_free must be preferred or required");
    }
    if (req.reduction != "addition" && req.reduction != "subtraction" &&
        req.reduction != "xor" && req.reduction != "min" &&
        req.reduction != "max" && req.reduction != "overwrite") {
        throw std::runtime_error("requirements.dependence.reduction is unsupported");
    }
    if (req.value_width_bits != 8 && req.value_width_bits != 16 &&
        req.value_width_bits != 32 && req.value_width_bits != 64) {
        throw std::runtime_error(
            "requirements.dependence.value_width_bits must be 8, 16, 32 or 64");
    }
    if (req.row_width < 1) {
        throw std::runtime_error("requirements.dependence.row_width must be >= 1");
    }
    if (req.numerical_mode != "strict" &&
        req.numerical_mode != "relaxed") {
        throw std::runtime_error(
            "requirements.numerical.mode must be strict or relaxed");
    }
    if (req.reduction_semantics ==
            SemanticRequirements::ReductionSemantics::FloatingPointRelaxed &&
        req.numerical_mode != "relaxed") {
        throw std::runtime_error(
            "Relaxed floating-point reduction requires relaxed numerical mode");
    }
    if (req.reduction_semantics ==
            SemanticRequirements::ReductionSemantics::IntegerModularAddition &&
        req.numerical_mode == "relaxed") {
        throw std::runtime_error(
            "Relaxed numerical mode requires floating-point semantics");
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

std::vector<SemanticRequirements> parse_regions(const json& data) {
    if (data.contains("regions")) {
        if (!data.at("regions").is_array()) {
            throw std::runtime_error("regions must be an array");
        }
        std::vector<SemanticRequirements> regions;
        for (const auto& entry : data.at("regions")) {
            regions.push_back(parse_requirements(entry));
        }
        return regions;
    }
    // Legacy single-region object.
    return {parse_requirements(data)};
}

// ------------------------------------------------------------------
// Tier-3 signed contracts: portable SHA-256 + HMAC-SHA256 (no
// platform crypto dependency, so signing verifies identically on
// macOS/Linux). Test vector: HMAC("The quick brown fox jumps over
// the lazy dog", key="key") ==
// f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8
// (asserted in the Stage 5 tests).
namespace {

class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bit_length_ = 0;
        buffer_size_ = 0;
    }
    void update(const std::uint8_t* data, std::size_t length) {
        for (std::size_t i = 0; i < length; ++i) {
            buffer_[buffer_size_++] = data[i];
            if (buffer_size_ == 64) {
                transform(buffer_.data());
                bit_length_ += 512;
                buffer_size_ = 0;
            }
        }
    }
    std::array<std::uint8_t, 32> finish() {
        std::size_t i = buffer_size_;
        if (buffer_size_ < 56) {
            buffer_[i++] = 0x80;
            while (i < 56) buffer_[i++] = 0x00;
        } else {
            buffer_[i++] = 0x80;
            while (i < 64) buffer_[i++] = 0x00;
            transform(buffer_.data());
            std::memset(buffer_.data(), 0, 56);
        }
        bit_length_ += static_cast<std::uint64_t>(buffer_size_) * 8;
        buffer_[63] = static_cast<std::uint8_t>(bit_length_);
        buffer_[62] = static_cast<std::uint8_t>(bit_length_ >> 8);
        buffer_[61] = static_cast<std::uint8_t>(bit_length_ >> 16);
        buffer_[60] = static_cast<std::uint8_t>(bit_length_ >> 24);
        buffer_[59] = static_cast<std::uint8_t>(bit_length_ >> 32);
        buffer_[58] = static_cast<std::uint8_t>(bit_length_ >> 40);
        buffer_[57] = static_cast<std::uint8_t>(bit_length_ >> 48);
        buffer_[56] = static_cast<std::uint8_t>(bit_length_ >> 56);
        transform(buffer_.data());
        std::array<std::uint8_t, 32> digest{};
        for (int j = 0; j < 8; ++j) {
            digest[4 * j] = static_cast<std::uint8_t>(state_[j] >> 24);
            digest[4 * j + 1] = static_cast<std::uint8_t>(state_[j] >> 16);
            digest[4 * j + 2] = static_cast<std::uint8_t>(state_[j] >> 8);
            digest[4 * j + 3] = static_cast<std::uint8_t>(state_[j]);
        }
        return digest;
    }

private:
    static std::uint32_t rotr(std::uint32_t x, std::uint32_t n) {
        return (x >> n) | (x << (32 - n));
    }
    void transform(const std::uint8_t* block) {
        static const std::uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        std::uint32_t m[64];
        for (int i = 0, j = 0; i < 16; ++i, j += 4) {
            m[i] = (static_cast<std::uint32_t>(block[j]) << 24) |
                   (static_cast<std::uint32_t>(block[j + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[j + 2]) << 8) |
                   static_cast<std::uint32_t>(block[j + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^
                                     (m[i - 15] >> 3);
            const std::uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^
                                     (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        std::uint32_t a = state_[0], b = state_[1], c = state_[2],
                      d = state_[3], e = state_[4], f = state_[5],
                      g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ (~e & g);
            const std::uint32_t t1 = h + s1 + ch + k[i] + m[i];
            const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }
    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t buffer_size_ = 0;
    std::uint64_t bit_length_ = 0;
};

std::array<std::uint8_t, 32> sha256_once(const std::string& data) {
    Sha256 hasher;
    hasher.update(reinterpret_cast<const std::uint8_t*>(data.data()),
                  data.size());
    return hasher.finish();
}

std::string hex_lower(const std::array<std::uint8_t, 32>& digest) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (std::uint8_t byte : digest) {
        out.push_back(digits[byte >> 4]);
        out.push_back(digits[byte & 0x0f]);
    }
    return out;
}

std::string to_lower_ascii(std::string value) {
    for (char& c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return value;
}

}  // namespace

std::string contract_hmac_sha256_hex(const std::string& data,
                                     const std::string& key) {
    // RFC 2104: keys longer than the block size are hashed first.
    std::array<std::uint8_t, 64> key_pad{};
    if (key.size() > 64) {
        const auto hashed = sha256_once(key);
        std::memcpy(key_pad.data(), hashed.data(), hashed.size());
    } else {
        std::memcpy(key_pad.data(), key.data(), key.size());
    }
    std::string inner;
    inner.reserve(64 + data.size());
    for (std::uint8_t byte : key_pad) {
        inner.push_back(static_cast<char>(byte ^ 0x36));
    }
    inner += data;
    const auto inner_digest = sha256_once(inner);
    std::string outer;
    outer.reserve(64 + inner_digest.size());
    for (std::uint8_t byte : key_pad) {
        outer.push_back(static_cast<char>(byte ^ 0x5c));
    }
    outer.append(reinterpret_cast<const char*>(inner_digest.data()),
                 inner_digest.size());
    return hex_lower(sha256_once(outer));
}

json sign_contract_document(json doc, const std::string& key) {
    doc.erase("hmac_sha256");
    // Scaling S6: kid is part of the signed payload. Env selects
    // the signing key id; absent kid env = legacy "default".
    const char* kid_env = std::getenv("SEMANTIC_LEASES_CONTRACT_KID");
    doc["kid"] = (kid_env && kid_env[0] != '\0') ? kid_env : "default";
    doc["hmac_sha256"] = contract_hmac_sha256_hex(doc.dump(), key);
    return doc;
}

void verify_contract_signature(const json& doc) {
    const char* key_env = std::getenv("SEMANTIC_LEASES_CONTRACT_KEY");
    const char* require_env =
        std::getenv("SEMANTIC_LEASES_REQUIRE_SIGNATURE");
    const bool required = require_env != nullptr && require_env[0] != '\0' &&
                          std::strcmp(require_env, "0") != 0;
    const bool has_signature = doc.is_object() &&
                               doc.contains("hmac_sha256") &&
                               doc.at("hmac_sha256").is_string();
    if (!has_signature) {
        if (required) {
            throw std::runtime_error(
                "unsigned contract rejected "
                "(SEMANTIC_LEASES_REQUIRE_SIGNATURE is set)");
        }
        return;
    }
    // Scaling S6: per-kid key resolution. Legacy docs (no kid
    // field) use the default env key. Unknown kid = fail closed
    // (rotation must provision the key before deploying docs).
    const std::string kid =
        doc.contains("kid") && doc.at("kid").is_string()
            ? doc.at("kid").get<std::string>()
            : "default";
    std::string resolved_key;
    if (kid == "default") {
        if (key_env && key_env[0] != '\0') resolved_key = key_env;
    } else {
        bool kid_ok = !kid.empty();
        for (char ch : kid)
            kid_ok &= (std::isalnum(static_cast<unsigned char>(ch)) ||
                       ch == '_' || ch == '-');
        if (kid_ok) {
            const std::string env_name =
                "SEMANTIC_LEASES_CONTRACT_KEY_" + kid;
            if (const char* k = std::getenv(env_name.c_str()))
                resolved_key = k;
        }
    }
    if (resolved_key.empty()) {
        throw std::runtime_error(
            "contract signature kid '" + kid +
            "' has no configured key (unknown kid)");
    }
    json raw = doc;
    const std::string presented =
        to_lower_ascii(raw.at("hmac_sha256").get<std::string>());
    raw.erase("hmac_sha256");
    const std::string expected =
        contract_hmac_sha256_hex(raw.dump(), resolved_key);
    if (expected != presented) {
        throw std::runtime_error("contract signature mismatch");
    }
}

SemanticRequirements load_requirements(const std::string& filename,
                                       int region_index) {
    std::ifstream file(filename);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Could not open requirements file: " + filename
        );
    }

    json data;
    file >> data;

    // Scaling S2 (ABI freeze): schemaVersion negotiation.
    // Absent = legacy v1 document shape (accepted). Version > 2
    // is from a newer toolchain: fail closed with a clear error
    // rather than misinterpreting unknown fields.
    if (data.contains("schemaVersion")) {
        const long long v = data.at("schemaVersion").get<long long>();
        if (v > 2) {
            throw std::runtime_error(
                "contract schemaVersion " + std::to_string(v) +
                " is newer than this runtime supports (2)");
        }
    }

    // Tier-3: fail closed on signed-contract problems (see
    // verify_contract_signature). Unsigned documents load normally
    // unless SEMANTIC_LEASES_REQUIRE_SIGNATURE=1.
    verify_contract_signature(data);

    const std::vector<SemanticRequirements> regions = parse_regions(data);
    if (regions.empty()) {
        throw std::runtime_error(
            "Contract contains no regions: " + filename);
    }
    if (region_index < 0 ||
        region_index >= static_cast<int>(regions.size())) {
        throw std::runtime_error(
            "Region index " + std::to_string(region_index) +
            " out of range (contract has " +
            std::to_string(regions.size()) + " region(s))");
    }
    return regions[static_cast<std::size_t>(region_index)];
}

bool verify_plan(const ExecutionPlan& plan, const Certificate& cert,
                 const SemanticRequirements& req, std::string& why) {
    if (plan.region_id != cert.region_id ||
        cert.region_id != req.region_id) {
        why = "plan region mismatch";
        return false;
    }
    if (plan.window_id != cert.window_id ||
        plan.window_begin != cert.window_begin ||
        plan.window_end != cert.window_end) {
        why = "plan window scope mismatch";
        return false;
    }
    if (!req.requirements_hash.empty() &&
        (plan.requirements_hash != req.requirements_hash ||
         cert.requirements_hash != req.requirements_hash)) {
        why = "plan contract hash mismatch";
        return false;
    }

    // Execution always requires proved bounds and a non-overlapping
    // index/output buffer pair; a Disproved alias is never safe.
    if (cert.bounds_status != EvidenceStatus::Proved) {
        why = "plan requires proved bounds";
        return false;
    }
    if (cert.alias_status == EvidenceStatus::Disproved) {
        why = "index and output buffers overlap";
        return false;
    }

    const Permission cert_permission = determine_permission(cert, req);
    if (cert_permission == Permission::None) {
        why = "certificate supports no permission";
        return false;
    }

    Permission mode_required = Permission::SequentialConventional;
    if (plan.mode == ScheduleMode::AtomicParallel ||
        plan.mode == ScheduleMode::NearMemoryStaged) {
        mode_required = Permission::AtomicReduction;
    }
    else if (plan.mode == ScheduleMode::ConflictFreeParallel) {
        mode_required = Permission::ConflictFreeParallel;
    }
    else if (plan.mode == ScheduleMode::WavefrontParallel) {
        mode_required = Permission::WavefrontParallel;
    }
    // Wavefront is incomparable with Atomic/Reproducible in the
    // true permission order; the total-order rank must not let an
    // Atomic certificate support a Wavefront plan (or vice versa).
    if ((plan.permission == Permission::WavefrontParallel ||
         cert_permission == Permission::WavefrontParallel) &&
        plan.permission != cert_permission) {
        why = "wavefront permission requires exact wavefront evidence";
        return false;
    }
    if (!permission_allows(plan.permission, mode_required)) {
        why = "plan permission below mode requirement";
        return false;
    }
    if (!permission_allows(cert_permission, plan.permission)) {
        why = "certificate does not support plan permission";
        return false;
    }

    const long long iters = cert.window_end - cert.window_begin;
    if (plan.mode == ScheduleMode::NearMemoryStaged) {
        if (plan.component_id != 1 ||
            !component_eligible(make_near_memory_component(), plan.permission,
                                iters, req)) {
            why = "near-memory component not eligible";
            return false;
        }
    }
    else if (plan.mode == ScheduleMode::ConflictFreeParallel ||
             plan.mode == ScheduleMode::AtomicParallel) {
        if (plan.component_id != 0 ||
            !component_eligible(make_cpu_component(), plan.permission, iters,
                                req)) {
            why = "CPU component not eligible";
            return false;
        }
    }
    else if (plan.component_id != -1 && plan.component_id != 0) {
        why = "sequential plan component mismatch";
        return false;
    }

    // Obligations apply per plan mode: distinctness is only required
    // for conflict-free execution; bounds and alias disjointness are
    // required for every executing plan.
    for (const std::string& token : req.plan_requirements) {
        const bool bounds = token == "indices_in_bounds";
        const bool distinct = token == "distinct_write_indices";
        const bool alias = token == "index_output_disjoint";
        if (!bounds && !distinct && !alias) {
            why = "unknown plan obligation: " + token;
            return false;
        }
        const bool needed =
            bounds || alias ||
            (distinct && plan.mode == ScheduleMode::ConflictFreeParallel);
        if (!needed) continue;
        if (bounds && cert.bounds_status != EvidenceStatus::Proved) {
            why = "obligation indices_in_bounds not proved";
            return false;
        }
        if (distinct && cert.distinct_status != EvidenceStatus::Proved) {
            why = "obligation distinct_write_indices not proved";
            return false;
        }
        if (alias && cert.alias_status != EvidenceStatus::Proved) {
            why = "obligation index_output_disjoint not proved";
            return false;
        }
    }

    why = "plan verified";
    return true;
}

// Scheduler: profitability only (minimum_parallel_iterations).
ScheduleDecision schedule_window(Permission permission,
                                 long long window_iterations,
                                 const SemanticRequirements& req) {
    if (permission == Permission::WavefrontParallel) {
        if (window_iterations >= req.minimum_parallel_iterations) {
            return {ScheduleMode::WavefrontParallel,
                    "Wavefront lease granted; profitability threshold met"};
        }
        return {ScheduleMode::Sequential,
                "Wavefront legal but below profitability threshold; sequential scheduled"};
    }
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
    data["metal_launch_overhead_ns"] = model.metal_launch_overhead_ns;
    data["metal_ns_per_iter"] = model.metal_ns_per_iter;
    data["metal_transfer_ns_per_byte"] = model.metal_transfer_ns_per_byte;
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
    // V7.0 Metal terms are optional: older fitted files predate them
    // and keep the calibrated header defaults.
    model.metal_launch_overhead_ns =
        data.contains("metal_launch_overhead_ns")
            ? data.at("metal_launch_overhead_ns").get<double>()
            : model.metal_launch_overhead_ns;
    model.metal_ns_per_iter =
        data.contains("metal_ns_per_iter")
            ? data.at("metal_ns_per_iter").get<double>()
            : model.metal_ns_per_iter;
    model.metal_transfer_ns_per_byte =
        data.contains("metal_transfer_ns_per_byte")
            ? data.at("metal_transfer_ns_per_byte").get<double>()
            : model.metal_transfer_ns_per_byte;
    return model;
}

// Per-iteration cost at the current work scale.
double per_iter_at_work_scale(double base_ns, const CostModel& model,
                              int work_scale) {
    return base_ns +
           model.work_ns_per_scale *
               static_cast<double>(work_scale - 1);
}

CostEstimates estimate_costs(const Certificate& cert,
                             const SemanticRequirements& req,
                             int threads,
                             const CostModel& model) {
    const long long iters = std::max<long long>(0, cert.window_end - cert.window_begin);
    const long long footprint = cert.distinct_destinations > 0
        ? cert.distinct_destinations : iters;
    const long long span = cert.destination_span;
    const bool dense = use_dense_staging(span, iters);

    CostEstimates est;
    est.dense_staging = dense;
    est.cpu_atomic_ms = estimate_cpu_parallel_ms(iters, threads,
                                                  req.work_scale, model);
    const double staging_ns_per_iter =
        per_iter_at_work_scale(model.staging_ns_per_iter, model, req.work_scale);
    est.near_memory_ms =
        (static_cast<double>(iters) *
             (dense ? staging_ns_per_iter
                    : staging_ns_per_iter *
                          model.hash_staging_ratio) +
         static_cast<double>(footprint) * model.merge_ns_per_dest) / 1e6;
    est.metal_ms = estimate_metal_ms(
        iters, accelerator_transfer_bytes(iters, span), req.work_scale, model);
    est.nvptx_ms = estimate_nvptx_ms(
        iters, accelerator_transfer_bytes(iters, span), req.work_scale, model);
    (void)req;
    return est;
}

// CPU parallel-for estimate for one batch/window. This is the exact
// formula estimate_costs has always used for cpu_atomic_ms, factored
// out so the executor's accelerator comparison cannot drift from it.
double estimate_cpu_parallel_ms(long long iterations, int threads,
                                int work_scale, const CostModel& model) {
    const double threads_d = threads > 0 ? static_cast<double>(threads) : 1.0;
    const double cpu_ns_per_iter =
        per_iter_at_work_scale(model.cpu_ns_per_iter, model, work_scale) *
        std::pow(threads_d, -model.thread_exponent);
    const double window_overhead_ns =
        model.window_overhead_ns +
        model.window_overhead_per_thread_ns * threads_d;
    const long long iters = std::max<long long>(0, iterations);
    return (static_cast<double>(iters) * cpu_ns_per_iter +
            window_overhead_ns) / 1e6;
}

long long accelerator_transfer_bytes(long long iterations,
                                     long long destination_span) {
    const long long iters = std::max<long long>(0, iterations);
    const long long span =
        destination_span > 0 ? destination_span : iters;
    return iters * 4 + span * 16;
}

// Metal mechanism estimate (V7.0): fixed launch cost + device time
// (scaled linearly with work_scale; calibrated at scale 1) + the
// index/output-span transfers. Atomics contention is deliberately
// not modelled: for integer-modular addition the result is exact
// regardless of order, so this is a profitability estimate only.
double estimate_metal_ms(long long iterations, long long transfer_bytes,
                         int work_scale, const CostModel& model) {
    const long long iters = std::max<long long>(0, iterations);
    const long long bytes = std::max<long long>(0, transfer_bytes);
    const double scale = work_scale > 0 ? static_cast<double>(work_scale) : 1.0;
    const double ns = model.metal_launch_overhead_ns +
                      static_cast<double>(iters) * model.metal_ns_per_iter *
                          scale +
                      static_cast<double>(bytes) *
                          model.metal_transfer_ns_per_byte;
    return ns / 1e6;
}
// NVPTX mechanism estimate: same shape as estimate_metal_ms with the
// NVPTX terms (driver launch + device time + transfers). Calibrated
// by --nvptx-sweep; like the Metal estimate this is profitability
// only and never changes legality or the scheduled mode.
double estimate_nvptx_ms(long long iterations, long long transfer_bytes,
                         int work_scale, const CostModel& model) {
    const long long iters = std::max<long long>(0, iterations);
    const long long bytes = std::max<long long>(0, transfer_bytes);
    const double scale = work_scale > 0 ? static_cast<double>(work_scale) : 1.0;
    const double ns = model.nvptx_launch_overhead_ns +
                      static_cast<double>(iters) * model.nvptx_ns_per_iter *
                          scale +
                      static_cast<double>(bytes) *
                          model.nvptx_transfer_ns_per_byte;
    return ns / 1e6;
}


bool near_memory_profitable(const Certificate& cert,
                            const SemanticRequirements& req,
                            int threads,
                            const CostModel& model,
                            CostEstimates* out_est) {
    const CostEstimates est = estimate_costs(cert, req, threads, model);
    if (out_est) *out_est = est;
    return est.near_memory_ms < req.near_memory_margin * est.cpu_atomic_ms;
}
