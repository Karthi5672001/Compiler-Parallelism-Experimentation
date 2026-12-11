// Shared contract fixture for the focused runtime tests.
#pragma once

#include "semantic_leases.hpp"

namespace stage_test {

inline json make_entry(int region_id, const std::string& hash,
                       long long scale = 1, long long offset = 0) {
    const std::string form =
        std::to_string(scale) + "*iv" +
        (offset >= 0 ? "+" : "") + std::to_string(offset);

    json region;
    region["kind"] = "indirect_update";
    region["function"] = "kernel";
    region["inputs"] = json::array({"idx", "A"});
    region["outputs"] = json::array({"A"});
    region["trip_count"] = 4;
    region["index_expression"] = {
        {"kind", "affine"},
        {"iv", "iv"},
        {"form", form},
        {"scale", scale},
        {"offset", offset},
    };

    json memory;
    memory["bounds"] = "required";
    memory["access_mode"] = "read_write";
    memory["index_output_alias"] = "required";

    json overflow;
    overflow["no_signed_wrap"] = false;
    overflow["no_unsigned_wrap"] = false;

    json dependence;
    dependence["conflict_free"] = "preferred";
    dependence["reduction"] = "addition";
    dependence["semantics"] = "integer_modular";
    dependence["overflow"] = overflow;

    json requirements;
    requirements["memory"] = memory;
    requirements["dependence"] = dependence;
    requirements["numerical"] = {{"mode", "strict"}};
    requirements["effects"] = {{"unknown_calls", false}};

    json entry;
    entry["region_id"] = region_id;
    entry["requirements_hash"] = hash;
    entry["region"] = region;
    entry["requirements"] = requirements;
    entry["semantic_requirements"] = json::array(
        {"preserve_integer_modular_addition",
         "preserve_observable_memory_behaviour"});
    entry["plan_requirements"] = json::array(
        {"indices_in_bounds", "distinct_write_indices",
         "index_output_disjoint"});
    entry["evidence"] = {
        {"window_size", 4},
        {"max_inspected_elements", 4096},
        {"max_certificate_bytes", 4096},
    };
    entry["scheduling_policy"] = {
        {"minimum_parallel_iterations", 0},
        {"fallback", "sequential"},
    };
    return entry;
}

}  // namespace stage_test
