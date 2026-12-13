#include "semantic_leases.hpp"

#include <map>

#include <unordered_set>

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
    std::string out = "certv3";
    out += "|region=" + std::to_string(cert.region_id);
    out += "|window=" + std::to_string(cert.window_id);
    out += "|begin=" + std::to_string(cert.window_begin);
    out += "|end=" + std::to_string(cert.window_end);
    out += "|bounds=";
    out += evidence_status_name(cert.bounds_status);
    out += "|distinct=";
    out += evidence_status_name(cert.distinct_status);
    out += "|alias=";
    out += evidence_status_name(cert.alias_status);
    out += "|contract=" + cert.requirements_hash;
    out += "|aliasw=" + cert.alias_witness;
    out += "|witness=" + cert.witness_digest;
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
    out += "|coverage=";
    out += evidence_status_name(cert.coverage_status);
    out += ":" + std::to_string(cert.covered_elements);
    out += "|sect=";
    out += evidence_status_name(cert.sector_status);
    out += ":" + std::to_string(cert.covered_sectors);
    out += ":" + std::to_string(cert.total_sectors);
    out += "|dist=";
    out += evidence_status_name(cert.distance_status);
    out += ":" + std::to_string(cert.measured_min_distance);
    out += ":" + std::to_string(cert.level_count);
    out += ":" + std::to_string(cert.max_level_width);
    out += "|mem=" + cert.memory_summary;
    out += "|fp=" + std::to_string(cert.fp_certified ? 1 : 0);
    out += ":" + std::to_string(cert.fp_segments);
    out += ":" + std::to_string(cert.fp_promoted_iterations);
    {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", cert.fp_max_bound_abs);
        out += ":" + std::string(buf);
    }
    out += ":" + cert.fp_mode_summary;
    out += "|reason=" + cert.reason;
    return out;
}

std::size_t measure_certificate_bytes(const Certificate& cert) {
    return serialize_certificate(cert).size();
}

namespace {

std::uint64_t fnv_feed(std::uint64_t hash, const void* data,
                       std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

}  // namespace

std::string witness_digest(const int* index, long long begin,
                           long long end) {
    std::uint64_t hash = 1469598103934665603ULL;
    hash = fnv_feed(hash, "w1", 2);
    const std::uint64_t b = static_cast<std::uint64_t>(begin);
    const std::uint64_t e = static_cast<std::uint64_t>(end);
    hash = fnv_feed(hash, &b, sizeof(b));
    hash = fnv_feed(hash, &e, sizeof(e));
    for (long long i = begin; i < end; ++i) {
        const std::int32_t value =
            index[static_cast<std::size_t>(i)];
        hash = fnv_feed(hash, &value, sizeof(value));
    }
    return hex64(hash);
}

std::string alias_witness(const void* index_data, std::size_t index_bytes,
                          const void* output_data, std::size_t output_bytes) {
    std::uint64_t hash = 1469598103934665603ULL;
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(index_data);
    const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(output_data);
    hash = fnv_feed(hash, &a, sizeof(a));
    hash = fnv_feed(hash, &index_bytes, sizeof(index_bytes));
    hash = fnv_feed(hash, &b, sizeof(b));
    hash = fnv_feed(hash, &output_bytes, sizeof(output_bytes));
    return hex64(hash);
}

// Plan J Phase 2: per-object memory-class dispositions.
// Advisory classes are recorded verbatim (never verified).
// Exact classes are discharged from evidence already in the
// certificate: read_only_shared needs the alias proof plus the
// object being the index input; thread_private needs matching
// generations; producer_consumer is proved on the consumer
// window (pending on the producer). Anything else: disproved.
void attach_memory_dispositions(Certificate& cert,
                                const SemanticRequirements& req,
                                bool generations_match) {
    if (req.memory_classes.empty()) return;
    std::string summary;
    bool any_proved = false;
    for (const auto& claim : req.memory_classes) {
        std::string disp;
        const std::string& k = claim.klass;
        if (k == "streaming" || k == "persistent" ||
            k == "index_stream") {
            disp = "advisory";
        } else if (k == "read_only_shared") {
            const bool is_index_input =
                !req.inputs.empty() && req.inputs[0] == claim.object;
            disp = (is_index_input &&
                    cert.alias_status == EvidenceStatus::Proved)
                       ? "proved" : "disproved";
        } else if (k == "thread_private") {
            disp = generations_match ? "proved" : "disproved";
        } else if (k == "producer_consumer") {
            if (cert.window_id == claim.producer_window)
                disp = "pending";
            else if (cert.window_id == claim.consumer_window &&
                     claim.consumer_window > claim.producer_window)
                disp = "proved";
            else
                disp = "disproved";
        } else {
            disp = "disproved";
        }
        if (disp == "proved") any_proved = true;
        if (!summary.empty()) summary += ";";
        summary += claim.object + ":" + k + "=" + disp;
    }
    cert.memory_summary = summary;
    if (any_proved) {
        bool has = false;
        for (const auto& c : cert.claims)
            if (c == "memory_class_proved") has = true;
        if (!has) cert.claims.push_back("memory_class_proved");
    }
}

// Evaluate one window WITHOUT modifying A or calling work().
// Budget exhaustion yields Unknown, never Disproved.
Certificate evaluate_window(
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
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
    cert.requirements_hash = req.requirements_hash;
    cert.witness_digest = witness_digest(index, begin, end);
    // A static NoAlias proof needs no buffer inspection; otherwise the
    // obligation remains Unknown until evaluate_region checks the
    // actual index/output buffer ranges.
    cert.alias_status = req.index_output_alias == "proved_disjoint"
                            ? EvidenceStatus::Proved
                            : EvidenceStatus::Unknown;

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

    // Stage-15 sampled evidence: when a sampling budget is set and
    // the window exceeds it, distinctness is sampled at evenly
    // spaced iterations. A duplicate in the sample DISPROVES
    // (sound); a clean sample yields Unknown -- never Proved -- so
    // sampled windows can never receive conflict-free leases, only
    // the weaker atomic/sequential permissions. Bounds above are
    // still fully checked.
    bool sampled_handled = false;
    // Stage-15 static proof: affine index with nonzero scale is
    // injective, so distinctness is proved without inspection
    // (bounds above were still checked over every iteration).
    if (req.static_conflict_free && req.index_expr_scale != 0) {
        sampled_handled = true;
        cert.distinct_status = EvidenceStatus::Proved;
        cert.distinct_destinations = iterations;
        cert.reason = "All configured evidence established";
        cert.claims.push_back("distinct_write_indices_proved_static");
    }
    if (!sampled_handled && req.sampled_evidence_limit > 0 &&
        iterations > req.sampled_evidence_limit) {
        sampled_handled = true;
        const long long limit = req.sampled_evidence_limit;
        std::unordered_set<int> sampled;
        sampled.reserve(static_cast<std::size_t>(limit));
        bool sampled_duplicate = false;
        for (long long k = 0; k < limit; ++k) {
            const long long i =
                begin + (limit == 1
                             ? 0
                             : k * (iterations - 1) / (limit - 1));
            const int dest = index[static_cast<std::size_t>(i)];
            if (!sampled.insert(dest).second) {
                sampled_duplicate = true;
            }
        }
        cert.distinct_destinations =
            static_cast<long long>(sampled.size());
        if (sampled_duplicate) {
            cert.distinct_status = EvidenceStatus::Disproved;
            cert.reason = "Duplicate write indices found (sampled)";
            cert.claims.push_back("distinct_write_indices_disproved");
        } else {
            cert.distinct_status = EvidenceStatus::Unknown;
            cert.reason = "Sampled distinctness only (not a proof)";
            cert.claims.push_back("sampled_distinctness_no_duplicate");
        }
    }

    // Distinct-write evidence + footprint. V5.9b: O(n) bitmap over the
    // (already established) destination span instead of a sort; wide
    // spans keep the sort path. The validator deliberately uses a
    // different structure (open addressing).
    if (!sampled_handled) {
    const long long span = cert.destination_span;
    bool has_duplicate = false;

    const long long kSectorElems = 4;
    // P4: thread-local reuse avoids per-window allocation churn
    // (sectors buffer exceeds the malloc mmap threshold on wide
    // spans). assign() below still zeroes exactly the live range;
    // results are identical.
    static thread_local std::vector<unsigned char> sect_seen_tls;
    std::vector<unsigned char>& sect_seen = sect_seen_tls;
    if (span > 0)
        sect_seen.assign(static_cast<std::size_t>(
                             (span + kSectorElems - 1) / kSectorElems), 0);

    if (iterations > 0 && use_dense_staging(span, iterations) &&
        cert.destination_min >= 0) {

        static thread_local std::vector<unsigned char> seen_tls;
        seen_tls.assign(static_cast<std::size_t>(span), 0);
        std::vector<unsigned char>& seen = seen_tls;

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
                sect_seen[off / static_cast<std::size_t>(kSectorElems)] = 1;
            }
        }
    }
    else {
        std::vector<int> window_indices(
            index + static_cast<std::ptrdiff_t>(begin),
            index + static_cast<std::ptrdiff_t>(end));
        std::sort(window_indices.begin(), window_indices.end());
        has_duplicate =
            std::adjacent_find(window_indices.begin(), window_indices.end()) !=
            window_indices.end();
        cert.distinct_destinations = static_cast<long long>(
            std::unique(window_indices.begin(), window_indices.end()) -
            window_indices.begin());
        for (long long u = 0; u < cert.distinct_destinations; ++u) {
            const long long off =
                static_cast<long long>(window_indices[static_cast<std::size_t>(u)]) -
                cert.destination_min;
            if (off >= 0 && off < span)
                sect_seen[static_cast<std::size_t>(off / kSectorElems)] = 1;
        }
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
    // Plan N completion: sector coverage (4 elements/sector),
    // marked during the distinctness pass above (fused, S3).
    if (cert.destination_span > 0) {
        cert.total_sectors =
            (cert.destination_span + kSectorElems - 1) / kSectorElems;
        cert.covered_sectors = 0;
        for (unsigned char v : sect_seen) cert.covered_sectors += v;
        cert.sector_status =
            cert.covered_sectors == cert.total_sectors
                ? EvidenceStatus::Proved
                : EvidenceStatus::Disproved;
        cert.claims.push_back(cert.sector_status == EvidenceStatus::Proved
                                  ? "sector_coverage_proved"
                                  : "sector_coverage_disproved");
    }
    // Focus-6 substrate (Plan N): write coverage from the same
    // fully-inspected pass - no extra scan. Proved iff every
    // position of the span is written (distinct == span).
    if (cert.destination_span > 0) {
        cert.covered_elements = cert.distinct_destinations;
        if (cert.distinct_destinations == cert.destination_span) {
            cert.coverage_status = EvidenceStatus::Proved;
            cert.claims.push_back("write_coverage_proved");
        } else {
            cert.coverage_status = EvidenceStatus::Disproved;
            cert.claims.push_back("write_coverage_disproved");
        }
    }
    }  // if (!sampled_handled)

    attach_memory_dispositions(cert, req, true);
    cert.certificate_bytes = measure_certificate_bytes(cert);

    if (static_cast<long long>(cert.certificate_bytes) > req.max_certificate_bytes) {
        cert.bounds_status = EvidenceStatus::Unknown;
        cert.distinct_status = EvidenceStatus::Unknown;
        cert.coverage_status = EvidenceStatus::Unknown;
        cert.covered_elements = 0;
        cert.sector_status = EvidenceStatus::Unknown;
        cert.covered_sectors = 0;
        cert.total_sectors = 0;
        cert.memory_summary.clear();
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
    const int* index,
    std::size_t index_n,
    const uint64_t* A_data,
    std::size_t array_size,
    const ObjectGenerations& generations
) {
    const long long N = static_cast<long long>(index_n);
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
        certs[static_cast<std::size_t>(w)] =
            req.wavefront_requested
                ? evaluate_wavefront_window(req, index, index_n, array_size,
                                            static_cast<int>(w), s, e,
                                            generations)
                : evaluate_window(req, index, index_n, array_size,
                                  static_cast<int>(w), s, e, generations);
    }

    // V5.17 alias obligation: compare the actual index-buffer and
    // output-buffer byte ranges. This is region-level evidence (both
    // objects are known here) stamped on every window certificate.
    const std::size_t index_bytes = index_n * sizeof(int);
    const std::size_t output_bytes = array_size * sizeof(std::uint64_t);
    const bool disjoint = byte_ranges_disjoint(
        index, index_bytes, A_data, output_bytes);
    const std::string alias_id = alias_witness(
        index, index_bytes, A_data, output_bytes);
    for (Certificate& cert : certs) {
        cert.alias_status =
            disjoint ? EvidenceStatus::Proved : EvidenceStatus::Disproved;
        cert.alias_witness = alias_id;
        // Plan J: dispositions may depend on the alias proof just
        // stamped; recompute + re-measure before budget check.
        cert.memory_summary.clear();
        for (const auto& c : cert.claims)
            (void)c;
        attach_memory_dispositions(cert, req, true);
        cert.certificate_bytes = measure_certificate_bytes(cert);
        if (static_cast<long long>(cert.certificate_bytes) >
            req.max_certificate_bytes) {
            cert.bounds_status = EvidenceStatus::Unknown;
            cert.distinct_status = EvidenceStatus::Unknown;
            cert.alias_status = EvidenceStatus::Unknown;
            cert.reason = "Certificate budget exhausted; properties unknown";
            cert.claims = {"evidence_incomplete"};
            cert.memory_summary.clear();
            cert.certificate_bytes = measure_certificate_bytes(cert);
        }
    }

    return certs;
}

// Independent validator (V5.1): re-checks scope, generations,
// budgets, serialised size, AND independently re-derives the
// bounds/distinctness claims from the underlying input data.
// A forged certificate whose labels lie about the data is rejected.
bool validate_certificate(
    const Certificate& cert,
    const SemanticRequirements& req,
    const int* index,
    std::size_t index_n,
    std::size_t array_size,
    const ObjectGenerations& current,
    std::string& why,
    const uint64_t* output_data,
    std::size_t output_size
) {
    if (cert.region_id != req.region_id) { why = "region mismatch"; return false; }
    if (!req.requirements_hash.empty() &&
        cert.requirements_hash != req.requirements_hash) {
        why = "contract hash mismatch (stale certificate)"; return false;
    }

    // Window scope must be a valid slice of the actual input.
    const long long n = static_cast<long long>(index_n);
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

    // Digest-first: a stale or mutated certificate is rejected before
    // the full re-derivation below.
    if (cert.witness_digest !=
        witness_digest(index, cert.window_begin, cert.window_end)) {
        why = "witness digest mismatch (stale or tampered certificate)";
        return false;
    }

    if (cert.object_generations.size() != 2 ||
        cert.object_generations[0] != current.index_generation ||
        cert.object_generations[1] != current.data_generation) {
        why = "object generation mismatch (stale certificate)";
        return false;
    }

    // V5.17 alias obligation. A Disproved alias is never safe; when
    // the output buffer is available, re-derive the actual ranges.
    if (cert.alias_status == EvidenceStatus::Disproved) {
        why = "index and output buffers overlap"; return false;
    }
    if (output_data != nullptr) {
        const std::size_t index_bytes = index_n * sizeof(int);
        const std::size_t output_bytes = output_size * sizeof(std::uint64_t);
        const bool disjoint = byte_ranges_disjoint(
            index, index_bytes, output_data, output_bytes);
        const EvidenceStatus expected =
            disjoint ? EvidenceStatus::Proved : EvidenceStatus::Disproved;
        if (cert.alias_status != expected) {
            why = "alias evidence mismatch"; return false;
        }
        if (cert.alias_witness != alias_witness(
                index, index_bytes, output_data, output_bytes)) {
            why = "alias witness mismatch"; return false;
        }
        if (!disjoint) {
            why = "index and output buffers overlap"; return false;
        }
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

        const long long kSectorElemsV = 4;
        const long long actual_span_v = actual_max - actual_min + 1;
        // P4: the sector buffer is only read when a coverage
        // claim is enforced below (coverage_status != Unknown);
        // skip its allocation/marking otherwise. Thread-local
        // reuse avoids per-window allocation churn when active.
        static thread_local std::vector<unsigned char> sect_seen_tls_v;
        const bool sector_active =
            cert.coverage_status != EvidenceStatus::Unknown;
        if (sector_active)
            sect_seen_tls_v.assign(
                static_cast<std::size_t>(
                    (actual_span_v + kSectorElemsV - 1) / kSectorElemsV),
                0);
        std::vector<unsigned char>& sect_seen_v = sect_seen_tls_v;
        for (long long i = cert.window_begin; i < cert.window_end; ++i) {
            const int destination =
                index[static_cast<std::size_t>(i)];
            if (table.insert(destination)) {
                ++actual_destinations;
                const long long off =
                    static_cast<long long>(destination) - actual_min;
                if (sector_active && off >= 0 && off < actual_span_v)
                    sect_seen_v[static_cast<std::size_t>(off / kSectorElemsV)] = 1;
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
        // Focus-6 substrate (Plan N): independent coverage
        // re-derivation from the same open-addressing pass.
        // Only enforced when a coverage claim is made (status
        // != Unknown): sampled/static paths legitimately leave
        // coverage Unknown. Forging *down* to Unknown loses a
        // capability only (fail-safe); forging up is caught.
        if (cert.coverage_status != EvidenceStatus::Unknown) {
            const long long actual_span = actual_max - actual_min + 1;
            const EvidenceStatus expected_cov =
                iters == 0 || actual_span <= 0
                    ? EvidenceStatus::Unknown
                    : (actual_destinations == actual_span
                           ? EvidenceStatus::Proved
                           : EvidenceStatus::Disproved);
            if (cert.coverage_status != expected_cov ||
                cert.covered_elements != actual_destinations) {
                why = "coverage mismatch";
                return false;
            }
            bool has_cov_proved = false;
            for (const auto& c : cert.claims)
                if (c == "write_coverage_proved") has_cov_proved = true;
            if (expected_cov == EvidenceStatus::Proved && !has_cov_proved) {
                why = "proved coverage without claim";
                return false;
            }
            if (expected_cov != EvidenceStatus::Proved && has_cov_proved) {
                why = "coverage claim without proof";
                return false;
            }
            // Sector re-derivation (marked during the table pass).
            {
                const long long exp_total =
                    static_cast<long long>(sect_seen_v.size());
                long long exp_cov = 0;
                for (unsigned char v : sect_seen_v) exp_cov += v;
                const EvidenceStatus exp_sect =
                    exp_cov == exp_total && exp_total > 0
                        ? EvidenceStatus::Proved
                        : EvidenceStatus::Disproved;
                if (cert.sector_status != exp_sect ||
                    cert.covered_sectors != exp_cov ||
                    cert.total_sectors != exp_total) {
                    why = "sector coverage mismatch";
                    return false;
                }
            }
        }
    }

    // Plan D: FP certificate internal consistency (deep check is
    // validate_fp_certification in the executor preflight).
    {
        bool has_fp_claim = false;
        for (const auto& c : cert.claims)
            if (c == "fp_error_bound_certified") has_fp_claim = true;
        if (cert.fp_certified != has_fp_claim) {
            why = "FP certification claim mismatch";
            return false;
        }
        if (cert.fp_certified) {
            long long total = 0;
            std::size_t pos = 0;
            const std::string& sum = cert.fp_mode_summary;
            while (pos < sum.size()) {
                const std::size_t comma = sum.find(',', pos);
                const std::string tok = sum.substr(
                    pos, comma == std::string::npos
                             ? std::string::npos
                             : comma - pos);
                const std::size_t eq = tok.find('=');
                if (eq == std::string::npos) {
                    why = "malformed FP mode summary";
                    return false;
                }
                total += std::stoll(tok.substr(eq + 1));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (total != cert.fp_segments) {
                why = "FP mode summary does not sum to segment count";
                return false;
            }
            if (cert.fp_promoted_iterations < 0 ||
                cert.fp_promoted_iterations > iters) {
                why = "FP promoted iterations out of range";
                return false;
            }
        }
    }

    // Plan B: independent distance re-derivation (bitmap-per-level,
    // deliberately unlike the evaluator's sort-based check).
    if (cert.distance_status != EvidenceStatus::Unknown) {
        if (!req.wavefront_requested) {
            why = "distance claim without wavefront request";
            return false;
        }
        const long long eff_w =
            wavefront_effective_width(req, array_size);
        const auto levels = wavefront_partition(
            cert.window_begin, cert.window_end, eff_w,
            req.wavefront_min_distance);
        const long long span = cert.destination_span;
        bool level_distinct = true;
        long long max_w = 0;
        std::vector<unsigned char> seen;
        for (const auto& lvl : levels) {
            max_w = std::max(max_w, static_cast<long long>(lvl.size()));
            if (span > 0) {
                seen.assign(static_cast<std::size_t>(span), 0);
                for (long long i : lvl) {
                    const long long off =
                        static_cast<long long>(
                            index[static_cast<std::size_t>(i)]) -
                        cert.destination_min;
                    if (off < 0 || off >= span ||
                        seen[static_cast<std::size_t>(off)]) {
                        level_distinct = false;
                    } else {
                        seen[static_cast<std::size_t>(off)] = 1;
                    }
                }
            }
        }
        const long long exp_levels =
            static_cast<long long>(levels.size());
        long long exp_min_dist = 1;
        if (eff_w == 0) {
            // Recompute the measured minimum gap independently.
            std::unordered_map<int, long long> last;
            long long best = cert.window_end - cert.window_begin;
            for (long long i = cert.window_begin; i < cert.window_end; ++i) {
                const int d = index[static_cast<std::size_t>(i)];
                auto it = last.find(d);
                if (it != last.end()) best = std::min(best, i - it->second);
                last[d] = i;
            }
            exp_min_dist = best;
            if (best < std::max(1LL, req.wavefront_min_distance))
                level_distinct = false;  // reuse flag: claim unmet
        }
        const EvidenceStatus expected =
            (level_distinct && cert.level_count == exp_levels)
                ? EvidenceStatus::Proved
                : EvidenceStatus::Disproved;
        if (cert.distance_status != expected ||
            cert.level_count != exp_levels ||
            cert.max_level_width != max_w ||
            cert.measured_min_distance != exp_min_dist) {
            why = "distance evidence mismatch";
            return false;
        }
        bool has_dw_claim = false;
        for (const auto& c : cert.claims)
            if (c == "wavefront_distance_proved") has_dw_claim = true;
        if ((expected == EvidenceStatus::Proved) != has_dw_claim) {
            why = "wavefront claim mismatch";
            return false;
        }
    }

    // Plan J Phase 2: memory-class dispositions recomputed from
    // cert fields (alias status, generations, window id).
    if (!req.memory_classes.empty()) {
        Certificate probe = cert;
        probe.memory_summary.clear();
        probe.claims.clear();
        const bool gens_match =
            cert.object_generations.size() == 2 &&
            cert.object_generations[0] == current.index_generation &&
            cert.object_generations[1] == current.data_generation;
        attach_memory_dispositions(probe, req, gens_match);
        if (probe.memory_summary != cert.memory_summary) {
            why = "memory class disposition mismatch";
            return false;
        }
        const bool has_claim =
            std::find(cert.claims.begin(), cert.claims.end(),
                      "memory_class_proved") != cert.claims.end();
        const bool any_proved =
            cert.memory_summary.find("=proved") != std::string::npos;
        if (has_claim != any_proved) {
            why = "memory class claim mismatch";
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
    // Stage-15: overwrite has no atomic/staged semantics; saturating
    // and sub-64-bit widths are not weak-update safe on the atomic
    // path (per-update mask/clamp cannot compose atomically), so
    // duplicates fall back to sequential. Conflict-free was already
    // handled above and remains available to all of these.
    if (req.reduction_op == SemanticRequirements::ReductionOp::Overwrite ||
        req.saturating || req.value_width_bits < 64) {
        return Permission::SequentialConventional;
    }
    // Plan B: distance-verified wavefront. Placed after the
    // required/overwrite guards; strict-FP (1,1)-wavefront is
    // per-cell sequential-equivalent (THEORY_B_D B.4), and the
    // blocked 1-D form is chunk-independent by the distance
    // claim, so neither needs the strict downgrade below.
    if (req.wavefront_requested &&
        cert.distance_status == EvidenceStatus::Proved) {
        return Permission::WavefrontParallel;
    }
    // V5.13 numerical semantics: strict floating-point reduction
    // forbids reassociation, so atomic/staged updates to a duplicate
    // destination are not legal. Integer-modular addition is
    // associative/commutative and remains atomic-safe.
    if (req.numerical_mode == "strict" &&
        req.reduction_semantics !=
            SemanticRequirements::ReductionSemantics::IntegerModularAddition) {
        return Permission::SequentialConventional;
    }
    return Permission::AtomicReduction;
}

// Plan B Phase 1: wavefront level arithmetic + evidence.
long long wavefront_effective_width(const SemanticRequirements& req,
                                      std::size_t array_size) {
    if (req.wavefront_width > 0) return req.wavefront_width;
    if (req.wavefront_dynamic_width) {
        const long long w = static_cast<long long>(std::sqrt(
            static_cast<double>(array_size)));
        if (w > 0 && w * w == static_cast<long long>(array_size)) return w;
    }
    return 0;
}

long long wavefront_level_of(long long global_i, long long width,
                             long long min_distance) {
    if (width > 0) return global_i / width + global_i % width;
    const long long d = std::max(1LL, min_distance);
    return global_i / d;
}

std::vector<std::vector<long long>> wavefront_partition(
    long long begin, long long end, long long width,
    long long min_distance) {
    std::map<long long, std::vector<long long>> by_level;
    std::vector<long long> order;
    for (long long i = begin; i < end; ++i) {
        const long long lvl = wavefront_level_of(i, width, min_distance);
        auto it = by_level.find(lvl);
        if (it == by_level.end()) {
            order.push_back(lvl);
            by_level.emplace(lvl, std::vector<long long>{i});
        } else {
            it->second.push_back(i);
        }
    }
    std::sort(order.begin(), order.end());
    std::vector<std::vector<long long>> out;
    out.reserve(order.size());
    for (long long lvl : order) out.push_back(std::move(by_level[lvl]));
    return out;
}

Certificate evaluate_wavefront_window(
    const SemanticRequirements& req, const int* index,
    std::size_t index_n,
    std::size_t array_size, int window_id, long long begin, long long end,
    const ObjectGenerations& generations) {
    Certificate cert = evaluate_window(req, index, index_n, array_size, window_id,
                                       begin, end, generations);
    if (!req.wavefront_requested ||
        cert.bounds_status != EvidenceStatus::Proved) {
        return cert;  // distance Unknown (default serialisation)
    }
    const long long eff_width =
        wavefront_effective_width(req, array_size);
    const auto levels = wavefront_partition(
        begin, end, eff_width, req.wavefront_min_distance);
    cert.level_count = static_cast<long long>(levels.size());
    cert.max_level_width = 0;
    for (const auto& lvl : levels)
        cert.max_level_width =
            std::max(cert.max_level_width,
                     static_cast<long long>(lvl.size()));

    bool ok = true;
    // Intra-level distinctness via sort (validator uses bitmaps).
    std::vector<std::pair<long long, int>> lvl_dest;
    lvl_dest.reserve(static_cast<std::size_t>(end - begin));
    for (std::size_t li = 0; li < levels.size(); ++li)
        for (long long i : levels[li])
            lvl_dest.emplace_back(static_cast<long long>(li),
                                  index[static_cast<std::size_t>(i)]);
    std::sort(lvl_dest.begin(), lvl_dest.end());
    for (std::size_t k = 1; k < lvl_dest.size(); ++k) {
        if (lvl_dest[k] == lvl_dest[k - 1]) { ok = false; break; }
    }
    long long measured_min = -1;
    if (eff_width > 0) {
        measured_min = 1;
        // Level arithmetic: east (+1 col) and north (+width) steps
        // must strictly increase the level.
        const long long W = eff_width;
        for (long long i = begin; i < end && ok; ++i) {
            if (i % W != W - 1 && i + 1 < end) {
                if (wavefront_level_of(i + 1, W, 0) <=
                    wavefront_level_of(i, W, 0)) ok = false;
            }
            if (i + W < end) {
                if (wavefront_level_of(i + W, W, 0) <=
                    wavefront_level_of(i, W, 0)) ok = false;
            }
        }
    } else {
        // 1-D blocked: measured minimum gap between successive
        // writes to the same destination.
        std::unordered_map<int, long long> last;
        long long best = end - begin;
        for (long long i = begin; i < end; ++i) {
            const int d = index[static_cast<std::size_t>(i)];
            auto it = last.find(d);
            if (it != last.end())
                best = std::min(best, i - it->second);
            last[d] = i;
        }
        measured_min = best;
        if (best < std::max(1LL, req.wavefront_min_distance)) ok = false;
    }
    cert.measured_min_distance = measured_min;
    cert.distance_status =
        ok ? EvidenceStatus::Proved : EvidenceStatus::Disproved;
    cert.claims.push_back(ok ? "wavefront_distance_proved"
                             : "wavefront_distance_disproved");
    cert.certificate_bytes = measure_certificate_bytes(cert);
    if (static_cast<long long>(cert.certificate_bytes) >
        req.max_certificate_bytes) {
        // Drop only the distance claim (bounds/distinct stand).
        cert.distance_status = EvidenceStatus::Unknown;
        cert.claims.erase(
            std::remove_if(cert.claims.begin(), cert.claims.end(),
                           [](const std::string& c) {
                               return c.rfind("wavefront_", 0) == 0;
                           }),
            cert.claims.end());
        cert.certificate_bytes = measure_certificate_bytes(cert);
    }
    return cert;
}
