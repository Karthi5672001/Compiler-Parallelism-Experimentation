#include "semantic_leases.hpp"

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
    std::string out = "certv2";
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

std::string witness_digest(const std::vector<int>& index, long long begin,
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

    // V5.17 alias obligation: compare the actual index-buffer and
    // output-buffer byte ranges. This is region-level evidence (both
    // objects are known here) stamped on every window certificate.
    const std::size_t index_bytes = index.size() * sizeof(int);
    const std::size_t output_bytes = A.size() * sizeof(std::uint64_t);
    const bool disjoint = byte_ranges_disjoint(
        index.data(), index_bytes, A.data(), output_bytes);
    const std::string alias_id = alias_witness(
        index.data(), index_bytes, A.data(), output_bytes);
    for (Certificate& cert : certs) {
        cert.alias_status =
            disjoint ? EvidenceStatus::Proved : EvidenceStatus::Disproved;
        cert.alias_witness = alias_id;
        cert.certificate_bytes = measure_certificate_bytes(cert);
        if (static_cast<long long>(cert.certificate_bytes) >
            req.max_certificate_bytes) {
            cert.bounds_status = EvidenceStatus::Unknown;
            cert.distinct_status = EvidenceStatus::Unknown;
            cert.alias_status = EvidenceStatus::Unknown;
            cert.reason = "Certificate budget exhausted; properties unknown";
            cert.claims = {"evidence_incomplete"};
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
    const std::vector<int>& index,
    std::size_t array_size,
    const ObjectGenerations& current,
    std::string& why,
    const Data* output
) {
    if (cert.region_id != req.region_id) { why = "region mismatch"; return false; }
    if (!req.requirements_hash.empty() &&
        cert.requirements_hash != req.requirements_hash) {
        why = "contract hash mismatch (stale certificate)"; return false;
    }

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
    if (output != nullptr) {
        const std::size_t index_bytes = index.size() * sizeof(int);
        const std::size_t output_bytes = output->size() * sizeof(std::uint64_t);
        const bool disjoint = byte_ranges_disjoint(
            index.data(), index_bytes, output->data(), output_bytes);
        const EvidenceStatus expected =
            disjoint ? EvidenceStatus::Proved : EvidenceStatus::Disproved;
        if (cert.alias_status != expected) {
            why = "alias evidence mismatch"; return false;
        }
        if (cert.alias_witness != alias_witness(
                index.data(), index_bytes, output->data(), output_bytes)) {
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
