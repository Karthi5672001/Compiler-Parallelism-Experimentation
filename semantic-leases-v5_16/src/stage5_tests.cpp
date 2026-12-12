// V5.17 Stage 5 focused runtime tests.
//
// These complement the adversarial/fuzz suites by pinning the new
// contract-side guarantees: region parsing and selection, fail-closed
// obligation tokens, digest-first certificate validation, alias
// evidence, explicit plan verification, lease binding/one-shot
// semantics, and hash-aware region caching.

#include "semantic_leases.hpp"
#include "test_contract.hpp"

#include <cstdio>

namespace {

using stage_test::make_entry;

int failures = 0;

void check(bool condition, const std::string& label) {
    std::cout << (condition ? "PASS: " : "FAIL: ") << label << "\n";
    if (!condition) ++failures;
}

void test_region_parsing() {
    const std::string h1 = "1111111111111111";
    const std::string h2 = "2222222222222222";

    json document;
    document["schemaVersion"] = 2;
    document["producer"] = "llvm";
    document["regions"] = json::array(
        {make_entry(1, h1, 1, 0), make_entry(2, h2, 3, -2)});

    const std::vector<SemanticRequirements> regions = parse_regions(document);
    check(regions.size() == 2, "parse_regions returns every region");
    check(regions[0].requirements_hash == h1 &&
              regions[1].requirements_hash == h2,
          "region hashes preserved in order");
    check(regions[1].index_expr_kind == "affine" &&
              regions[1].index_expr_form == "3*iv-2",
          "canonical index form parsed");

    const std::string path = "stage5_tmp_contract.json";
    {
        std::ofstream out(path);
        out << document.dump(2) << "\n";
    }
    check(load_requirements(path, 1).region_id == 2,
          "load_requirements selects --region 1 (second region)");
    bool range_rejected = false;
    try {
        (void)load_requirements(path, 2);
    } catch (const std::exception&) {
        range_rejected = true;
    }
    check(range_rejected, "out-of-range region selection rejected");
    std::remove(path.c_str());

    // Fail-closed obligation and shape checks.
    json bad_token = make_entry(1, h1);
    bad_token["plan_requirements"].push_back("made_up_obligation");
    bool token_rejected = false;
    try {
        (void)parse_requirements(bad_token);
    } catch (const std::exception&) {
        token_rejected = true;
    }
    check(token_rejected, "unknown plan obligation rejected");

    json bad_form = make_entry(1, h1);
    bad_form["region"]["index_expression"]["form"] = "2*iv+0";
    bool form_rejected = false;
    try {
        (void)parse_requirements(bad_form);
    } catch (const std::exception&) {
        form_rejected = true;
    }
    check(form_rejected, "inconsistent index form rejected");

    json legacy_alias = make_entry(1, h1);
    legacy_alias["requirements"]["memory"].erase("index_output_alias");
    check(parse_requirements(legacy_alias).index_output_alias == "required",
          "missing alias policy defaults to runtime obligation");
}

void test_digest_and_alias() {
    const std::string hash = "abcdef0123456789";
    SemanticRequirements req = parse_requirements(make_entry(1, hash));
    const ObjectGenerations generations{1, 1};
    Data output(4, 0);

    std::vector<int> index = {0, 1, 2, 3};
    const std::vector<Certificate> certs =
        evaluate_region(req, index, output, generations);
    check(certs.size() == 1, "evaluate_region produced one window");
    check(certs[0].requirements_hash == hash,
          "certificate carries the contract hash");
    check(certs[0].alias_status == EvidenceStatus::Proved,
          "distinct buffers discharge the alias obligation");

    std::string why;
    check(validate_certificate(certs[0], req, index, 4, generations, why,
                               &output),
          "valid certificate accepted");

    index[2] = 1;  // stale certificate: witness digest no longer matches
    const bool digest_rejected = !validate_certificate(
        certs[0], req, index, 4, generations, why, &output);
    check(digest_rejected && why.find("digest") != std::string::npos,
          "mutated index rejected digest-first");

    char buffer[16] = {};
    check(!byte_ranges_disjoint(buffer, 8, buffer + 4, 8),
          "overlapping byte ranges detected");
    check(byte_ranges_disjoint(buffer, 4, buffer + 4, 4),
          "adjacent byte ranges are disjoint");
}

void test_plan_verification() {
    const std::string hash = "0123456789abcdef";
    SemanticRequirements req = parse_requirements(make_entry(1, hash));
    const ObjectGenerations generations{1, 1};
    const std::vector<int> index = {0, 1, 2, 3};
    Data output(4, 0);
    std::string why;

    // A bare window certificate has no region-level alias evidence.
    Certificate raw = evaluate_window(req, index, 4, 0, 0, 4, generations);

    ExecutionPlan atomic;
    atomic.region_id = raw.region_id;
    atomic.window_id = raw.window_id;
    atomic.window_begin = raw.window_begin;
    atomic.window_end = raw.window_end;
    atomic.mode = ScheduleMode::AtomicParallel;
    atomic.component_id = 0;
    atomic.permission = Permission::AtomicReduction;
    atomic.requirements_hash = hash;

    check(!verify_plan(atomic, raw, req, why) &&
              why.find("index_output_disjoint") != std::string::npos,
          "plan rejected without alias evidence");

    Certificate bound = raw;
    bound.alias_status = EvidenceStatus::Proved;
    check(verify_plan(atomic, bound, req, why),
          "atomic plan verified once obligations are discharged");

    ExecutionPlan wrong_hash = atomic;
    wrong_hash.requirements_hash = "ffffffffffffffff";
    check(!verify_plan(wrong_hash, bound, req, why),
          "plan with wrong contract hash rejected");

    Certificate wrong_cert_hash = bound;
    wrong_cert_hash.requirements_hash = "ffffffffffffffff";
    check(!verify_plan(atomic, wrong_cert_hash, req, why),
          "certificate with wrong contract hash rejected");

    Certificate no_alias = bound;
    no_alias.alias_status = EvidenceStatus::Disproved;
    check(!verify_plan(atomic, no_alias, req, why),
          "plan rejected when buffers actually overlap");
}

void test_lease_binding() {
    const std::string hash = "fedcba9876543210";
    const std::string other = "0000000000000000";
    SemanticRequirements req = parse_requirements(make_entry(1, hash));
    const ObjectGenerations generations{1, 1};
    const std::vector<int> index = {0, 1, 2, 3};
    Data output(4, 0);

    Certificate cert = evaluate_window(req, index, 4, 0, 0, 4, generations);
    cert.alias_status = EvidenceStatus::Proved;
    const Component cpu = make_cpu_component();

    LeaseManager manager;
    check(manager.issue(cert, cpu, Permission::AtomicReduction, generations,
                        req, LeaseScope::Window, LeaseCompute,
                        ScheduleMode::AtomicParallel),
          "lease issued against a verified certificate");
    check(manager.is_usable(1, 0, 0, generations, LeaseCompute, hash),
          "lease usable with the matching contract hash");
    check(!manager.is_usable(1, 0, 0, generations, LeaseCompute, other),
          "lease rejected for a different contract hash");

    check(manager.consume(1, 0, 0, generations, LeaseCompute, hash),
          "window lease consumed once");
    check(!manager.is_usable(1, 0, 0, generations, LeaseCompute, hash),
          "consumed lease is not usable");
    check(!manager.consume(1, 0, 0, generations, LeaseCompute, hash),
          "double consumption rejected");
    const Lease* lease = manager.find(1, 0, 0);
    check(lease != nullptr && lease->consumed,
          "consumed flag recorded on the lease");

    LeaseManager timed;
    check(timed.issue(cert, cpu, Permission::AtomicReduction, generations,
                      req, LeaseScope::Window, LeaseCompute,
                      ScheduleMode::AtomicParallel, /*deadline_ms=*/0),
          "lease with deadline issued");
    const Lease* timed_lease = timed.find(1, 0, 0);
    check(timed_lease != nullptr && timed_lease->has_deadline,
          "deadline recorded on the lease");
    while (timed_lease != nullptr && Clock::now() <= timed_lease->deadline) {
        // Wait out the zero-millisecond deadline (bounded by the clock
        // resolution; no sleeping primitives are used).
    }
    check(!timed.is_usable(1, 0, 0, generations, LeaseCompute, hash),
          "lease past its deadline rejected");
}

void test_cache_binding() {
    const std::string hash = "0011223344556677";
    SemanticRequirements req = parse_requirements(make_entry(1, hash));
    const ObjectGenerations generations{1, 1};
    const std::vector<int> index = {0, 1, 2, 3};
    Data output(4, 0);
    const CostModel model;

    RegionCache cache;
    V5RunResult first = run_v5_pipeline_cached(
        req, index, output, generations, cache, model);
    check(!first.rejected_region && cache.misses == 1,
          "first run misses the region cache");

    V5RunResult second = run_v5_pipeline_cached(
        req, index, output, generations, cache, model);
    check(cache.hits == 1, "same contract hash hits the region cache");
    check(second.permissions.size() == first.permissions.size() &&
              second.near_memory_eligible_windows ==
                  first.near_memory_eligible_windows,
          "cache hit restores permissions and eligibility counts");

    // A cache hit must be executable: leases are re-issued fresh.
    {
        Data cached_output(4, 0);
        bool started = false;
        execute_region_v5(req, index, cached_output, second.certs,
                          second.schedules, second.leases, generations,
                          started, nullptr, nullptr, true, nullptr);
        Data expected(4, 0);
        run_sequential(index, expected, req.work_scale);
        check(started && cached_output == expected,
              "cached pipeline result executes correctly (leases reissued)");
    }

    SemanticRequirements other = req;
    other.requirements_hash = "8899aabbccddeeff";
    V5RunResult third = run_v5_pipeline_cached(
        other, index, output, generations, cache, model);
    (void)third;
    check(cache.misses == 2, "different contract hash misses the cache");
}

void test_signed_contracts() {
    // Known HMAC-SHA256 test vector.
    check(contract_hmac_sha256_hex(
              "The quick brown fox jumps over the lazy dog", "key") ==
              "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8",
          "HMAC-SHA256 matches the known test vector");

    json doc;
    doc["schemaVersion"] = 2;
    doc["producer"] = "test";
    doc["window"] = 4096;
    const json signed_doc = sign_contract_document(doc, "test-key");
    check(signed_doc.contains("hmac_sha256"),
          "signing adds the hmac_sha256 field");

#if defined(__APPLE__) || defined(__linux__)
    const char* saved_key_ptr = std::getenv("SEMANTIC_LEASES_CONTRACT_KEY");
    const char* saved_require_ptr =
        std::getenv("SEMANTIC_LEASES_REQUIRE_SIGNATURE");
    const bool had_key = saved_key_ptr != nullptr;
    const bool had_require = saved_require_ptr != nullptr;
    const std::string saved_key = had_key ? saved_key_ptr : "";
    const std::string saved_require = had_require ? saved_require_ptr : "";
    setenv("SEMANTIC_LEASES_CONTRACT_KEY", "test-key", 1);
    unsetenv("SEMANTIC_LEASES_REQUIRE_SIGNATURE");

    bool ok = true;
    try {
        verify_contract_signature(signed_doc);
    } catch (...) {
        ok = false;
    }
    check(ok, "valid signature verifies");

    json tampered = signed_doc;
    tampered["window"] = 8192;
    bool rejected = false;
    try {
        verify_contract_signature(tampered);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "tampered signed contract is rejected");

    setenv("SEMANTIC_LEASES_REQUIRE_SIGNATURE", "1", 1);
    bool unsigned_rejected = false;
    try {
        verify_contract_signature(doc);
    } catch (const std::exception&) {
        unsigned_rejected = true;
    }
    check(unsigned_rejected,
          "unsigned contract rejected when signature required");

    if (had_key) {
        setenv("SEMANTIC_LEASES_CONTRACT_KEY", saved_key.c_str(), 1);
    } else {
        unsetenv("SEMANTIC_LEASES_CONTRACT_KEY");
    }
    if (had_require) {
        setenv("SEMANTIC_LEASES_REQUIRE_SIGNATURE", saved_require.c_str(), 1);
    } else {
        unsetenv("SEMANTIC_LEASES_REQUIRE_SIGNATURE");
    }
    // Scaling S6 rotation: kid-scoped keys; unknown kid fails.
    {
        setenv("SEMANTIC_LEASES_CONTRACT_KID", "2026a", 1);
        const json rot_doc = sign_contract_document(doc, "rot-key");
        check(rot_doc.value("kid", "") == "2026a",
              "signing stamps kid from env");
        setenv("SEMANTIC_LEASES_CONTRACT_KEY_2026a", "rot-key", 1);
        bool rot_ok = true;
        try { verify_contract_signature(rot_doc); } catch (...) { rot_ok = false; }
        check(rot_ok, "rotated kid signature verifies");
        unsetenv("SEMANTIC_LEASES_CONTRACT_KEY_2026a");
        bool unknown_kid = false;
        try { verify_contract_signature(rot_doc); }
        catch (const std::exception&) { unknown_kid = true; }
        check(unknown_kid, "unknown kid fails closed");
        unsetenv("SEMANTIC_LEASES_CONTRACT_KID");
    }

    if (!had_key) {
        bool no_key_rejected = false;
        try {
            verify_contract_signature(signed_doc);
        } catch (const std::exception&) {
            no_key_rejected = true;
        }
        check(no_key_rejected,
              "signed contract without a configured key fails closed");
    }
#endif
}

void test_sampled_evidence() {
    SemanticRequirements req =
        parse_requirements(make_entry(1, "0011223344556677"));
    req.window_size = 8192;
    req.max_inspected_elements = 8192;
    req.max_certificate_bytes = 1 << 20;
    const ObjectGenerations generations{1, 1};
    std::vector<int> identity(8192);
    for (int i = 0; i < 8192; ++i) identity[static_cast<std::size_t>(i)] = i;

    req.sampled_evidence_limit = 0;
    Certificate full = evaluate_window(req, identity, 8192, 0, 0, 8192,
                                       generations);
    check(full.distinct_status == EvidenceStatus::Proved,
          "full evidence proves distinctness");

    req.sampled_evidence_limit = 64;
    Certificate sampled = evaluate_window(req, identity, 8192, 0, 0, 8192,
                                          generations);
    check(sampled.distinct_status == EvidenceStatus::Unknown &&
              sampled.bounds_status == EvidenceStatus::Proved,
          "sampled clean window is Unknown (never proved from a sample)");

    std::vector<int> dup_at_end = identity;
    dup_at_end[8191] = dup_at_end[0];
    Certificate sampled_dup =
        evaluate_window(req, dup_at_end, 8192, 0, 0, 8192, generations);
    check(sampled_dup.distinct_status == EvidenceStatus::Disproved,
          "duplicate inside the sample disproves distinctness");

    // Static affine proof takes precedence over sampling: with a
    // scale-2 destination stream the sampled limit is bypassed and
    // distinctness is proved (bounds still fully checked).
    req.static_conflict_free = true;
    req.index_expr_scale = 2;
    std::vector<int> affine(8192);
    for (int i = 0; i < 8192; ++i) affine[static_cast<std::size_t>(i)] = 2 * i;
    Certificate stat = evaluate_window(req, affine, 16384, 0, 0, 8192,
                                       generations);
    check(stat.distinct_status == EvidenceStatus::Proved &&
              stat.distinct_destinations == 8192,
          "static affine proof establishes distinctness without sampling");
}

}  // namespace

// Plan J Phase 1: memory_classes parsing (advisory gate before
// any verification semantics land in Phase 2).
void test_memory_classes_parsing() {
    json doc = make_entry(1, "8899aabbccddeeff");
    doc["requirements"]["memory"]["memory_classes"] = json::array({
        {{"object", "idx"}, {"class", "index_stream"}},
        {{"object", "A"}, {"class", "streaming"}},
    });
    const SemanticRequirements req = parse_requirements(doc);
    check(req.memory_classes.size() == 2 &&
              req.memory_classes[0].klass == "index_stream" &&
              req.memory_classes[1].object == "A",
          "memory_classes parse into req fields");

    auto rejects = [&](json d, const char* label) {
        bool threw = false;
        try { (void)parse_requirements(d); } catch (...) { threw = true; }
        check(threw, label);
    };
    {
        json bad = make_entry(1, "8899aabbccddeeff");
        bad["requirements"]["memory"]["memory_classes"] = json::array({
            {{"object", "idx"}, {"class", "bogus_class"}},
        });
        rejects(bad, "unknown memory class rejected");
    }
    {
        json bad = make_entry(1, "8899aabbccddeeff");
        bad["requirements"]["memory"]["memory_classes"] = json::array({
            {{"object", "A"}, {"class", "read_only_shared"}},
        });
        rejects(bad, "read_only_shared on output rejected");
    }
    {
        json bad = make_entry(1, "8899aabbccddeeff");
        bad["requirements"]["memory"]["memory_classes"] = json::array({
            {{"object", "idx"}, {"class", "streaming"}},
            {{"object", "idx"}, {"class", "persistent"}},
        });
        rejects(bad, "duplicate memory-class object rejected");
    }
    {
        json bad = make_entry(1, "8899aabbccddeeff");
        bad["requirements"]["memory"]["memory_classes"] = json::array({
            {{"object", "A"},
             {"class", "producer_consumer"},
             {"producer_window", 2},
             {"consumer_window", 1}},
        });
        rejects(bad, "producer_consumer window order rejected");
    }
    {
        // Absent = legacy empty.
        const SemanticRequirements legacy =
            parse_requirements(make_entry(1, "8899aabbccddeeff"));
        check(legacy.memory_classes.empty(),
              "absent memory_classes parses as legacy empty");
    }
}

// Scaling S2: schemaVersion negotiation (future rejected, legacy ok).
void test_schema_version_negotiation() {
    json future = make_entry(1, "8899aabbccddeeff");
    future["schemaVersion"] = 99;
    bool threw = false;
    try { (void)parse_requirements(future); } catch (...) { threw = true; }
    // parse_requirements is version-agnostic; the gate lives in
    // load_requirements (file path). Exercise via temp file.
    const std::string path = "schema_future_test.json";
    { std::ofstream out(path); out << future.dump(); }
    threw = false;
    try { (void)load_requirements(path); } catch (...) { threw = true; }
    std::remove(path.c_str());
    check(threw, "future schemaVersion rejected at load");
    json legacy = make_entry(1, "8899aabbccddeeff");
    legacy.erase("schemaVersion");
    const std::string lpath = "schema_legacy_test.json";
    { std::ofstream out(lpath); out << legacy.dump(); }
    bool ok = true;
    try { (void)load_requirements(lpath); } catch (...) { ok = false; }
    std::remove(lpath.c_str());
    check(ok, "legacy contract without schemaVersion loads");
}

int run_stage5_tests() {
    std::cout << "Stage 5 runtime tests (V5.17)\n";
    test_region_parsing();
    test_digest_and_alias();
    test_plan_verification();
    test_lease_binding();
    test_cache_binding();
    test_signed_contracts();
    test_sampled_evidence();
    test_memory_classes_parsing();
    test_schema_version_negotiation();
    check(run_formal_model() == 0, "formal lease model");

    if (failures == 0) {
        std::cout << "ALL STAGE 5 RUNTIME TESTS PASSED\n";
        return 0;
    }
    std::cout << "STAGE 5 RUNTIME TESTS FAILED (" << failures << ")\n";
    return 1;
}
