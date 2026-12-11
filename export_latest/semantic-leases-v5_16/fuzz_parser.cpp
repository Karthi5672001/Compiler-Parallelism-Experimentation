// libFuzzer harness for the v2 contract parser (Tier-3 hardening).
//
// The contract JSON is the trust boundary between compiler
// frontends and the runtime: parse_requirements must reject (throw
// on) malformed input without crashing, and signature verification
// must fail closed. This harness feeds arbitrary bytes through
// json::parse + parse_requirements + signature verification; any
// exception is an expected rejection, a crash/abort is a bug.
//
// Build:  make fuzz-parser   (clang++ with -fsanitize=fuzzer,address)
// Run:    ./fuzz_parser fuzz_corpus -max_total_time=60

#include "semantic_leases.hpp"

#include <cstdint>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
    if (size == 0 || size > (1u << 20)) {
        return 0;
    }
    try {
        const std::string text(reinterpret_cast<const char*>(data), size);
        const json doc = json::parse(text);
        // Signature verification fails closed on mismatch; with no
        // key configured it is a no-op unless a signature is present
        // and SEMANTIC_LEASES_REQUIRE_SIGNATURE is set by the caller.
        verify_contract_signature(doc);
        const SemanticRequirements req = parse_requirements(doc);
        // Touch derived state so lazy paths are exercised too.
        (void)req.requirements_hash.size();
        (void)req.window_size;
        (void)req.minimum_parallel_iterations;
        (void)req.max_inspected_elements;
    } catch (...) {
        // Malformed input must land here, never crash.
    }
    return 0;
}
