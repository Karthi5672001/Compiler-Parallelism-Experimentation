// Non-Apple fallback for the V6.1 Metal adapter. The scheduler and
// default executor never reference Metal, so builds on other platforms
// simply report that the opt-in backend is unavailable.

#include "semantic_leases.hpp"

#if !defined(__APPLE__)

std::unique_ptr<ExecutionBackend> make_metal_backend(std::string& why) {
    why = "Metal is only available on Apple platforms";
    return nullptr;
}

std::unique_ptr<ExecutionBackend> make_metal_conflict_free_backend(
    std::string& why) {
    return make_metal_backend(why);
}

std::unique_ptr<ExecutionBackend> make_metal_staged_backend(
    std::string& why) {
    return make_metal_backend(why);
}

std::unique_ptr<ExecutionBackend> make_metal_pipelined_backend(
    std::string& why) {
    return make_metal_backend(why);
}

bool run_metal_fp_reproducible(const std::vector<int>&,
                               const std::vector<float>&,
                               std::vector<float>&, int,
                               std::string& why) {
    why = "Metal is only available on Apple platforms";
    return false;
}

bool query_metal_backend_stats(ExecutionBackend*, MetalBackendStats&) {
    return false;
}

std::unique_ptr<ExecutionBackend> make_metal_resident_backend(
    std::string& why) {
    return make_metal_backend(why);
}

std::unique_ptr<FloatExecutionBackend> make_metal_fp_backend(
    std::string& why) {
    why = "Metal is only available on Apple platforms";
    return nullptr;
}

std::string metal_backend_description() {
    return std::string();
}

#endif  // !__APPLE__
