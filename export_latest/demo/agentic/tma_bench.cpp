// TMA staged-path bench: tensor-shaped staged submits (TMA
// tile kernel) vs the flat dense/sparse staged paths on the
// same data. Median of 5 submit+wait reps per arm.
#include "semantic_leases.hpp"
#include "test_contract.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace {
double now_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}
}  // namespace

int main(int argc, char** argv) {
    const long long span = argc > 1 ? std::atoll(argv[1]) : 1048576;
    const long long count = argc > 2 ? std::atoll(argv[2]) : 1000000;
    SemanticRequirements req =
        parse_requirements(stage_test::make_entry(1, "8899aabbccddeeff"));
    std::vector<int> index(static_cast<std::size_t>(count));
    std::uint32_t s = 4242;
    for (long long i = 0; i < count; ++i) {
        s = s * 1664525u + 1013904223u;
        index[static_cast<std::size_t>(i)] =
            static_cast<int>((s >> 8) % span);
    }
    std::string why;
    auto staged = make_nvptx_staged_backend(why);
    if (!staged) {
        std::printf("SKIP: %s\n", why.c_str());
        return 0;
    }
    struct Arm {
        const char* name;
        bool tensor;
    };
    for (const Arm arm : {Arm{"flat", false}, Arm{"tma", true}}) {
        std::vector<double> reps;
        long long checksum = 0;
        for (int rep = 0; rep < 5; ++rep) {
            Data output(static_cast<std::size_t>(span), 0);
            ExecutionRequest request;
            request.requirements = &req;
            request.index = {index.data(), index.size()};
            request.output = {output.data(), output.size()};
            request.begin = 0;
            request.end = count;
            request.mode = ScheduleMode::NearMemoryStaged;
            request.destination_min = 0;
            request.destination_span = span;
            if (arm.tensor) {
                request.tensor_cols = 1024;
                request.tensor_rows = span / 1024;
            }
            CompletionToken token;
            std::string w2;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = staged->submit(request, token, w2) &&
                            staged->wait(token, w2);
            reps.push_back(now_ms(t0));
            if (!ok) {
                std::printf("%s FAILED: %s\n", arm.name, w2.c_str());
                return 1;
            }
            for (std::uint64_t v : output) checksum += static_cast<long long>(v % 1000003);
        }
        std::sort(reps.begin(), reps.end());
        std::printf("%s median=%.2fms reps=[%.1f %.1f %.1f %.1f %.1f] "
                    "checksum=%lld\n",
                    arm.name, reps[2], reps[0], reps[1], reps[2], reps[3],
                    reps[4], checksum);
    }
    return 0;
}
