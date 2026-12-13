// P4 overhead attribution timers (env-gated, SL_PROFILE=1).
// Zero-cost when disabled apart from one predictable branch per
// instrumented scope; accumulators are process-global and dumped
// by execute_region_v5's exit guard. Used to split executor time
// into lease management vs backend apply vs residual inline work
// so optimisation targets evidence, not guesses.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace slprof {

struct Counters {
    double lease_ms = 0.0;
    double backend_ms = 0.0;
    double executor_ms = 0.0;
    long long lease_calls = 0;
    long long backend_calls = 0;
};

inline Counters& counters() {
    static Counters c;
    return c;
}

inline bool enabled() {
    static const bool on = std::getenv("SL_PROFILE") != nullptr;
    return on;
}

struct Scoped {
    double* acc = nullptr;
    std::chrono::steady_clock::time_point t0{};
    bool on = false;
    explicit Scoped(double* a) : acc(a), on(enabled()) {
        if (on) t0 = std::chrono::steady_clock::now();
    }
    ~Scoped() {
        if (on) {
            *acc += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
        }
    }
    Scoped(const Scoped&) = delete;
    Scoped& operator=(const Scoped&) = delete;
};

inline void dump(const char* where) {
    if (!enabled()) return;
    const Counters& c = counters();
    std::fprintf(stderr,
                 "[SL_PROFILE] %s executor=%.2fms lease=%.2fms(%lld) "
                 "backend=%.2fms(%lld) residual=%.2fms\n",
                 where, c.executor_ms, c.lease_ms, c.lease_calls,
                 c.backend_ms, c.backend_calls,
                 c.executor_ms - c.lease_ms - c.backend_ms);
}

}  // namespace slprof
