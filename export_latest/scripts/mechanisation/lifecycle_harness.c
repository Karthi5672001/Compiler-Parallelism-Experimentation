/* CBMC harness for the lifecycle transition system (WP2).
 *
 * Nondeterministic operation sequences over two leases; asserts
 * INV7/INV8/INV10-shaped state invariants plus "bad transition
 * never taken" at every step. Real model must verify; the
 * WEAKENED build admits expire-in-flight / complete-unsubmitted
 * and must be refuted (negative control).
 *
 * Under CBMC, nondet_int is the built-in source. For a plain
 * gcc/clang sanity compile (#ifndef __CPROVER__), a tiny LCG
 * stands in so the harness also runs as a smoke test.
 */
#include "lifecycle_fsm.h"

#ifndef __CPROVER__
#include <stdlib.h>
static unsigned long long lcg_state = 0x9e3779b97f4a7c15ULL;
int nondet_int(void) {
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (int)(lcg_state >> 33);
}
#define ASSUME(c) ((void)0)
#else
int nondet_int(void);
#define ASSUME(c) __CPROVER_assume(c)
#endif

#include <assert.h>

int main(void) {
    State s = {{LUnissued, LUnissued}, {0, 0}, {0, 0}, 0, 0};
    /* Depth 32 comfortably exceeds the reachable-graph diameter
     * for the interesting interleavings (completed->submitted
     * reuse cycles included); CBMC unwinds the constant bound. */
    for (int i = 0; i < 32; ++i) {
        int op = nondet_int();
        ASSUME(op >= 0 && op < OP_COUNT);
        int k = nondet_int();
        ASSUME(k == 0 || k == 1);
        lifecycle_step(&s, op, k);
        assert(!s.bad_expiry);
        assert(!s.bad_completion);
        for (int j = 0; j < 2; ++j) {
            if (s.state[j] == LSubmitted) assert(!s.retired[j]);
            if (s.retired[j]) assert(s.state[j] == LCompleted);
            if (s.state[j] == LCompleted) assert(s.executed[j]);
        }
    }
    return 0;
}
