// Formal lease model with exhaustive invariant checking (V6.0).
//
// A small abstract state machine models two leases over one region:
// issue, cause-specific revocation (generation change, ownership
// loss, component failure, migration), expiry, generation mutation,
// and use (parallel or conventional). The reachable state space is
// explored exhaustively. Invariants:
//
//   INV1  a revoked lease is never Active again
//   INV2  a parallel use is only recorded when, at that moment, every
//         lease was Active, generation-matched, and never revoked
//   INV3  a parallel use requires an Atomic-or-stronger permission
//   INV4  a recorded use implies execution completed
//   INV5  a lease carrying a revocation cause is Revoked
//   INV6  component-failure revocation applies only to component 1
//
// Staleness of generation-change revocation is guarded by the
// transition itself and is covered at use time by INV2; it is not a
// state invariant, because generation can be mutated back.
//
// The exploration is then repeated on a deliberately weakened model
// that omits the generation check at use. The checker must report no
// violations for the real model and at least one for the weakened
// one; otherwise the check itself would be vacuous.

#include "semantic_leases.hpp"

#include <set>

namespace {

enum LeaseState : int {
    Unissued = 0,
    Active = 1,
    Expired = 2,
    Revoked = 3
};

enum RevocationCause : int {
    NoCause = 0,
    GenerationChange = 1,
    OwnershipLoss = 2,
    ComponentFailure = 3,
    Migration = 4
};

struct ModelState {
    int generation = 0;
    int lease_state[2] = {Unissued, Unissued};
    int lease_generation[2] = {0, 0};
    bool ever_revoked[2] = {false, false};
    int cause[2] = {NoCause, NoCause};
    int permission = 3;  // 0 none, 1 sequential, 2 atomic, 3 conflict-free
    bool executed = false;
    bool used_parallel = false;
    bool authorised_at_use = false;
};

std::uint64_t encode(const ModelState& s) {
    std::uint64_t bits = 0;
    int shift = 0;
    auto put = [&bits, &shift](unsigned value, int width) {
        bits |= static_cast<std::uint64_t>(value) << shift;
        shift += width;
    };
    put(static_cast<unsigned>(s.generation), 1);
    for (int k = 0; k < 2; ++k) put(static_cast<unsigned>(s.lease_state[k]), 2);
    for (int k = 0; k < 2; ++k) put(static_cast<unsigned>(s.lease_generation[k]), 1);
    for (int k = 0; k < 2; ++k) put(s.ever_revoked[k] ? 1 : 0, 1);
    for (int k = 0; k < 2; ++k) put(static_cast<unsigned>(s.cause[k]), 3);
    put(static_cast<unsigned>(s.permission), 2);
    put(s.executed ? 1 : 0, 1);
    put(s.used_parallel ? 1 : 0, 1);
    put(s.authorised_at_use ? 1 : 0, 1);
    return bits;
}

struct ModelReport {
    long long states = 0;
    long long transitions = 0;
    long long violations = 0;
};

struct PlanCheckReport {
    long long states = 0;
    long long accepted = 0;
    long long violations = 0;
};

// What any accepted plan must actually guarantee: matching contract
// hash/window, proved bounds, disjoint index/output buffers, and (for
// conflict-free execution) proved distinctness.
bool plan_is_safe(bool hash_match, bool window_match, EvidenceStatus bounds,
                  EvidenceStatus alias, EvidenceStatus distinct,
                  ScheduleMode mode) {
    if (!hash_match || !window_match) return false;
    if (bounds != EvidenceStatus::Proved) return false;
    if (alias != EvidenceStatus::Proved) return false;
    if (mode == ScheduleMode::ConflictFreeParallel &&
        distinct != EvidenceStatus::Proved) return false;
    return true;
}

// Expected verify_plan() decision for the enumerated state.
bool expected_plan_accept(bool hash_match, bool window_match,
                          EvidenceStatus bounds, EvidenceStatus alias,
                          EvidenceStatus distinct, ScheduleMode mode) {
    return plan_is_safe(hash_match, window_match, bounds, alias, distinct,
                        mode);
}

// Cross-check the implementation against the model over every
// combination of hash/window/evidence statuses and schedule mode.
PlanCheckReport check_plan_implementation() {
    PlanCheckReport report;
    const std::vector<EvidenceStatus> statuses = {
        EvidenceStatus::Proved, EvidenceStatus::Disproved,
        EvidenceStatus::Unknown};
    const std::vector<ScheduleMode> modes = {
        ScheduleMode::ConflictFreeParallel, ScheduleMode::AtomicParallel,
        ScheduleMode::NearMemoryStaged, ScheduleMode::Sequential};

    for (bool hash_match : {false, true}) {
        for (bool window_match : {false, true}) {
            for (EvidenceStatus bounds : statuses) {
                for (EvidenceStatus alias : statuses) {
                    for (EvidenceStatus distinct : statuses) {
                        for (bool require_distinct : {false, true}) {
                            for (ScheduleMode mode : modes) {
                                ++report.states;

                                SemanticRequirements req;
                                req.region_id = 1;
                                req.window_size = 4;
                                req.requirements_hash = "1111111111111111";
                                req.plan_requirements = {
                                    "indices_in_bounds",
                                    "index_output_disjoint"};
                                if (require_distinct) {
                                    req.plan_requirements.push_back(
                                        "distinct_write_indices");
                                }

                                Certificate cert;
                                cert.region_id = 1;
                                cert.window_id = 0;
                                cert.window_begin = 0;
                                cert.window_end = window_match ? 4 : 3;
                                cert.bounds_status = bounds;
                                cert.distinct_status = distinct;
                                cert.alias_status = alias;
                                cert.requirements_hash =
                                    hash_match
                                        ? req.requirements_hash
                                        : "2222222222222222";

                                ExecutionPlan plan;
                                plan.region_id = 1;
                                plan.window_id = 0;
                                plan.window_begin = 0;
                                plan.window_end = 4;
                                plan.mode = mode;
                                plan.requirements_hash =
                                    cert.requirements_hash;
                                switch (mode) {
                                    case ScheduleMode::ConflictFreeParallel:
                                        plan.permission =
                                            Permission::ConflictFreeParallel;
                                        plan.component_id = 0;
                                        break;
                                    case ScheduleMode::AtomicParallel:
                                        plan.permission =
                                            Permission::AtomicReduction;
                                        plan.component_id = 0;
                                        break;
                                    case ScheduleMode::NearMemoryStaged:
                                        plan.permission =
                                            Permission::AtomicReduction;
                                        plan.component_id = 1;
                                        break;
                                    case ScheduleMode::WavefrontParallel:
                                        plan.permission =
                                            Permission::WavefrontParallel;
                                        plan.component_id = 0;
                                        break;
                                    case ScheduleMode::Sequential:
                                        plan.permission =
                                            Permission::SequentialConventional;
                                        plan.component_id = 0;
                                        break;
                                }

                                std::string why;
                                const bool got =
                                    verify_plan(plan, cert, req, why);
                                const bool expected = expected_plan_accept(
                                    hash_match, window_match, bounds, alias,
                                    distinct, mode);
                                if (got != expected) ++report.violations;
                                if (got) {
                                    ++report.accepted;
                                    if (!plan_is_safe(hash_match, window_match,
                                                      bounds, alias, distinct,
                                                      mode)) {
                                        ++report.violations;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return report;
}

// Deliberately weakened checker: ignores the alias obligation. It must
// not certify plans that the real model rejects.
PlanCheckReport explore_weakened_plan_model() {
    PlanCheckReport report;
    const std::vector<EvidenceStatus> statuses = {
        EvidenceStatus::Proved, EvidenceStatus::Disproved,
        EvidenceStatus::Unknown};
    const std::vector<ScheduleMode> modes = {
        ScheduleMode::ConflictFreeParallel, ScheduleMode::AtomicParallel,
        ScheduleMode::NearMemoryStaged, ScheduleMode::Sequential};

    for (bool hash_match : {false, true}) {
        for (bool window_match : {false, true}) {
            for (EvidenceStatus bounds : statuses) {
                for (EvidenceStatus alias : statuses) {
                    for (EvidenceStatus distinct : statuses) {
                        for (ScheduleMode mode : modes) {
                            ++report.states;
                            const bool accepted =
                                hash_match && window_match &&
                                bounds == EvidenceStatus::Proved &&
                                (mode !=
                                     ScheduleMode::ConflictFreeParallel ||
                                 distinct == EvidenceStatus::Proved);
                            if (!accepted) continue;
                            ++report.accepted;
                            if (!plan_is_safe(hash_match, window_match, bounds,
                                              alias, distinct, mode)) {
                                ++report.violations;
                            }
                        }
                    }
                }
            }
        }
    }
    return report;
}

// `check_generation` selects the real (true) or weakened (false)
// generation guard at use.
ModelReport explore(bool check_generation) {
    ModelReport report;

    ModelState initial;

    std::set<std::uint64_t> visited;
    std::vector<ModelState> frontier = {initial};
    visited.insert(encode(initial));

    while (!frontier.empty()) {
        std::vector<ModelState> next;
        for (const ModelState& s : frontier) {
            ++report.states;

            for (int k = 0; k < 2; ++k) {
                if (s.ever_revoked[k] && s.lease_state[k] == Active) {
                    ++report.violations;  // INV1
                }
                if (s.cause[k] != NoCause && s.lease_state[k] != Revoked) {
                    ++report.violations;  // INV5
                }
                if (s.cause[k] == ComponentFailure && k != 1) {
                    ++report.violations;  // INV6
                }
            }
            if (s.used_parallel && !s.authorised_at_use) {
                ++report.violations;  // INV2
            }
            if (s.used_parallel && s.permission < 2) {
                ++report.violations;  // INV3
            }
            if (s.used_parallel && !s.executed) {
                ++report.violations;  // INV4
            }

            std::vector<ModelState> successors;

            for (int k = 0; k < 2; ++k) {
                if (s.lease_state[k] == Unissued) {
                    ModelState n = s;
                    n.lease_state[k] = Active;
                    n.lease_generation[k] = s.generation;
                    successors.push_back(n);
                }
                if (s.lease_state[k] == Active) {
                    ModelState expired = s;
                    expired.lease_state[k] = Expired;
                    successors.push_back(expired);
                }
            }

            // Cause-specific revocation.
            auto revoke = [&](int k, RevocationCause cause) {
                ModelState n = s;
                if (n.lease_state[k] == Active) {
                    n.lease_state[k] = Revoked;
                    n.ever_revoked[k] = true;
                    n.cause[k] = cause;
                    successors.push_back(n);
                }
            };

            for (int k = 0; k < 2; ++k) {
                if (s.lease_generation[k] != s.generation) {
                    revoke(k, GenerationChange);
                }
                revoke(k, OwnershipLoss);
                revoke(k, Migration);
                if (k == 1) {
                    revoke(k, ComponentFailure);
                }
            }

            {
                ModelState mutated = s;
                mutated.generation ^= 1;
                successors.push_back(mutated);
            }

            if (!s.executed) {
                ModelState sequential = s;
                sequential.executed = true;
                successors.push_back(sequential);

                bool guard = s.permission >= 2;
                for (int k = 0; k < 2 && guard; ++k) {
                    if (s.lease_state[k] != Active || s.ever_revoked[k]) {
                        guard = false;
                    }
                    if (check_generation &&
                        s.lease_generation[k] != s.generation) {
                        guard = false;
                    }
                }
                if (guard) {
                    bool truly_authorised = s.permission >= 2;
                    for (int k = 0; k < 2; ++k) {
                        if (s.lease_state[k] != Active ||
                            s.ever_revoked[k] ||
                            s.lease_generation[k] != s.generation) {
                            truly_authorised = false;
                        }
                    }
                    ModelState parallel = s;
                    parallel.executed = true;
                    parallel.used_parallel = true;
                    parallel.authorised_at_use = truly_authorised;
                    successors.push_back(parallel);
                }
            }

            for (const ModelState& n : successors) {
                ++report.transitions;
                if (visited.insert(encode(n)).second) {
                    next.push_back(n);
                }
            }
        }
        frontier = std::move(next);
    }

    return report;
}

// V6.0 lifecycle model: submission is distinct from completion.
//   INV7  a lease is Submitted exactly while it is in flight
//   INV8  Completed is reachable only from Submitted, after execution
//   INV9  expiry never retires an in-flight (Submitted) lease
//   INV10 a retired lease is Completed and can never be submitted again
//
// The weakened variant allows expiry of a Submitted lease; the checker
// must report it.

enum LifecycleState : int {
    LUnissued = 0,
    LIssued = 1,
    LSubmitted = 2,
    LCompleted = 3,
    LFailed = 4,
    LExpired = 5,
    LRevokedIssued = 6,
    LRevokedSubmitted = 7
};

struct LifecycleModelState {
    int state[2] = {LUnissued, LUnissued};
    bool retired[2] = {false, false};
    bool executed[2] = {false, false};
    bool bad_expiry_in_flight = false;
    bool bad_completion_unsubmitted = false;
};

std::uint64_t encode_lifecycle(const LifecycleModelState& s) {
    std::uint64_t bits = 0;
    int shift = 0;
    auto put = [&bits, &shift](unsigned value, int width) {
        bits |= static_cast<std::uint64_t>(value) << shift;
        shift += width;
    };
    for (int k = 0; k < 2; ++k) {
        put(static_cast<unsigned>(s.state[k]), 3);
    }
    for (int k = 0; k < 2; ++k) put(s.retired[k] ? 1 : 0, 1);
    for (int k = 0; k < 2; ++k) put(s.executed[k] ? 1 : 0, 1);
    put(s.bad_expiry_in_flight ? 1 : 0, 1);
    put(s.bad_completion_unsubmitted ? 1 : 0, 1);
    return bits;
}

ModelReport explore_lifecycle(bool allow_unsafe_transitions) {
    ModelReport report;
    LifecycleModelState initial;

    std::set<std::uint64_t> visited;
    std::vector<LifecycleModelState> frontier = {initial};
    visited.insert(encode_lifecycle(initial));

    while (!frontier.empty()) {
        std::vector<LifecycleModelState> next;
        for (const LifecycleModelState& s : frontier) {
            ++report.states;

            if (s.bad_expiry_in_flight ||
                s.bad_completion_unsubmitted) {
                ++report.violations;
            }
            for (int k = 0; k < 2; ++k) {
                const int state = s.state[k];
                if (state == LSubmitted) {
                    if (s.retired[k]) ++report.violations;   // INV7/10
                }
                if (s.retired[k] && state != LCompleted) {
                    ++report.violations;                     // INV10
                }
                if (state == LCompleted && !s.executed[k]) {
                    ++report.violations;                     // INV8
                }
            }

            std::vector<LifecycleModelState> successors;
            for (int k = 0; k < 2; ++k) {
                const int state = s.state[k];
                if (state == LUnissued) {
                    LifecycleModelState n = s;
                    n.state[k] = LIssued;
                    successors.push_back(n);
                }
                if (state == LIssued) {
                    LifecycleModelState expired = s;
                    expired.state[k] = LExpired;
                    successors.push_back(expired);

                    LifecycleModelState submitted = s;
                    submitted.state[k] = LSubmitted;
                    successors.push_back(submitted);

                    // Stage-15 cancel: production cancel() moves
                    // Issued (never submitted) leases to Failed.
                    LifecycleModelState cancelled = s;
                    cancelled.state[k] = LFailed;
                    successors.push_back(cancelled);

                    LifecycleModelState revoked = s;
                    revoked.state[k] = LRevokedIssued;
                    successors.push_back(revoked);
                }
                if (state == LSubmitted) {
                    for (bool retire : {false, true}) {
                        LifecycleModelState completed = s;
                        completed.state[k] = LCompleted;
                        completed.executed[k] = true;
                        completed.retired[k] = retire;
                        successors.push_back(completed);
                    }

                    LifecycleModelState failed = s;
                    failed.state[k] = LFailed;
                    successors.push_back(failed);

                    // Revocation while in flight affects future use
                    // only; the in-flight record must survive until
                    // completion.
                    LifecycleModelState revoked = s;
                    revoked.state[k] = LRevokedSubmitted;
                    successors.push_back(revoked);

                    if (allow_unsafe_transitions) {
                        // Deliberately wrong: expire in-flight work.
                        LifecycleModelState bad = s;
                        bad.state[k] = LExpired;
                        bad.bad_expiry_in_flight = true;
                        successors.push_back(bad);
                    }
                }
                if (state == LRevokedSubmitted) {
                    for (bool retire : {false, true}) {
                        LifecycleModelState completed = s;
                        completed.state[k] = LCompleted;
                        completed.executed[k] = true;
                        completed.retired[k] = retire;
                        successors.push_back(completed);
                    }
                    // WP1 audit finding: production fail() does not
                    // check the revoked flag, so a revoked in-flight
                    // lease can still fail terminally.
                    LifecycleModelState failed = s;
                    failed.state[k] = LFailed;
                    successors.push_back(failed);
                }
                if (state == LCompleted && !s.retired[k]) {
                    LifecycleModelState reused = s;
                    reused.state[k] = LSubmitted;
                    successors.push_back(reused);
                    // WP1 audit finding: expire/consume after a
                    // keep-completion retires the lease in place
                    // (Completed, retired=true) with no new completion.
                    LifecycleModelState retired = s;
                    retired.retired[k] = true;
                    successors.push_back(retired);
                }
                if (state == LExpired || state == LRevokedIssued) {
                    // WP1 audit finding: production cancel() guards
                    // only on state==Issued (which Expired under the
                    // projection still is) and !in_flight, so an
                    // expired/revoked lease can still be cancelled
                    // into Failed. Terminal-to-terminal; INV7-10
                    // unaffected.
                    LifecycleModelState cancelled = s;
                    cancelled.state[k] = LFailed;
                    successors.push_back(cancelled);
                }
                if (state == LIssued && allow_unsafe_transitions) {
                    // Deliberately wrong: complete before submission.
                    LifecycleModelState bad = s;
                    bad.state[k] = LCompleted;
                    bad.executed[k] = true;
                    bad.bad_completion_unsubmitted = true;
                    successors.push_back(bad);
                }
            }

            for (const LifecycleModelState& n : successors) {
                ++report.transitions;
                if (visited.insert(encode_lifecycle(n)).second) {
                    next.push_back(n);
                }
            }
        }
        frontier = std::move(next);
    }

    return report;
}

}  // namespace

// Stage-15 deadline/cancel model: one lease, abstract clock.
// Phases: 0 Issued, 1 Submitted, 2 Completed, 3 Failed, 4 Expired.
// Clock: 0 before deadline, 1 at/past deadline. Real transitions
// guard submit to Before, expiry to Issued+Past, and cancellation
// to Issued only (in-flight leases can only complete or fail via
// the device). The weakened variant admits submit-after-deadline,
// cancel/expire while submitted -- each admission is a violation.
ModelReport explore_deadline_cancel(bool allow_unsafe_transitions) {
    ModelReport report;
    auto encode = [](int phase, int clock) {
        return static_cast<std::uint64_t>(phase * 2 + clock);
    };
    std::set<std::uint64_t> visited;
    std::vector<std::pair<int, int>> frontier{{0, 0}};
    visited.insert(encode(0, 0));
    while (!frontier.empty()) {
        std::vector<std::pair<int, int>> next;
        for (const auto& [phase, clock] : frontier) {
            ++report.states;
            auto emit = [&](int nphase, int nclock, bool violation) {
                ++report.transitions;
                if (violation) ++report.violations;
                const std::uint64_t code = encode(nphase, nclock);
                if (!visited.count(code)) {
                    visited.insert(code);
                    next.emplace_back(nphase, nclock);
                }
            };
            if (clock == 0) emit(phase, 1, false);  // tick
            if (phase == 0) {                        // Issued
                if (clock == 0) {
                    emit(1, clock, false);           // submit
                } else if (allow_unsafe_transitions) {
                    emit(1, clock, true);            // submit past deadline
                }
                emit(3, clock, false);               // cancel
                if (clock == 1) emit(4, clock, false);  // expire
            } else if (phase == 1) {                 // Submitted
                emit(2, clock, false);               // complete
                emit(3, clock, false);               // device failure
                if (allow_unsafe_transitions) {
                    emit(3, clock, true);            // cancel in-flight
                    emit(4, clock, true);            // expire in-flight
                }
            }
            // Completed/Failed/Expired are absorbing (tick only).
        }
        frontier = std::move(next);
    }
    return report;
}


// WP1 lifecycle audit (docs/plans/MECHANISATION_SCOPING.md):
// drive the real LeaseManager through enumerated operation
// sequences and check every observed transition against the
// lifecycle model under an explicit projection -- the same
// implementation-in-the-loop pattern as check_plan_implementation
// above, extended from verify_plan to the lease lifecycle.
namespace {

struct Proj {
    int state = LUnissued;
    bool retired = false;
    bool executed = false;
};

int proj_key(const Proj& p) {
    return p.state * 4 + (p.retired ? 2 : 0) + (p.executed ? 1 : 0);
}

const char* life_name(int s) {
    static const char* names[] = {"LUnissued", "LIssued",   "LSubmitted",
                                  "LCompleted", "LFailed",  "LExpired",
                                  "LRevokedIssued", "LRevokedSubmitted"};
    return (s >= 0 && s < 8) ? names[s] : "?";
}

std::string proj_str(const Proj& p) {
    return std::string(life_name(p.state)) + "/" +
           (p.retired ? "ret" : "-") + "/" + (p.executed ? "exe" : "-");
}

// Single-lease projection of explore_lifecycle's successor rules
// (real model only; the other lease and bad_* flags project away).
std::set<int> lifecycle_successors_1(const Proj& p) {
    std::set<int> out;
    auto add = [&](int state, bool retired, bool executed) {
        out.insert(proj_key(Proj{state, retired, executed}));
    };
    switch (p.state) {
        case LUnissued:
            add(LIssued, p.retired, p.executed);
            break;
        case LIssued:
            add(LExpired, p.retired, p.executed);
            add(LSubmitted, p.retired, p.executed);
            add(LRevokedIssued, p.retired, p.executed);
            add(LFailed, p.retired, p.executed);  // cancel
            break;
        case LSubmitted:
            add(LCompleted, false, true);
            add(LCompleted, true, true);
            add(LFailed, p.retired, p.executed);
            add(LRevokedSubmitted, p.retired, p.executed);
            break;
        case LRevokedSubmitted:
            add(LCompleted, false, true);
            add(LCompleted, true, true);
            add(LFailed, p.retired, p.executed);
            break;
        case LCompleted:
            if (!p.retired) {
                add(LSubmitted, p.retired, p.executed);
                add(LCompleted, true, p.executed);
            }
            break;
        case LExpired:
        case LRevokedIssued:
            add(LFailed, p.retired, p.executed);
            break;
        default:
            break;
    }
    return out;
}

std::set<int> lifecycle_reachable_1() {
    std::set<int> seen;
    std::vector<Proj> frontier{{LUnissued, false, false}};
    seen.insert(proj_key(frontier[0]));
    while (!frontier.empty()) {
        std::vector<Proj> next;
        for (const Proj& p : frontier) {
            for (int key : lifecycle_successors_1(p)) {
                if (seen.insert(key).second) {
                    next.push_back(Proj{key / 4, (key % 4) >= 2, (key % 2) == 1});
                }
            }
        }
        frontier = std::move(next);
    }
    return seen;
}

// Projection from production Lease fields to the lifecycle model.
// retired := Completed-and-consumed (one-shot window lease retired
// at completion); executed := completions > 0 (only completion
// transitions set it in the model). Consume()/expiry on an Issued
// lease both project to LExpired (indistinguishable in production
// fields, identical in the model).
Proj project_lease(const Lease& l) {
    Proj p{};
    p.executed = l.completions > 0;
    if (l.in_flight) {
        p.state = l.revoked ? LRevokedSubmitted : LSubmitted;
        p.retired = false;
    } else if (l.state == ::LeaseState::Completed) {
        p.state = LCompleted;
        p.retired = l.consumed;
    } else if (l.state == ::LeaseState::Failed) {
        p.state = LFailed;
        p.retired = false;
    } else if (l.active) {
        p.state = LIssued;
        p.retired = false;
    } else if (l.revoked) {
        p.state = LRevokedIssued;
        p.retired = false;
    } else {
        p.state = LExpired;
        p.retired = false;
    }
    return p;
}

enum AuditOp {
    AopSubmit,
    AopSubmitStale,
    AopCompleteRetire,
    AopCompleteKeep,
    AopFail,
    AopCancel,
    AopConsume,
    AopExpireWindow,
    AopExpireAny,
    AopExpireAll,
    AopRevokeWindow,
    AopRevokeStale,
    AopRevokeOwnership,
    kAuditOpCount
};

const char* audit_op_name(int op) {
    static const char* names[] = {
        "submit",          "submit-stale",  "complete-retire",
        "complete-keep",   "fail",          "cancel",
        "consume",         "expire-window", "expire-any",
        "expire-all",      "revoke-window", "revoke-stale",
        "revoke-ownership"};
    return (op >= 0 && op < kAuditOpCount) ? names[op] : "?";
}

struct AuditReport {
    long long sequences = 0;
    long long steps = 0;
    long long mismatches = 0;
    std::vector<std::string> examples;
};

const char* kAuditHash = "1111111111111111";

bool audit_setup(LeaseManager& lm, int deadline_ms) {
    SemanticRequirements req;
    req.region_id = 1;
    req.requirements_hash = kAuditHash;
    Certificate cert;
    cert.region_id = 1;
    cert.window_id = 0;
    cert.window_begin = 0;
    cert.window_end = 4;
    cert.object_generations = {1, 1};
    cert.requirements_hash = kAuditHash;
    const ObjectGenerations gens{1, 1};
    return lm.issue(cert, make_cpu_component(),
                    Permission::ConflictFreeParallel, gens, req,
                    LeaseScope::Window, LeaseCompute,
                    ScheduleMode::ConflictFreeParallel, deadline_ms);
}

void audit_apply(LeaseManager& lm, int op) {
    const ObjectGenerations cur{1, 1};
    const ObjectGenerations stale{2, 1};
    switch (op) {
        case AopSubmit:
            lm.submit(1, 0, 0, cur, LeaseCompute, kAuditHash);
            break;
        case AopSubmitStale:
            lm.submit(1, 0, 0, stale, LeaseCompute, kAuditHash);
            break;
        case AopCompleteRetire:
            lm.complete(1, 0, 0, true);
            break;
        case AopCompleteKeep:
            lm.complete(1, 0, 0, false);
            break;
        case AopFail:
            lm.fail(1, 0, 0, "audit");
            break;
        case AopCancel:
            lm.cancel(1, 0, 0, "audit");
            break;
        case AopConsume:
            lm.consume(1, 0, 0, cur, LeaseCompute, kAuditHash);
            break;
        case AopExpireWindow:
            lm.expire_window(1, 0, 0);
            break;
        case AopExpireAny:
            lm.expire_any_component(1, 0);
            break;
        case AopExpireAll:
            lm.expire_all();
            break;
        case AopRevokeWindow:
            lm.revoke_window(1, 0, 0);
            break;
        case AopRevokeStale:
            lm.revoke_stale(stale);
            break;
        case AopRevokeOwnership:
            lm.revoke_ownership_loss();
            break;
        default:
            break;
    }
}

// Replay one sequence on a fresh manager, checking every step's
// projection against the model successors and reachable set.
void audit_replay(const std::vector<int>& seq, int deadline_ms,
                  const std::set<int>& reachable, AuditReport& report) {
    LeaseManager lm;
    if (!audit_setup(lm, deadline_ms)) {
        ++report.mismatches;
        if (report.examples.size() < 12)
            report.examples.push_back("setup: issue() rejected audit lease");
        return;
    }
    const Lease* first = lm.find(1, 0, 0);
    if (!first) {
        ++report.mismatches;
        if (report.examples.size() < 12)
            report.examples.push_back("setup: lease missing after issue");
        return;
    }
    Proj prev = project_lease(*first);
    if (proj_key(prev) != proj_key(Proj{LIssued, false, false})) {
        ++report.mismatches;
        if (report.examples.size() < 12)
            report.examples.push_back("setup: post-issue projection " +
                                      proj_str(prev) + " != LIssued");
        return;
    }
    std::string trace;
    for (int op : seq) {
        if (!trace.empty()) trace += ",";
        trace += audit_op_name(op);
        audit_apply(lm, op);
        ++report.steps;
        const Lease* l = lm.find(1, 0, 0);
        if (!l) {
            ++report.mismatches;
            if (report.examples.size() < 12)
                report.examples.push_back("seq=[" + trace + "] lease vanished");
            return;
        }
        const Proj now = project_lease(*l);
        const int now_key = proj_key(now);
        const bool step_ok =
            now_key == proj_key(prev) ||
            lifecycle_successors_1(prev).count(now_key) > 0;
        if (!step_ok || reachable.count(now_key) == 0) {
            ++report.mismatches;
            if (report.examples.size() < 12) {
                report.examples.push_back("seq=[" + trace + "] " +
                                          proj_str(prev) + " -> " +
                                          proj_str(now) +
                                          (reachable.count(now_key) == 0
                                               ? " (unreachable in model)"
                                               : " (not a model successor)"));
            }
            return;
        }
        prev = now;
    }
}

void audit_enumerate(std::vector<int>& seq, int max_depth, int deadline_ms,
                     const std::set<int>& reachable, AuditReport& report) {
    if (!seq.empty()) {
        ++report.sequences;
        audit_replay(seq, deadline_ms, reachable, report);
    }
    if (static_cast<int>(seq.size()) >= max_depth) return;
    for (int op = 0; op < kAuditOpCount; ++op) {
        seq.push_back(op);
        audit_enumerate(seq, max_depth, deadline_ms, reachable, report);
        seq.pop_back();
    }
}

AuditReport audit_lease_lifecycle(int deadline_ms, int max_depth) {
    AuditReport report;
    const std::set<int> reachable = lifecycle_reachable_1();
    std::vector<int> seq;
    audit_enumerate(seq, max_depth, deadline_ms, reachable, report);
    return report;
}

}  // namespace

int run_formal_model() {
    std::cout << "formal_lease_model: exhaustive state exploration\n";

    const ModelReport real = explore(/*check_generation=*/true);
    std::cout << "real_model,states=" << real.states
              << ",transitions=" << real.transitions
              << ",violations=" << real.violations << "\n";

    const ModelReport weakened = explore(/*check_generation=*/false);
    std::cout << "weakened_model,states=" << weakened.states
              << ",transitions=" << weakened.transitions
              << ",violations=" << weakened.violations << "\n";

    const PlanCheckReport plans = check_plan_implementation();
    std::cout << "real_plan_model,states=" << plans.states
              << ",accepted=" << plans.accepted
              << ",violations=" << plans.violations << "\n";

    const PlanCheckReport weak_plans = explore_weakened_plan_model();
    std::cout << "weakened_plan_model,states=" << weak_plans.states
              << ",accepted=" << weak_plans.accepted
              << ",violations=" << weak_plans.violations << "\n";

    const ModelReport lifecycle =
        explore_lifecycle(/*allow_unsafe_transitions=*/false);
    std::cout << "lifecycle_model,states=" << lifecycle.states
              << ",transitions=" << lifecycle.transitions
              << ",violations=" << lifecycle.violations << "\n";

    const ModelReport weak_lifecycle =
        explore_lifecycle(/*allow_unsafe_transitions=*/true);

    const ModelReport deadline =
        explore_deadline_cancel(/*allow_unsafe_transitions=*/false);
    std::cout << "deadline_cancel_model,states=" << deadline.states
              << ",transitions=" << deadline.transitions
              << ",violations=" << deadline.violations << "\n";

    const ModelReport weak_deadline =
        explore_deadline_cancel(/*allow_unsafe_transitions=*/true);
    std::cout << "weakened_deadline_cancel_model,states="
              << weak_deadline.states
              << ",transitions=" << weak_deadline.transitions
              << ",violations=" << weak_deadline.violations << "\n";
    std::cout << "weakened_lifecycle_model,states=" << weak_lifecycle.states
              << ",transitions=" << weak_lifecycle.transitions
              << ",violations=" << weak_lifecycle.violations << "\n";

    const bool real_ok = real.violations == 0;
    const bool checker_sensitive = weakened.violations > 0;
    const bool plans_ok = plans.violations == 0 && plans.accepted > 0;
    const bool plan_checker_sensitive = weak_plans.violations > 0;
    const bool lifecycle_ok = lifecycle.violations == 0;
    const bool lifecycle_checker_sensitive =
        weak_lifecycle.violations > 0;
    const AuditReport audit = audit_lease_lifecycle(-1, 4);
    std::cout << "lifecycle_audit,sequences=" << audit.sequences
              << ",steps=" << audit.steps
              << ",mismatches=" << audit.mismatches << "\n";
    for (const auto& ex : audit.examples) {
        std::cout << "  audit mismatch: " << ex << "\n";
    }
    const AuditReport audit_dl = audit_lease_lifecycle(0, 2);
    std::cout << "lifecycle_audit_deadline,sequences=" << audit_dl.sequences
              << ",steps=" << audit_dl.steps
              << ",mismatches=" << audit_dl.mismatches << "\n";
    for (const auto& ex : audit_dl.examples) {
        std::cout << "  audit mismatch: " << ex << "\n";
    }
    const bool audit_ok =
        audit.mismatches == 0 && audit_dl.mismatches == 0;

    const bool deadline_ok = deadline.violations == 0;
    const bool deadline_checker_sensitive = weak_deadline.violations > 0;

    std::cout << (real_ok ? "PASS: real model satisfies INV1-INV6\n"
                          : "FAIL: real model violates invariants\n");
    std::cout << (checker_sensitive
                      ? "PASS: weakened model (no generation check) is "
                        "correctly rejected\n"
                      : "FAIL: checker did not detect the weakened model\n");
    std::cout << (plans_ok
                      ? "PASS: verify_plan matches the safety model\n"
                      : "FAIL: verify_plan disagrees with the safety model\n");
    std::cout
        << (plan_checker_sensitive
                ? "PASS: weakened plan model (no alias check) is "
                  "correctly rejected\n"
                : "FAIL: checker did not detect the weakened plan model\n");
    std::cout << (lifecycle_ok
                      ? "PASS: real lifecycle model satisfies INV7-INV10\n"
                      : "FAIL: real lifecycle model violates invariants\n");
    std::cout
        << (lifecycle_checker_sensitive
                ? "PASS: weakened lifecycle model (expiry of in-flight "
                  "lease) is correctly rejected\n"
                : "FAIL: checker did not detect the weakened lifecycle "
                  "model\n");

    std::cout << (deadline_ok
                      ? "PASS: real deadline/cancel model satisfies "
                        "submit-before-deadline + no-in-flight-cancel\n"
                      : "FAIL: deadline/cancel model violates invariants\n");
    std::cout << (audit_ok
                      ? "PASS: production LeaseManager transitions match "
                        "the lifecycle model (WP1 audit)\n"
                      : "FAIL: production LeaseManager transitions diverge "
                        "from the lifecycle model (see audit above)\n");
    std::cout << (deadline_checker_sensitive
                      ? "PASS: weakened deadline/cancel model is "
                        "correctly rejected\n"
                      : "FAIL: deadline checker did not detect the "
                        "weakened model\n");

    return (real_ok && checker_sensitive && plans_ok &&
            plan_checker_sensitive && lifecycle_ok &&
            lifecycle_checker_sensitive && deadline_ok &&
            deadline_checker_sensitive && audit_ok)
               ? 0
               : 1;
}
