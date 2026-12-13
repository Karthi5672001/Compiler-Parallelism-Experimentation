# Threat Model — Semantic Leases runtime

Status: 2026-12-13 (P6). Companion: `docs/COMPILER_ABI.md` (contract
and signing rules), `docs/plans/MECHANISATION_SCOPING.md` (formal
model limits and hardening plan).

## 1. Security claim

A forged, tampered, stale, or malformed contract or certificate can
at worst cause the runtime to **degrade to sequential execution of
the workload the host supplied** — it cannot escalate permissions,
cannot make the executor run attacker-chosen code, and cannot make
a parallel plan execute without evidence re-derived from the actual
data. The contract is data, never code: backends execute fixed
kernel templates parameterised only by buffer pointers, counts, and
delta values.

## 2. Assets and trust boundaries

| Asset / boundary | Trust | Notes |
|---|---|---|
| Host application (C/C++ API caller) | Trusted code | In-process callers can invoke any API; the boundary defended here is *data* crossing into parser/evaluator/validator/executor, not the caller. |
| Contract documents (sidecar JSON, embedded `SEML` records) | **Untrusted input** | Parsed fail-closed; see §4 T5. Producer may be a compromised or buggy compiler pass. |
| Workload buffers (index, delta, output) | Untrusted data | Contents are evidence-checked, never trusted (bounds/distinctness are derived, not asserted). |
| Certificates | Runtime-generated; forgeable if an attacker reaches the API | Treated as untrusted by the validator: independent re-derivation + digest/size/claim consistency (§4 T1/T2). |
| Signing keys | Trusted, host-held | Environment only, never committed; per-`kid` keys (§5). |
| Backend kernels (CPU loops, Metal shaders, NVPTX PTX) | Trusted code shipped in the binary | Fixed templates; contract fields select modes/parameters only. |
| Object generations / ownership lock | Runtime-internal | Modelled TOCTOU synchronisation (§4 T6); a real deployment needs the host to honour the same lock discipline. |

Out of scope: side channels and timing, memory safety of the host
application itself, and the host's choice of *which* contract to
load (integrity of that choice is what signing protects, §4 T3).

## 3. Adversary capabilities

The adversary may: supply or modify contract documents (including
embedded sections), choose workload buffer contents, present forged
or mutated certificates through any API surface that accepts them,
replay stale contracts/certificates against new data, and race
buffer mutation against execution (subject to the host lock
discipline in §2). The adversary does **not** control keys, host
code, or the runtime binary.

## 4. Threats and mitigations

**T1 — Forged contract upgrading permissions** (e.g. claiming
conflict-free windows over conflicting indices).
Mitigation: permissions are never taken from the contract's word.
The evaluator derives bounds/distinctness/span evidence from the
actual index data (`evaluate_window`); the independent validator
re-derives it with deliberately different data structures
(`validate_certificate`: digest-first, then fused bounds/span scan
and an open-addressing distinctness pass — the evaluator uses
bitmap/sort paths). `verify_plan`/`schedule_window` only grant a
mode when the permission lattice and certificate claims agree.
Enforcement: `evidence.cpp`, `leases.cpp`. Tested by
`adversarial.cpp` (forgery suite) and the differential fuzzer
(`fuzz.cpp`, oracle-compared).

**T2 — Tampered or stale certificate.**
Mitigation: `witness_digest` binds each certificate to its exact
index slice; `certificate_bytes` is re-measured and compared;
claim/status consistency is checked (proved status requires the
matching claim; Unknown requires incomplete inspection, budget
downgrade, or disproved bounds). Any mismatch rejects before
re-derivation completes. Evidence: certificate mutation fuzz —
5,000 trials in every `make gate`, 10⁶ nightly
(`CERT_MUTATION_TRIALS`, `.github/workflows/nightly-mutation.yml`),
0 accepted at both tiers.

**T3 — Contract substitution (semantics swap).**
A replaced contract changes which semantics the host's buffers are
executed under (e.g. a different reduction). Mitigations:
`requirements_hash` binds certificates to the exact contract;
optional HMAC signing (`hmac_sha256`, per-`kid` keys) with
fail-closed unknown-kid handling; `SEMANTIC_LEASES_REQUIRE_SIGNATURE`
rejects unsigned documents in locked-down deployments. Residual
risk, documented: with signing off (the default), contract
*integrity* rests on the host's file/channel security — the runtime
guarantees execution safety (§1), not intent. See `COMPILER_ABI.md`
§5.

**T4 — Replay across versions or workloads.**
`schemaVersion > 2` is rejected; unknown tokens/keys fail parsing;
empty region lists cannot execute; region selection is range-checked
(end-to-end suite). Cross-version compatibility is pinned by
stage-5 tests (additive v2 fields tolerated both directions at the
tested boundary).

**T5 — Malformed input crashes or undefined behaviour.**
Parser is fail-closed: schema-violating JSON, unknown enum tokens,
negative/non-finite FP tolerances, and oversized values throw at
load time and the context is not created. Inspection budgets
(`max_inspected_elements`, certificate byte budgets) bound work;
exhaustion downgrades evidence to Unknown, which can only schedule
sequentially. Wide spans use sort fallback instead of span-sized
allocation in the evaluator (`use_dense_staging` gate).

**T6 — TOCTOU between validation and execution.**
The executor holds the lease ownership lock for the whole region
and re-checks object generations under it (`revoke_stale` at entry,
generation equality in the lease guard). This is a *software
model*: `execution.cpp` documents that a production deployment
needs hardware/runtime synchronisation equivalent to the lock.
Generation counters are runtime-internal state, not attacker input.

**T7 — Lease lifecycle abuse** (complete-before-submit,
double-complete, resubmitting retired leases, expiring in-flight
leases, stale-generation use).
Mitigation: `LeaseManager` transitions are guarded (submit /
complete / fail / cancel / expire / revoke), and the exhaustive
formal model checks invariants INV1–INV10 over all reachable
states (144-state lifecycle model, zero violations; weakened
variants are correctly rejected — checker sensitivity is itself
asserted). Deadline/cancel model additionally proves
no-submit-after-deadline and no-cancel-in-flight over its abstract
clock. Enforcement: `leases.hpp` (header `LeaseManager`),
`formal_model.cpp`; per-rule tests in stage-6 suite.
Residual risk: the formal model is a hand-written mirror of the
production transitions — drift between model and code is possible.
Tracked in `docs/plans/MECHANISATION_SCOPING.md`.

**T8 — Deadline/cancel races.**
Executor checks the wall-clock deadline before every batch/window
submission; in-flight batches drain through the normal fail path
(leases fail terminally, never retried). Cancel applies only to
Issued (not yet submitted) leases.

**T9 — Numeric forgery.**
FP tolerances are validated at parse (finite, non-negative).
Certified FP plans are built and validated in a preflight *before
any lease is issued* — failure means no application work starts.
A deterministic cross-device claim is refused when the backend
cannot guarantee bitwise determinism (fail-closed, measured on
Metal). No determinism claim is made without memcmp evidence
(`HANDOFF.md`).

**T10 — Resource exhaustion.**
Budgets bound inspected elements and certificate size; sampled
evidence degrades claims to Unknown (sequential) rather than
guessing. Per-window work is O(window) with small constants;
no span-proportional allocation remains on hot paths except the
gated dense distinctness bitmap (P4 fix, 2026-12-13).

**T11 — Backend/code injection via contract.**
Reductions, modes, widths, and delta kinds select among fixed
kernel templates. Delta *values* are data. NVPTX PTX and Metal
shaders are string literals in the binary; no contract field is
spliced into kernel source. Unavailable backends degrade to
CPU/sequential (capability probing is fail-closed).

**T12 — Stale cache entries.**
`RegionCache` keys by contract hash + object generations;
stage-5 pins binding (plan reports must carry the selected
region's hash).

## 5. Key custody

- Keys live only in the environment:
  `SEMANTIC_LEASES_CONTRACT_KEY` (default kid),
  `SEMANTIC_LEASES_CONTRACT_KID`,
  `SEMANTIC_LEASES_CONTRACT_KEY_<kid>`. Keys are never committed
  (the repository contains no key material; `kid`-scoped rotation
  was completed in Scaling S6).
- Rotation: provision `SEMANTIC_LEASES_CONTRACT_KEY_<newkid>`,
  sign new contracts with that kid, retain the old key until
  outstanding documents expire, then destroy it. Unknown kid at
  load ⇒ reject. Compromise of one kid affects only documents
  signed under it.
- `SEMANTIC_LEASES_REQUIRE_SIGNATURE=<nonzero>` for deployments
  that must reject unsigned documents (T3 residual risk closed).

## 6. Verification matrix

| Threat | Primary evidence |
|---|---|
| T1, T2 | `adversarial.cpp` forgery suite; mutation fuzz 5k (gate) + 10⁶ (nightly); differential fuzzer |
| T3, T4 | stage-5 signing/tamper/unknown-kid/schemaVersion tests; cross-version compat pin |
| T5 | stage-5 parser tests; schema validation; budget downgrade paths |
| T6, T7, T8 | formal model (INV1–10 + deadline/cancel, weakened variants rejected); stage-6 lifecycle tests |
| T9 | SEG-CERT bound harness (100k configs, 0 violations — `PERFORMANCE_ANALYSIS.md` §2); FP preflight tests |
| T10 | budget/sampled-evidence tests; P4 measurements |
| T11 | code inspection (fixed templates); backend capability fallbacks in stage-6 |
| T12 | stage-5 signing tests; key-custody procedure above |

## 7. Non-goals and honest limits

- This is a *safety* model (no wrong parallel execution from bad
  data), not a *confidentiality* model.
- The formal model is exhaustive over an abstraction, not a proof
  about the compiled C++ (see MECHANISATION_SCOPING).
- Sanitizer/fuzz campaigns run in CI tiers; TSan reports on the
  parallel evidence loops are documented in
  `PERFORMANCE_ANALYSIS.md` §3 (known, non-functional).
