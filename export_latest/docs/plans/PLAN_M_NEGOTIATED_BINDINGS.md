# Plan M — NSB: Negotiated Semantic Bindings

Standalone plan. Devices: **CPU ✓ (binding solver + existing
mechanisms), Metal ◐ (bindings limited to what the backend can
honour), hardware model ◐ (gem5)**.

Differentiation: medium-high as a system; high on the specific question of
a *conflict algebra* among compiler-driven hardware mechanisms.
No two-way per-region semantic binding protocol was found in the
sweeps performed (partial; Crossref rate-limited at times).

---

## 1. Concept

All existing compiler→hardware schemes are one-way: software
asserts a hint, hardware uses or ignores it, and mechanisms are
decided in isolation. Two facts make that inadequate:

1. **Independent mechanisms conflict.** Project examples:
   streaming/non-temporal classification vs wavefront reuse
   (a line marked dead is read at the next level); compaction vs
   distance-based scheduling (indices remapped); FP association
   modes vs bitwise wavefront claims.
2. **Mechanisms differ per machine, the binary is fixed.** A
   one-way hint is either right for the build machine or silently
   ignored on another.

NSB makes the channel two-way and per-region:

- **Binary side:** per-region *intent records* - requested
  semantic services with parameters AND a compatibility algebra
  (which combinations are legal, which conflict, declared by the
  compiler that knows the program).
- **Processor side:** *capability descriptors* - which services it
  implements, with limits and costs.
- **Binding solver (loader/runtime):** per region, choose a maximal
  compatible set of services that the processor advertises and the
  runtime can verify; install it as ONE binding (an execution
  contract), e.g. `wavefront(levels,tile=64) + FP(bound=1e-5,
  partial4) + memory(read_only_payload) + speculation(off)`.
- **Lifecycle:** binding recorded in the certificate; any
  obligation failure at runtime downgrades to the next binding,
  ultimately plain AOT.

## 2. Intent record format (v1)

```json
"intent": {
  "services": {
    "schedule":  {"kind": "wavefront", "weights": [1,1], "tile_max": 256},
    "numerics":  {"kind": "bounded", "rel_tol": 1e-5},
    "memory":    {"classes": ["read_only_shared", "streaming"]},
    "speculation": {"mode": "proven_independent"}
  },
  "requires":  [["schedule:wavefront", "numerics:bitwise"], ["memory:streaming", "schedule:wavefront"]],
  "forbids":   [["memory:streaming", "schedule:wavefront"]]
}
```

`requires`/`forbids` are the compatibility algebra. They are
declarations checked by the solver and validated against the
runtime's own composition rules (INTEGRATION_PLANS §8) - a wrong
`requires` is a binding failure, never a correctness failure,
because every bound service is independently verified.

## 3. Binding solver

Objective: maximise expected speedup over the region's binding
candidates subject to (i) processor capability, (ii) runtime
verifiability, (iii) intent algebra consistency. v1 enumerates
the powerset (regions have ≤4 services) and scores with the
existing cost model; later, a learned scorer (Plan I) ranks.
Determinism: ties broken by a fixed service order; binding id =
hash of (service set, parameters, model version).

## 4. Benefit estimation (method)

- **Composition gain:** measure joint bindings vs best independent
  single mechanism on combined corpora (wavefront+SEG-CERT FP,
  density+distance, streaming+wavefront) - the delta is the
  value of solving conflicts instead of discovering them in
  tests.
- **Portability gain:** same binary bound differently under two
  capability sets (e.g., Metal present/absent, hint buffer
  32/8 entries); report per-deployment bindings.
- **Overhead:** solver time (µs), binding size in cert.
- Kill gate: no corpus where joint binding beats the best single
  mechanism by ≥10%; or solver overhead >1% of invocation.

## 5. Phases

0. (1 wk) Conflict matrix v1: enumerate pairwise interactions of
   the mechanisms already implemented (distinctness, atomic,
   staged, wavefront when it lands, FP modes, compaction, prefetch,
   streaming) from INTEGRATION_PLANS §8 + tests; checkpoint.
1. (2-3 wk) Intent/capability schema + parser + capability table
   (hard-coded per backend in v1) in the runtime.
2. (3-4 wk) Binding solver + binding record in certificate +
   executor honouring bound services (reusing existing
   mechanisms behind one dispatcher).
3. (2-3 wk) Evaluation (§4).

## 6. Test suite

- Solver correctness: exhaustive small cases vs brute force;
  determinism (same inputs → same binding id, 100 repeats).
- Conflict tests: every `forbids` pair in the matrix is never
  co-bound; every `requires` pair co-binds or the region falls back.
- Garbage intent: random/algebra-inconsistent intents → valid
  fallback binding, oracle-identical results.
- Capability mismatch: binding never contains a service the
  backend does not advertise (mock capability table).
- Downgrade: inject obligation failure → next binding used →
  final fallback → correct results.
- Forged intent: signature check; a descriptor cannot widen its
  own signed service set.
- Regression: gate suite green; no-intent contracts byte-identical.

## 7. Prior-art audit

| Prior art | Delta |
|---|---|
| CPUID / device capability discovery (HSA, OpenCL, GPU launch descriptors) | Coarse, one-time feature query; NSB negotiates per-region semantic services with parameters and limits |
| Autotuners (compiler flag search, kernel autotuning) | Search configuration spaces offline/online; NSB binds semantic mechanisms per region at load time under a declared algebra |
| OpenMP/OpenACC pragmas | Source-level declarations, one-way; NSB is a binary-carried two-way binding |
| Plans A-J (this project) | Each preserves one fact/mechanism; NSB is the interface that composes them under conflict resolution |
| Phase detection / runtime adaptation | Hardware infers phases from history; NSB's binding is negotiated up front and recorded |

## 8. Risks

- May be judged "capability discovery + hints" → the conflict
  algebra and joint-selection result must carry the paper.
- Mechanisms not yet landed (wavefront) → Phase 0 matrix uses
  what exists; extend as B lands.
- Metal cannot honour most services → per-deployment binding is
  exactly the honest answer (it binds less), and is part of the
  evaluation rather than a weakness.

## 9. Interactions

- Subsumes the intent-carrying parts of A-E, J, K, L.
- H's constraint graph is the strongest possible intent record;
  NSB is the weaker, deployable form.
- I's model scores binding candidates; bindings are training rows.
