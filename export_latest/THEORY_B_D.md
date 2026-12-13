# Theory of B (DISTANCE) and D (SEG-CERT), with differentiation Audit

Purpose: writing-grade theoretical foundations for the two focused
plans (`docs/plans/PLAN_B_DISTANCE.md`, `docs/plans/PLAN_D_SEG_CERT.md`,
`FOCUS_B_D.md`), plus an aggressive prior-art doubt-check performed
2026-12-12 (scoop-hunting searches, not confirmation searches).
Verdicts up front:

- **B (DISTANCE): concept not new for sparse codes** — SC '16 /
  PLDI '19 already automate inspector-generated wavefront
  parallelisation there. Residual contribution: distance-*bound*
  contracts (vs exact dependence collection), general LLVM loops
  (dense + indirect, not polyhedral sparse IR), lease-permission
  integration and cross-backend execution. **System differentiation: medium.
  Concept differentiation: low-medium.**
- **D (SEG-CERT): no direct scoop found.** Components are all
  published (bounds, modes, reproducibility), but the combination —
  per-segment runtime-adaptive selection for *scattered* FP under a
  contract bound with certificate and fail-closed refusal — was not
  found in the literature searched. **Differentiation: medium-high, with the
  FPAN-verification caveat on Neumaier bounds (§D.6).**

---

# Part I — DISTANCE theory

## B.1 Formal model

Consider a loop nest with iteration space `I ⊆ Z^d` executed in
lexicographic order (the sequential semantics). Memory accesses
induce a **dependence relation** `δ ⊆ I × I`: `(i, j) ∈ δ` iff
iteration `j` may read a location last written by `i`, or the
WAR/WAW analogues, with `i ≺ j` lexicographically. For affine
accesses `A[a·i + b]`, classical theory (Lamport 1974; Banerjee;
GCD test; Omega/Feautrier) represents dependences by **direction
vectors** (signs of `j−i` per dimension) and **distance vectors**
(exact values `j−i` when constant). A *schedule* is a function
`L : I → Z^k`; a schedule is legal iff every dependence is
respected: `(i,j) ∈ δ ⇒ L(i) ≺_lex L(j)` whenever the dependence
must be honoured in that order (flow dependences always; anti/
output dependences under the usual privatisation caveats).

## B.2 Level (wavefront) schedules

**Definition.** A level function is `L(i) = w·i = Σ w_d i_d`,
`w_d ≥ 0` integers, not all zero. Iterations with equal `L` form a
*level* (anti-diagonal for w=(1,1) in 2-D).

**Theorem (level legality).** If every dependence satisfies
`w·(j−i) ≥ 1`, then executing levels in increasing order, with
iterations inside a level in any order (including parallel), is
equivalent to sequential execution.

*Proof sketch.* Any dependence strictly increases L, so source
and sink can never share a level; hence no intra-level execution
order can violate it, and all dependences from level ℓ complete
before level ℓ+1 begins (barrier semantics). Flow values read by
an iteration are therefore exactly those the sequential execution
produced (the last writer in sequential order lies within a
strictly earlier level and is the only writer another iteration
at the same or later levels can observe — the standard argument
requires care for anti-dependences, handled by the fact that the
sink's reads precede any same-level writes to the same location
only if no same-level dependence exists, which the hypothesis
gives). ∎

**Corollary (blocked wavefront).** If all dependences satisfy
`j_d − i_d ≥ B` in dimension d (min-distance ≥ B), then any B
consecutive iterations along d are pairwise independent in that
dimension's dependences, so a *chunk* of B iterations may execute
internally in parallel and commit before the next chunk. *Proof:*
two iterations in one chunk differ by < B in d, so no dependence
can connect them (dependences jump ≥ B). ∎ This is the runtime-
measured analogue of skewed/diamond tiling, with tile size
derived from measured distance rather than proved statically.

**Width bound.** Parallelism available is at most the maximum
level width; total sequential-equivalent work `W` over `L_max`
levels with barrier cost `b` per level gives time
`≈ W/P + L_max·b` for P threads. This predicts the measured
behaviour exactly (Exp2): per-diagonal execution (L_max = 2N,
b = fork/barrier ≈ 25 µs) loses until N=4096; tiled execution
(L_max = 2N/T) recovers 2.27×. Level width also predicts the
skinny-front failure (width ≤ min(N,M)).

## B.3 Indirect dependences and levelisation

When dependences flow through index arrays, no affine distance
exists. The measured relation over a window is a finite directed
graph; **levelisation** assigns `L(i) = 0` if `i` has no measured
predecessors in-window, else `1 + max L(pred)`. If the graph is
acyclic, L is a legal schedule by the same argument as B.2 (every
dependence increases L by ≥1 by construction); if cyclic, no
level assignment exists ⇒ sequential fallback. This is the
SpTRSV level-scheduling construction generalised from CSR
triangular structure to any recognised index stream. Cost:
O(N·sites) to build measured edges + O(N+E) to levelise; the
inspector's job is to make the *measured* graph a superset of
true window dependences (sound over-approximation at the access-
site level: if the pass cannot enumerate a flow, the claim is
refused, not approximated).

**Inspector soundness obligation.** The runtime verification that
DISTANCE adds over SC'16/PLDI'19-style inspectors is about
*claims*, not graph construction: the frontend claims
`min_distance ≥ d` (affine case) or "dependence sites are exactly
these access pairs" (measured case); the inspector re-derives
distances from the address stream and the validator re-derives
them by an independent method (different data structure, as in
the existing bounds/distinctness evaluator–validator split). A
false claim degrades to sequential. Formally: soundness reduces
to (i) access-site enumeration completeness (frontend obligation,
checked by corpus + fallbacks) and (ii) measured-distance
computation correctness (validator).

## B.4 FP bitwise preservation (specific, limited claim)

For Gauss–Seidel with w=(1,1): cell (i,j) reads west (i,j−1) and
north (i−1,j), both on level i+j−1 < i+j. Sequential GS reads the
same already-updated values. Writes are to distinct cells within
a level. Hence per-cell operand *values* and per-cell operation
order are identical to sequential ⇒ bitwise-identical FP results,
*provided* the cell body is not reassociated (no FMA contraction
changes, no vectorised cross-cell reductions). For other weights
or Jacobi-form updates the statement changes (Jacobi reads only
previous-sweep values: any order is bitwise-safe). The plan
therefore restricts the FP bitwise claim to w=(1,1) GS shapes
and verifies it by test rather than asserting it generally.

## B.5 Prior-art audit — DISTANCE (doubt-check)

| Prior art | What it already does | What DISTANCE adds | Threat level |
|---|---|---|---|
| **Automating Wavefront Parallelization for Sparse Matrix Computations (SC '16)** | Compiler+runtime framework: *automatically generated runtime inspector* collects dependences, wavefront execution; polyhedral framework extended for sparse codes; ILU + symmetric GS in PCG; **2.97× median on 12 cores, within 6% of manual** | General LLVM loops (dense DP/GS + indirect), distance-*bound* contracts instead of exact dependence collection, lease permissions, CPU-pool/Metal backends | **HIGH — core concept published.** Must cite as foundation; differentiation cannot be claimed here |
| **Sparse dependence simplification for compiler-generated inspectors (PLDI '19)** | Compile-time equality/subset simplifications to cut inspector overhead; 2–8× on 5 large matrices | Same delta as above; our inspector-cost argument must beat/compare with simplified inspectors | **HIGH** (same lineage) |
| Speculative polyhedral compilation (thesis '15; memoized speculative loop optimiser, CC '20) | Runtime-checked speculative polyhedral transforms with versioning/rollback | DISTANCE verifies *before* execution (no rollback needed for claimed sites), non-polyhedral loops included | Medium |
| OpenMP DOACROSS / taskloop speculative DOACROSS ('23) | Programmer-annotated wavefront; speculative variants | Automation (no source change) + verification | Medium (baseline, not scoop) |
| Wavefront diamond blocking (SIAM '15) | Static blocked wavefronts for stencils | Runtime-derived block size from measured min-distance | Low-medium |
| LoopFrog (MICRO '25) | In-core HW hints parallelise loops | Compiler contracts, verified, cross-device | Medium (different layer) |
| Tiramisu/pluto polyhedral | Static affine scheduling proofs | Runtime distances for non-affine/indirect | Low (complementary) |

**Residual defensible differentiation (after audit):**
(1) distance *lower-bound contracts* verified by measurement —
cheaper obligations than exact dependence-set collection, with
blocked-wavefront block size derived from the measured bound;
(2) generality across dense affine *and* indirect loops through
one permission in a leased cross-backend executor (CPU pool +
Metal CF batches + generations/fail-closed semantics);
(3) the empirical barrier/tile economics on modern many-core
CPUs and the measured GPU negative results. **Write it as a
systems/generalisation paper building explicitly on SC'16/PLDI'19,
not as the invention of inspector-driven wavefronts.** Reviewers
in this area will know those papers; claiming their core idea
would be fatal, claiming the delta above is defensible.

## B.6 Open theoretical points to address in writing

- Completeness of access-site enumeration for indirect shapes
  (when must the pass refuse? characterise).
- Optimal tile/block size combining measured min-distance,
  level width, and barrier cost (closed-form choice rule).
- Interaction of level barriers with lease completion semantics
  (a level completes only when all its leases complete — the
  executor already guarantees this; state it).
- Anti-dependence handling under privatisation vs level order.

---

# Part II — SEG-CERT theory

## D.1 Floating-point model and notation

Standard model: `fl(a ∘ b) = (a∘b)(1+δ)`, `|δ| ≤ u`, for
`∘ ∈ {+,−}`, ignoring overflow/underflow (handled by fail-closed
preconditions). fp32: `u32 = 2⁻²⁴`; fp64: `u64 = 2⁻⁵³`.
For a segment with operands `x₀` (initial output) and
`x₁..xₙ` (deltas), define scale `S = Σ|xᵢ|` and condition
number `κ = S / |Σxᵢ|` (exact sum). All bounds are stated
against the exact real sum; κ is why relative-to-result bounds
blow up under cancellation even when relative-to-scale bounds
are tiny — the contract's two terms (`rel_tol·|exact|` +
`abs_ulps·u32·S`) exist precisely to separate these.

## D.2 Mode bounds (derivations)

Let `γ_k(u) = ku/(1−ku)` (Higham). Summation of m operands in a
binary tree of depth d has error ≤ `γ_d(u)·S` (each operand's
error contribution passes through ≤ d roundings, each bounded
by u times the partial sums' magnitudes, summing to ≤ S).
Hence, with the finish step `fl(x₀ + total)` adding one level:

- **Sequential:** depth n ⇒ `γ_n(u32)·S`.
- **Tree (current):** depth ⌈log₂n⌉ + 1 ⇒ `γ_{⌈log₂n⌉+1}(u32)·S`.
- **Partial4:** per-accumulator depth ⌈n/4⌉, combine depth 2,
  finish 1 ⇒ `γ_{⌈n/4⌉+2}(u32)·S`. (Partial sums ≤ S in
  magnitude, so the standard bound applies.)
- **Neumaier:** compensated summation error is
  `O(u)·S + O(n·u²)·S` in the literature (Kahan 1965; Neumaier
  1974; Ogita–Rump–Oishi 2005 give precise forms). **Caution:**
  the FPAN automatic-verification work (2025) found a published
  error bound for a widely used accumulation network to be
  *incorrect* and produced machine-checked tight bounds instead.
  SEG-CERT must therefore (a) pin the exact cited bound in
  Phase 0, (b) apply a safety factor, and (c) validate
  empirically at ≥10⁴ randomized configurations vs a
  double-double oracle — the bound is an engineering claim
  until machine-checked, and the paper must say so.
- **Fp64Accum:** operands convert fp32→fp64 exactly; accumulate
  in fp64 (error `γ_n(u64)·S`, negligible), one final rounding
  `≤ u32·|result|` ⇒ bound `u32·|result| + γ_n(u64)·S`.
  Double-rounding analysis: the fp64 sum is rounded once to
  fp32; no double rounding arises (single rounding of an
  already-rounded fp64 value differs from exact→fp32 by ≤ the
  γ_n(u64) term, included).

## D.3 Adaptive selection is optimal (given separable costs)

**Proposition.** Segments are independent (disjoint destinations,
no shared operands), and mode cost is additive over segments.
Therefore per-segment greedy selection — cheapest mode whose
bound ≤ allowance — yields a globally cost-optimal assignment
among the offered modes. *Proof:* exchange argument; any global
assignment's restriction to a segment is feasible for that
segment, so replacing it by the segment's cheapest feasible
mode never increases cost and preserves feasibility. ∎
Caveats: mode costs are backend-dependent (measured: CPU
Partial4 < Fp64Accum < Neumaier; Metal: Fp64Accum unavailable),
so "cheapest" is per-backend measured cost, and GPU
thread-per-segment execution makes long-segment costs
nonlinear — the cost model must therefore be empirical
(autotune), with the proposition holding w.r.t. that model.

## D.4 Soundness of the runtime ingredients

- **Exact-result estimate:** inspector computes the segment sum
  in compensated fp64 (operands exact in fp64). Its error is
  ≤ `γ_n(u64)·S` (plus Neumaier second-order terms, negligible
  at u64). The certificate adds this term to every claimed
  bound, converting an *estimate* into a sound interval.
- **Bound arithmetic:** computed in fp64, rounded up
  (`nextafter` + safety factor) so floating-point evaluation
  of the bound itself cannot understate it.
- **Fail-closed conditions:** non-finite operands, S overflow,
  subnormal exact results (standard model inapplicable),
  `ku ≥ 1`, or no feasible mode ⇒ refuse. Refusal is complete:
  the system never silently executes an uncertified mode under
  a certified contract.
- **Reproducibility proposition:** given (i) fixed association
  per mode, (ii) IEEE-754 round-to-nearest +, (iii) no FMA
  contraction (certified kernels are adds/subs/selects only —
  auditable in disassembly), (iv) exact fp32→fp64 conversion,
  CPU and GPU kernels produce bitwise-identical segment totals.
  Each condition is testable; the test suite asserts (i)–(iv)
  via per-mode memcmp, which is the empirical form of the proof.

## D.5 Conservatism and the probabilistic view

Worst-case γ-bounds are pessimistic by roughly the ratio of
max to typical rounding accumulation. A 2026 second-moment
theory for reduction trees (arXiv:2607.18758) derives expected
MSE `pᵀK_T p` showing tree-shape-dependent variance that
worst-case bounds omit — relevant as (a) evidence that
tree-vs-sequential *typical* errors differ less than bounds
suggest, and (b) a possible future probabilistic contract
semantics ("bound holds with probability ≥ 1−ε under random
rounding model"). SEG-CERT v1 stays worst-case (sound for
certificates); the paper should discuss tightness empirically
(claimed-vs-achieved bound ratios) rather than hide it.

## D.6 Prior-art audit — SEG-CERT (doubt-check)

| Prior art | What it already does | SEG-CERT delta | Threat |
|---|---|---|---|
| ReproBLAS / Ahrens et al. (TOMS '20); NVIDIA RFA | Order-independent reproducible *dense* summation; binned/indexed accumulators, architecture-independent | Scattered/indirect pattern; per-segment *adaptive* mode choice (not uniform bins); contract bound + certificate; fail-closed | Medium (foundation, not scoop) |
| FPTuner (POPL '17), Rosa, Chassis (ASPLOS '25) | Static, expression-level precision allocation under error bounds | Runtime, loop-level, data-dependent conditioning; scattered accumulation over iterations | Medium |
| RealCake (ECOOP '22); verified-FP translation validation ('25) | Mechanised proofs for expression optimisations incl. accuracy | Runtime certificates for *loop execution modes* (empirical bounds, honestly labelled) | Low-medium |
| FPAN automatic verification ('25) | Machine-checked tight error bounds for accumulation networks; found a published bound wrong | Importable: use verified FPAN bounds for Neumaier where available — strengthens, not scoops | Low (tool to reuse) |
| ApproxHPVM ('21); HW variable-precision ('21) | Accuracy-aware approximate compiler/runtime frameworks; runtime HW precision tuning | Bound-*certified* (not approximate-tolerant) semantics; per-destination adaptivity | Low-medium |
| Deterministic segment ops in ML frameworks | Deterministic unsorted-segment sums via sorting | Error bounds, adaptivity, cross-device bitwise, refusal semantics | Low |
| P4016 canonical reduction ('26 prop.) | Language-level fixed association for dense reduce/scan | Scattered pattern + error-bound contracts | Low |

**Residual defensible differentiation:** the combination — (1) scattered
FP pattern recognised in ordinary loops, (2) runtime per-segment
evidence (n, S, κ) unknowable statically, (3) cheapest-feasible
mode selection per segment against a contract bound (optimality
§D.3), (4) bitwise cross-device execution per mode with
backend-capability-aware ladders (Metal fp64 absence), (5) bound
in the lease certificate + fail-closed refusal. Each ingredient
is published; the *composition as a certified runtime contract
for indirect loops* was not found. **Risk to manage in writing:**
reviewers may call per-segment bound application "straightforward
once the plan exists" — the counter is that the plan (one-sort
segment construction shared with execution, interval-sound exact
estimation, backend-capability ladders, empirical bound
validation at scale) is the contribution, stated as systems work.

## D.7 Open theoretical points to address in writing

- Import machine-checked FPAN bounds for Neumaier (replace
  literature bound + safety factor with verified bound).
- Tightness analysis: claimed vs achieved error distributions
  per mode; where Partial4's bound is loose vs tree.
- Probabilistic contract semantics via second-moment theory.
- Optimality under measured (non-separable) GPU costs:
  long-segment serialisation breaks additivity — bound the
  suboptimality or dispatch long segments to Tree explicitly.
- Subnormal/overflow boundary formalisation (preconditions of
  the standard model, made explicit in the contract).

---

## Summary for the writing itself

- **B:** write it as generalisation + verification of a known
  idea (SC'16/PLDI'19 are foundations to cite prominently, not
  hide). Your claims: distance-bound contracts, general LLVM
  loops, leased cross-backend execution, measured barrier
  economics. §B.2–B.4 give the proofs; §B.5 gives the honest
  delta. Do not claim invention of inspector wavefronts.
- **D:** write it as a certified-runtime composition (§D.3
  optimality + §D.4 soundness are the theoretical spine).
  §D.6's table is your related-work section pre-drafted; the
  FPAN caveat (§D.2) is the credibility detail reviewers in
  numerics will look for.
- Both: the shared thesis that survives audit is *verified
  contracts over asserted hints* — the runtime re-derives what
  the compiler claims, and failure degrades safely. That
  framing is new as a system stance even where components
  are known.
