# Plan K — SEEDED: Forecast-Seeded Binaries

Standalone plan. Devices: **ARM64/x86-64 CPU ✓ (gem5 model) ·
Metal ✗ (no predictor-state interface) · real hardware ✗ (no
seed interface exists; gem5 is the evaluation vehicle)**.

Prior-art position: the compiler-seeded microarchitectural state
channel was not found in the literature checked (warm-up work is
simulation-focused; predictor state save/restore exists for
context switches; PGO informs code layout, not hardware tables).
Verdict: medium differentiation, narrow-but-real benefit (cold start).

---

## 1. Concept

Modern cores are learning machines: branch predictors,
indirect-target predictors, data prefetchers, replacement
policies and memory-dependence predictors all start empty on
every process launch and context switch, and spend the first
thousands of instructions being wrong. The compiler already
knows much of what that warm-up period needs to learn: dominant
branches per loop, small closed indirect-target sets, which
arrays are streamed first, trip-count classes. SEEDED preserves
that knowledge as a signed `forecast` section and initialises the
microarchitecture's learned state at process start (or at region
entries for phase changes), so execution begins as if a short
training run had already happened.

Seeds are **advisory by construction**: they only pre-load tables
that hardware continues to update and may override immediately.
No seed can change architectural results, so the correctness
argument is empty (which is the point). A malicious seed can
only waste its own process's cycles, and tables are flushed/
tagged on context switch as today.

Why not the old branch-hint instructions: x86 segment-prefix hints
and ARM `BHI` were per-instruction assertions mid-stream, and
hardware rightly ignored them because it learns faster. SEEDED
initialises *state* at *boundaries* (load, phase change), which is
exactly the window where learning has not happened yet.

## 2. What is seeded (v1, bounded)

| Record | Content | Consumer | Cap |
|---|---|---|---|
| `branch` | function-relative PC offset, taken probability, confidence | direction predictor (BHT/TAGE base) | 4 KB / DSO |
| `indirect` | site offset, ≤4 target offsets | indirect target predictor / BTB | 2 KB |
| `stream` | base pointer expression id, stride, length, read/write | L1/L2 stride prefetcher | 2 KB |
| `trip` | loop header offset, trip-count bucket | loop predictor / prefetch distance | 1 KB |

All records function-relative; the loader re-bases at load time
(ASLR-safe). Signature: existing HMAC producer signing. Total
budget capped (e.g., 16 KB/DSO) so fetch/decode cost is bounded;
the loader verifies the section before use.

## 3. Hardware interface

- Capability discovery: ID register bit (`HAS_SEED_BUFFER`).
- Seed buffer: a small write-only memory-mapped region (or hint
  instruction forms carrying record ids) that the loader writes
  before transferring control to the DSO's entry.
- Application timing: at DSO load and at declared region entry
  for re-seeding; hardware applies records opportunistically
  (best-effort, no ordering requirement).
- Failure semantics: unsupported ⇒ ignored (NOP path); malformed
  record ⇒ skipped; seeds expire after use or on flush.
- Non-augmented binaries: section absent ⇒ buffer untouched ⇒
  identical behaviour, verified by test.

## 4. Benefit estimation (method)

Cold-start cost decomposes: mispredicts until predictor settles
(per static branch), prefetcher training misses (first iterations
of each stream), indirect target discovery, TLB warm-up (out of
scope v1). Measurement (gem5, spec-like and microservice-shaped
workloads):
- short-lived process (1–50 ms) with several DSOs: seeds cover
  the first windows of each DSO;
- long-running process with phase changes: re-seed at region
  entry vs natural learning.
Metrics: IPC over the first K million instructions, mispredict
count to steady state, prefetcher accuracy ramp, seed size.
Expected (to be measured, not asserted): meaningful fraction of
cold-start mispredicts recoverable for short-lived processes;
near-zero for long-running. Kill gate: <10% cold-start IPC gain
on the short-process corpus ⇒ stop.

## 5. Phases

- **Phase 0 (1–2 wk):** gem5 capability check (table seeding hooks)
  + cold-start headroom measurement with *oracle* seeds (upper
  bound). Kill if headroom <10%.
- **Phase 1 (2–3 wk):** compiler emission (LLVM pass sibling):
  branch probabilities (static heuristics first, PGO if
  available), indirect target sets, stream descriptors from
  existing SCEV/LAA facts; section format + signing; DSO-relative
  encoding.
- **Phase 2 (2 wk):** loader/runtime writer (mmap the seed region,
  write records at DSO load), plus CLI contract for enabling.
- **Phase 3 (3–4 wk):** gem5 model consuming seeds into predictor/
  prefetcher state; ablations per record type.
- **Phase 4 (2–3 wk):** evaluation vs oracle and vs no seeds;
  ASLR-on/off; size sweep.

## 6. Test suite

- **Correctness:** seeded and unseeded runs produce identical
  architectural state (diff of committed traces) on corpus;
  malformed/oversized/forged seeds rejected or ignored.
- **Compatibility:** binary with section stripped behaves
  identically; core without seed support ignores buffer
  (NOP test); seed region disabled via env ⇒ byte-identical
  baseline results.
- **Security:** seeds cannot cross process boundaries (buffer per
  address space, flush on switch test in gem5); signed section
  tamper rejected; size cap enforced.
- **Performance gates:** cold-start IPC gain on short-process
  corpus; long-running regression ≤1%; seed bytes per DSO.

## 7. Prior-art audit

| Prior art | Delta |
|---|---|
| Simulator warm-up (BLRL, 2005; checkpoint warm-up literature) | Simulation-speed technique, not a compiler→hardware channel |
| Branch predictor state save/restore across context switches | Preserves *learned* state within a process; SEEDED initialises from *compiler forecasts* at first use |
| PGO (profile-guided optimisation) | Profiles consumed by the compiler for layout/inlining; never forwarded to hardware |
| Branch hint instructions (x86 prefixes, ARM BHI) | Per-instruction assertions ignored by hardware; SEEDED initialises tables at boundaries and is explicitly best-effort |
| Hardware prefetcher training / phase detection | Hardware infers from history; SEEDED provides semantic lead time from the compiler |

## 8. Risks

- Benefit concentrated in short-lived processes (serverless,
  CLI tools, DSO startup) → measure and state honestly.
- Predictor indexing is microarchitecture-specific → seeds are
  advisory records, hardware maps them to its own tables.
- Security review: seed buffer as a channel → per-process,
  flushed, bounded, signed.
- Hardware industry would need to expose the interface → the
  proposal's job is to quantify the benefit first.

## 9. Interactions with other plans

- × ML-gated verification (I): a learned model could generate
  seeds from binary features at build time; measured outcomes
  feed back.
- × Living binaries (G): the persistence cache could store
  *learned* seeds across runs (hardware feedback → next run),
  extending the one-way forecast into a two-way loop.
- × B/D/E: none at runtime; shared inspector features (trip
  buckets, stream classes) reused for seed generation.
