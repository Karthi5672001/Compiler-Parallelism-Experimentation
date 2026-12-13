# Compiler ABI — stability policy (Scaling S2)

This document freezes the interfaces other code may depend on.
Everything not listed here is internal and may change freely.

## 1. C ABI v1 (`semantic-leases-v5_16/include/semantic_leases_c.h`)

Frozen surface:

- `sl_create_context(const char* contract_path) -> SlContext*`
  (NULL on failure; reason via `sl_last_error()`)
- `sl_run_workload(ctx, index, n, output, output_capacity, use_metal)`
  (0 ok, −1 error with `sl_last_error()` set, −2 region rejected
  with `output` untouched)
- `sl_last_error() -> const char*` (thread-local storage)
- `sl_destroy_context(ctx)` (NULL-safe)

Rules:

- **Additive only.** New functions may be added in future minor
  versions; existing signatures, enum values (`use_metal` 0/1/2),
  and error codes never change within v1.
- One context per thread (contexts are not thread-safe);
  `sl_last_error()` is thread-local.
- No exceptions cross the ABI; all failures report via return
  code + `sl_last_error()`.
- Ownership: the context owns the parsed contract; caller buffers
  passed to `sl_run_workload` remain caller-owned.

## 2. Contract document (`schemaVersion: 2`)

- Absent `schemaVersion` = legacy v1 shape, accepted.
- `schemaVersion > 2` (newer toolchain): **fail closed** with a
  clear error — never misinterpret unknown fields
  (`src/leases.cpp`, `load_requirements`).
- Fields are append-only within v2: new optional keys with
  fail-closed validation (the Focus-6 `delta`, `value_width_bits`,
  `saturating`, `masked`, wavefront and `memory_classes` keys are
  additive). Removing or redefining a key requires the next
  schema major version.
- The JSON schema at `schema/semantic_requirements.schema.json`
  (in `export_latest/`) is the machine-checked grammar; both
  frontends' documents are gated against it in CI
  (`tests/contract/`).

## 3. Certificate format (certv3)

Append-only suffix fields (`|coverage=…|sect=…|dist=…|mem=…|fp=…`)
after the certv2 prefix. Rules:

- New fields are only ever **appended**; existing field order and
  meaning never change within a cert major version.
- `certificate_bytes` is the measured serialisation size and must
  match exactly — size forgery is rejected by the validator.
- A breaking change bumps the prefix (`certv4`); the validator
  must then accept current + previous major during one release
  window, with cross-version tests in stage5.

## 4. Embedded records (SEML v1)

`SEML` magic + little-endian version/length + JSON payload in the
`sem_leases` (ELF) / `__DATA,__sem_leases` (Mach-O) section.
Version 1 is current. Readers must ignore records whose version
they do not understand only when a sidecar contract is available;
otherwise fail closed. Payload is the same v2 contract document.

## 5. Signing (`kid` rotation)

- Keys come from the environment only: `SEMANTIC_LEASES_CONTRACT_KEY`
  (legacy/default kid), `SEMANTIC_LEASES_CONTRACT_KID`,
  `SEMANTIC_LEASES_CONTRACT_KEY_<kid>`. Keys are never committed.
- Documents carrying `hmac_sha256` must verify; an unknown `kid`
  (no configured key) fails closed.
- Unsigned documents load normally unless
  `SEMANTIC_LEASES_REQUIRE_SIGNATURE` is set non-zero.

## 6. Driver contract (`semantic-leases-clang`)

- Annotation-only guarantee: output semantics equal a plain
  Clang++ build of the same sources (the pass emits contracts,
  it does not transform code).
- `--semantic-leases-out=<path>` contract sidecar;
  `--semantic-leases-no-link` emits annotated bitcode to `-o`;
  `--semantic-leases-link-runtime` links the runtime archive.
- IR generation always uses `-O0 -fno-discard-value-names
  -disable-O0-optnone` (pass requirement); user optimisation
  flags apply at link time on the annotated IR.

## 7. Compatibility testing

Stage-5 suite pins: legacy-shape acceptance, unknown-token and
empty-contract rejection, signing tamper/unknown-kid paths, and
certificate size/digest binding. Cross-version compatibility was
verified empirically 2026-12-12 in both directions at the
`42ce643` → current boundary: the previous runtime executes a
current contract correctly (additive v2 fields tolerated), and
the current runtime executes the previous contract correctly.
The reverse major-bump direction is covered by the
`schemaVersion > 2` fail-closed rule.

## 8. Schema v2 additive fields (2026-12-13)

Three optional `dependence` fields, all backward-compatible
(absent = legacy behaviour; previous runtimes ignore them via
the unknown-field tolerance above, current runtime defaults
them to 0):

- `row_stride_elems` (≥0): ranked destinations,
  `flat = (iter / trip_count) * row_stride_elems + idx`.
  Requires `region.trip_count > 0`; runtime materialises the
  flat stream before evidence/execution and rejects
  fail-closed when the trip count is unknown.
- `index_base_offset_elems`, `output_base_offset_elems` (≥0):
  container-field buffer offsets from the named root, in
  buffer-element units. Metadata for exact naming and
  compile-time alias reasoning; runtime addressing always
  uses caller-provided pointers.
