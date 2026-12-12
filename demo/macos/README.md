# Semantic Leases demo (macOS)

A small Swift CLI showing the macOS-facing surface of the runtime:
it launches the C++ `contract_test` binary, runs the executor gate
and a 200k mixed workload, and brackets everything in an
`os_signpost` interval (`com.semantic-leases.demo` / `run`). The
runtime itself emits matching intervals (`com.semantic-leases.runtime`
/ `execute_region`, `submit`, `wait`), so Instruments shows one
timeline from demo launch down to individual backend submissions.

## Build & run

From the repository root (runtime must be built first):

```bash
make -C semantic-leases-v5_16 gate
cd demo/macos
swift build -c release
.build/release/SemanticLeasesDemo
```

Overrides: `SEMANTIC_LEASES_BIN=/path/to/contract_test`,
`SEMANTIC_LEASES_CONTRACT=/path/to/contract_from_llvm.json`, or pass
the binary path as the first argument. Exit status propagates from
`contract_test`.

## View the signposts in Instruments

```bash
xcrun xctrace record --template 'Signposts' --launch -- \
  .build/release/SemanticLeasesDemo
```

In Instruments, filter the Points of Interest/signpost track by
subsystem `com.semantic-leases` to see `contract_test_run`
(Swift) containing `execute_region` → `submit`/`wait` spans (C++).
