# One-command installer plan (2026-12-13)

**Status: IMPLEMENTED 2026-12-13** (`scripts/install.sh`, driver
auto-link default + `-c` handling, CMake install rules).
Acceptance verified in WSL2 from a fresh prefix: shim `clang++`
with no Semantic-Leases flags builds `demo/automated` with leased
execution taken (CF=500 under `SL_PROFILE`, identical results),
`-c` compile-only works, and the benefit demo links the runtime
automatically. **Windows/MSYS2 variant DONE 2026-12-13**:
`scripts/install.ps1` drives the same `install.sh` under MSYS2
(UCRT64 clang/LLVM 23.1.7); acceptance from a fresh prefix —
plugin `.dll`, runtime archive (g++ + `-lgomp`: MSYS2 clang has
no libomp), PE embedded-metadata readback, shim `clang++` builds
`demo/automated` (CF=500 leased, identical) and the benefit demo
correctly; `install.ps1` verified end-to-end. Prebuilt binaries
remain future work (see Out of scope).

Goal: **one installation command, then zero programmer work** —
existing `make`/`cmake`/`clang++` invocations transparently build
with the Semantic Leases pass + runtime (ccache-style compiler
shim on PATH). Execution automation (A1) is complementary; the
installer does not depend on it.

## Current state

- macOS: Homebrew formula (`Formula/semantic-leases.rb`, source
  build; SHA current at HEAD). Driver auto-detects Homebrew
  `nlohmann` includes since 2026-12-13.
- Linux/WSL2: manual source builds (`build_llvm_plugin.sh`,
  `make`), driver invoked explicitly with
  `--semantic-leases-link-runtime`.
- Windows: MSYS2 CMake build (`sl-build-win` pattern), validated.
- Driver gaps found during planning: no `-c` compile-only
  handling (grep-verified 2026-12-13 — `-c` falls through to
  PASSTHROUGH and the driver still links a full executable flow);
  runtime linking is opt-in via flag.

## Design

`scripts/install.sh` (bash, `set -euo pipefail`):

1. **Discover toolchain**: honour `$CLANGXX`/`$LLVM_BIN`; else
   Darwin → `$(brew --prefix llvm)`, Linux → `/usr/lib/llvm-18`
   (then `llvm-config-*` search). Verify `clang++ --version`
   major ∈ {18, 20, 23} (tested set; warn otherwise, proceed).
2. **Build plugin** via `scripts/build_llvm_plugin.sh` with the
   discovered LLVM (records the toolchain in `prefix/env.sh`).
3. **Build + install runtime**: CMake install to `$PREFIX`
   (requires `install()` rules for lib + headers in
   `semantic-leases-v5_16/CMakeLists.txt` — add if missing;
   archive `libsemantic_leases.a` + shared lib + `include/`).
4. **Install driver + plugin**: copy `scripts/semantic-leases-clang.sh`
   → `$PREFIX/bin/semantic-leases-clang`, plugin `.so/.dylib` →
   `$PREFIX/lib/`, runtime archive → `$PREFIX/lib/`.
5. **Shims**: `$PREFIX/shim/{clang,clang++,cc,c++}` →
   `../bin/semantic-leases-clang` (the script already treats
   `.c`/`.cpp` uniformly; C++ mode is the superset). Shims source
   `$PREFIX/env.sh` first (baked `LLVM_BIN`/`CLANGXX` absolute
   paths prevent shim recursion).
6. **PATH**: print the one export line; `--path` appends a marked
   block to `~/.bashrc`/`~/.zshrc` (with `.bak` backup).
   `--uninstall` removes prefix + marked block.

Driver changes (prerequisite, separate commit):

- **Auto-link by default**: executable links append the runtime
  archive unless `--semantic-leases-no-runtime` given (invert
  today's opt-in `--semantic-leases-link-runtime`; keep the old
  flag accepted as a no-op for compatibility).
- **Compile-only `-c`**: detect `-c` → compile `opt.bc` to the
  `-o` object only, no runtime link flags, no contract-sidecar
  requirement changes (contract still emitted).
- `-shared` links: append runtime only if automating A1 symbols
  are needed — v1: treat like executables (archive is static,
  safe to link into shared libs).

Windows (phase 2, DONE): same script under MSYS2 bash via
`scripts/install.ps1` (shims are shell scripts — works for
MSYS2-shell builds; native cmd.exe builds documented as
unsupported, consistent with `docs/WINDOWS.md`). MSYS2 quirks
handled in-tree: plugin `.dll` built with g++ against LLVM
import libs, cached runtime archive built with g++ + `-lgomp`,
GCC `omp.h` staged for clang parsing, embedded records read
from the PE `sem_leas` section.

## Acceptance gate

Clean WSL environment (fresh `~/install_test` copy of the repo
tarball): run `bash install.sh --prefix /tmp/sl-install --path`
(in a scratch shell rc), then in `demo/benefit` build with plain

```bash
clang++ -O2 -o benefit_demo benefit_demo.cpp -I semantic-leases-v5_16/include
```

(no driver name, no plugin flag, no runtime link flag) →
binary runs with identical results and a contract was emitted.
Repeat for `demo/pic_sim` (needs `-fopenmp`, forwarded by shim).

## Estimates / risks

install.sh + shims 1–2 d; driver auto-link/-c 1 d; CMake install
rules 0.5 d; acceptance + docs 0.5 d. Risks: CMake compiler
caching (document fresh build dir / `CMAKE_CXX_COMPILER` shim
path), PATH precedence surprises (shim dir documented first),
LLVM major drift (installer warns outside tested set; plugin
rebuild per toolchain is automatic).

## Out of scope

Prebuilt bottles/binaries per LLVM major (needs CI release
pipeline + signing decision), distro packages (deb/PKGBUILD),
auto-provisioning a bundled LLVM toolchain download (~GBs;
only if system-clang discovery proves too fragile in practice).
