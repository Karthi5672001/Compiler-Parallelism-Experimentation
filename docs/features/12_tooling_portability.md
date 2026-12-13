# 12 — Tooling, C ABI, and PC Portability

## What it does
- **Driver wrapper** `scripts/semantic-leases-clang.sh`: compiles
  one TU to IR, runs the pass, links (single-TU v1; -I/-D not
  forwarded to IR generation — documented in the script).
- **C ABI** (`include/semantic_leases_c.h`, `src/c_api.cpp`):
  minimal thread-per-context interface (`sl_run_workload` etc.),
  verified from Python ctypes (CPU path; Metal-from-Python has
  a documented GPUCompiler quirk).
- **Builds**: Makefile + CMake + presets; toolchain discovery
  (Homebrew LLVM/libomp on macOS, system LLVM on Linux), Metal
  stub on non-Apple, bash test scripts.
- **Windows**: WSL2 is the supported path (`docs/WINDOWS.md`,
  `scripts/windows/setup_wsl2.ps1`); native MSVC/PE unsupported
  by design. Linux build verified in ARM64 Ubuntu VM
  (`scripts/verify_linux_vm.sh`); native x86_64 run not claimed.
- **CI**: `.github/workflows/ci.yml` (macOS + Linux jobs;
  not yet executed on hosted runners — no remote push here).

## Why written this way
Portability is structured as *discovery*, not assumption: one
coherent LLVM toolchain per host (mixing system clang with a
different LLVM's opt produces incompatible IR — a real failure
mode encountered). The Metal stub keeps the scheduler and
default executor reference-free of Apple frameworks.

## PC bundle
`pc_transfer/` (built 2026-12-12) carries this tree to the
Windows machine; `pc_transfer/MANIFEST.md` + `docs/AGENT_MESSAGE.md`
list contents and the PC-only NVPTX files that must be
preserved from the Windows tree.
