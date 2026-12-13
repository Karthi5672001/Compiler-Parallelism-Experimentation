# Developing Semantic Leases on a Windows PC

Three paths exist. **WSL2 is the supported, verified route** — it is
the same Linux toolchain path that `scripts/verify_linux_vm.sh`
executes successfully on macOS (Ubuntu 24.04 ARM64 VM, LLVM 18).
**Docker + Ubuntu 24.04 (Path B) is likewise verified**, on x86_64
(Windows PC, 2026-12-11), and needs no WSL distro install.
Native Windows (MSYS2/UCRT64) is **verified as of 2026-12-13**
(Path C below, incl. the one-command `scripts/install.ps1`);
pure MSVC/cmd.exe builds remain unsupported.

## Path A (recommended): WSL2 + Ubuntu

### 1. Install WSL2 (host side, one time)

Windows 10 (2004+) or Windows 11, from an **elevated** PowerShell:

```powershell
wsl --install -d Ubuntu
```

Reboot if prompted, then launch Ubuntu once to create your user.
Alternatively run `scripts/windows/setup_wsl2.ps1` from an elevated
PowerShell — it performs the same check/install and prints the next
steps.

Distros installed via `--import` (tarball fallback above) have no
first-run user and default to root. To create a normal user, run
inside Ubuntu as root once:

```bash
sudo useradd -m -s /bin/bash <username>
sudo usermod -aG sudo <username>
printf '[user]\ndefault=<username>\n' | sudo tee /etc/wsl.conf
```

then `wsl --terminate Ubuntu` on the host so the default applies.

### 2. Install the toolchain (inside Ubuntu)

```bash
sudo apt update
sudo apt install -y clang llvm llvm-dev libomp-dev \
  nlohmann-json3-dev make cmake ninja-build python3 git curl file \
  libmlir-18-dev mlir-18-tools
```

This is the package set used by the VM verification (plus cmake /
ninja / git for development). `llvm-dev` provides `llvm-config`,
`opt-18`, `clang-18` and `FileCheck` under `/usr/lib/llvm-18/bin`,
which `scripts/llvm_env.sh` discovers automatically.
`libmlir-18-dev` + `mlir-18-tools` are only needed for the MLIR
driver (step 4, optional); `mlir-18-tools` is mandatory there
because Ubuntu's `MLIRTargets.cmake` references the `mlir-pdll` /
`mlir-translate` binaries it ships, and CMake configure fails
without them.

### 3. Get the code into the Linux filesystem

Unzip `export_latest.zip` **inside WSL** (e.g. `~/work/`), not on
`/mnt/c/...` — builds on the Windows mount are slow and file
permission semantics differ:

```bash
mkdir -p ~/work && cd ~/work
unzip ~/export_latest.zip        # adjust path to where you saved it
cd export_latest
```

### 4. Build and verify (exactly the VM-verified commands)

```bash
bash scripts/build_llvm_plugin.sh
make -C semantic-leases-v5_16 gate
./semantic-leases-v5_16/contract_test --executor-tests
./semantic-leases-v5_16/contract_test --metal-tests   # prints SKIP, exit 0
bash tests/run_tests.sh                               # full suites
```

Expected: plugin builds as `llvm/IndirectUpdatePass.so`, `make gate`
ends with `Result correct: YES`, executor/Stage-5 tests pass, and
the Metal tests report `SKIP` (stub — no Metal on Linux/Windows).

Optional MLIR driver (needs the `libmlir-18-dev` + `mlir-18-tools`
packages from step 2, or a source LLVM build):

```bash
cmake -S mlir -B mlir/build \
  -DMLIR_DIR="$(llvm-config --prefix)/lib/cmake/mlir" \
  -DLLVM_DIR="$(llvm-config --prefix)/lib/cmake/llvm"
cmake --build mlir/build --target semantic-leases-opt -j
```

### 5. Day-to-day development in WSL2

- Work in `~/work/export_latest` (or clone your own fork/copy — the
  archive is a snapshot, not a git repo).
- Rebuild loop: `bash scripts/build_llvm_plugin.sh` after pass
  changes; `make -C semantic-leases-v5_16 gate` after runtime changes.
- VS Code: install the **WSL** extension and open the folder from
  inside Ubuntu (`code .` in the WSL shell) so IntelliSense/toolchains
  use the Linux filesystem.
- Keep line endings LF (the archive ships LF; editors on the Windows
  side should not convert `.sh` files to CRLF or bash will fail).
- `scripts/verify_linux_vm.sh` in the archive is the macOS-side
  verifier; on Windows you are already on the verified path — the
  equivalent local check is step 4 above.

## Path B (verified on a Windows PC): Docker + Ubuntu 24.04

Useful when no WSL Ubuntu distro is installed but Docker Desktop is
available. Verified 2026-12-11 on an x86_64 Windows PC (Docker
Desktop, Ubuntu 24.04, LLVM 18.1.3): plugin, gate, MLIR driver and
the full `tests/run_tests.sh` suite pass; `--metal-tests` SKIPs.

```powershell
docker pull ubuntu:24.04
docker run -d --name sl-pc ubuntu:24.04 sleep infinity
docker exec sl-pc bash -c 'export DEBIAN_FRONTEND=noninteractive && apt-get update -qq && apt-get install -y -qq clang llvm llvm-dev libomp-dev nlohmann-json3-dev cmake make ninja-build python3 git file libmlir-18-dev mlir-18-tools zlib1g-dev libzstd-dev'
```

Copy the source tree into the container's Linux filesystem (not a
bind mount — the tree's scripts keep LF endings, and build outputs
stay out of the Windows tree) and build there:

```powershell
docker exec sl-pc mkdir -p /work
docker cp "C:\path\to\Compiler work\compiler" sl-pc:/work/compiler
docker cp "C:\path\to\Compiler work\mlir" sl-pc:/work/mlir
docker cp "C:\path\to\Compiler work\scripts" sl-pc:/work/scripts
docker cp "C:\path\to\Compiler work\semantic-leases-v5_16" sl-pc:/work/semantic-leases-v5_16
docker cp "C:\path\to\Compiler work\tests" sl-pc:/work/tests
docker exec sl-pc bash -c 'cd /work && bash scripts/build_llvm_plugin.sh'
docker exec sl-pc bash -c 'cd /work && make -C semantic-leases-v5_16 gate'
docker exec sl-pc bash -c 'cmake -S /work/mlir -B /work/mlir/build -G Ninja -DMLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir -DLLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm && cmake --build /work/mlir/build --target semantic-leases-opt -j'
docker exec sl-pc bash -c 'bash /work/tests/run_tests.sh'
```

Source edits are made on the Windows side and copied back in with
`docker cp <file> sl-pc:/work/<path>`; the container filesystem is
scratch. Stop it with `docker stop sl-pc` when done.

For NVPTX development, start the container with GPU access instead
(Docker Desktop passes the host NVIDIA GPU through via DXG; verified
on an RTX 5090, driver 621.40):

```powershell
docker run -d --name sl-gpu --gpus all ubuntu:24.04 sleep infinity
```

The NVPTX backend loads `libcuda` by dlopen and JIT-compiles its
embedded sm_90 PTX with the host driver, so no CUDA toolkit is
needed in the guest. It executes conflict-free, integer-atomic and
staged windows. In this Docker/WSL shim `cuMemAlloc` is rejected
(`CUDA_ERROR_INVALID_CONTEXT`); the backend probes once at startup
and falls back to managed allocations automatically, quiescing
streams before host-touching managed pages (touching them while a
kernel is in flight segfaults the shim — reproduced standalone).
`./semantic-leases-v5_16/contract_test --nvptx-tests` is the
hardware gate (SKIP + exit 0 without a GPU);
`./semantic-leases-v5_16/contract_test 200000 mixed contract_from_llvm.json --nvptx`
runs cost-aware (add `--nvptx-force` or `--nvptx-pipeline` to force
GPU execution; `--nvptx-sweep` recalibrates the cost terms,
`--nvptx-holdout` refits with held-out scoring, `--nvptx-energy`
reports NVML board-power energy, and `--nvptx-fp-repro` checks the
bitwise-reproducible FP kernels). Launch sequences are CUDA-graph
captured automatically when the driver supports it
(`SL_NVPTX_GRAPHS=0` disables).

## Path C: native Windows via MSYS2 (verified 2026-12-13)

One-command install (PowerShell wrapper around `scripts/install.sh`):

```powershell
# once, in an MSYS2 UCRT64 shell:
pacman -S mingw-w64-ucrt-x86_64-clang mingw-w64-ucrt-x86_64-llvm `
          mingw-w64-ucrt-x86_64-nlohmann-json ninja cmake
# then, from PowerShell at the repo root:
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

Verified end-to-end on this PC (MSYS2 at `%USERPROFILE%\msys64`,
clang/LLVM 23.1.7): plugin `.dll` builds, the runtime CMake
build + `contract_test` suites pass (6/6 CTest, executor 141
PASS), the shim `clang++` builds `demo/automated` with leased
execution (CF=500) and the benefit demo correctly. Known MSYS2
quirks, all handled in-tree: MSYS2 clang ships no libomp
headers/libs, so the plugin and the driver's cached runtime
archive build with g++ (`-lgomp` linked) and the driver stages
GCC's `omp.h` alone for clang source parsing; the plugin links
the LLVM import libs directly (no host-symbol resolution).

What is known:

- **CMake is the only plausible route** (the Makefile and bash scripts
  require a POSIX shell; use WSL2 or MSYS2 for those). Requirements:
  Visual Studio 2022 C++ workload (or ClangCL), the Windows LLVM
  binaries (same major version as your `opt`), and `nlohmann/json.hpp`
  (vcpkg: `vcpkg install nlohmann-json:x64-windows`).

  ```powershell
  cmake -S semantic-leases-v5_16 -B build `
    -DLLVM_BIN="C:\Program Files\LLVM\bin" `
    -DCMAKE_TOOLCHAIN_FILE="C:\vcpkg\scripts\buildsystems\vcpkg.cmake"
  cmake --build build --config Release
  build\Release\contract_test.exe --executor-tests
  ```

- **Embedded metadata on PE/COFF works** (since 2026-12-13): the
  pass names the record section `sem_leas` on Windows triples
  (COFF names are 8 bytes) and `src/metadata.cpp` walks the main
  image's PE section table, so A1 automation dispatches by hash
  natively on Windows; the JSON contract path remains available.
- **Metal is unavailable** (stub): `--metal-tests` prints SKIP,
  `--metal` reports unavailable; CPU/near-memory paths unaffected.
- **The LLVM pass plugin** builds as a `.dll` via
  `scripts/build_llvm_plugin.sh` under MSYS2 (g++ + LLVM import
  libs linked directly, so no host-exported-symbols requirement).
  A pure MSVC/clang-cl build matching a distribution `opt` remains
  untested.
- The atomic thread pool has an MSVC fallback (`_InterlockedAdd64`
  in `src/backends.cpp`), but other MSVC-specific issues may surface
  first. Treat native Windows as a porting task, not a verified
  configuration.

## Troubleshooting (WSL2 path)

| Symptom | Fix |
|---|---|
| `wsl: command not found` / install hangs | Re-run elevated `wsl --install -d Ubuntu`; reboot once |
| apt lock stalls (`Waiting for cache lock`) | Wait, or `sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer` then retry (the VM script waits on the dpkg lock the same way) |
| `Failed to load passes … Request ignored` from `opt` | Your LLVM was built without exported plugin symbols; use the distribution LLVM from apt (verified) |
| `FileCheck not found` in MLIR tests | `apt install llvm-18-tools` or set `FILECHECK=/usr/lib/llvm-18/bin/FileCheck` |
| Build very slow | Move the tree off `/mnt/c` into `~/work` (see step 3) |
| CRLF errors in `.sh` scripts (`$'\r': command not found`) | Convert to LF: `sed -i 's/\r$//' scripts/*.sh tests/**/*.sh` or fix editor settings |
| CMake: imported target "mlir-pdll" references a missing file | `sudo apt install -y mlir-18-tools` (Ubuntu splits the MLIR tools out of `libmlir-18-dev`) |
| `opt` parse error (`expected type`) in `metadata/*.ll` | Stale IR generated by a different LLVM version; delete `semantic-leases-v5_16/metadata/*.ll` and rebuild — `make` regenerates them |
| `wsl --install` fails with `E_ACCESSDENIED` at the download step (elevated and not) | Installer download path is blocked on some systems. Bypass it: download `ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz` from `https://cloud-images.ubuntu.com/wsl/releases/24.04/current/`, then `wsl --import Ubuntu "$env:LOCALAPPDATA\WSL\Ubuntu" <tarball> --version 2` |
