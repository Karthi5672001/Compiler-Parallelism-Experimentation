#!/usr/bin/env bash
# semantic-leases-clang: drop-in compiler driver for the Semantic
# Leases pass. Compiles C++ sources to LLVM IR (one per TU), links
# them with llvm-link, runs the indirect-update pass over the
# linked module (emitting the semantic-requirements contract and
# embedded metadata records), then compiles and links the output.
#
# Usage:
#   scripts/semantic-leases-clang.sh [flags] -o <prog> <src1.cpp> [src2.cpp ...]
#       [--semantic-leases-out=<contract.json>]
#       [--semantic-leases-no-link]
#       [--semantic-leases-link-runtime]
#
# -I/-D/-std= flags are forwarded to the IR-generation step.
# Other flags go to the final link. IR generation always uses -O0
# with value names preserved (pass requirement); optimization
# happens on the annotated IR at link time. The pass is
# annotation-only (contracts/metadata; no code transformation),
# so the output executable is semantically a plain clang++ build.
#
# --semantic-leases-link-runtime builds (and caches) a static
# archive from semantic-leases-v5_16 core runtime sources and
# links it, for programs that call the runtime API directly.
#
# Limitations: C++ sources only; one module link per invocation;
# runtime archive rebuilt only when its sources change (hash-keyed
# cache under ${TMPDIR:-/tmp}/semantic-leases-runtime).
# Response files (@file) are expanded (whitespace-separated words,
# no quoting). Depfiles: -MD/-MMD/-MF are honoured; per-TU .d rules
# are concatenated into ${OUT}.d (or the -MF path) with the
# intermediate .ll targets.
set -euo pipefail

# Resolve symlinks in $0 (Homebrew bin/ symlinks into libexec/)
# so HERE/ROOT name the real install/repo layout.
DRIVER_PATH="$0"
while [[ -L "$DRIVER_PATH" ]]; do
  link_dir=$(cd "$(dirname "$DRIVER_PATH")" && pwd)
  DRIVER_PATH=$(readlink "$DRIVER_PATH")
  [[ "$DRIVER_PATH" != /* ]] && DRIVER_PATH="$link_dir/$DRIVER_PATH"
done
HERE=$(cd "$(dirname "$DRIVER_PATH")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
source "$HERE/llvm_env.sh"

usage() {
  echo "usage: semantic-leases-clang.sh [flags] -o <prog> <src1.cpp> [src2.cpp ...]"
  echo "  --semantic-leases-out=<contract.json>  contract sidecar path"
  echo "  --semantic-leases-no-link              emit annotated bitcode to -o"
  echo "  --semantic-leases-link-runtime         link the runtime archive (default on)"
  echo "  --semantic-leases-no-runtime           do not link the runtime archive"
  echo "  --semantic-leases-automate             insert preheader dispatch (A1)"
  echo "  -I/-D/-std=...                         forwarded to IR generation"
  echo "  -MD/-MMD/-MF <file>                    depfile generation"
  echo "  @file                                  response file (whitespace-split)"
  echo "  other flags                            forwarded to the final link"
}

# SHA-256 hex digest (first 16 chars) of stdin, portable:
# macOS ships shasum, Linux/MSYS2 ship sha256sum, openssl fallback.
sha256_fp() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | cut -c1-16
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum | cut -c1-16
  else
    openssl dgst -sha256 | awk '{print $NF}' | cut -c1-16
  fi
}

# Expand response files (@file: whitespace-separated words).
EXPANDED=()
for arg in "$@"; do
  if [[ "$arg" == @* && -f "${arg:1}" ]]; then
    while IFS= read -r word; do
      [[ -n "$word" ]] && EXPANDED+=("$word")
    done < <(tr ' \t\r' '\n' < "${arg:1}")
  else
    EXPANDED+=("$arg")
  fi
done
set -- ${EXPANDED[@]+"${EXPANDED[@]}"}

OUT=""
CONTRACT=""
NO_LINK=0
LINK_RUNTIME=1
AUTOMATE=0
COMPILE_ONLY=0
SHARED=0
OUT_SET=0
DEP_MODE=""
DEP_FILE=""
SOURCES=()
PASSTHROUGH=()
IRFLAGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    -MD) DEP_MODE="-MD" ;;
    -MMD) DEP_MODE="-MMD" ;;
    -MF) shift; DEP_FILE="${1:?}" ;;
    -MF*) DEP_FILE="${1#-MF}" ;;
    --semantic-leases-out=*) CONTRACT="${1#*=}" ;;
    --semantic-leases-out) shift; CONTRACT="${1:?--semantic-leases-out needs a value}" ;;
    --semantic-leases-no-link) NO_LINK=1 ;;
    --semantic-leases-link-runtime) LINK_RUNTIME=1 ;;
    --semantic-leases-no-runtime) LINK_RUNTIME=0 ;;
    --semantic-leases-automate) AUTOMATE=1 ;;
    -o) shift; OUT="${1:?}"; OUT_SET=1 ;;
    -o*) OUT="${1#-o}"; OUT_SET=1 ;;
    -c) COMPILE_ONLY=1; PASSTHROUGH+=("$1") ;;
    -shared) SHARED=1; PASSTHROUGH+=("$1") ;;
    -I|-D) IRFLAGS+=("$1$2"); PASSTHROUGH+=("$1$2"); shift ;;
    -I*|-D*|-std=*|-g*|-fopenmp*) IRFLAGS+=("$1"); PASSTHROUGH+=("$1") ;;
    *.c|*.cc|*.cpp|*.cxx) SOURCES+=("$1") ;;
    *) PASSTHROUGH+=("$1") ;;
  esac
  shift
done

if [[ ${#SOURCES[@]} -lt 1 ]]; then
  echo "usage: semantic-leases-clang.sh [flags] -o <prog> <src.cpp>..." >&2
  echo "error: at least one source file is required" >&2
  exit 2
fi
if [[ -z "$OUT" ]]; then OUT="a.out"; fi
if [[ -z "$CONTRACT" ]]; then CONTRACT="contract_from_llvm.json"; fi
if [[ -z "${PLUGIN:-}" || ! -f "$PLUGIN" ]]; then
  echo "error: Semantic Leases plugin not found (build it with scripts/build_llvm_plugin.sh)" >&2
  exit 1
fi

# macOS/Homebrew: nlohmann-json headers live outside clang's
# default search path. Add them to TU IR flags and (via RT_EXTRA)
# the runtime-archive compiles below, when present.
RT_EXTRA=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  for d in /opt/homebrew/include /usr/local/include; do
    if [[ -d "$d/nlohmann" ]]; then
      RT_EXTRA+=("-I$d")
      IRFLAGS+=("-I$d")
    fi
  done
fi
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    # MSYS2 clang has no omp.h, but the runtime header includes it
    # unconditionally. Stage GCC libgomp's omp.h alone (its full
    # internal include dir would shadow clang's stddef.h wrappers)
    # for source parsing; declarations only -- the archive is
    # built with g++ and -lgomp linked (see step 3).
    if command -v g++ >/dev/null 2>&1; then
      gcc_inc=$(g++ -print-file-name=include 2>/dev/null || true)
      if [[ -n "$gcc_inc" && -f "$gcc_inc/omp.h" ]]; then
        omp_stage="${TMPDIR:-/tmp}/semantic-leases-ompinc"
        mkdir -p "$omp_stage"
        if cp "$gcc_inc/omp.h" "$omp_stage/omp.h" 2>/dev/null; then
          IRFLAGS+=("-I$omp_stage")
        fi
      fi
    fi
    ;;
esac

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
CLANGXX_BIN="${CLANGXX:-${LLVM_BIN:-}/clang++}"
OPT_BIN="${OPT:-${LLVM_BIN:-}/opt}"
LLVMLINK_BIN="${LLVM_BIN:-}/llvm-link"

# 1. Per-TU bitcode (llvm-link cannot parse text IR with target
# directives on all versions, so stay in bitcode end-to-end).
BC_FILES=()
i=0
for SRC in "${SOURCES[@]}"; do
  BC="$TMP/tu$i.bc"
  DEP_FLAGS=()
  if [[ -n "$DEP_MODE" ]]; then
    DEP_FLAGS=("$DEP_MODE" -MF "$TMP/tu$i.d")
  fi
  "$CLANGXX_BIN" -O0 -fno-discard-value-names -Xclang -disable-O0-optnone \
    ${IRFLAGS[@]+"${IRFLAGS[@]}"} ${DEP_FLAGS[@]+"${DEP_FLAGS[@]}"} \
    -emit-llvm -S "$SRC" -o "$TMP/tu$i.ll"
  "$OPT_BIN" "$TMP/tu$i.ll" -o "$BC"
  BC_FILES+=("$BC")
  i=$((i+1))
done

if [[ -n "$DEP_MODE" ]]; then
  DEP_OUT="${DEP_FILE:-${OUT}.d}"
  cat "$TMP"/tu*.d > "$DEP_OUT"
fi

# 2. Link modules, run pass once over the linked module.
"$LLVMLINK_BIN" "${BC_FILES[@]}" -o "$TMP/linked.bc"
AUTOMATE_ENV=()
[[ "$AUTOMATE" == "1" ]] && AUTOMATE_ENV=(INDIRECT_UPDATE_AUTOMATE=1)
env INDIRECT_UPDATE_REQUIREMENTS_OUT="$CONTRACT" \
  ${AUTOMATE_ENV[@]+"${AUTOMATE_ENV[@]}"} \
  "$OPT_BIN" -load-pass-plugin="$PLUGIN" -passes=indirect-update \
  "$TMP/linked.bc" -o "$TMP/opt.bc" 2>"$TMP/opt.log" || {
    cat "$TMP/opt.log" >&2
    echo "error: indirect-update pass failed" >&2
    exit 1
  }
cat "$TMP/opt.log" >&2

if [[ "$NO_LINK" == "1" ]]; then
  cp "$TMP/opt.bc" "$OUT"
  echo "semantic-leases-clang: annotated IR at $OUT (contract: $CONTRACT)"
  exit 0
fi

# 3. Optional runtime archive (hash-cached).
# MSYS2/MinGW: clang ships no libomp headers/libs there (verified),
# while GCC libgomp is present. Build the cached archive with g++
# and link -lgomp; g++ objects mix cleanly with clang++ objects
# (shared libstdc++ / Itanium ABI on MinGW).
RT_CXX="$CLANGXX_BIN"
RT_OMP_LINK="-fopenmp"
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    if command -v g++ >/dev/null 2>&1; then
      RT_CXX="$(command -v g++)"
      RT_OMP_LINK="-lgomp"
    fi
    ;;
esac
RUNTIME_LIB=""
if [[ "$LINK_RUNTIME" == "1" && "$COMPILE_ONLY" != "1" && "$SHARED" != "1" ]]; then
  RT_DIR="$ROOT/semantic-leases-v5_16"
  CACHE_BASE="${TMPDIR:-/tmp}/semantic-leases-runtime"
  mkdir -p "$CACHE_BASE"
  HASH=$(cat "$RT_DIR"/include/semantic_leases.hpp "$RT_DIR"/src/backends.cpp \
        "$RT_DIR"/src/evidence.cpp "$RT_DIR"/src/execution.cpp \
        "$RT_DIR"/src/leases.cpp "$RT_DIR"/src/metadata.cpp \
        "$RT_DIR"/src/pipeline.cpp "$RT_DIR"/src/fp_segment.cpp \
        "$RT_DIR"/src/nvptx_backend.cpp "$RT_DIR"/src/dispatcher.cpp \
        "$RT_DIR"/src/c_api.cpp 2>/dev/null | sha256_fp)
  RUNTIME_LIB="$CACHE_BASE/libsl-$HASH-$(basename "$RT_CXX").a"
  if [[ ! -f "$RUNTIME_LIB" ]]; then
    RT_TMP=$(mktemp -d)
    for tu in backends evidence execution leases metadata pipeline fp_segment nvptx_backend dispatcher c_api; do
      "$RT_CXX" -std=c++17 -O2 -fopenmp -I"$RT_DIR/include" \
        ${RT_EXTRA[@]+"${RT_EXTRA[@]}"} \
        -I"${LLVM_BIN:-/opt/homebrew/opt/llvm}/include" \
        -c "$RT_DIR/src/$tu.cpp" -o "$RT_TMP/$tu.o"
    done
    if [[ "$(uname -s)" == "Darwin" ]]; then
      "$RT_CXX" -std=c++17 -O2 -fobjc-arc -fopenmp -I"$RT_DIR/include" \
        ${RT_EXTRA[@]+"${RT_EXTRA[@]}"} \
        -c "$RT_DIR/src/metal_backend.mm" -o "$RT_TMP/metal_backend.o"
    else
      "$RT_CXX" -std=c++17 -O2 -fopenmp -I"$RT_DIR/include" \
        ${RT_EXTRA[@]+"${RT_EXTRA[@]}"} \
        -c "$RT_DIR/src/metal_backend_stub.cpp" -o "$RT_TMP/metal_backend_stub.o"
    fi
    AR_BIN=$(command -v ar || true)
    if [[ -z "$AR_BIN" ]]; then AR_BIN="$(dirname "$RT_CXX")/ar"; fi
    "$AR_BIN" rcs "$RT_TMP/libsl.a" "$RT_TMP"/*.o
    mv "$RT_TMP/libsl.a" "$RUNTIME_LIB"
    rm -rf "$RT_TMP"
  fi
fi

# 4. Compile annotated IR and link.
LINK_FLAGS=()
if [[ -n "$RUNTIME_LIB" ]]; then
  LINK_FLAGS+=("$RUNTIME_LIB" "$RT_OMP_LINK")
  if [[ "$(uname -s)" == "Linux" ]]; then
    LINK_FLAGS+=(-ldl)
  fi
  if [[ "$(uname -s)" == "Darwin" ]]; then
    LINK_FLAGS+=(-framework Metal -framework Foundation
                 -L/opt/homebrew/opt/libomp/lib)
  fi
fi
if [[ "$COMPILE_ONLY" == "1" && "$OUT_SET" != "1" ]]; then
  OUT="$(basename "${SOURCES[0]}" | sed 's/\.[^.]*$//').o"
fi
"$CLANGXX_BIN" "$TMP/opt.bc" ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"} \
  ${LINK_FLAGS[@]+"${LINK_FLAGS[@]}"} -o "$OUT"
echo "semantic-leases-clang: built $OUT (contract: $CONTRACT, sources: ${#SOURCES[@]})"
