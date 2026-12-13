#!/bin/bash
# Build the LLVM Semantic Leases pass plugin.
#
# Works in both repository layouts (compiler/ or llvm/), discovers the
# platform suffix (.dylib on macOS, .so elsewhere), and honours:
#
#   SEMANTIC_LEASES_LLVM_DIR  frontend directory (compiler/ or llvm/)
#   SEMANTIC_LEASES_PLUGIN    explicit output path
#   LLVM_BIN                  directory containing opt/clang++/llvm-config
#   CXX                       compiler to use
#
# Usage: scripts/build_llvm_plugin.sh
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)

if [[ -n "${SEMANTIC_LEASES_LLVM_DIR:-}" ]]; then
  LLVM_DIR="$SEMANTIC_LEASES_LLVM_DIR"
fi
source "$HERE/llvm_env.sh"

if [[ -z "${LLVM_DIR:-}" || ! -d "$LLVM_DIR" ]]; then
  echo "error: LLVM frontend directory not found (compiler/ or llvm/)" >&2
  exit 1
fi
if [[ ! -f "$LLVM_DIR/indirect_update_pass.cpp" ]]; then
  echo "error: $LLVM_DIR/indirect_update_pass.cpp not found" >&2
  exit 1
fi

case "$(uname -s)" in
  Darwin) PLUGIN_SUFFIX=dylib ;;
  MINGW*|MSYS*|CYGWIN*) PLUGIN_SUFFIX=dll ;;
  *)      PLUGIN_SUFFIX=so ;;
esac
PLUGIN_OUT="${SEMANTIC_LEASES_PLUGIN:-$LLVM_DIR/IndirectUpdatePass.$PLUGIN_SUFFIX}"

if [[ -n "${CXX:-}" && ! -x "$CXX" ]]; then
  CXX=$(command -v "$CXX" || true)
fi
CXX_BIN="${CXX:-${CLANGXX:-}}"
if [[ -z "${CXX_BIN:-}" || ! -x "$CXX_BIN" ]]; then
  CXX_BIN=$(command -v clang++ || true)
fi
if [[ -z "$CXX_BIN" || ! -x "$CXX_BIN" ]]; then
  CXX_BIN=$(command -v g++ || true)
fi
if [[ -z "$CXX_BIN" ]]; then
  echo "error: no C++ compiler found (set CXX)" >&2
  exit 1
fi

# llvm-config may be given as a path or resolved from PATH.
if [[ -n "${LLVM_CONFIG:-}" && ! -x "$LLVM_CONFIG" ]]; then
  LLVM_CONFIG=$(command -v "$LLVM_CONFIG" 2>/dev/null || true)
fi
if [[ -z "${LLVM_CONFIG:-}" ]]; then
  LLVM_CONFIG="${LLVM_BIN:+$LLVM_BIN/llvm-config}"
fi
if [[ -z "${LLVM_CONFIG:-}" || ! -x "$LLVM_CONFIG" ]]; then
  LLVM_CONFIG=$(command -v llvm-config || true)
fi
if [[ -z "$LLVM_CONFIG" ]]; then
  echo "error: llvm-config not found (set LLVM_BIN or LLVM_CONFIG)" >&2
  exit 1
fi

CXXFLAGS=(-std=c++20 -shared -fPIC -Wall -Wextra)
if [[ "$(uname -s)" == "Darwin" ]]; then
  CXXFLAGS+=(-Wl,-undefined,dynamic_lookup)
fi
read -r -a LLVM_CXXFLAGS <<< "$("$LLVM_CONFIG" --cxxflags)"
# MSYS2/MinGW GCC: -isystem <ucrt include> placed before the C++
# stdlib directory breaks libstdc++'s #include_next <stdlib.h>
# chain (verified: fatal error). Keep -I as-is there.
WIN_LIBC=0
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) WIN_LIBC=1 ;;
esac
for flag in "${LLVM_CXXFLAGS[@]}"; do
  case "$flag" in
    -I*)
      # Treat LLVM headers as system headers so -Wall -Wextra reports
      # only issues in this pass, not in LLVM's own templates.
      if [[ "$WIN_LIBC" == "1" ]]; then
        CXXFLAGS+=("$flag")
      else
        CXXFLAGS+=(-isystem "${flag#-I}")
      fi
      ;;
    *)
      CXXFLAGS+=("$flag")
      ;;
  esac
done

LLVM_LINK_FLAGS=()
if [[ "$WIN_LIBC" == "1" ]]; then
  # Windows/MSYS2: plugin DLLs cannot resolve LLVM symbols from the
  # host opt.exe at load time; link the LLVM import libs directly.
  read -r -a _ldflags <<< "$("$LLVM_CONFIG" --ldflags)"
  read -r -a _libs <<< "$("$LLVM_CONFIG" --libs)"
  LLVM_LINK_FLAGS+=("${_ldflags[@]}" "${_libs[@]}")
fi

mkdir -p "$(dirname "$PLUGIN_OUT")"
"$CXX_BIN" "${CXXFLAGS[@]}" \
  "$LLVM_DIR/indirect_update_pass.cpp" \
  ${LLVM_LINK_FLAGS[@]+"${LLVM_LINK_FLAGS[@]}"} -o "$PLUGIN_OUT"

echo "Built $PLUGIN_OUT"
