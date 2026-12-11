# Shared discovery for the LLVM frontend.
#
# Source this after setting ROOT to the repository root. It supports
# both layouts used by this project:
#
#   working tree:  compiler/indirect_update_pass.cpp
#   export archive: llvm/indirect_update_pass.cpp
#
# Callers may override any value before sourcing:
#   LLVM_DIR, LLVM_BIN, LLVM_CONFIG, CLANGXX, OPT, PLUGIN.
#
# Discovery is portable: Homebrew paths are only a fallback, so Linux
# and WSL2 installs resolve through llvm-config or PATH. The plugin
# suffix is discovered, so macOS (.dylib) and Linux (.so) builds use
# the same scripts.

if [[ -z "${ROOT:-}" ]]; then
  echo "llvm_env.sh: ROOT must be set" >&2
  return 1 2>/dev/null || exit 1
fi

if [[ -z "${LLVM_DIR:-}" ]]; then
  for candidate in "$ROOT/compiler" "$ROOT/llvm"; do
    if [[ -d "$candidate" ]]; then
      LLVM_DIR="$candidate"
      break
    fi
  done
fi

# Pick one coherent LLVM toolchain. macOS defaults to the Homebrew keg
# (which also built the plugin) because a dev-build llvm-config on PATH
# may not match; Linux resolves llvm-config from PATH. Explicit
# LLVM_BIN/LLVM_CONFIG always win.
if [[ -z "${LLVM_BIN:-}" ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    if [[ -x /opt/homebrew/opt/llvm/bin/opt ]]; then
      LLVM_BIN=/opt/homebrew/opt/llvm/bin
    elif [[ -x /usr/local/opt/llvm/bin/opt ]]; then
      LLVM_BIN=/usr/local/opt/llvm/bin
    fi
  fi
fi
if [[ -z "${LLVM_BIN:-}" ]]; then
  if [[ -z "${LLVM_CONFIG:-}" ]]; then
    if command -v llvm-config >/dev/null 2>&1; then
      LLVM_CONFIG=$(command -v llvm-config)
    elif [[ -x /opt/homebrew/opt/llvm/bin/llvm-config ]]; then
      LLVM_CONFIG=/opt/homebrew/opt/llvm/bin/llvm-config
    elif [[ -x /usr/local/opt/llvm/bin/llvm-config ]]; then
      LLVM_CONFIG=/usr/local/opt/llvm/bin/llvm-config
    fi
  fi
  if [[ -n "${LLVM_CONFIG:-}" && -x "$LLVM_CONFIG" ]]; then
    LLVM_BIN=$("$LLVM_CONFIG" --bindir 2>/dev/null)
  fi
fi

if [[ -z "${CLANGXX:-}" ]]; then
  if [[ -n "${LLVM_BIN:-}" && -x "$LLVM_BIN/clang++" ]]; then
    CLANGXX="$LLVM_BIN/clang++"
  elif command -v clang++ >/dev/null 2>&1; then
    CLANGXX=$(command -v clang++)
  elif command -v clang >/dev/null 2>&1; then
    CLANGXX=$(command -v clang)
  fi
fi

if [[ -z "${OPT:-}" ]]; then
  if [[ -n "${LLVM_BIN:-}" && -x "$LLVM_BIN/opt" ]]; then
    OPT="$LLVM_BIN/opt"
  elif command -v opt >/dev/null 2>&1; then
    OPT=$(command -v opt)
  fi
fi

if [[ -z "${PLUGIN:-}" && -n "${LLVM_DIR:-}" ]]; then
  for ext in dylib so dll; do
    if [[ -f "$LLVM_DIR/IndirectUpdatePass.$ext" ]]; then
      PLUGIN="$LLVM_DIR/IndirectUpdatePass.$ext"
      break
    fi
  done
fi
