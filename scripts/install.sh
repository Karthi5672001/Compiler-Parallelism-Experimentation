#!/usr/bin/env bash
# One-command installer (docs/plans/INSTALLER.md).
#
#   bash scripts/install.sh [--prefix DIR] [--path] [--uninstall]
#       [--llvm-bin DIR]
#
# Builds the LLVM plugin against the discovered toolchain, installs
# the runtime (CMake install rules) under the prefix, copies the
# driver + runtime sources the driver's archive cache needs, and
# creates ccache-style shims (clang/clang++/cc/c++) that invoke the
# driver with the discovered toolchain baked in. Afterwards, with
# the shim directory on PATH, plain `clang++` builds emit contracts,
# link the runtime automatically, and (via INDIRECT_UPDATE_AUTOMATE=1
# in env.sh) dispatch eligible loops through the leased pipeline --
# zero changes to user source or build files.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
PREFIX="${SL_PREFIX:-$HOME/.semantic-leases}"
LLVMBIN_ARG=""
DO_PATH=0
DO_UNINSTALL=0

usage() {
  echo "usage: install.sh [--prefix DIR] [--path] [--uninstall] [--llvm-bin DIR]"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) shift; PREFIX="${1:?--prefix needs a value}" ;;
    --prefix=*) PREFIX="${1#*=}" ;;
    --path) DO_PATH=1 ;;
    --uninstall) DO_UNINSTALL=1 ;;
    --llvm-bin) shift; LLVMBIN_ARG="${1:?--llvm-bin needs a value}" ;;
    --llvm-bin=*) LLVMBIN_ARG="${1#*=}" ;;
    --help|-h) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

OS=$(uname -s)

remove_path_block() {
  local rc="$1"
  [[ -f "$rc" ]] || return 0
  python3 - "$rc" <<'PYEOF'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
lines = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
out, skip = [], False
for line in lines:
    if line.startswith("# semantic-leases shim (install.sh)"):
        skip = True
        continue
    if skip and line.startswith("# semantic-leases shim end"):
        skip = False
        continue
    if not skip:
        out.append(line)
p.write_text("".join(out), encoding="utf-8")
PYEOF
}

add_path_block() {
  local rc="$1"
  [[ -f "$rc" ]] || return 0
  if grep -q "semantic-leases shim (install.sh)" "$rc" 2>/dev/null; then
    return 0
  fi
  cp "$rc" "$rc.bak-sl"
  {
    echo "# semantic-leases shim (install.sh)"
    echo "export PATH=\"$PREFIX/shim:\$PATH\""
    echo "# semantic-leases shim end"
  } >> "$rc"
  echo "added $PREFIX/shim to PATH in $rc (backup: $rc.bak-sl)"
}

if [[ "$DO_UNINSTALL" == "1" ]]; then
  for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
    remove_path_block "$rc"
  done
  case "$PREFIX" in
    /|"") echo "error: refusing to remove '$PREFIX'" >&2; exit 1 ;;
  esac
  rm -rf "$PREFIX"
  echo "uninstalled semantic-leases from $PREFIX"
  exit 0
fi

# --- Toolchain discovery -------------------------------------------------
discover_llvm_bin() {
  if [[ -n "$LLVMBIN_ARG" ]]; then echo "$LLVMBIN_ARG"; return; fi
  if [[ -n "${LLVM_BIN:-}" ]]; then echo "$LLVM_BIN"; return; fi
  if [[ "$OS" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
    local p
    p="$(brew --prefix llvm 2>/dev/null || true)"
    if [[ -n "$p" && -x "$p/bin/clang++" ]]; then echo "$p/bin"; return; fi
  fi
  for d in /usr/lib/llvm-18/bin /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin \
           /ucrt64/bin /clang64/bin /mingw64/bin; do
    if [[ -x "$d/clang++" ]]; then echo "$d"; return; fi
  done
  if command -v clang++ >/dev/null 2>&1; then
    dirname "$(command -v clang++)"
    return
  fi
  echo ""
}

LLVM_BIN_DISC=$(discover_llvm_bin)
if [[ -z "$LLVM_BIN_DISC" || ! -x "$LLVM_BIN_DISC/clang++" ]]; then
  echo "error: no usable clang++ found." >&2
  echo "hint: macOS: brew install llvm libomp nlohmann-json ninja cmake" >&2
  echo "      Linux: sudo apt install clang llvm-18 llvm-18-dev libomp-18-dev nlohmann-json3-dev" >&2
  echo "      or pass --llvm-bin DIR / set LLVM_BIN." >&2
  exit 1
fi
# Make the discovered toolchain's tools (cmake/ninja/opt) findable
# for the build steps below (MSYS2 login shells may not PATH them).
export PATH="$LLVM_BIN_DISC:$PATH"
CLANGVER=$("$LLVM_BIN_DISC/clang++" --version | head -1)
MAJOR=$(echo "$CLANGVER" | sed -E 's/.*clang version ([0-9]+).*/\1/')
case "$MAJOR" in
  18|20|23) ;;
  *) echo "warning: clang major $MAJOR is outside the tested set {18, 20, 23}; proceeding" >&2 ;;
esac
echo "toolchain: $CLANGVER"
echo "prefix:    $PREFIX"

# --- Build plugin ---------------------------------------------------------
case "$OS" in
  MINGW*|MSYS*|CYGWIN*)
    # MSYS2 clang++ mis-resolves libstdc++ headers (GCC headers plus
    # a missing UCRT include_next target); g++ builds the plugin
    # cleanly against the same LLVM headers and libstdc++ ABI that
    # MSYS2 clang targets by default.
    if command -v g++ >/dev/null 2>&1; then export CXX="${CXX:-g++}"; fi
    ;;
esac
echo "== building LLVM plugin =="
LLVM_BIN="$LLVM_BIN_DISC" bash "$ROOT/scripts/build_llvm_plugin.sh"
PLUGIN_SRC=""
# Prefer the platform's extension: a stale plugin from another OS
# (e.g. a .dylib left by a Mac bundle) may sit in-tree and must not
# shadow the one just built.
case "$OS" in
  MINGW*|MSYS*|CYGWIN*) PLUGIN_EXTS="dll so dylib" ;;
  Darwin*)              PLUGIN_EXTS="dylib so dll" ;;
  *)                    PLUGIN_EXTS="so dylib dll" ;;
esac
for ext in $PLUGIN_EXTS; do
  for cand in "$ROOT/compiler/IndirectUpdatePass.$ext" \
              "$ROOT/llvm/IndirectUpdatePass.$ext"; do
    if [[ -f "$cand" ]]; then PLUGIN_SRC="$cand"; break 2; fi
  done
done
if [[ -z "$PLUGIN_SRC" ]]; then
  echo "error: plugin build produced no library under compiler/ or llvm/" >&2
  exit 1
fi
PLUGIN_EXT="${PLUGIN_SRC##*.}"

# --- Build + install runtime (CMake) --------------------------------------
echo "== building runtime (CMake install) =="
BUILD_DIR=$(mktemp -d)
trap 'rm -rf "$BUILD_DIR"' EXIT
cmake -S "$ROOT/semantic-leases-v5_16" -B "$BUILD_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release -G Ninja \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DLLVM_BIN="$LLVM_BIN_DISC" > /dev/null
cmake --build "$BUILD_DIR/build" -j > /dev/null
cmake --install "$BUILD_DIR/build" > /dev/null

# --- Layout the driver expects --------------------------------------------
mkdir -p "$PREFIX/bin" "$PREFIX/lib" "$PREFIX/shim" "$PREFIX/scripts" \
  "$PREFIX/semantic-leases-v5_16/include" "$PREFIX/semantic-leases-v5_16/src"
cp "$PLUGIN_SRC" "$PREFIX/lib/IndirectUpdatePass.$PLUGIN_EXT"
cp "$ROOT/scripts/semantic-leases-clang.sh" "$PREFIX/bin/semantic-leases-clang"
chmod +x "$PREFIX/bin/semantic-leases-clang"
# The installed driver sources llvm_env.sh from its own directory
# (repo layout: scripts/; installed layout: $PREFIX/bin/).
cp "$ROOT/scripts/llvm_env.sh" "$PREFIX/bin/llvm_env.sh"
cp "$ROOT/scripts/llvm_env.sh" "$PREFIX/scripts/llvm_env.sh"
cp "$ROOT/semantic-leases-v5_16"/include/*.hpp \
   "$ROOT/semantic-leases-v5_16"/include/*.h \
   "$PREFIX/semantic-leases-v5_16/include/" 2>/dev/null || \
  cp "$ROOT/semantic-leases-v5_16"/include/* "$PREFIX/semantic-leases-v5_16/include/"
cp "$ROOT/semantic-leases-v5_16"/src/*.cpp \
   "$ROOT/semantic-leases-v5_16"/src/*.hpp \
   "$ROOT/semantic-leases-v5_16"/src/*.mm \
   "$PREFIX/semantic-leases-v5_16/src/" 2>/dev/null || true

cat > "$PREFIX/env.sh" <<EOF
# Generated by install.sh -- semantic-leases toolchain environment.
export LLVM_BIN="$LLVM_BIN_DISC"
export CLANGXX="$LLVM_BIN_DISC/clang++"
export OPT="$LLVM_BIN_DISC/opt"
export PLUGIN="$PREFIX/lib/IndirectUpdatePass.$PLUGIN_EXT"
: "\${INDIRECT_UPDATE_AUTOMATE:=1}"
export INDIRECT_UPDATE_AUTOMATE
EOF

for name in clang clang++ cc c++; do
  cat > "$PREFIX/shim/$name" <<EOF
#!/usr/bin/env bash
# semantic-leases shim (generated by install.sh) -- do not edit.
source "$PREFIX/env.sh"
exec "$PREFIX/bin/semantic-leases-clang" "\$@"
EOF
  chmod +x "$PREFIX/shim/$name"
done

if [[ "$DO_PATH" == "1" ]]; then
  add_path_block "$HOME/.bashrc"
  add_path_block "$HOME/.zshrc"
fi

cat <<EOF

installed: $PREFIX
  plugin:  $PREFIX/lib/IndirectUpdatePass.$PLUGIN_EXT ($CLANGVER)
  driver:  $PREFIX/bin/semantic-leases-clang
  shims:   $PREFIX/shim/{clang,clang++,cc,c++}

to use (per shell):
  export PATH="$PREFIX/shim:\$PATH"

verify:
  PATH="$PREFIX/shim:\$PATH" clang++ --help >/dev/null \\
      --semantic-leases-automate 2>/dev/null || true
  cd demo/automated && PATH="$PREFIX/shim:\$PATH" \\
      clang++ -O2 -I ../../semantic-leases-v5_16/include -o /tmp/auto_demo auto_demo.cpp \\
      && /tmp/auto_demo

uninstall: bash scripts/install.sh --prefix "$PREFIX" --uninstall
EOF
echo "INSTALL DONE: $PREFIX"
