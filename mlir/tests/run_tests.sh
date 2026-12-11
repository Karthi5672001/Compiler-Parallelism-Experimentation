#!/usr/bin/env bash
# MLIR pass test runner: executes each .mlir file's first RUN line,
# substituting the built tool and FileCheck.

set -u

HERE=$(dirname "$0")
DEFAULT_BIN="$HERE/../build/bin/semantic-leases-opt"
if [[ ! -x "$DEFAULT_BIN" ]]; then
  DEFAULT_BIN="$HERE/../build/tools/semantic-leases-opt/semantic-leases-opt"
fi
BIN=${SEMANTIC_LEASES_OPT:-$DEFAULT_BIN}

# FileCheck ships with LLVM but is not always on PATH (Homebrew keeps
# it keg-only). Reuse the shared discovery logic used by the other
# suites, then fall back to PATH.
if [[ -z "${FILECHECK:-}" ]]; then
  LLVM_ENV_ROOT=$(cd "$HERE/../.." && pwd)
  if [[ -f "$LLVM_ENV_ROOT/scripts/llvm_env.sh" ]]; then
    ROOT=$LLVM_ENV_ROOT
    source "$LLVM_ENV_ROOT/scripts/llvm_env.sh"
  fi
  if [[ -n "${LLVM_BIN:-}" && -x "$LLVM_BIN/FileCheck" ]]; then
    FILECHECK="$LLVM_BIN/FileCheck"
  elif command -v FileCheck >/dev/null 2>&1; then
    FILECHECK=$(command -v FileCheck)
  fi
fi

if [[ ! -x "$BIN" ]]; then
  echo "FAIL: semantic-leases-opt not found at $BIN (build it first)"
  exit 1
fi
if [[ -z "${FILECHECK:-}" || ! -x "$FILECHECK" ]]; then
  echo "FAIL: FileCheck not found (set FILECHECK or LLVM_BIN)"
  exit 1
fi

failures=0

for file in "$HERE"/*.mlir; do
  run=$(grep -m1 '^// RUN:' "$file" | sed 's|^// RUN: ||')
  if [[ -z "$run" ]]; then
    echo "SKIP: $(basename "$file") (no RUN line)"
    continue
  fi
  # Quote substituted paths: they may contain spaces.
  run=$(printf '%s' "$run" | sed \
    -e "s|%s|'$file'|g" \
    -e "s|semantic-leases-opt|'$BIN'|g" \
    -e "s|FileCheck|'$FILECHECK'|g")

  if eval "$run"; then
    echo "PASS: $(basename "$file")"
  else
    echo "FAIL: $(basename "$file")"
    failures=$((failures + 1))
  fi
done

# V7.0 embedded-metadata parity: the pass must embed a SEML record
# per region (Mach-O __DATA,__sem_leases / ELF sem_leases), matching
# the sidecar document, and the runtime reader must consume the
# object produced from it via mlir-translate -> LLVM IR -> object.
EMB_TMP=$(mktemp -d)
trap 'rm -rf "$EMB_TMP"' EXIT
EMB_ROOT=$(cd "$HERE/../.." && pwd)
ROOT=$EMB_ROOT
source "$EMB_ROOT/scripts/llvm_env.sh"
EMB_CLANGXX=${CLANGXX:-${LLVM_BIN:-}/clang++}
EMB_TRANSLATE=${MLIR_TRANSLATE:-}
if [[ -z "$EMB_TRANSLATE" ]]; then
  if [[ -n "${LLVM_BIN:-}" && -x "$LLVM_BIN/mlir-translate" ]]; then
    EMB_TRANSLATE="$LLVM_BIN/mlir-translate"
  else
    EMB_TRANSLATE=$(command -v mlir-translate || true)
  fi
fi
expected_section='sem_leases'
if [[ "$(uname -s)" == "Darwin" ]]; then
  expected_section='__DATA,__sem_leases'
fi

embedded_ok=1
expected_hash=""
if [[ -z "${EMB_TRANSLATE:-}" || ! -x "$EMB_TRANSLATE" ]]; then
  echo "SKIP: embedded MLIR metadata check (no mlir-translate; set MLIR_TRANSLATE)"
else
  SEMANTIC_LEASES_MLIR_OUT="$EMB_TMP/sidecar.json" "$BIN" \
    "$HERE/indirect_update.mlir" \
    -pass-pipeline='builtin.module(semantic-leases)' \
    -o "$EMB_TMP/out.mlir" 2>/dev/null || embedded_ok=0
  grep -q '__semantic_leases_region_1' "$EMB_TMP/out.mlir" 2>/dev/null || embedded_ok=0
  grep -q "$expected_section" "$EMB_TMP/out.mlir" 2>/dev/null || embedded_ok=0
  if [[ $embedded_ok -eq 1 ]]; then
    python3 - "$EMB_TMP/out.mlir" "$EMB_TMP/global.mlir" <<'PYEOF' || embedded_ok=0
import sys
src, dst = sys.argv[1], sys.argv[2]
lines = [l.strip() for l in open(src) if "__semantic_leases_region_1" in l]
if len(lines) != 1:
    sys.exit(1)
open(dst, "w").write("module {\n" + lines[0] + "\n}\n")
PYEOF
  fi
  if [[ $embedded_ok -eq 1 ]]; then
    "$EMB_TRANSLATE" "$EMB_TMP/global.mlir" --mlir-to-llvmir \
      -o "$EMB_TMP/global.ll" 2>/dev/null || embedded_ok=0
  fi
  if [[ $embedded_ok -eq 1 ]]; then
    "$EMB_CLANGXX" -c "$EMB_TMP/global.ll" -o "$EMB_TMP/global.o" \
      2>/dev/null || embedded_ok=0
  fi
  if [[ $embedded_ok -eq 1 ]]; then
    expected_hash=$(python3 - "$EMB_TMP/sidecar.json" "$EMB_TMP/global.o" <<'PYEOF' || embedded_ok=0
import json, struct, sys
sidecar = json.load(open(sys.argv[1]))
want = sidecar["regions"][0]["requirements_hash"]
data = open(sys.argv[2], "rb").read()
at = data.find(b"SEML")
if at < 0:
    sys.exit(1)
version, length = struct.unpack_from("<II", data, at + 4)
payload = json.loads(data[at + 12:at + 12 + length])
if version != 1 or payload["requirements_hash"] != want:
    sys.exit(1)
if payload["region_id"] != 1 or payload["region"]["kind"] != "indirect_update":
    sys.exit(1)
print(want)
PYEOF
)
  fi
  if [[ $embedded_ok -eq 1 && -n "$expected_hash" ]]; then
    cat > "$EMB_TMP/reader.cpp" <<'EOF'
#include <cstdio>
#include <string>
#include <vector>
std::vector<std::string> read_embedded_requirements_records();
int main() {
    const auto records = read_embedded_requirements_records();
    std::printf("records=%zu\n", records.size());
    if (!records.empty()) {
        const std::string key = "\"requirements_hash\": \"";
        const auto pos = records[0].find(key);
        if (pos != std::string::npos) {
            std::printf("hash=%s\n",
                        records[0].substr(pos + key.size(), 16).c_str());
        }
    }
    return records.empty() ? 1 : 0;
}
EOF
    JSON_INC=""
    if [[ -d /opt/homebrew/include ]]; then
      JSON_INC="-I/opt/homebrew/include"
    fi
    if ! "$EMB_CLANGXX" -std=c++17 -I"$EMB_ROOT/semantic-leases-v5_16/include" \
        $JSON_INC "$EMB_TMP/reader.cpp" \
        "$EMB_ROOT/semantic-leases-v5_16/src/metadata.cpp" \
        "$EMB_TMP/global.o" -o "$EMB_TMP/reader" 2>/dev/null; then
      embedded_ok=0
    elif ! "$EMB_TMP/reader" 2>/dev/null | grep -q "hash=$expected_hash"; then
      embedded_ok=0
    fi
  else
    embedded_ok=0
  fi
fi

if [[ $embedded_ok -eq 1 ]]; then
  echo "PASS: embedded MLIR metadata (section record matches sidecar, runtime reader consumes it)"
else
  if [[ -n "${EMB_TRANSLATE:-}" && -x "${EMB_TRANSLATE:-}" ]]; then
    echo "FAIL: embedded MLIR metadata"
    failures=$((failures + 1))
  fi
fi

bash "$HERE/gpu_lowering_check.sh" || failures=$((failures + 1))

if [[ $failures -eq 0 ]]; then
  echo "ALL MLIR PASS TESTS PASSED"
  exit 0
fi
echo "$failures MLIR PASS TEST(S) FAILED"
exit 1
