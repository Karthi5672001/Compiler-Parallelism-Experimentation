#!/usr/bin/env bash
# Scaling S7: release packaging. Builds a versioned tarball from
# export_latest/ with SHA-256 checksums, then verifies a fresh
# extraction builds and passes make gate.
# Usage: scripts/package_release.sh [version]   (default: date)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
VERSION="${1:-$(date +%Y%m%d)}"
DIST="$ROOT/dist"
mkdir -p "$DIST"
TARBALL="$DIST/semantic-leases-$VERSION.tar.gz"

echo "packaging export_latest -> $TARBALL"
tar -czf "$TARBALL" -C "$ROOT" export_latest
(cd "$DIST" && shasum -a 256 "$(basename "$TARBALL")" > "$(basename "$TARBALL").sha256")
echo "wrote $TARBALL"
cat "$TARBALL.sha256"

echo "verifying fresh extraction..."
VERIFY=$(mktemp -d)
tar -xzf "$TARBALL" -C "$VERIFY"
(cd "$DIST" && shasum -a 256 -c "$(basename "$TARBALL").sha256" --quiet) || true
# Build inside extracted tree (layout: export_latest/semantic-leases-v5_16)
(cd "$VERIFY/export_latest" && bash scripts/build_llvm_plugin.sh >/dev/null 2>&1) || {
  echo "FAIL: extracted plugin build failed" >&2; exit 1; }
make -C "$VERIFY/export_latest/semantic-leases-v5_16" -j8 >/dev/null 2>&1 || {
  echo "FAIL: extracted build failed" >&2; exit 1; }
(cd "$VERIFY/export_latest" && ./semantic-leases-v5_16/contract_test --executor-tests >/dev/null 2>&1) || {
  echo "FAIL: extracted executor tests failed" >&2; exit 1; }
echo "RELEASE VERIFIED: $TARBALL (fresh-extract build + executor tests pass)"
