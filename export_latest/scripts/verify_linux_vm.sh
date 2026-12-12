#!/usr/bin/env bash
# Tier-3 Linux verification: boot an ARM64 Ubuntu 24.04 VM (QEMU +
# HVF on Apple Silicon), build the export archive inside it with the
# distribution toolchain (clang/LLVM 18, libomp, nlohmann-json), and
# run the CPU gates. Metal tests must SKIP (stub) with exit 0.
#
# Usage: scripts/verify_linux_vm.sh
# Env:   SL_VM_IMAGE  cached ubuntu cloud image (downloaded if unset
#                     or missing; ~200 MB into ${TMPDIR:-/tmp})
#        SL_VM_KEEP=1 keep the work directory for debugging
#        SL_VM_REUSE=1 reuse a persistent work dir + run.img across
#                     runs (guest packages persist; the apt step is
#                     skipped when dpkg sees the toolchain installed)
#        SL_VM_WORK_DIR reuse directory (default: <cache>/reuse-work)
#
# Requires: macOS, qemu-system-aarch64 (brew install qemu), python3.
# The guest fetches the archive over QEMU user networking from a
# loopback HTTP server on the host; results return the same way.
set -u

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "SKIP: this verifier runs on the macOS host (subsequent Linux claims are ARM64 VM results)"
  exit 0
fi
QEMU=$(command -v qemu-system-aarch64 || true)
if [[ -z "$QEMU" ]]; then
  echo "SKIP: qemu-system-aarch64 not found (brew install qemu)"
  exit 0
fi
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
if [[ ! -d "$ROOT/export_latest" ]]; then
  echo "SKIP: $ROOT/export_latest not found (sync the export first)"
  exit 0
fi

CACHE_DIR="${TMPDIR:-/tmp}/sl-vm-cache"
mkdir -p "$CACHE_DIR"
IMAGE=${SL_VM_IMAGE:-"$CACHE_DIR/ubuntu-24.04-minimal-cloudimg-arm64.img"}
if [[ ! -f "$IMAGE" ]]; then
  echo "Downloading Ubuntu 24.04 minimal ARM64 image..."
  curl -sS -o "$IMAGE" \
    https://cloud-images.ubuntu.com/minimal/releases/noble/release/ubuntu-24.04-minimal-cloudimg-arm64.img || {
    echo "FAIL: image download failed"
    exit 1
  }
fi

REUSE=${SL_VM_REUSE:-0}
if [[ "$REUSE" == "1" ]]; then
  WORK=${SL_VM_WORK_DIR:-"$CACHE_DIR/reuse-work"}
  mkdir -p "$WORK"
else
  WORK=$(mktemp -d "${TMPDIR:-/tmp}/sl-vm-run.XXXXXX")
fi
echo "VM work directory: $WORK (reuse=$REUSE)"
cleanup() {
  if [[ "$REUSE" == "1" ]]; then
    echo "reuse work dir kept: $WORK (run.img + guest state persist)"
  elif [[ "${SL_VM_KEEP:-0}" != "1" ]]; then
    rm -rf "$WORK"
  else
    echo "kept: $WORK"
  fi
}
trap cleanup EXIT

if [[ -f "$WORK/run.img" ]]; then
  echo "Reusing existing guest image: $WORK/run.img"
else
  cp -c "$IMAGE" "$WORK/run.img" 2>/dev/null || cp "$IMAGE" "$WORK/run.img"
  qemu-img resize "$WORK/run.img" 8G >/dev/null
fi
tar -czf "$WORK/export.tar.gz" -C "$ROOT/export_latest" .

mkdir -p "$WORK/seed"
INSTANCE_ID="sl-verify-$(date +%s)"
cat > "$WORK/seed/user-data" <<EOF
#cloud-config
users:
  - name: ubuntu
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
runcmd:
  - [bash, -c, "export DEBIAN_FRONTEND=noninteractive; if dpkg -s clang llvm-dev libomp-dev nlohmann-json3-dev >/dev/null 2>&1; then echo DEPS_REUSED=1 >> /tmp/diag.log; else systemctl stop apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service 2>/dev/null; while ! flock -n /var/lib/dpkg/lock-frontend true 2>/dev/null; do sleep 5; done; apt-get update && apt-get install -y clang llvm-dev libomp-dev nlohmann-json3-dev make curl file > /tmp/diag.log 2>&1; echo DEPS_INSTALLED=1 >> /tmp/diag.log; fi; curl -s http://10.0.2.2:18765/export.tar.gz -o /tmp/export.tar.gz && mkdir -p /tmp/export_latest && tar -xzf /tmp/export.tar.gz -C /tmp/export_latest 2>>/tmp/diag.log && cd /tmp/export_latest && bash scripts/build_llvm_plugin.sh >> /tmp/diag.log 2>&1; echo PLUGIN_EXIT=\$? >> /tmp/diag.log; make -C semantic-leases-v5_16 -j4 >> /tmp/diag.log 2>&1; echo MAKE_EXIT=\$? >> /tmp/diag.log; ./semantic-leases-v5_16/contract_test --executor-tests >> /tmp/diag.log 2>&1; echo EXECUTOR_EXIT=\$? >> /tmp/diag.log; ./semantic-leases-v5_16/contract_test --stage5-tests >> /tmp/diag.log 2>&1; echo STAGE5_EXIT=\$? >> /tmp/diag.log; make -C semantic-leases-v5_16 gate >> /tmp/diag.log 2>&1; echo GATE_EXIT=\$? >> /tmp/diag.log; ./semantic-leases-v5_16/contract_test --metal-tests >> /tmp/diag.log 2>&1; echo METAL_EXIT=\$? >> /tmp/diag.log; cp /tmp/diag.log /tmp/result.txt; curl -s --data-binary @/tmp/result.txt http://10.0.2.2:18765/result || true"]
EOF
cat > "$WORK/seed/meta-data" <<EOF
instance-id: $INSTANCE_ID
local-hostname: sl-verify
EOF
rm -f "$WORK/seed.iso"
hdiutil makehybrid -o "$WORK/seed.iso" -iso -joliet \
  -iso-volume-name CIDATA -joliet-volume-name CIDATA \
  "$WORK/seed" >/dev/null 2>&1 || {
  echo "FAIL: could not create cloud-init seed ISO (hdiutil required)"
  exit 1
}

cat > "$WORK/driver.py" <<'PYEOF'
import http.server, os, subprocess, sys, threading, time

WORK = sys.argv[1]
QEMU = sys.argv[2]
PORT = 18765
RESULT = os.path.join(WORK, "result.txt")
SERIAL = os.path.join(WORK, "serial.log")
tarball = open(os.path.join(WORK, "export.tar.gz"), "rb").read()

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.path == "/export.tar.gz":
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(len(tarball)))
            self.end_headers()
            self.wfile.write(tarball)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        with open(RESULT, "wb") as fh: fh.write(body)
        self.send_response(200); self.end_headers()

server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
code = "/opt/homebrew/opt/qemu/share/qemu/edk2-aarch64-code.fd"
cmd = [QEMU, "-machine", "virt,accel=hvf", "-cpu", "max", "-m", "4096",
       "-smp", "4",
       "-drive", f"file={code},if=pflash,format=raw,readonly=on",
       "-drive", f"file={WORK}/run.img,format=qcow2,if=virtio",
       "-drive", f"file={WORK}/seed.iso,format=raw,if=virtio,readonly=on",
       "-netdev", "user,id=net0", "-device", "virtio-net-pci,netdev=net0",
       "-serial", f"file:{SERIAL}", "-display", "none", "-monitor", "none"]
proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
deadline = time.time() + 1200
outcome = "timeout"
while time.time() < deadline:
    if os.path.exists(RESULT):
        outcome = "result-received"; break
    if proc.poll() is not None:
        outcome = f"qemu-exited-{proc.returncode}"; break
    time.sleep(5)
try: proc.terminate(); proc.wait(timeout=15)
except Exception: proc.kill()
server.shutdown()
print("outcome:", outcome)
if os.path.exists(RESULT):
    print(open(RESULT, errors="replace").read())
sys.exit(0 if outcome == "result-received" else 1)
PYEOF

rm -f "$WORK/result.txt" "$WORK/serial.log"
if ! python3 "$WORK/driver.py" "$WORK" "$QEMU"; then
  echo "FAIL: VM verification did not complete (see $WORK/serial.log with SL_VM_KEEP=1)"
  exit 1
fi

# The guest log must show every stage passing.
RESULT="$WORK/result.txt"
status=0
for marker in PLUGIN_EXIT=0 MAKE_EXIT=0 EXECUTOR_EXIT=0 STAGE5_EXIT=0 GATE_EXIT=0 METAL_EXIT=0; do
  if ! grep -q "$marker" "$RESULT"; then
    echo "FAIL: guest did not report $marker"
    status=1
  fi
done
grep -q "SKIP: Metal backend unavailable" "$RESULT" || {
  echo "FAIL: Metal stub did not SKIP in the guest"
  status=1
}
if [[ $status -eq 0 ]]; then
  echo "LINUX VM VERIFICATION PASSED (Ubuntu 24.04 ARM64, LLVM 18)"
fi
exit $status
