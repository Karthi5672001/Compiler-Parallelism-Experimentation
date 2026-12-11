# setup_wsl2.ps1 - Semantic Leases Windows development setup helper.
#
# Run from an ELEVATED PowerShell (Start > Windows PowerShell > Run as
# administrator). It checks for WSL2 + Ubuntu, installs Ubuntu if
# missing, and prints the in-WSL next steps. It does not reboot the
# machine and does not modify the Semantic Leases tree.

$ErrorActionPreference = "Stop"

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Write-Host "wsl.exe not found. This Windows needs the WSL feature:"
    Write-Host "  Enable it via 'Turn Windows features on or off' (WSL + Virtual Machine Platform), then reboot."
    exit 1
}

$distros = (& wsl.exe --list --quiet) -join "`n"
if ($distros -match "Ubuntu") {
    Write-Host "Ubuntu (WSL2) is already installed."
} else {
    Write-Host "Installing Ubuntu under WSL2 (may require a reboot)..."
    wsl.exe --install -d Ubuntu
    Write-Host ""
    Write-Host "After the reboot / first launch completes, open Ubuntu and run:"
    exit 0
}

Write-Host ""
Write-Host "Next steps inside Ubuntu (see WINDOWS.md in the archive root):"
Write-Host "  sudo apt update"
Write-Host "  sudo apt install -y clang llvm llvm-dev libomp-dev nlohmann-json3-dev make cmake ninja-build python3 git curl file libmlir-18-dev mlir-18-tools"
Write-Host "  mkdir -p ~/work && cd ~/work && unzip <path-to>/export_latest.zip && cd export_latest"
Write-Host "  bash scripts/build_llvm_plugin.sh && make -C semantic-leases-v5_16 gate"
