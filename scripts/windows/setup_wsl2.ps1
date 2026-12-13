# setup_wsl2.ps1 - Semantic Leases Windows development setup helper.
#
# Run from an ELEVATED PowerShell (Start > Windows PowerShell > Run as
# administrator). It enables the WSL + VirtualMachinePlatform Windows
# features, installs Ubuntu under WSL2 (web download, no launch), and
# prints the in-WSL next steps. It does not reboot the machine: if a
# feature enable requires a reboot it stops and asks you to reboot
# and re-run. It does not modify the Semantic Leases tree.
#
# Why --web-download: plain `wsl --install -d Ubuntu` provisions via
# the Microsoft Store identity, which fails with
# Wsl/InstallDistro/E_ACCESSDENIED in some elevated/policy contexts.
# --web-download fetches the distro tarball directly instead.

$ErrorActionPreference = "Stop"

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "This script needs elevation (WSL feature/distro install is admin-only)."
    Write-Host "Open an elevated PowerShell (Start > Windows PowerShell > Run as administrator), then re-run:"
    Write-Host "  & `"C:\Users\Karthi\Compiler work\scripts\windows\setup_wsl2.ps1`""
    exit 1
}

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Write-Host "wsl.exe not found. Enable the WSL feature via DISM (below) or"
    Write-Host "'Turn Windows features on or off' (WSL + Virtual Machine Platform), reboot, then re-run."
    exit 1
}

# --- Windows features ---------------------------------------------------
# DISM exit 0 = enabled now, 3010 = enabled, reboot required.
$needsReboot = $false
foreach ($feature in @("Microsoft-Windows-Subsystem-Linux", "VirtualMachinePlatform")) {
    Write-Host "Enabling feature $feature ..."
    & dism.exe /online /enable-feature /featurename:$feature /all /norestart | Out-Null
    if ($LASTEXITCODE -eq 3010) {
        $needsReboot = $true
    } elseif ($LASTEXITCODE -ne 0) {
        Write-Host "DISM failed for $feature (exit $LASTEXITCODE). Aborting."
        exit $LASTEXITCODE
    }
}
if ($needsReboot) {
    Write-Host ""
    Write-Host "A Windows feature update requires a reboot before WSL can install."
    Write-Host "Reboot, then re-run this script in an elevated PowerShell."
    exit 3010
}

# --- Default WSL version -------------------------------------------------
& wsl.exe --set-default-version 2 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "wsl --set-default-version 2 failed (exit $LASTEXITCODE)."
    Write-Host "If a reboot is pending, reboot and re-run this script."
    exit $LASTEXITCODE
}

# --- Distro --------------------------------------------------------------
$distros = (& wsl.exe --list --quiet 2>$null) -join "`n"
if ($distros -match "Ubuntu") {
    Write-Host "Ubuntu (WSL2) is already installed."
} else {
    Write-Host "Installing Ubuntu under WSL2 (web download, no launch)..."
    & wsl.exe --install -d Ubuntu --web-download --no-launch
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "Ubuntu install failed (wsl exit $LASTEXITCODE)."
        Write-Host "Diagnostics to try, in an elevated PowerShell:"
        Write-Host "  wsl --status"
        Write-Host "  wsl --install -d Ubuntu --web-download --no-launch"
        Write-Host "If the web download still returns E_ACCESSDENIED, retry the"
        Write-Host "install command from a NON-elevated user PowerShell (features"
        Write-Host "are already enabled above; distro registration is per-user)."
        Write-Host "Last resort (verified on a PC where both paths were denied):"
        Write-Host "download ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz from"
        Write-Host "https://cloud-images.ubuntu.com/wsl/releases/24.04/current/ and run:"
        Write-Host "  wsl --import Ubuntu `"`$env:LOCALAPPDATA\WSL\Ubuntu`" <tarball> --version 2"
        exit $LASTEXITCODE
    }
    Write-Host ""
    Write-Host "Ubuntu installed. Launch it once from the Start menu to create"
    Write-Host "your Unix user, then run the steps below."
    exit 0
}

Write-Host ""
Write-Host "Next steps inside Ubuntu (see docs/WINDOWS.md in the archive root):"
Write-Host "  sudo apt update"
Write-Host "  sudo apt install -y clang llvm llvm-dev libomp-dev nlohmann-json3-dev make cmake ninja-build python3 git curl file unzip gdb libmlir-18-dev mlir-18-tools"
Write-Host "  mkdir -p ~/work && cd ~/work && unzip <path-to>/export_latest.zip && cd export_latest"
Write-Host "  bash scripts/build_llvm_plugin.sh && make -C semantic-leases-v5_16 gate"
