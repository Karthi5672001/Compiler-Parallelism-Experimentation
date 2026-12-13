# One-command installer for Windows (MSYS2): wraps scripts/install.sh.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1 [-Prefix DIR] [-LlvmBin DIR] [-Path] [-Uninstall]
#
# Prerequisites (once):
#   pacman -S mingw-w64-ucrt-x86_64-clang mingw-w64-ucrt-x86_64-llvm `
#             mingw-w64-ucrt-x86_64-nlohmann-json ninja cmake
# Builds are MSYS2-shell builds (the shims are shell scripts);
# native cmd.exe builds are unsupported, matching docs/WINDOWS.md.
[CmdletBinding()]
param(
    [string]$Prefix = "",
    [string]$LlvmBin = "",
    [switch]$Path,
    [switch]$Uninstall
)
$ErrorActionPreference = 'Stop'

$msysCandidates = @()
if ($env:MSYS2_ROOT) { $msysCandidates += $env:MSYS2_ROOT }
$msysCandidates += 'C:\msys64'
$msysCandidates += (Join-Path $HOME 'msys64')
$msysRoot = $msysCandidates | Where-Object {
    $_ -and (Test-Path (Join-Path $_ 'usr\bin\bash.exe'))
} | Select-Object -First 1
if (-not $msysRoot) {
    throw "MSYS2 not found. Install MSYS2 (https://www.msys2.org), then run:`npacman -S mingw-w64-ucrt-x86_64-clang mingw-w64-ucrt-x86_64-llvm mingw-w64-ucrt-x86_64-nlohmann-json ninja cmake"
}
$bash = Join-Path $msysRoot 'usr\bin\bash.exe'
# This script lives in <repo>\scripts; the repo root is its parent.
$repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

function ToPosix([string]$winPath) {
    return (& $bash -lc "cygpath -u '$winPath'").Trim()
}

$repoPosix = ToPosix $repo
$argList = @()
if ($Prefix) { $argList += "--prefix '" + (ToPosix $Prefix) + "'" }
if ($LlvmBin) { $argList += "--llvm-bin '" + (ToPosix $LlvmBin) + "'" }
if ($Path) { $argList += "--path" }
if ($Uninstall) { $argList += "--uninstall" }

$cmd = "cd '$repoPosix' && bash scripts/install.sh $($argList -join ' ')"
Write-Host "MSYS2: $cmd"
& $bash -lc $cmd
exit $LASTEXITCODE
