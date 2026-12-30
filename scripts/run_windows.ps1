# Copyright 2026 Say-A Contributors (CC BY-NC-SA 4.0)
# Windows Python Studio launcher for Say-A (`say_a`) + Fish Audio REST/WS API + /v1/memory endpoints.
# Usage examples:
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -Autoload
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -MemoryMode vram_save -Autoload
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -VramBudget 10 -Autoload
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -CloudflareTunnel -ApiKey "my-secret" -Autoload

param(
    [string]$ModelDir = ".\models",
    [string]$AllowedRefDir = "",
    [string]$VoiceDir = ".\voices",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8877,
    [ValidateSet("auto", "vram_save", "full_vram", "t4_safe", "ssd_cache_16", "ssd_cache_32", "ssd_cache_48", "ssd_cache_64", "ssd_cache_96", "ssd_cache_128")]
    [string]$MemoryMode = "auto",
    [double]$VramBudget = 0.0,
    [string]$ApiKey = "",
    [switch]$Autoload,
    [switch]$CloudflareTunnel,
    [string]$CloudflaredBin = "cloudflared",
    [string]$VenvDir = ".venv"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Virtual environment not found at $VenvPy. Run .\scripts\setup_windows.ps1 first."
}

$ArgsList = @(
    "-m", "say_a",
    "--host", $HostAddr,
    "--port", "$Port",
    "--memory-mode", $MemoryMode
)

if ($ModelDir -ne "" -and (Test-Path $ModelDir)) {
    $ArgsList += @("--model-dir", (Resolve-Path $ModelDir).Path)
} elseif ($ModelDir -ne "") {
    Write-Host "[Say-A] Warning: ModelDir '$ModelDir' does not exist yet (creating empty folder)." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    $ArgsList += @("--model-dir", (Resolve-Path $ModelDir).Path)
}

if ($AllowedRefDir -ne "" -and (Test-Path $AllowedRefDir)) {
    $ArgsList += @("--allowed-ref-dir", (Resolve-Path $AllowedRefDir).Path)
}

if ($VoiceDir -ne "") {
    New-Item -ItemType Directory -Force -Path $VoiceDir | Out-Null
    $ArgsList += @("--voice-dir", (Resolve-Path $VoiceDir).Path)
}

if ($VramBudget -gt 0.0) {
    $ArgsList += @("--vram-budget", "$VramBudget")
}

if ($ApiKey -ne "") {
    $env:SAY_A_API_KEY = $ApiKey
}

if ($Autoload) {
    $ArgsList += "--autoload"
}

if ($CloudflareTunnel) {
    $ArgsList += "--cloudflare-tunnel"
    if ($CloudflaredBin -ne "" -and $CloudflaredBin -ne "cloudflared") {
        $ArgsList += @("--cloudflared-bin", $CloudflaredBin)
    }
}

Write-Host "[Say-A] Launching http://$HostAddr`:$Port (memory-mode=$MemoryMode, vram-budget=$VramBudget, cloudflare-tunnel=$CloudflareTunnel)..." -ForegroundColor Cyan
& $VenvPy @ArgsList
