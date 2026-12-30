# Copyright 2026 Say-A Contributors (CC BY-NC-SA 4.0)
# One-shot Windows Python Studio setup for Say-A (`say_a` + optional `fitq_drama3` + Gradio UI).
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -Cuda cu126

param(
    [ValidateSet("cu128", "cu126", "cpu")]
    [string]$Cuda = "cu128",
    [string]$PythonExe = "python",
    [string]$VenvDir = ".venv"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

Write-Host "[Say-A] Repo root: $RepoRoot" -ForegroundColor Cyan
Write-Host "[Say-A] Target PyTorch wheel: $Cuda" -ForegroundColor Cyan

if (-not (Test-Path $VenvDir)) {
    Write-Host "[Say-A] Creating virtual environment at $VenvDir ..."
    & $PythonExe -m venv $VenvDir
}

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Could not find venv Python at $VenvPy"
}

& $VenvPy -m pip install --upgrade pip wheel setuptools

if ($Cuda -eq "cpu") {
    Write-Host "[Say-A] Installing CPU PyTorch..."
    & $VenvPy -m pip install torch
} else {
    Write-Host "[Say-A] Installing PyTorch ($Cuda)..."
    & $VenvPy -m pip install torch --index-url "https://download.pytorch.org/whl/$Cuda"
    Write-Host "[Say-A] Installing triton-windows..."
    & $VenvPy -m pip install -U triton-windows
}

Write-Host "[Say-A] Installing Say-A core & FITQ requirements..."
& $VenvPy -m pip install -r requirements.txt -r requirements-fitq.txt

Write-Host "`n[Say-A] Running environment self-check..." -ForegroundColor Cyan
& $VenvPy -c @"
import torch
print('torch:', torch.__version__, '| cuda_available:', torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}: {p.name} ({p.total_memory / (1024**3):.2f} GiB, sm_{p.major}{p.minor})')
try:
    import triton
    print('triton:', getattr(triton, '__version__', 'installed'))
except Exception as exc:
    print('triton: NOT AVAILABLE ->', exc)
from say_a.audio import ensure_ffmpeg_on_path
print('ffmpeg:', ensure_ffmpeg_on_path())
"@

Write-Host "`n[Say-A] Setup complete! Launch with:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -Autoload" -ForegroundColor Green
Write-Host "  (VRAM 절약 모드: -MemoryMode vram_save 추가)" -ForegroundColor Yellow
