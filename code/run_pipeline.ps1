# run_pipeline.ps1 -- Full analysis pipeline for the tactile world-model paper.
# Usage:  pwsh -File run_pipeline.ps1
# Produces: wm_results.json, reweight_results.json, figures/*.png, and paper PDF.

$ErrorActionPreference = 'Stop'
$PY = 'D:\dsh-python\tacto\python.exe'
$TECTONIC = 'D:\dsh-python\tools\tectonic.exe'
$DATA = 'D:\dsh-python\src\tacto-main\experiments\grasp_stability\data\grasp_slip_multi_b'
$EXP = 'C:\Users\lenovo\Documents\deepseek-harness\default-workspace\experiment'
$PAPER = 'C:\Users\lenovo\Documents\deepseek-harness\default-workspace\paper-wm'

$env:MPLCONFIGDIR = 'C:\Users\lenovo\Documents\deepseek-harness\default-workspace\.mplconfig'
$env:PYTHONUNBUFFERED = '1'
Set-Location $EXP

Write-Host "=== 1/4 train world models (linear / gru / transformer) ==="
& $PY train_wm.py --dirs $DATA --models linear gru transformer `
    --n_comp 8 --epochs 1500 --out wm_results.json

Write-Host "=== 2/4 reweighting ablation (falsification) ==="
& $PY exp_reweight.py --dirs $DATA --lambdas 0 3 10 30 `
    --n_comp 8 --epochs 1200 --out reweight_results.json

Write-Host "=== 3/4 figures ==="
& $PY make_figures.py --results wm_results.json --outdir figures
Copy-Item "figures\*.png" (Join-Path $PAPER 'figures') -Force

Write-Host "=== 4/4 compile paper ==="
Set-Location $PAPER
& $TECTONIC main.tex
Write-Host "done: $PAPER\main.pdf"
