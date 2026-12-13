# Eğitim sonrası benchmark kuyruğu (sırayla; paralel koşu süre ölçümlerini bozar).
# Kullanım (proje kökünden):  powershell -ExecutionPolicy Bypass -File scripts/run_all_benchmarks.ps1
#
# Ağlar CPU'da çalışır (--device cpu): seçici etiketi "yeterli kalitedeki EN HIZLI yöntem" olduğu için
# süreler aynı donanımda ölçülmeli; GPU'da PConv klasik yöntemlerden hızlı çıkar ve ödünleşim kaybolur.
# LPIPS metriği yine GPU'da hesaplanır (süreye dahil değil). Yarıda kalırsa aynı komut kaldığı yerden devam eder.
# Ardından: özellikler hazır (results/features_*.csv) → python scripts/evaluate_selectors.py

param([string]$Device = "cpu")

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force (Join-Path $root "results\logs") | Out-Null

$queue = @(
    @("bench_val_pred",          @("--split", "val",  "--mask-source", "pred",         "--methods", "telea", "ns", "pconv")),
    @("bench_test_pred",         @("--split", "test", "--mask-source", "pred",         "--methods", "telea", "ns", "pconv", "conv")),
    @("bench_test_gt",           @("--split", "test", "--mask-source", "gt",           "--methods", "telea", "ns", "pconv", "conv")),
    @("bench_test_pred_dilated", @("--split", "test", "--mask-source", "pred_dilated", "--methods", "telea", "ns", "pconv", "conv"))
)

$summary = @()
foreach ($job in $queue) {
    $name, $a = $job[0], $job[1]
    $out = Join-Path $root "results\logs\$name.out.txt"
    $start = Get-Date
    Write-Host "[$($start.ToString('HH:mm:ss'))] BAŞLADI  $name  →  $out"
    & $py scripts/run_benchmark.py @a --device $Device *>&1 | Out-File -FilePath $out -Encoding utf8
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
    $status = if ($code -eq 0) { "OK" } else { "HATA($code)" }
    Write-Host "[$((Get-Date).ToString('HH:mm:ss'))] $status  $name  ($mins dk)"
    $summary += "{0,-24} {1,-9} {2,6} dk" -f $name, $status, $mins
}
Write-Host "`n=== Özet ==="
$summary | ForEach-Object { Write-Host $_ }
