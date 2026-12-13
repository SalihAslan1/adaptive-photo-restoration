# Gece eğitim kuyruğu: GPU tek olduğu için eğitimler SIRAYLA koşar.
# Kullanım (proje kökünden):  powershell -ExecutionPolicy Bypass -File scripts/run_all_training.ps1
# Yalnızca bazı adımlar:      ... -File scripts/run_all_training.ps1 -Steps seg
# Süre bütçeli inpainting:    ... -Steps pconv,conv -PConvBudgetMin 29 -ConvBudgetMin 20 -ConvSeeds 0
#
# Her koşunun konsol çıktısı results/logs/<ad>.out.txt dosyasına yazılır.
# Bir koşu hata verirse kuyruk durmaz, sonrakine geçer; sonda özet basılır.
# Yarıda kalan bir koşu aynı komuta --resume eklenerek last.pt'den sürdürülebilir.

param(
    [string[]]$Steps = @("seg"),          # "seg", "pconv", "conv"
    [int[]]$Seeds = @(0, 1, 2),
    [int[]]$ConvSeeds = @(0, 1, 2),      # Conv ablasyonu için tohumlar (zaman yetmezse yalnız 0)
    [double]$PConvBudgetMin = 0,          # tohum başına süre bütçesi (dk); 0 = config'teki değer
    [double]$ConvBudgetMin = 0
)

$ErrorActionPreference = "Continue"
# -File ile "pconv,conv" tek bir dize olarak gelir: virgülden ayır
$Steps = @($Steps | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force (Join-Path $root "results\logs") | Out-Null

$queue = @()
foreach ($s in $Seeds) { if ($Steps -contains "seg")   { $queue += ,@("seg_seed$s",   @("scripts/train_segmentation.py", "--seed", "$s")) } }
# Kişi B: PConv ve Conv ablasyonu hazır olduğunda -Steps seg,pconv ile kuyruğa girer
$pBudget = if ($PConvBudgetMin -gt 0) { @("--time-budget-min", "$PConvBudgetMin") } else { @() }
$cBudget = if ($ConvBudgetMin -gt 0) { @("--time-budget-min", "$ConvBudgetMin") } else { @() }
foreach ($s in $Seeds)     { if ($Steps -contains "pconv") { $queue += ,@("pconv_seed$s", (@("scripts/train_inpainting.py", "--model", "pconv", "--seed", "$s") + $pBudget)) } }
foreach ($s in $ConvSeeds) { if ($Steps -contains "conv")  { $queue += ,@("conv_seed$s",  (@("scripts/train_inpainting.py", "--model", "conv",  "--seed", "$s") + $cBudget)) } }

$summary = @()
foreach ($job in $queue) {
    $name, $cmdArgs = $job[0], $job[1]
    $out = Join-Path $root "results\logs\$name.out.txt"
    $start = Get-Date
    Write-Host "[$($start.ToString('HH:mm:ss'))] BAŞLADI  $name  →  $out"
    & $py @cmdArgs *>&1 | Tee-Object -FilePath $out
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
    $status = if ($code -eq 0) { "OK" } else { "HATA($code)" }
    Write-Host "[$((Get-Date).ToString('HH:mm:ss'))] $status  $name  ($mins dk)"
    $summary += "{0,-14} {1,-9} {2,6} dk" -f $name, $status, $mins
}

Write-Host "`n=== Özet ==="
$summary | ForEach-Object { Write-Host $_ }
