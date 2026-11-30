# Черга до фіналу: A/B/C на валідації -> 3 раунди АМН (random, 3 сіди) на валідації -> вибір старту ->
# фінальні прогони на новому пулі (без валідації), тест SARD. Готові кроки пропускаються (--resume).
# powershell -NoProfile -ExecutionPolicy Bypass -File scripts\power_runner.ps1 -Job scripts\run_final.ps1 -Name final
param([string]$Name = "final", [int]$Iters = 660, [int]$Nbs = 64, [double]$CloseMosaicFrac = 0.67, [int]$FrameGap = 5)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$logs = Join-Path $root "runs\$Name"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:MLFLOW_DISABLE_AGENT_HINT = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
Add-Type -Namespace Win32 -Name Power3 -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
"@
[Win32.Power3]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # не засинати
$progress = "$logs\progress.txt"
function Log($m) { ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $m) | Tee-Object -FilePath $progress -Append }
$sard = "data\processed\sard"

function Run-AL($tag, $s, $seed, $weights, $pool, $test, $rounds) {
    $run = "${tag}_${s}_seed$seed"
    Log "START $run"
    & $py src\al_loop.py --strategy $s --seeds $seed --tag $tag --experiment $Name `
        --pool-json "$sard\$pool" --pool-images "$sard\images" `
        --test-json "$sard\$test" --test-images "$sard\images" --rounds $rounds `
        --init-weights $weights --nbs $Nbs --iters $Iters --close-mosaic-frac $CloseMosaicFrac `
        --frame-gap $FrameGap --eval-fixed --resume --workers 2 *> "$logs\$run.log"
    Log "END $run exit=$LASTEXITCODE"
}

# 0) варіант C, якщо ще не навчено
if (-not (Test-Path "models\yolo11n_c2a_scaled.pt")) {
    $last = "runs\c2a_scaled\yolo11n_scaled_e15\weights\last.pt"
    Log "START train C"
    if (Test-Path $last) { & $py src\train_baseline.py --resume --name yolo11n_scaled_e15 --experiment c2a_scaled *> "$logs\train_c.log" }
    else { & $py src\train_baseline.py --data data\processed\c2a_scaled\c2a_scaled.yaml --epochs 15 --name yolo11n_scaled_e15 --experiment c2a_scaled *> "$logs\train_c.log" }
    Copy-Item "runs\c2a_scaled\yolo11n_scaled_e15\weights\best.pt" "models\yolo11n_c2a_scaled.pt"
    Log "END train C exit=$LASTEXITCODE"
}

# 1) без донавчання на валідації
if (-not (Test-Path "reports\tables\start_models_val.csv") -or
    -not ((Get-Content "reports\tables\start_models_val.csv" -Raw) -match "C_c2a_scaled")) {
    Log "START start_models val"
    & $py src\exp_start_models.py --split val *> "$logs\start_models.log"
    Log "END start_models exit=$LASTEXITCODE"
}

# 2) перші 3 раунди АМН (0..2) на валідації
$vars = [ordered]@{ "v_coco" = "yolo11n.pt"; "v_c2a" = "models\yolo11n_c2a.pt"; "v_c2ascaled" = "models\yolo11n_c2a_scaled.pt" }
foreach ($seed in 0, 1, 2) {
    foreach ($tag in $vars.Keys) { Run-AL $tag "random" $seed $vars[$tag] "pool_al.json" "val.json" 2 }
}

# 3) вибір старту
& $py src\choose_start.py *> "$logs\choose_start.log"
$w = (Get-Content "data\work\start_choice.txt")[1]
Log "CHOSEN $w"

# 4) фінал за пріоритетом: що встигне до дедлайну
$plan = @()
foreach ($seed in 0, 1, 2, 3) { $plan += , @("random", $seed); $plan += , @("uncertainty", $seed) }
foreach ($s in "entropy_sum", "coreset", "badge", "hybrid", "tta") { $plan += , @($s, 0) }
foreach ($seed in 4) { $plan += , @("random", $seed); $plan += , @("uncertainty", $seed) }
foreach ($s in "entropy_sum", "coreset", "badge", "hybrid", "tta") { $plan += , @($s, 1) }
foreach ($p in $plan) { Run-AL "fin" $p[0] $p[1] $w "pool_al.json" "test.json" 6 }
Log "ALL DONE"
