# АМН з однаковими ітераціями на раунд, без сусідніх кадрів, recall@0.25 + AP50 (пілот: nbs=8; повний: nbs=64).
# Старт C2A -> SARD і COCO -> SARD, ті самі сіди. Перерваний прогін продовжується з останнього раунду (--resume).
param([string[]]$Seeds = @("0"), [string[]]$Strategies = @("random", "uncertainty"), [int]$Iters = 600,
      [int]$FrameGap = 5, [switch]$WithChecks, [string]$Name = "pilot",
      [string[]]$Inits = @("c2a", "coco"), [string]$Prefix = "p", [int]$Nbs = 8,
      [double]$CloseMosaicFrac = 0.1)
$ErrorActionPreference = "Continue"
# через -File масиви приходять рядком "0,1,2"
$Seeds = @($Seeds -join "," -split "," | ForEach-Object { [int]$_ })
$Strategies = @($Strategies -join "," -split ",")
$Inits = @($Inits -join "," -split ",")
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$logs = Join-Path $root "runs\$Name"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:MLFLOW_DISABLE_AGENT_HINT = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
Add-Type -Namespace Win32 -Name Power2 -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
"@
[Win32.Power2]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # не засинати
$progress = "$logs\progress.txt"
function Log($m) { ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $m) | Tee-Object -FilePath $progress -Append }

if ($WithChecks) {
    Log "START explain --compare (увесь тест)"
    & $py src\explain.py --compare *> "$logs\explain_compare.log"; Log "END explain exit=$LASTEXITCODE"
    Log "START exp_scale"
    & $py src\exp_scale.py *> "$logs\exp_scale.log"; Log "END exp_scale exit=$LASTEXITCODE"
}

$sard = "data\processed\sard"
$weights = @{ "c2a" = "models\yolo11n_c2a.pt"; "coco" = "yolo11n.pt" }
foreach ($seed in $Seeds) {
    foreach ($init in $Inits) {
        $tag = "${Prefix}_${init}_sard"
        foreach ($s in $Strategies) {
            $run = "${tag}_${s}_seed$seed"
            Log "START $run"
            & $py src\al_loop.py --strategy $s --seeds $seed --tag $tag --experiment $Name `
                --pool-json "$sard\pool.json" --pool-images "$sard\images" `
                --test-json "$sard\test.json" --test-images "$sard\images" `
                --init-weights $weights[$init] --nbs $Nbs --iters $Iters --close-mosaic-frac $CloseMosaicFrac --frame-gap $FrameGap `
                --eval-fixed --eval-init --resume --workers 2 *> "$logs\$run.log"
            Log "END $run exit=$LASTEXITCODE"
        }
    }
}
Log "ALL DONE"
