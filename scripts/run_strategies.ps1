# Порівняння стратегій АН на SARD (налаштування як у run_overnight.ps1; random і uncertainty вже є).
# powershell -ExecutionPolicy Bypass -File scripts\run_strategies.ps1 -Seeds 0,1,2
# Сторож: якщо лог кроку не оновлюється IdleMin хвилин (зависання завантажувача даних на Windows),
# процес зупиняється і крок повторюється з --workers 0.
# -Deadline 09:30: новий прогін АН не стартує, якщо не встигне до цього часу (оцінка RunHours).
# Повторний запуск продовжує перервані прогони з останнього раунду (--resume), готові пропускає.
# -Shutdown: після аналізу вимкнути комп'ютер. Поки скрипт працює, Windows не засинає.
param([int[]]$Seeds = @(0, 1, 2), [string[]]$Strategies = @("entropy_sum", "coreset", "hybrid", "tta"),
      [int]$Workers = 2, [int]$IdleMin = 20, [string]$Deadline = "", [double]$RunHours = 1.3,
      [switch]$Shutdown)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$logs = Join-Path $root "runs\overnight"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$c2aWeights = "runs\baseline_c2a\yolo11n_e30\weights\best.pt"
$progress = "$logs\progress_strategies.txt"

Add-Type -Namespace Win32 -Name Power -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
"@
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

$deadlineAt = $null
if ($Deadline) {
    $deadlineAt = [datetime]::ParseExact($Deadline, "HH:mm", $null)
    if ($deadlineAt -lt (Get-Date)) { $deadlineAt = $deadlineAt.AddDays(1) }
}
function Test-Fits { -not $deadlineAt -or ((Get-Date).AddHours($RunHours) -le $deadlineAt) }

function Write-Progress2($msg) { ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $msg) | Tee-Object -FilePath $progress -Append }

function Start-Watched($name, [string[]]$argv) {
    $out, $err = "$logs\$name.log", "$logs\$name.err.log"
    $p = Start-Process -FilePath $py -ArgumentList $argv -RedirectStandardOutput $out `
        -RedirectStandardError $err -NoNewWindow -PassThru
    $null = $p.Handle   # інакше ExitCode після WaitForExit може бути порожнім
    $size, $changed = -1, (Get-Date)
    while (-not $p.WaitForExit(30000)) {
        # розмір читаємо через відкритий потік: час зміни відкритого файлу Windows оновлює із запізненням
        $now = 0
        foreach ($f in @($out, $err)) {
            try {
                $fs = [IO.File]::Open($f, "Open", "Read", "ReadWrite")
                $now += $fs.Length
                $fs.Close()
            } catch {}
        }
        if ($now -ne $size) { $size, $changed = $now, (Get-Date) }
        if (((Get-Date) - $changed).TotalMinutes -gt $IdleMin) {
            Write-Progress2 "HANG  $name (лог не оновлювався $IdleMin хв) -> зупиняю" | Out-Null
            & taskkill /T /F /PID $p.Id | Out-Null
            return -999
        }
    }
    return $p.ExitCode
}

function Invoke-Step($name, [string[]]$argv, [switch]$Retry) {
    $t0 = Get-Date
    Write-Progress2 "START $name"
    $code = Start-Watched $name $argv
    if ($Retry -and $code -ne 0 -and (Test-Fits)) {
        Write-Progress2 "RETRY $name з --workers 0 (код $code)"
        $argv = @($argv | ForEach-Object { $_ }) + @("--workers", "0")
        $code = Start-Watched "${name}_retry" $argv
    }
    Write-Progress2 ("END   {0} exit={1} ({2:N0} min)" -f $name, $code, ((Get-Date) - $t0).TotalMinutes)
}

if (-not (Test-Path "logslench_strategies.json")) {
    Invoke-Step "bench_strategies" @("src\bench_strategies.py", "--candidates", "1000", "--repeats", "1")
}
foreach ($s in $Seeds) {
    foreach ($st in $Strategies) {
        if (-not (Test-Fits)) { Write-Progress2 "SKIP  al_${st}_seed$s (не встигне до $Deadline)"; continue }
        Invoke-Step "al_${st}_seed$s" @("src\al_loop.py", "--strategy", $st, "--seeds", "$s",
            "--pool-json", "data\processed\sard\pool.json", "--pool-images", "data\processed\sard\images",
            "--test-json", "data\processed\sard\test.json", "--test-images", "data\processed\sard\images",
            "--init-weights", $c2aWeights, "--n0", "50", "--batch-size", "50", "--rounds", "6", "--epochs", "15",
            "--eval-init", "--tag", "q2_sard", "--experiment", "q2_al_sard", "--workers", "$Workers",
            "--resume") -Retry
    }
}
Invoke-Step "analyze_strategies" @("src\analyze_strategies.py", "--tag", "q2_sard", "--seeds", "0", "1", "2")
Write-Progress2 "ALL DONE"
if ($Shutdown) {
    Write-Progress2 "SHUTDOWN через 2 хв (скасувати: shutdown /a)"
    & shutdown /s /t 120 /c "Порівняння стратегій АН завершено"
}
