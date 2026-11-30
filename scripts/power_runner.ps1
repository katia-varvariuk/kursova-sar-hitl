# Працює лише від мережі: без зарядки ~1 хв -> зупиняє пілот (завершені раунди збережені),
# зарядка повернулась -> продовжує з останнього раунду (--resume). Виходить, коли пілот завершено.
# powershell -NoProfile -ExecutionPolicy Bypass -File scripts\power_runner.ps1
param([int]$IntervalSec = 30, [int]$OfflineChecks = 2, [string]$Job = "scripts\run_pilot.ps1",
      [string]$Name = "pilot", [string]$JobArgs = "")
Add-Type -AssemblyName System.Windows.Forms
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$progress = Join-Path $root "runs\$Name\progress.txt"
$log = Join-Path $root "runs\$Name\power.txt"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
function Log($m) { ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $m) | Out-File -FilePath $log -Append -Encoding utf8 }

function Get-JobProcs {
    Get-CimInstance Win32_Process -Filter "Name='powershell.exe' or Name='python.exe'" |
        Where-Object { $_.CommandLine -and $_.CommandLine -notlike "*power_runner*" -and ($_.CommandLine -like "*$(Split-Path $Job -Leaf)*" -or $_.CommandLine -like "*src\al_loop.py*" -or
            $_.CommandLine -like "*src\train_baseline.py*" -or $_.CommandLine -like "*src\exp_start_models.py*") }
}
function Test-Done { (Test-Path $progress) -and ((Get-Content $progress -Raw) -match "ALL DONE") }

Log "старт: працюю лише від мережі"
$offline = 0
while (-not (Test-Done)) {
    $plugged = [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq "Online"
    $procs = @(Get-JobProcs)
    if ($plugged) {
        $offline = 0
        if (-not $procs) {
            Log "зарядка є -> запускаю/продовжую пілот"
            Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File $Job -Name $Name $JobArgs" -WindowStyle Hidden
            Start-Sleep -Seconds 60
        }
    } else {
        $offline++
        if ($offline -ge $OfflineChecks -and $procs) {
            $pct = [int]([System.Windows.Forms.SystemInformation]::PowerStatus.BatteryLifePercent * 100)
            Log "немає зарядки ($pct%) -> зупиняю пілот, чекаю на світло"
            foreach ($p in $procs) { & taskkill /T /F /PID $p.ProcessId 2>$null | Out-Null }
        }
    }
    Start-Sleep -Seconds $IntervalSec
}
Log "пілот завершено, сторож виходить"
