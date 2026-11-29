# Сторож живлення для нічного прогону: якщо ноутбук ~1 хв без зарядки (вимкнули світло),
# зупиняє процес RunnerPid з дочірніми процесами і вимикає комп'ютер.
# Завершені раунди лишаються в logs/al; продовження: run_strategies.ps1 (з --resume).
# powershell -ExecutionPolicy Bypass -File scripts\power_guard.ps1 -RunnerPid 1234
param([Parameter(Mandatory)][int]$RunnerPid, [int]$IntervalSec = 30, [int]$OfflineChecks = 2,
      [switch]$DryRun)  # DryRun: вважати, що зарядки немає, і не вимикати (для перевірки)
Add-Type -AssemblyName System.Windows.Forms
$log = Join-Path (Split-Path -Parent $PSScriptRoot) "runs\overnight\progress_strategies.txt"
function Write-Log($msg) { ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $msg) | Out-File -FilePath $log -Append -Encoding Unicode }  # як Tee-Object у PS 5.1

Write-Log "POWER guard: стежу за живленням (процес $RunnerPid)"
$offline = 0
while (Get-Process -Id $RunnerPid -ErrorAction SilentlyContinue) {
    $line = [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus
    if ($DryRun) { $line = "Offline" }
    if ($line -eq "Offline") { $offline++ } else { $offline = 0 }
    if ($offline -ge $OfflineChecks) {
        $pct = [int]([System.Windows.Forms.SystemInformation]::PowerStatus.BatteryLifePercent * 100)
        Write-Log "POWER немає зарядки ($pct%) -> зупиняю прогін і вимикаю комп'ютер"
        & taskkill /T /F /PID $RunnerPid | Out-Null
        Start-Sleep -Seconds 5
        if ($DryRun) { Write-Log "POWER (dry run) тут було б вимкнення"; exit 0 }
        & shutdown /s /t 60 /c "Немає живлення: прогін зупинено, продовжити можна з --resume"
        exit 0
    }
    Start-Sleep -Seconds $IntervalSec
}
Write-Log "POWER guard: прогін завершився, сторож виходить"
