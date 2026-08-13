param(
    [string]$TaskName = "AI Video Localizer Watcher"
)

$ErrorActionPreference = "Stop"
$StatusShortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "AI Video Localizer Status.lnk"
$StatusLauncher = Join-Path ([Environment]::GetFolderPath("Desktop")) "AI Video Localizer Status.cmd"
$Task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -eq $Task) {
    Write-Host "Scheduled task is not installed: $TaskName"
} else {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Stopped and removed scheduled task: $TaskName"
}

if (Test-Path -LiteralPath $StatusShortcut) {
    Remove-Item -LiteralPath $StatusShortcut
    Write-Host "Removed desktop status shortcut: $StatusShortcut"
}
if (Test-Path -LiteralPath $StatusLauncher) {
    Remove-Item -LiteralPath $StatusLauncher
    Write-Host "Removed desktop status launcher: $StatusLauncher"
}
