param(
    [string]$TaskName = "AI Video Localizer Watcher"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Pythonw = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Virtual environment Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Pythonw)) {
    throw "Background Python executable was not found: $Pythonw"
}

& $Python -m video_localizer.watcher `
    --project-root $ProjectRoot `
    --input-dir input `
    --output-dir output `
    --runs-dir runs `
    --profiles profiles.yaml `
    --voice-profile target_voice `
    --face-profile target_face `
    --provider-mode real `
    --subtitle-mode burn `
    --initialize-only
if ($LASTEXITCODE -ne 0) {
    throw "Watcher baseline initialization failed with exit code $LASTEXITCODE"
}

$Arguments = @(
    "-m video_localizer.watcher",
    "--project-root `"$ProjectRoot`"",
    "--input-dir input",
    "--output-dir output",
    "--runs-dir runs",
    "--profiles profiles.yaml",
    "--voice-profile target_voice",
    "--face-profile target_face",
    "--provider-mode real",
    "--subtitle-mode burn"
) -join " "

$UserId = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$Action = New-ScheduledTaskAction `
    -Execute $Pythonw `
    -Argument $Arguments `
    -WorkingDirectory $ProjectRoot
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId
$Principal = New-ScheduledTaskPrincipal `
    -UserId $UserId `
    -LogonType Interactive `
    -RunLevel Limited
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Principal $Principal `
    -Settings $Settings `
    -Description "Automatically localize new videos placed in the ai-video-localizer input folder." `
    -Force | Out-Null

$Desktop = [Environment]::GetFolderPath("Desktop")
$StatusShortcut = Join-Path $Desktop "AI Video Localizer Status.lnk"
$StatusLauncher = Join-Path $Desktop "AI Video Localizer Status.cmd"
$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($StatusShortcut)
$Shortcut.TargetPath = $Pythonw
$Shortcut.Arguments = "-m video_localizer.status_window --project-root `"$ProjectRoot`""
$Shortcut.WorkingDirectory = $ProjectRoot
$Shortcut.Description = "Show automatic video localization progress and errors."
$StatusEntry = $StatusShortcut
try {
    $Shortcut.Save()
} catch {
    # Some OneDrive-managed Desktop folders reject .lnk creation. A small command
    # launcher provides the same double-click behavior without requiring a shortcut.
    $LauncherContent = "@echo off`r`nstart `"`" `"$Pythonw`" -m video_localizer.status_window --project-root `"$ProjectRoot`"`r`n"
    [System.IO.File]::WriteAllText($StatusLauncher, $LauncherContent)
    $StatusEntry = $StatusLauncher
}

Start-ScheduledTask -TaskName $TaskName
Write-Host "Installed and started scheduled task: $TaskName"
Write-Host "Input:  $(Join-Path $ProjectRoot 'input')"
Write-Host "Output: $(Join-Path $ProjectRoot 'output')"
Write-Host "Log:    $(Join-Path $ProjectRoot '.video-localizer-watcher\watcher.log')"
Write-Host "Status: $StatusEntry"
