$AppRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Launcher = Join-Path $AppRoot "launch_auto.bat"
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "Airfoil Designer.lnk"

$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $Launcher
$Shortcut.WorkingDirectory = $AppRoot
$Shortcut.Description = "Launch the local LAM Airfoil Prediction App"
$Shortcut.Save()

Write-Host "Created desktop shortcut: $ShortcutPath"
