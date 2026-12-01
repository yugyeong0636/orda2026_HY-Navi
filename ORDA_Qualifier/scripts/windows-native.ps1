param([ValidateSet('Install','Run')][string]$Mode = 'Run', [string]$Distro = 'Ubuntu-24.04', [switch]$Evaluation)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
function Invoke-Wsl([string[]]$Arguments) {
    & wsl.exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "WSL command failed ($LASTEXITCODE)." }
}
function Port-Open {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $task = $client.ConnectAsync('127.0.0.1', 10000)
        return ($task.Wait(300) -and $client.Connected)
    } catch { return $false } finally { $client.Dispose() }
}
try {
    if (!(Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
        throw 'WSL is unavailable. Install WSL2 on Windows 10/11 first: https://aka.ms/wslinstall'
    }
    $distros = (& wsl.exe --list --quiet 2>$null | Out-String) -replace "`0", ''
    if ($distros -notmatch ('(?m)^\s*' + [regex]::Escape($Distro) + '\s*$')) {
        if ($Mode -ne 'Install') { throw 'Double-click the installation BAT first.' }
        # Installing Windows features can require elevation and a reboot.
        $admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
        if (!$admin) {
            Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',('"' + $PSCommandPath + '"'),'-Mode','Install','-Distro',$Distro)
            throw 'Finish WSL installation/reboot if requested, then run the installation BAT again.'
        }
        Invoke-Wsl -Arguments @('--install','-d',$Distro,'--no-launch')
        Write-Host "Open $Distro from Start, create your Linux username/password, then run the installation BAT again."
        exit 2
    }
    $uid = & wsl.exe -d $Distro -- id -u
    if ($LASTEXITCODE -ne 0 -or "$uid".Trim() -eq '0') {
        throw 'Initialize Ubuntu with a normal Linux user first. Do not run participant code as root.'
    }
    $kernel = & wsl.exe -d $Distro -- uname -r
    if ($LASTEXITCODE -ne 0 -or "$kernel" -notmatch '(?i)WSL2') {
        throw "WSL2 is required. Run: wsl --set-version $Distro 2, then retry."
    }
    if ($Mode -eq 'Install') {
        Invoke-Wsl -Arguments @('-d',$Distro,'-u','root','--cd',$root,'--','bash','scripts/native_ros.sh','install')
        Invoke-Wsl -Arguments @('-d',$Distro,'--cd',$root,'--','bash','scripts/native_ros.sh','check')
        Write-Host 'Ready. Edit ros2_ws/src/hanyang_autonomy, then double-click the run BAT.'
        exit 0
    }
    $player = Join-Path $root 'simulator/ORDA_Qualifier.exe'
    if (!(Test-Path $player)) { throw 'ORDA_Qualifier.exe is missing. Use the official Windows release ZIP, not the source template.' }
    if (Port-Open) { throw 'Port 10000 is already in use. Stop the previous simulator/ROS or Docker session first.' }
    New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs'),(Join-Path $root 'results') | Out-Null
    $backend = $null
    $unity = $null
    try {
        $backend = Start-Process wsl.exe -PassThru -ArgumentList @('-d',$Distro,'--cd',('"' + $root + '"'),'--','bash','scripts/native_ros.sh','run') -RedirectStandardOutput (Join-Path $root 'logs/native-ros.log') -RedirectStandardError (Join-Path $root 'logs/native-ros-error.log')
        Write-Host 'Building participant package and starting ROS. First launch may take a few minutes...'
        $deadline = (Get-Date).AddMinutes(5)
        while (!(Port-Open)) {
            if ($backend.HasExited) { throw 'ROS startup failed. Read logs/native-ros-error.log.' }
            if ((Get-Date) -gt $deadline) { throw 'ROS startup timed out. Read logs/native-ros.log.' }
            Start-Sleep -Milliseconds 500
        }
        $playerArgs = @('--result-dir',('"' + (Join-Path $root 'results') + '"'))
        if ($Evaluation) { $playerArgs += '--evaluation' }
        $unity = Start-Process $player -WorkingDirectory (Split-Path $player) -PassThru -ArgumentList $playerArgs
        Write-Host 'Simulator running. Close its window to stop. Participant source changes apply on the next launch.'
        while (!$unity.HasExited) {
            if ($backend.HasExited) { throw 'ROS/participant stopped unexpectedly. Read the logs.' }
            Start-Sleep -Milliseconds 500
        }
    } finally {
        # Request graceful cleanup of this session only; never terminate a whole WSL distro.
        if ($backend -and !$backend.HasExited) {
            & wsl.exe -d $Distro --cd $root -- bash scripts/native_ros.sh stop
            if (!$backend.WaitForExit(15000)) { Write-Warning 'ROS did not stop; inspect the session log before starting again.' }
        }
        if ($unity -and !$unity.HasExited) { Stop-Process -Id $unity.Id }
    }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
