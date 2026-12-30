@echo off
setlocal
set "VITE_ROOT=%~dp0frontend\node_modules\"
echo Stopping this project's Vite server...
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'node.exe' -and $_.CommandLine -and $_.CommandLine.Replace('/', '\').IndexOf($env:VITE_ROOT, [StringComparison]::OrdinalIgnoreCase) -ge 0 -and $_.CommandLine -match 'vite[\\/]bin[\\/]vite.js' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"

echo Stopping this project's WSL backend...
wsl.exe -d Ubuntu-24.04 --cd "%~dp0." --exec /usr/bin/python3 scripts/stop_backend.py
if errorlevel 1 exit /b 1
"%SystemRoot%\System32\ping.exe" -n 3 -w 1000 127.0.0.1 >nul
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/ss -H -ltn "sport = :8000" | findstr ":8000" >nul
if not errorlevel 1 goto wsl_listener_remains

netstat -ano -p tcp | findstr /r /c:":8000 .*LISTENING" >nul
if not errorlevel 1 goto windows_listener_remains
netstat -ano -p tcp | findstr /r /c:":5173 .*LISTENING" >nul
if not errorlevel 1 goto windows_vite_listener_remains

echo Port 8000 is clear in WSL and Windows; project Vite port 5173 is clear.
endlocal
exit /b 0

:wsl_listener_remains
echo ERROR: WSL still has a listener on port 8000:
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/ss -tlnp
exit /b 1

:windows_listener_remains
echo ERROR: Windows still reports a listener on port 8000; it was not killed automatically:
netstat -ano -p tcp | findstr /r /c:":8000 .*LISTENING"
exit /b 1

:windows_vite_listener_remains
echo ERROR: A process still listens on port 5173 after stopping this project's Vite process; it was not killed automatically:
netstat -ano -p tcp | findstr /r /c:":5173 .*LISTENING"
exit /b 1
