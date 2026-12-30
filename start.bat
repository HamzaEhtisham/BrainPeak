@echo off
setlocal

set "PROJECT_ROOT=%~dp0"
set "BACKEND_TIMEOUT_SECONDS=120"
set "FRONTEND_ROOT=%PROJECT_ROOT%frontend"
set "CONFIG_CHECK_FILE=%TEMP%\brain_tumor_dip_config_%RANDOM%.json"

cd /d "%PROJECT_ROOT%"

if not exist "%FRONTEND_ROOT%\package.json" (
    echo ERROR: Frontend package.json was not found at "%FRONTEND_ROOT%\package.json".
    exit /b 1
)

where wsl.exe >nul 2>nul
if errorlevel 1 (
    echo ERROR: wsl.exe was not found. Ubuntu-24.04 WSL is required.
    exit /b 1
)
where curl.exe >nul 2>nul
if errorlevel 1 (
    echo ERROR: curl.exe was not found; backend readiness checks require it.
    exit /b 1
)

echo Checking WSL backend runtime...
wsl.exe -d Ubuntu-24.04 --cd "%PROJECT_ROOT%." --exec .venv/bin/python -m uvicorn --version
if errorlevel 1 (
    echo ERROR: Uvicorn is unavailable in the Ubuntu-24.04 .venv.
    exit /b 1
)

echo Checking whether port 8000 is already occupied...
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/ss -H -ltn "sport = :8000" | findstr ":8000" >nul
if not errorlevel 1 goto port_already_in_use
netstat -ano -p tcp | findstr /r /c:":8000 .*LISTENING" >nul
if not errorlevel 1 goto port_already_in_use

echo Starting fresh backend at http://127.0.0.1:8000 ...
start /B "" wsl.exe -d Ubuntu-24.04 --cd "%PROJECT_ROOT%." --exec .venv/bin/python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000

echo Waiting up to %BACKEND_TIMEOUT_SECONDS% seconds for the health, 2D upload, and required configuration routes...
for /L %%I in (1,1,%BACKEND_TIMEOUT_SECONDS%) do (
    curl.exe -sf http://127.0.0.1:8000/api/health >nul 2>&1
    if not errorlevel 1 (
        curl.exe -sf http://127.0.0.1:8000/api/2d/uploads >nul 2>&1
        if not errorlevel 1 (
            curl.exe -sf http://127.0.0.1:8000/api/config -o "%CONFIG_CHECK_FILE%" >nul 2>&1
            if not errorlevel 1 (
                powershell.exe -NoProfile -Command "$config = Get-Content -Raw -LiteralPath $env:CONFIG_CHECK_FILE | ConvertFrom-Json; if ($null -eq $config.image_2d.max_upload_size_mb -or $config.image_2d.max_upload_size_mb -le 0 -or $null -eq $config.upload_3d.max_file_mb -or $config.upload_3d.max_file_mb -le 0 -or $null -eq $config.upload_3d.max_case_total_mb -or $null -eq $config.convert_2d_to_3d.max_image_mb -or $config.convert_2d_to_3d.max_image_mb -le 0 -or $null -eq $config.convert_2d_to_3d.default_depth_slices) { exit 1 }" >nul 2>&1
                if not errorlevel 1 (
                    del "%CONFIG_CHECK_FILE%" >nul 2>&1
                    goto backend_ready
                )
            )
        )
    )
    "%SystemRoot%\System32\ping.exe" -n 2 -w 1000 127.0.0.1 >nul
)

del "%CONFIG_CHECK_FILE%" >nul 2>&1
echo ERROR: Backend did not pass the health, 2D upload, and required /api/config checks within %BACKEND_TIMEOUT_SECONDS% seconds.
echo Expected valid image_2d, upload_3d, and convert_2d_to_3d configuration.
echo Stopping the partially started backend.
call "%PROJECT_ROOT%stop.bat"
exit /b 1

:port_already_in_use
echo ERROR: Port 8000 already has a listener. Run .\stop.bat first, then retry .\start.bat.
exit /b 1

:backend_ready
echo Backend health and 2D upload routes are ready.
echo Frontend:     http://127.0.0.1:5173
echo FastAPI docs: http://127.0.0.1:8000/docs
echo Press Ctrl+C to stop Vite; the project backend will be stopped afterward.

cd /d "%FRONTEND_ROOT%"
call npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
call "%PROJECT_ROOT%stop.bat"
endlocal
