@echo off
setlocal
set "URL_FILE=%~dp0.tmp\web-url.txt"

for /L %%I in (1,1,20) do (
    if exist "%URL_FILE%" goto :open
    ping -n 2 127.0.0.1 >nul
)
exit /b 0

:open
set /p "URL="<"%URL_FILE%"
if not defined URL exit /b 0
start "" "%URL%"
exit /b 0
