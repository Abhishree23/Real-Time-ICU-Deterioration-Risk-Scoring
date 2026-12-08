@echo off
rem ======================================================================
rem  Real-Time ICU Deterioration Risk Prediction - one-click stop
rem  Works for both start_project.bat (4 windows) and
rem  start_project_terminal.bat (one Windows Terminal window).
rem ======================================================================
setlocal
title ICU project - stopping
echo.
echo  Stopping the ICU project...

rem Kafka and Spark JVMs, the three Python programs, and the pane shells
powershell -NoProfile -Command ^
  "Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and (" ^
  "  ($_.Name -eq 'java.exe'   -and $_.CommandLine -match 'kafka_2\.13|pyspark|spark') -or" ^
  "  ($_.Name -eq 'python.exe' -and $_.CommandLine -match 'generator\.producer|streaming\.pipeline|streamlit') -or" ^
  "  ($_.Name -eq 'cmd.exe'    -and $_.CommandLine -match 'start_project_terminal\.bat (kafka|simulator|spark|dashboard)') ) } |" ^
  "  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

rem the four windows opened by start_project.bat
for %%t in (Dashboard Spark Simulator Kafka) do (
  taskkill /F /T /FI "WINDOWTITLE eq ICU - %%t*" >nul 2>&1
)

rem anything still holding the Kafka or dashboard port
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:":9092 .*LISTENING" /c:":8501 .*LISTENING"') do (
  taskkill /F /T /PID %%p >nul 2>&1
)

ping -n 3 127.0.0.1 >nul
netstat -ano | findstr /r /c:":9092 .*LISTENING" /c:":8501 .*LISTENING" >nul
if errorlevel 1 (
  echo  Everything is stopped.
) else (
  echo  Something is still running on port 9092 or 8501. Restart the laptop if it persists.
)
echo.
echo  This window closes in 5 seconds.
ping -n 6 127.0.0.1 >nul
