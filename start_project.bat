@echo off
rem ======================================================================
rem  Real-Time ICU Deterioration Risk Prediction - one-click start
rem  Double-click to start Kafka, the patient simulator, the Spark
rem  pipeline and the Streamlit dashboard, each in its own window.
rem  Optional: start_project.bat 50   (number of patients, default 100)
rem  Stop everything with stop_project.bat
rem ======================================================================
setlocal
cd /d "%~dp0"
title ICU project launcher

set "KAFKA_HOME=C:\kafka_2.13-4.3.1"
set "PY=.venv\Scripts\python.exe"
set "PATIENTS=%~1"
if "%PATIENTS%"=="" set "PATIENTS=50"

rem Settings inherited by every window started below
rem (fixed heap: kafka-server-start.bat otherwise calls wmic, which is missing on new Windows 11 builds)
set "KAFKA_HEAP_OPTS=-Xmx512M -Xms256M"
set "PYTHONIOENCODING=utf-8"

echo.
echo  Real-Time ICU Deterioration Risk Prediction
echo  ===========================================
echo.

rem ---- checks -----------------------------------------------------------
if not exist "%KAFKA_HOME%\bin\windows\kafka-server-start.bat" (
  echo  ERROR: Kafka not found at %KAFKA_HOME%
  echo         Edit KAFKA_HOME at the top of this file.
  goto :fail
)
if not exist "%PY%" (
  echo  ERROR: Python virtual environment not found: %PY%
  goto :fail
)
netstat -ano | findstr /r /c:":9092 .*LISTENING" >nul
if not errorlevel 1 (
  echo  The project already seems to be running ^(port 9092 is in use^).
  echo  Run stop_project.bat first, then start again.
  goto :fail
)
for /f %%m in ('powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)"') do set "FREEMB=%%m"
if defined FREEMB if %FREEMB% LSS 2000 (
  echo  WARNING: only %FREEMB% MB of memory is free. The project needs about 2 GB.
  echo           Close Chrome, PowerPoint and other large apps for a smoother demo.
  echo.
)

rem ---- 1. fresh Kafka storage --------------------------------------------
rem Old Kafka data crashes the broker on Windows once it passes the 1 h
rem retention (it cannot delete its own open files), so every start is fresh.
echo  [1/5] Resetting Kafka data and Spark checkpoints...
if exist "data\kafka_kraft_logs" rmdir /s /q "data\kafka_kraft_logs"
for /d %%D in ("data\checkpoints\*") do rmdir /s /q "%%~D"
set "CID="
for /f "delims=" %%i in ('call "%KAFKA_HOME%\bin\windows\kafka-storage.bat" random-uuid 2^>nul') do set "CID=%%i"
if not defined CID (
  echo  ERROR: could not create a Kafka cluster id.
  goto :fail
)
call "%KAFKA_HOME%\bin\windows\kafka-storage.bat" format -t %CID% -c config\kafka_server_kraft.properties >nul 2>&1
if errorlevel 1 (
  echo  ERROR: formatting Kafka storage failed.
  goto :fail
)

rem ---- 2. Kafka broker ----------------------------------------------------
echo  [2/5] Starting Kafka...
start "ICU - Kafka" cmd /k "%KAFKA_HOME%\bin\windows\kafka-server-start.bat" config\kafka_server_kraft.properties
set /a tries=0
:wait_kafka
set /a tries+=1
if %tries% GTR 60 (
  echo  ERROR: Kafka did not start within 2 minutes. Check the "ICU - Kafka" window.
  goto :fail
)
ping -n 3 127.0.0.1 >nul
netstat -ano | findstr /r /c:":9092 .*LISTENING" >nul
if errorlevel 1 goto :wait_kafka

rem ---- 3. topics ----------------------------------------------------------
echo  [3/5] Creating Kafka topics...
call "%KAFKA_HOME%\bin\windows\kafka-topics.bat" --create --if-not-exists --topic vitals-telemetry --bootstrap-server 127.0.0.1:9092 --partitions 6 --replication-factor 1 >nul 2>&1
call "%KAFKA_HOME%\bin\windows\kafka-topics.bat" --create --if-not-exists --topic vitals-bp-events --bootstrap-server 127.0.0.1:9092 --partitions 2 --replication-factor 1 >nul 2>&1
call "%KAFKA_HOME%\bin\windows\kafka-topics.bat" --create --if-not-exists --topic vitals-alerts --bootstrap-server 127.0.0.1:9092 --partitions 2 --replication-factor 1 >nul 2>&1

rem ---- 4. simulator, Spark pipeline, dashboard ----------------------------
echo  [4/5] Starting the patient simulator (%PATIENTS% patients), Spark and the dashboard...
start "ICU - Simulator" cmd /k %PY% -m generator.producer --patients %PATIENTS% --speed 1.0
start "ICU - Spark" cmd /k %PY% -m streaming.pipeline
start "ICU - Dashboard" cmd /k %PY% -m streamlit run dashboard\app.py --server.headless true

rem ---- 5. open the dashboard ----------------------------------------------
echo  [5/5] Waiting for the dashboard...
set /a tries=0
:wait_dash
set /a tries+=1
if %tries% GTR 30 goto :open
ping -n 3 127.0.0.1 >nul
netstat -ano | findstr /r /c:":8501 .*LISTENING" >nul
if errorlevel 1 goto :wait_dash
:open
start "" http://localhost:8501

echo.
echo  Started. Dashboard: http://localhost:8501
echo  The first patient risk scores appear after about 1.5 minutes.
echo  To stop everything, double-click stop_project.bat.
echo.
echo  This window closes in 20 seconds.
ping -n 21 127.0.0.1 >nul
exit /b 0

:fail
echo.
pause
exit /b 1
