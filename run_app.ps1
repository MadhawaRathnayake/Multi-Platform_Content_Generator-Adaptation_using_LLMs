# Unified Startup Script for Content Generator

# 1. Activate Virtual Environment
if (Test-Path ".\venv\Scripts\activate.ps1") {
    . .\venv\Scripts\activate.ps1
} else {
    Write-Error "Virtual environment not found. Please run the setup steps in README.md first."
    exit
}

# 2. Set PYTHONPATH so modules can be found
$env:PYTHONPATH = "."

Write-Host "Starting Multi-Platform Content Generator..." -ForegroundColor Cyan

# 3. Start Backend (FastAPI)
Write-Host "Starting Backend (FastAPI) on http://localhost:8000..." -ForegroundColor Green
$backendProcess = Start-Process python -ArgumentList "-m uvicorn backend.main:app --host 127.0.0.1 --port 8000" -PassThru -NoNewWindow

# 4. Start Frontend (Streamlit)
Write-Host "Starting Frontend (Streamlit) on http://localhost:8501..." -ForegroundColor Green
$frontendProcess = Start-Process python -ArgumentList "-m streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1" -PassThru -NoNewWindow

Write-Host "Both services are starting!" -ForegroundColor Yellow
Write-Host "Press Ctrl+C in this window to stop both services." -ForegroundColor White

# Keep the script running to monitor the processes
try {
    while ($true) {
        if ($backendProcess.HasExited) { Write-Error "Backend exited unexpectedly!"; break }
        if ($frontendProcess.HasExited) { Write-Error "Frontend exited unexpectedly!"; break }
        Start-Sleep -Seconds 2
    }
}
finally {
    Write-Host "Stopping services..." -ForegroundColor Red
    if ($backendProcess -and !$backendProcess.HasExited) {
        Stop-Process -Id $backendProcess.Id -Force -ErrorAction SilentlyContinue
    }
    if ($frontendProcess -and !$frontendProcess.HasExited) {
        Stop-Process -Id $frontendProcess.Id -Force -ErrorAction SilentlyContinue
    }
}
