# Starts the FastAPI backend and the Vite frontend with one command.
# Run from the repo root:  .\dev.ps1
# Press Ctrl+C to stop both.

$root = $PSScriptRoot
$py   = Join-Path $root "backend\.venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Error "Backend venv not found at backend\.venv. See README (Backend setup) first."
    exit 1
}

# Backend (FastAPI) in the background, same console
$api = Start-Process -FilePath $py `
    -ArgumentList "-m", "uvicorn", "stroke_classifier.api.main:app", "--reload", "--port", "8000" `
    -WorkingDirectory (Join-Path $root "backend") -NoNewWindow -PassThru

try {
    Push-Location (Join-Path $root "frontend")
    npm run dev    # Vite in the foreground
}
finally {
    Pop-Location
    # Stop uvicorn and its reload workers when Vite exits
    if ($api -and -not $api.HasExited) { taskkill /PID $api.Id /T /F | Out-Null }
}
