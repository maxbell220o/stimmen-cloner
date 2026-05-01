$ErrorActionPreference = "Stop"
$venvPython = "$HOME\cb311\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
  Write-Host "Fehlt: $venvPython"
  Write-Host "Bitte erst deine 3.11-Umgebung erstellen (cb311)."
  exit 1
}

uv pip install --python $venvPython -r requirements.txt
& $venvPython app.py
