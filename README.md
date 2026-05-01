# Chatterbox TTS & Whisper Web-UI

Eine kleine Flask-App fuer:

- **Lokales TTS** via [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) (Voice-Cloning ueber Referenz-Sample)
- **Online-TTS** via Microsoft Edge (`edge-tts`)
- **Transkription** von Audio via OpenAI Whisper inkl. einfacher Sprecher-Erkennung

## Voraussetzungen

- Windows mit PowerShell
- Python **3.11** in einer venv unter `%USERPROFILE%\cb311` (also `C:\Users\<DU>\cb311`)
- [`uv`](https://github.com/astral-sh/uv) im PATH (`pip install uv` oder `winget install astral-sh.uv`)
- Optional: NVIDIA-GPU mit CUDA fuer schnellere Generierung (sonst CPU-Fallback)

### venv einmalig anlegen

```powershell
py -3.11 -m venv $HOME\cb311
```

## Starten

Im Projektordner ([Playground/](.)) ausfuehren:

```powershell
powershell -ExecutionPolicy Bypass -File .\start_server.ps1
```

Das Skript ([start_server.ps1](start_server.ps1)) macht zwei Dinge:

1. Installiert die Abhaengigkeiten aus [requirements.txt](requirements.txt) in die `cb311`-venv via `uv pip install`.
2. Startet [app.py](app.py) mit dem Python-Interpreter aus der venv.

Anschliessend ist die Oberflaeche unter **http://localhost:7860** erreichbar.

## Hinweise

- Beim ersten Aufruf des lokalen TTS wird das Chatterbox-Modell heruntergeladen — das kann einige Minuten dauern.
- Hochgeladene Samples landen in [uploads/](uploads/), generierte/transkribierte Ergebnisse in [outputs/](outputs/).
- Maximale Upload-Groesse: 25 MB. Erlaubte Audio-Formate: `wav`, `mp3`, `m4a`, `flac`, `ogg`.
- Falls die ExecutionPolicy dauerhaft gelockert werden soll, einmalig als Admin: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
