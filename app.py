from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
import subprocess
import threading
import time
import uuid

try:
    import edge_tts
except Exception:
    edge_tts = None
import numpy as np
import perth
import torch
import torch.nn.functional as F
import torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from imageio_ffmpeg import get_ffmpeg_exe
from werkzeug.utils import secure_filename

try:
    import whisper
except Exception:
    whisper = None

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
ALLOWED_EXTENSIONS = {"wav", "mp3", "m4a", "flac", "ogg"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

MODEL = None
MODEL_LOCK = threading.Lock()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WHISPER_MODEL = None
WHISPER_MODEL_NAME = None
WHISPER_LOCK = threading.Lock()

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


DEFAULT_EDGE_VOICES = [
    "de-DE-KatjaNeural",
    "de-DE-ConradNeural",
    "en-US-JennyNeural",
    "en-US-GuyNeural",
    "fr-FR-DeniseNeural",
    "es-ES-ElviraNeural",
]

DEFAULT_TRANSCRIBE_MODELS = ["tiny", "base", "small"]


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def estimate_total_seconds(text: str, is_cold_start: bool, provider: str) -> int:
    text_len = max(1, len(text))
    if provider == "edge":
        return max(6, 4 + int(text_len * 0.02))
    if provider == "transcribe":
        return 80

    if DEVICE == "cuda":
        base = 12
        per_char = 0.05
        cold_extra = 35
    else:
        base = 25
        per_char = 0.18
        cold_extra = 70

    total = base + int(text_len * per_char)
    if is_cold_start:
        total += cold_extra
    return max(total, 10)


def get_model() -> ChatterboxMultilingualTTS:
    global MODEL
    with MODEL_LOCK:
        if MODEL is None:
            if not callable(getattr(perth, "PerthImplicitWatermarker", None)):
                perth.PerthImplicitWatermarker = perth.DummyWatermarker
            MODEL = ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
    return MODEL


def get_whisper_model(model_name: str):
    global WHISPER_MODEL, WHISPER_MODEL_NAME
    if whisper is None:
        raise RuntimeError("openai-whisper ist nicht installiert. Bitte Abhaengigkeiten aktualisieren.")

    with WHISPER_LOCK:
        if WHISPER_MODEL is None or WHISPER_MODEL_NAME != model_name:
            WHISPER_MODEL = whisper.load_model(model_name, device=DEVICE)
            WHISPER_MODEL_NAME = model_name
    return WHISPER_MODEL


def _ffmpeg_convert_to_mono_sr(in_path: Path, out_path: Path, sample_rate: int) -> bool:
    try:
        ffmpeg_exe = get_ffmpeg_exe()
    except Exception:
        return False

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(in_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(out_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        return proc.returncode == 0
    except FileNotFoundError:
        return False


def to_mono_24k(in_path: Path, out_path: Path) -> None:
    if _ffmpeg_convert_to_mono_sr(in_path, out_path, 24000):
        return

    wav, sr = ta.load(str(in_path))
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != 24000:
        wav = ta.functional.resample(wav, sr, 24000)
    ta.save(str(out_path), wav, 24000)


def to_mono_16k(in_path: Path, out_path: Path) -> None:
    if _ffmpeg_convert_to_mono_sr(in_path, out_path, 16000):
        return

    wav, sr = ta.load(str(in_path))
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        wav = ta.functional.resample(wav, sr, 16000)
    ta.save(str(out_path), wav, 16000)


def _update_job(job_id: str, **kwargs) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job.update(kwargs)
        job["last_update_at"] = time.time()
        elapsed = time.time() - job["started_at"]
        job["elapsed_seconds"] = int(elapsed)
        if job.get("status") in {"done", "error"}:
            job["eta_seconds"] = 0
            job["overdue"] = False
        else:
            remaining = max(0, int(job["estimated_total_seconds"] - elapsed))
            job["eta_seconds"] = remaining
            job["overdue"] = elapsed > job["estimated_total_seconds"]


def _run_local_generation_worker(
    job_id: str,
    text: str,
    language: str,
    sample_bytes: bytes,
    original_filename: str,
) -> None:
    try:
        _update_job(job_id, status="running", stage="Sample wird gespeichert", progress=8)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_name = secure_filename(original_filename)
        raw_path = UPLOAD_DIR / f"{timestamp}_{raw_name}"
        with open(raw_path, "wb") as f:
            f.write(sample_bytes)

        _update_job(job_id, stage="Sample wird konvertiert", progress=18)
        ref_wav_path = UPLOAD_DIR / f"{timestamp}_ref.wav"
        to_mono_24k(raw_path, ref_wav_path)

        is_cold = MODEL is None
        _update_job(job_id, stage="Modell wird geladen", progress=30)
        model = get_model()

        _update_job(job_id, stage="Audio wird erzeugt", progress=40)
        generation_result: dict[str, object] = {"wav": None, "error": None}

        def _generate() -> None:
            try:
                generation_result["wav"] = model.generate(
                    text,
                    language_id=language,
                    audio_prompt_path=str(ref_wav_path),
                )
            except Exception as exc:
                generation_result["error"] = exc

        generation_thread = threading.Thread(target=_generate, daemon=True)
        generation_thread.start()

        with JOBS_LOCK:
            estimated_total = JOBS[job_id]["estimated_total_seconds"]

        generation_budget = max(8, int(estimated_total * (0.75 if is_cold else 0.65)))
        generation_start = time.time()
        while generation_thread.is_alive():
            elapsed = time.time() - generation_start
            ratio = min(1.0, elapsed / generation_budget)
            progress = 40 + int(ratio * 48)
            stage = "Audio wird erzeugt"
            if ratio >= 1.0:
                overtime = min(9, int((elapsed - generation_budget) / 8))
                progress = min(97, 88 + overtime)
                stage = "Audio wird erzeugt (laeuft laenger als erwartet)"
            _update_job(job_id, progress=progress, stage=stage)
            time.sleep(0.5)

        generation_thread.join()
        if generation_result.get("error") is not None:
            raise RuntimeError(str(generation_result["error"]))

        wav = generation_result.get("wav")
        if wav is None:
            raise RuntimeError("Modell hat kein Audio erzeugt.")

        if isinstance(wav, np.ndarray):
            wav = torch.from_numpy(wav)
        if not isinstance(wav, torch.Tensor):
            raise RuntimeError(f"Unerwarteter Audio-Typ: {type(wav).__name__}")
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.dtype != torch.float32:
            wav = wav.to(torch.float32)

        _update_job(job_id, stage="Datei wird gespeichert", progress=92)
        output_name = f"output_local_{timestamp}.wav"
        output_path = OUTPUT_DIR / output_name
        ta.save(str(output_path), wav.cpu(), model.sr)

        _update_job(
            job_id,
            status="done",
            stage="Fertig",
            progress=100,
            output_file=output_name,
            completed_at=time.time(),
        )
    except Exception as exc:
        app.logger.exception("Local generation failed")
        _update_job(
            job_id,
            status="error",
            stage="Fehler",
            error=f"{type(exc).__name__}: {exc}",
        )


def _run_edge_generation_worker(
    job_id: str,
    text: str,
    voice_name: str,
    rate: str,
    pitch: str,
) -> None:
    try:
        if edge_tts is None:
            raise RuntimeError("edge-tts ist nicht installiert. Bitte Abhaengigkeiten aktualisieren.")

        _update_job(job_id, status="running", stage="Online-Stimme wird vorbereitet", progress=20)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"output_edge_{timestamp}.mp3"
        output_path = OUTPUT_DIR / output_name

        async def _do_edge() -> None:
            communicate = edge_tts.Communicate(text=text, voice=voice_name, rate=rate, pitch=pitch)
            await communicate.save(str(output_path))

        _update_job(job_id, stage="Online-Stimme wird erzeugt", progress=55)
        asyncio.run(_do_edge())

        _update_job(
            job_id,
            status="done",
            stage="Fertig",
            progress=100,
            output_file=output_name,
            completed_at=time.time(),
        )
    except Exception as exc:
        app.logger.exception("Edge generation failed")
        _update_job(
            job_id,
            status="error",
            stage="Fehler",
            error=f"{type(exc).__name__}: {exc}",
        )


def _format_ts(seconds: float) -> str:
    s = max(0, int(seconds))
    m = s // 60
    sec = s % 60
    return f"{m:02d}:{sec:02d}"


def _segment_embedding(wav_16k: torch.Tensor) -> torch.Tensor:
    if wav_16k.ndim == 2:
        wav_16k = wav_16k.mean(dim=0)
    wav_16k = wav_16k.to(torch.float32).cpu()
    mfcc = ta.transforms.MFCC(sample_rate=16000, n_mfcc=20)(wav_16k.unsqueeze(0))[0]
    mean = mfcc.mean(dim=1)
    std = mfcc.std(dim=1)
    emb = torch.cat([mean, std], dim=0)
    emb = F.normalize(emb, dim=0)
    return emb


def _assign_speakers(segments: list[dict], wav: torch.Tensor, sr: int, max_speakers: int) -> list[dict]:
    centroids: list[torch.Tensor] = []
    counts: list[int] = []
    last_label = 1

    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        s_i = max(0, int(start * sr))
        e_i = min(wav.shape[-1], int(end * sr))
        if e_i <= s_i:
            seg["speaker"] = f"Sprecher {last_label}"
            continue

        clip = wav[s_i:e_i]
        if clip.numel() < int(0.35 * sr):
            seg["speaker"] = f"Sprecher {last_label}"
            continue

        emb = _segment_embedding(clip)
        if not centroids:
            centroids.append(emb)
            counts.append(1)
            last_label = 1
            seg["speaker"] = "Sprecher 1"
            continue

        sims = [float(F.cosine_similarity(emb, c, dim=0)) for c in centroids]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        if best_sim >= 0.88 or len(centroids) >= max_speakers:
            n = counts[best_idx]
            centroids[best_idx] = F.normalize((centroids[best_idx] * n + emb) / (n + 1), dim=0)
            counts[best_idx] = n + 1
            last_label = best_idx + 1
            seg["speaker"] = f"Sprecher {last_label}"
        else:
            centroids.append(emb)
            counts.append(1)
            last_label = len(centroids)
            seg["speaker"] = f"Sprecher {last_label}"

    return segments


def _run_transcription_worker(
    job_id: str,
    audio_bytes: bytes,
    original_filename: str,
    model_name: str,
    max_speakers: int,
) -> None:
    try:
        _update_job(job_id, status="running", stage="Audio wird gespeichert", progress=8)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_name = secure_filename(original_filename)
        raw_path = UPLOAD_DIR / f"{timestamp}_{raw_name}"
        with open(raw_path, "wb") as f:
            f.write(audio_bytes)

        _update_job(job_id, stage="Audio wird vorbereitet", progress=18)
        mono16_path = UPLOAD_DIR / f"{timestamp}_mono16.wav"
        to_mono_16k(raw_path, mono16_path)

        _update_job(job_id, stage="Transkriptionsmodell wird geladen", progress=30)
        model = get_whisper_model(model_name)

        wav, sr = ta.load(str(mono16_path))
        if wav.ndim == 2:
            wav = wav.mean(dim=0)
        wav_np = wav.to(torch.float32).cpu().numpy()

        _update_job(job_id, stage="Transkription laeuft", progress=45)
        result = model.transcribe(wav_np, language="de", fp16=(DEVICE == "cuda"), verbose=False)

        segs = result.get("segments", []) or []
        if not segs:
            raise RuntimeError("Keine Sprache erkannt.")

        _update_job(job_id, stage="Sprecher werden erkannt", progress=70)
        segments = []
        for s in segs:
            segments.append(
                {
                    "start": float(s.get("start", 0.0)),
                    "end": float(s.get("end", 0.0)),
                    "text": str(s.get("text", "")).strip(),
                }
            )
        segments = _assign_speakers(segments, wav, sr, max_speakers=max_speakers)

        _update_job(job_id, stage="Ergebnis wird aufbereitet", progress=92)
        plain_text = " ".join([s["text"] for s in segments if s["text"]]).strip()
        with_speakers_lines = [
            f'{s["speaker"]} [{_format_ts(s["start"])} - {_format_ts(s["end"])}]: {s["text"]}'
            for s in segments
            if s["text"]
        ]
        with_speakers = "\n".join(with_speakers_lines).strip()

        _update_job(
            job_id,
            status="done",
            stage="Fertig",
            progress=100,
            transcript_text=plain_text,
            transcript_with_speakers=with_speakers,
            transcript_segments=segments,
            completed_at=time.time(),
        )
    except Exception as exc:
        app.logger.exception("Transcription failed")
        _update_job(
            job_id,
            status="error",
            stage="Fehler",
            error=f"{type(exc).__name__}: {exc}",
        )


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        device=DEVICE,
        edge_voices=DEFAULT_EDGE_VOICES,
        transcribe_models=DEFAULT_TRANSCRIBE_MODELS,
    )


@app.route("/api/generate", methods=["POST"])
def api_generate():
    provider = (request.form.get("provider") or "local").strip().lower()
    text = (request.form.get("text") or "").strip()
    language = (request.form.get("language") or "de").strip()

    if provider not in {"local", "edge", "transcribe"}:
        return jsonify({"ok": False, "error": "Unbekannter Provider."}), 400
    if provider in {"local", "edge"} and not text:
        return jsonify({"ok": False, "error": "Bitte Text eingeben."}), 400

    sample_bytes = b""
    sample_filename = ""
    transcribe_bytes = b""
    transcribe_filename = ""

    edge_voice_name = (request.form.get("edge_voice_name") or "de-DE-KatjaNeural").strip()
    edge_rate = (request.form.get("edge_rate") or "+0%").strip()
    edge_pitch = (request.form.get("edge_pitch") or "+0Hz").strip()
    transcribe_model = (request.form.get("transcribe_model") or "base").strip().lower()
    transcribe_max_speakers = int(request.form.get("transcribe_max_speakers") or "4")
    transcribe_max_speakers = max(2, min(6, transcribe_max_speakers))

    if provider == "local":
        sample = request.files.get("sample")
        if sample is None or sample.filename == "":
            return jsonify({"ok": False, "error": "Bitte eine Referenz-Audiodatei hochladen."}), 400
        if not allowed_file(sample.filename):
            return jsonify({"ok": False, "error": "Dateityp nicht erlaubt. Erlaubt: wav, mp3, m4a, flac, ogg"}), 400
        sample_bytes = sample.read()
        sample_filename = sample.filename
        if not sample_bytes:
            return jsonify({"ok": False, "error": "Die hochgeladene Datei ist leer."}), 400
    elif provider == "transcribe":
        transcribe_audio = request.files.get("transcribe_audio")
        if transcribe_audio is None or transcribe_audio.filename == "":
            return jsonify({"ok": False, "error": "Bitte eine Audio-Datei hochladen."}), 400
        if not allowed_file(transcribe_audio.filename):
            return jsonify({"ok": False, "error": "Dateityp nicht erlaubt. Erlaubt: wav, mp3, m4a, flac, ogg"}), 400
        transcribe_bytes = transcribe_audio.read()
        transcribe_filename = transcribe_audio.filename
        if not transcribe_bytes:
            return jsonify({"ok": False, "error": "Die hochgeladene Datei ist leer."}), 400

    job_id = uuid.uuid4().hex[:12]
    started_at = time.time()
    estimated_total = estimate_total_seconds(
        text,
        is_cold_start=(MODEL is None),
        provider=provider,
    )

    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "provider": provider,
            "status": "queued",
            "stage": "Wartet auf Start",
            "progress": 2,
            "eta_seconds": estimated_total,
            "estimated_total_seconds": estimated_total,
            "started_at": started_at,
            "last_update_at": started_at,
            "elapsed_seconds": 0,
            "overdue": False,
            "output_file": None,
            "transcript_text": None,
            "transcript_with_speakers": None,
            "transcript_segments": None,
            "error": None,
        }

    if provider == "local":
        worker = threading.Thread(
            target=_run_local_generation_worker,
            args=(job_id, text, language, sample_bytes, sample_filename),
            daemon=True,
        )
    elif provider == "edge":
        worker = threading.Thread(
            target=_run_edge_generation_worker,
            args=(job_id, text, edge_voice_name, edge_rate, edge_pitch),
            daemon=True,
        )
    else:
        worker = threading.Thread(
            target=_run_transcription_worker,
            args=(job_id, transcribe_bytes, transcribe_filename, transcribe_model, transcribe_max_speakers),
            daemon=True,
        )
    worker.start()

    return jsonify({"ok": True, "job_id": job_id})


@app.route("/api/status/<job_id>", methods=["GET"])
def api_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"ok": False, "error": "Job nicht gefunden."}), 404

        if job["status"] not in {"done", "error"}:
            now = time.time()
            elapsed = int(now - job["started_at"])
            remaining = max(0, int(job["estimated_total_seconds"] - elapsed))
            overdue = elapsed > job["estimated_total_seconds"]
            job["elapsed_seconds"] = elapsed
            job["eta_seconds"] = remaining
            job["overdue"] = overdue

            if overdue and job["progress"] < 98:
                overtime = elapsed - int(job["estimated_total_seconds"])
                job["progress"] = min(98, max(int(job["progress"]), 88 + overtime // 10))
                if "laenger als erwartet" not in str(job["stage"]).lower():
                    job["stage"] = "Audio wird finalisiert (laeuft laenger als erwartet)"

        download_url = None
        if job.get("output_file"):
            download_url = url_for("download", filename=job["output_file"])
        file_url = None
        if job.get("output_file"):
            file_url = url_for("file", filename=job["output_file"])

        response = {
            "ok": True,
            "id": job["id"],
            "provider": job.get("provider", "local"),
            "status": job["status"],
            "stage": job["stage"],
            "progress": int(job["progress"]),
            "eta_seconds": int(job["eta_seconds"]),
            "elapsed_seconds": int(job.get("elapsed_seconds", 0)),
            "overdue": bool(job.get("overdue", False)),
            "output_file": job["output_file"],
            "download_url": download_url,
            "file_url": file_url,
            "transcript_text": job.get("transcript_text"),
            "transcript_with_speakers": job.get("transcript_with_speakers"),
            "transcript_segments": job.get("transcript_segments"),
            "error": job["error"],
        }
    return jsonify(response)


@app.route("/download/<path:filename>")
def download(filename: str):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


@app.route("/files/<path:filename>")
def file(filename: str):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=False)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
