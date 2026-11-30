"""Borrowed Voices -- RAVE reconstruction server for the Group 6 demo.

Receives a short recording from the web page, runs it through an exported
RAVE (v1) TorchScript model and returns the reconstruction as a WAV file.

Run locally:
    pip install -r requirements.txt
    RAVE_MODEL=models/rave_esc50_7day_099.ts uvicorn app:app --host 0.0.0.0 --port 7860

Environment variables:
    RAVE_MODEL       path to the exported TorchScript model (.ts)
    MAX_SECONDS      longest clip accepted, in seconds (default 8)
    ALLOWED_ORIGINS  comma-separated list of web origins allowed to call the server,
                     e.g. "https://<user>.github.io,http://localhost:8000" (default "*")
    TORCH_THREADS    CPU threads for inference (default 4)
"""
import io
import os
import threading
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("RAVE_MODEL", HERE / "models" / "rave.ts"))
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "8"))
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
HOP = 2048  # RAVE v1 processes audio in multiples of 2048 samples

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))

app = FastAPI(title="Borrowed Voices (Group 6)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Processing-Seconds", "X-Model", "X-Sample-Rate", "X-Input-Seconds"],
)


@app.middleware("http")
async def private_network_access(request: Request, call_next):
    """Allow an https page (e.g. GitHub Pages) to reach a server on localhost/LAN in Chrome."""
    response = await call_next(request)
    if request.headers.get("access-control-request-private-network") == "true":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


_model = None
_model_sr = 48000
_model_error = None
_lock = threading.Lock()


def load_model():
    global _model, _model_sr, _model_error
    try:
        model = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()
        sr = 48000
        if hasattr(model, "sampling_rate"):
            sr = int(model.sampling_rate)
        with torch.no_grad():  # warm up: the first TorchScript passes are slow
            for _ in range(2):
                model(torch.zeros(1, 1, HOP * 4))
        _model, _model_sr, _model_error = model, sr, None
        print(f"[borrowed-voices] loaded {MODEL_PATH} at {sr} Hz")
    except Exception as exc:  # keep the server up so /health can report the problem
        _model, _model_error = None, f"{type(exc).__name__}: {exc}"
        print(f"[borrowed-voices] could not load {MODEL_PATH}: {_model_error}")


load_model()


def to_mono_float(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return data


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    g = gcd(sr_in, sr_out)
    return resample_poly(audio, sr_out // g, sr_in // g).astype(np.float32)


@app.get("/health")
def health():
    return {
        "ok": _model is not None,
        "model": MODEL_PATH.name,
        "sample_rate": _model_sr,
        "max_seconds": MAX_SECONDS,
        "error": _model_error,
    }


@app.post("/reconstruct")
def reconstruct(audio: UploadFile = File(...), seed: int = 42):
    if _model is None:
        raise HTTPException(503, f"Model not loaded: {_model_error}")
    raw = audio.file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "File too large")
    try:
        data, sr = sf.read(io.BytesIO(raw), always_2d=False)
    except Exception as exc:
        raise HTTPException(400, f"Could not read audio (send WAV/FLAC/OGG): {exc}")
    x = resample(to_mono_float(data), int(sr), _model_sr)
    x = x[: int(MAX_SECONDS * _model_sr)]
    if len(x) < HOP:
        raise HTTPException(400, "Recording too short")
    n = len(x)
    x = np.pad(x, (0, (-n) % HOP))  # RAVE needs a multiple of the hop size
    t0 = time.time()
    with _lock, torch.no_grad():
        torch.manual_seed(seed)
        y = _model(torch.from_numpy(x).reshape(1, 1, -1)).reshape(-1).cpu().numpy()
    elapsed = time.time() - t0
    y = y[:n]
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-6:
        y = y * (0.95 / peak)  # normalise loudness for playback
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1, 1), _model_sr, format="WAV", subtype="PCM_16")
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={
            "X-Processing-Seconds": f"{elapsed:.3f}",
            "X-Model": MODEL_PATH.name,
            "X-Sample-Rate": str(_model_sr),
            "X-Input-Seconds": f"{n / _model_sr:.3f}",
        },
    )


# Serve the web page as well, so on poster day one command runs everything:
# open http://localhost:7860 in the browser.
DOCS = HERE.parent / "docs"
if DOCS.exists():
    @app.get("/")
    def index():
        return FileResponse(DOCS / "index.html")

    app.mount("/static", StaticFiles(directory=DOCS), name="static")
