"""RAVE Live -- reconstruction server for the Group 6 demo.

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
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("RAVE_MODEL", HERE / "models" / "rave.ts"))
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "8"))
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
HOP = 2048  # RAVE v1 processes audio in multiples of 2048 samples

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))

app = FastAPI(title="RAVE Live (Group 6)")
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
        print(f"[rave-live] loaded {MODEL_PATH} at {sr} Hz")
    except Exception as exc:  # keep the server up so /health can report the problem
        _model, _model_error = None, f"{type(exc).__name__}: {exc}"
        print(f"[rave-live] could not load {MODEL_PATH}: {_model_error}")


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
