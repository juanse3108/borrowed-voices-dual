
"""Borrowed Voices: dual-model RAVE reconstruction server."""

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
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"

MODEL_CONFIG = {
    "bird": {
        "path": MODELS_DIR / "birds_best_v2_nopca.ts",
        "sample_rate": 32000,
    },
    "everyday": {
        "path": MODELS_DIR / "everyday_model.ts",
        "sample_rate": 48000,
    },
}

MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "8"))
HOP = 2048

ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS", "*"
    ).split(",")
    if origin.strip()
]

torch.set_num_threads(
    int(os.environ.get("TORCH_THREADS", "4"))
)

app = FastAPI(title="Borrowed Voices: Dual RAVE")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=[
        "X-Processing-Seconds",
        "X-Model",
        "X-Sample-Rate",
        "X-Input-Seconds",
    ],
)


@app.middleware("http")
async def private_network_access(
    request: Request,
    call_next
):
    response = await call_next(request)

    if request.headers.get(
        "access-control-request-private-network"
    ) == "true":
        response.headers[
            "Access-Control-Allow-Private-Network"
        ] = "true"

    return response


models = {}
errors = {}
inference_lock = threading.Lock()


def load_models():
    for name, config in MODEL_CONFIG.items():
        try:
            model = torch.jit.load(
                str(config["path"]),
                map_location="cpu"
            ).eval()

            with torch.inference_mode():
                model(torch.zeros(1, 1, HOP * 4))

            models[name] = model
            errors[name] = None

            print(
                f"Loaded {name}: {config['path'].name}",
                flush=True
            )

        except Exception as exc:
            errors[name] = str(exc)
            print(
                f"Could not load {name}: {exc}",
                flush=True
            )


load_models()


def resample_audio(audio, sr_in, sr_out):
    if sr_in == sr_out:
        return audio

    factor = gcd(sr_in, sr_out)

    return resample_poly(
        audio,
        sr_out // factor,
        sr_in // factor
    ).astype(np.float32)


@app.get("/health")
def health():
    return {
        "ok": all(name in models for name in MODEL_CONFIG),
        "models": {
            name: {
                "loaded": name in models,
                "sample_rate": config["sample_rate"],
                "error": errors.get(name),
            }
            for name, config in MODEL_CONFIG.items()
        },
        "max_seconds": MAX_SECONDS,
        "model": MODEL_CONFIG["everyday"]["path"].name,
        "sample_rate": 48000,
        "error": errors.get("everyday"),
    }


def reconstruct_audio(
    audio: UploadFile,
    model_name: str,
    seed: int
):
    if model_name not in models:
        raise HTTPException(
            503,
            f"Model unavailable: {errors.get(model_name)}"
        )

    raw = audio.file.read()

    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "File too large")

    try:
        data, sr = sf.read(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(
            400,
            f"Cannot decode audio: {exc}"
        )

    data = np.asarray(data, dtype=np.float32)

    if data.ndim == 2:
        data = data.mean(axis=1)

    if len(data) == 0 or not np.all(np.isfinite(data)):
        raise HTTPException(400, "Invalid audio")

    target_sr = MODEL_CONFIG[model_name]["sample_rate"]

    data = data[:int(MAX_SECONDS * sr)]
    data = resample_audio(data, sr, target_sr)

    if len(data) < HOP:
        raise HTTPException(400, "Recording too short")

    original_length = len(data)

    data = np.pad(
        data,
        (0, (-original_length) % HOP)
    )

    start = time.perf_counter()

    with inference_lock, torch.inference_mode():
        torch.manual_seed(seed)

        output = models[model_name](
            torch.from_numpy(data).reshape(1, 1, -1)
        )

        result = output.reshape(-1).cpu().numpy()

    elapsed = time.perf_counter() - start

    if not np.all(np.isfinite(result)):
        raise HTTPException(
            500,
            "Model produced invalid audio"
        )

    result = result[:original_length]

    peak = float(np.max(np.abs(result)))

    if peak > 1e-6:
        result *= 0.95 / peak

    buffer = io.BytesIO()

    sf.write(
        buffer,
        np.clip(result, -1, 1),
        target_sr,
        format="WAV",
        subtype="PCM_16"
    )

    return Response(
        content=buffer.getvalue(),
        media_type="audio/wav",
        headers={
            "X-Processing-Seconds": f"{elapsed:.3f}",
            "X-Model": model_name,
            "X-Sample-Rate": str(target_sr),
            "X-Input-Seconds": f"{original_length / target_sr:.3f}",
        },
    )


@app.post("/reconstruct")
def reconstruct_original(
    audio: UploadFile = File(...),
    seed: int = 42
):
    return reconstruct_audio(audio, "everyday", seed)


@app.post("/reconstruct/everyday")
def reconstruct_everyday(
    audio: UploadFile = File(...),
    seed: int = 42
):
    return reconstruct_audio(audio, "everyday", seed)


@app.post("/reconstruct/bird")
def reconstruct_bird(
    audio: UploadFile = File(...),
    seed: int = 42
):
    return reconstruct_audio(audio, "bird", seed)


DOCS = HERE.parent / "docs"

if DOCS.exists():

    @app.get("/")
    def index():
        return FileResponse(DOCS / "index.html")

    app.mount(
        "/static",
        StaticFiles(directory=DOCS),
        name="static"
    )
