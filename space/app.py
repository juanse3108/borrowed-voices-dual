"""Borrowed Voices -- Hugging Face Gradio Space (ZeroGPU).

A plain Gradio app, launched the standard way so ZeroGPU is happy.
API endpoints (used by the GitHub Pages site through @gradio/client):
  /health        -> model info
  /rebuild_cpu   -> RAVE reconstruction on CPU (used by the web page; no GPU quota)
  /rebuild       -> RAVE reconstruction on the ZeroGPU GPU (used by the Gradio UI)
"""
import os
import tempfile
import time
from math import gcd
from pathlib import Path

import spaces  # ZeroGPU: import before torch touches CUDA
import gradio as gr
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("RAVE_MODEL", ROOT / "server" / "models" / "rave.ts"))
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "8"))
HOP = 2048  # RAVE v1 works on multiples of 2048 samples
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

MODEL = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()
SR = int(MODEL.sampling_rate) if hasattr(MODEL, "sampling_rate") else 48000
with torch.no_grad():  # warm up
    for _ in range(2):
        MODEL(torch.zeros(1, 1, HOP * 4))
print(f"[borrowed-voices] loaded {MODEL_PATH.name} at {SR} Hz")


def _load(path):
    if not path:
        raise gr.Error("Record or upload a sound first.")
    data, sr = sf.read(path, always_2d=False, dtype="float32")
    if data.ndim == 2:
        data = data.mean(axis=1)
    if int(sr) != SR:
        g = gcd(int(sr), SR)
        data = resample_poly(data, SR // g, int(sr) // g).astype(np.float32)
    data = data[: int(MAX_SECONDS * SR)]
    if len(data) < HOP:
        raise gr.Error("That recording is too short.")
    n = len(data)
    return np.pad(data, (0, (-n) % HOP)), n


def _run(audio, device):
    x, n = _load(audio)
    model = MODEL.to(device)
    t0 = time.time()
    with torch.no_grad():
        torch.manual_seed(42)
        y = model(torch.from_numpy(x).reshape(1, 1, -1).to(device)).reshape(-1).cpu().numpy()[:n]
    elapsed = time.time() - t0
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-6:
        y = y * (0.95 / peak)
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(out, np.clip(y, -1, 1), SR, subtype="PCM_16")
    info = {"processing_seconds": round(elapsed, 3), "sample_rate": SR,
            "input_seconds": round(n / SR, 3), "device": device, "model": MODEL_PATH.name}
    return out, info


def rebuild_cpu(audio):
    return _run(audio, "cpu")


@spaces.GPU(duration=20)
def rebuild(audio):
    return _run(audio, "cuda" if torch.cuda.is_available() else "cpu")


def health():
    return {"ok": True, "model": MODEL_PATH.name, "sample_rate": SR, "max_seconds": MAX_SECONDS}


with gr.Blocks(title="Borrowed Voices") as demo:
    gr.Markdown(
        "# Borrowed Voices\n"
        "Record an everyday sound and hear it rebuilt by a RAVE model trained on ESC-50 everyday sounds.  \n"
        "For the full experience — beats and live Strudel code — open "
        "[smritis21.github.io/borrowed-voices](https://smritis21.github.io/borrowed-voices/).  \n"
        "Group 6 · AI & Art · LIACS, Leiden University"
    )
    with gr.Row():
        inp = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your sound")
        out = gr.Audio(type="filepath", label="RAVE's version")
    info = gr.JSON(label="Details")
    gr.Button("Rebuild with RAVE", variant="primary").click(rebuild, inp, [out, info], api_name="rebuild")
    # API-only endpoints for the web page
    gr.Button(visible=False).click(rebuild_cpu, inp, [out, info], api_name="rebuild_cpu")
    gr.Button(visible=False).click(health, None, info, api_name="health")

demo.queue(default_concurrency_limit=2).launch()
