# Borrowed Voices

*The machine borrows your sound, and gives it back as music.* A live demo of RAVE, a neural audio model.

**Group 6 · AI & Art · LIACS, Leiden University**
Smriti Sridhar & Juan Sebastián Meléndez G.

Visitors record a short sound, such as a knock on the table, footsteps, typing or a clap.
Our RAVE model trained on ESC-50 everyday sounds rebuilds it, and a Strudel live-coding
editor loops the RAVE version into a beat they can edit.

```
 browser (docs/index.html)                     model server (server/app.py)
 ┌───────────────────────────┐   WAV clip     ┌──────────────────────────────┐
 │ 1 record / upload         │ ─────────────▶ │ resample to 48 kHz, mono     │
 │ 2 show original vs RAVE   │ ◀───────────── │ RAVE v1 TorchScript: model(x)│
 │ 3 Strudel live code + beat│   WAV result   │ return normalised WAV        │
 └───────────────────────────┘                └──────────────────────────────┘
   GitHub Pages (static)                        your laptop, or a Hugging Face Space
```

- `docs/index.html`: the whole web page in one file. GitHub Pages can serve it from `docs/`.
- `server/app.py`: a small FastAPI server that runs the model (`/health`, `/reconstruct`).
- `server/Dockerfile`: for hosting the server online, e.g. on a Hugging Face Docker Space.
- `tools/make_dummy_model.py`: a stand-in model with RAVE's interface, for testing without the real one.

---

## 1. Export the model (once, in the RAVE v1 environment)

Use a **non-cached** export, the same kind used for our evaluation. From the RAVE v1 checkout:

```bash
python export_rave.py --run /path/to/esc50_7day_run --fidelity 0.99 --name esc50_7day_099
# produces rave_esc50_7day_099.ts
```

Copy the `.ts` file to `server/models/`. Do not commit it if it is very large: GitHub rejects files over 100 MB.

## 2. Poster day: run everything on one laptop (most reliable)

```bash
cd server
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Windows PowerShell:  $env:RAVE_MODEL="models/rave_esc50_7day_099.ts"
# macOS/Linux:
export RAVE_MODEL=models/rave_esc50_7day_099.ts
uvicorn app:app --host 0.0.0.0 --port 7860
```

Open **http://localhost:7860** in Chrome or Edge. The server also serves the page, so this one
command is all you need, and step 2 does not need internet.

- The pill at the top right should say **model ready**.
- Strudel and its drum samples load from the internet. Without internet the page switches to
  its built-in beat player automatically.
- In a noisy hall, use a headset or a close microphone.
- Test without the real model: `python tools/make_dummy_model.py server/models/dummy.ts`,
  then set `RAVE_MODEL=models/dummy.ts`.

## 3. Public version: page on GitHub Pages, server online

**Page:** push this repo, then go to *Settings → Pages → Deploy from a branch → `main` / `docs`*.
The page will be at `https://<user>.github.io/<repo>/`.

**Server:** one free option is a Hugging Face Space:
1. Create a new Space with **Docker** as the SDK.
2. Upload the contents of `server/`, with your model saved as `models/rave.ts`
   (Spaces store large files with Git LFS).
3. Optionally set the variable `ALLOWED_ORIGINS=https://<user>.github.io`.
4. When it is running, the server address is `https://<user>-<space>.hf.space`.

**Connect them:** open the page with
`https://<user>.github.io/<repo>/?server=https://<user>-<space>.hf.space`,
or paste the address under **Settings** on the page; the page remembers it.

An https page can also use a server running on `http://localhost:7860` on the same computer,
which is useful for testing.

## Settings (server environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `RAVE_MODEL` | `models/rave.ts` | exported TorchScript model |
| `MAX_SECONDS` | `8` | longest clip accepted (the page records up to 4 s) |
| `ALLOWED_ORIGINS` | `*` | web origins allowed to call the server |
| `TORCH_THREADS` | `4` | CPU threads for inference |

## Notes and limits

- The page records a short clip, then converts it. It is not real-time streaming.
- Audio is processed in memory and not stored by the server.
- Results are stochastic. The server fixes the random seed (42) for each request.
- Licences: RAVE code is CC BY-NC 4.0 (Caillon & Esling, 2021) and ESC-50 is CC BY-NC
  (Piczak, 2015), so a model trained on it is for non-commercial use. Strudel (AGPL-3.0) is
  loaded from its CDN. Keep this repository public and non-commercial.
