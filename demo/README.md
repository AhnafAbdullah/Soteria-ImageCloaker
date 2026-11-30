# Soteria demo: web app and API

A Gradio app (English / Urdu, before/after slider, PNG download without
metadata) mounted on FastAPI, which adds a plain REST endpoint. It runs the
trained generator on CPU: about 0.3 s at 512 px, 1.2 s at 1024 px and 5 s at
2048 px on 2 cores (a free Hugging Face Space). Requests are queued one at a
time; every request gets its own output file.

## Run locally

```bash
.venv/Scripts/python -m pip install gradio fastapi uvicorn python-multipart
.venv/Scripts/python demo/app.py          # http://localhost:7860
```

It loads `$SOTERIA_CHECKPOINT`, else `demo/generator_ema.pt`, else the
most-trained `runs/**/generator_ema.pt` (download the 03_train output into `runs/`).

## API

| | |
|---|---|
| `POST /api/cloak` | form field `file` (JPEG/PNG/WebP, up to 20 MB), optional query `max_side` (64–2048, default 1080). Returns `image/png`; headers `X-Soteria-Seconds`, `X-Soteria-PSNR` |
| `GET /api/health` | model step, eps, max size, device |
| Gradio API `/cloak` | the same as the button; see "Use via API" in the app footer |

```bash
curl -F file=@photo.jpg "https://<user>-soteria.hf.space/api/cloak?max_side=1080" -o protected.png
```

## Deploy to Hugging Face Spaces (free CPU)

1. Build the upload folder (git-ignored; holds the 25 MB model):

   ```bash
   .venv/Scripts/python demo/build_space.py
   ```

   It writes `space/`: `app.py`, `soteria/` (4 modules), `generator_ema.pt`,
   a CPU-only `requirements.txt` and a `README.md` whose header configures the
   Space (Gradio 6.32.0, `app.py`, licence CC BY-NC-SA 4.0 because of FFHQ).
2. On huggingface.co: **New → Space**. Name `soteria`, SDK **Gradio**,
   hardware **CPU basic (free)**, public or private.
3. Upload the **contents** of `space/` (not the folder itself), either:
   - in the browser: the Space's **Files → Add file → Upload files**, dragging
     in everything inside `space/` including the `soteria` folder; or
   - from a terminal: `pip install -U huggingface_hub`, `hf auth login`, then
     `hf upload <user>/soteria space . --repo-type space`.
4. The first build takes ~5–10 min (it installs CPU PyTorch). The Space log
   should end with `Soteria: loaded ... generator_ema.pt (step 18000, eps 8/255)`.
5. Check `https://<user>-soteria.hf.space/api/health`.

To update the Space later, rerun `build_space.py` and upload again.
