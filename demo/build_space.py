"""Assemble a ready-to-upload Hugging Face Space in space/ (git-ignored).

    python demo/build_space.py [--checkpoint runs/.../generator_ema.pt] [--out space]

The Space gets only what the demo runs: the app, its gallery and samples, the
soteria modules it imports, the trained generator_ema.pt (~25 MB; kept out of
GitHub) and a CPU-only requirements.txt. The models it looks through (ArcFace,
AdaFace, CLIP, the SD VAE, ~1.5 GB) download when the Space starts. Upload the folder's contents to a Gradio Space
(see demo/README.md).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
MODULES = ["__init__.py", "generator.py", "mask.py", "infer.py",       # cloaking
           "surrogates.py", "augment.py", "config.py"]                 # the AI view and maximum mode
APP_FILES = ["app.py", "ui.py", "ai_view.py"]
APP_DIRS = ["gallery", "samples", "static"]
GRADIO_VERSION = "6.32.0"        # what the demo was tested with; HF installs it from sdk_version

# Gradio (and its FastAPI / uvicorn) come from the Space's sdk_version, so they
# are not listed. CPU wheels: the free Space has no GPU, and the CUDA build of
# torch is ~2 GB larger. Versions are the ones the demo was tested with.
REQUIREMENTS = """\
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.15.0
torchvision==0.29.2
segmentation-models-pytorch==0.6.0
timm==1.0.31
kornia==0.9.2
open_clip_torch
diffusers
transformers
safetensors
huggingface_hub
opencv-python-headless
pyyaml
numpy
pillow
python-multipart
"""

SPACE_README = """\
---
title: Soteria
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: {gradio}
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Cloak photos against deepfake editing and face recognition
---

# Soteria

Adds an adversarial cloak to a photo in one forward pass of a small U-Net
(trained {step} steps against Stable Diffusion's VAE, CLIP and ArcFace, at
8/255), to make AI editing, face recognition and image-understanding models
less reliable on it. English and Urdu.

**API:** `POST /api/cloak` with a `file` form field (optional query
`max_side`, 64-2048) returns the protected PNG. `GET /api/health` reports the
model. Gradio's own API is at `/cloak` (see "Use via API" in the footer).

Trained on FFHQ (CC BY-NC-SA 4.0) and COCO, hence the non-commercial licence.
Not a guarantee: see the limitations in the app.
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="default: the most-trained runs/**/generator_ema.pt")
    ap.add_argument("--out", type=Path, default=REPO / "space")
    args = ap.parse_args(argv)

    ckpt = args.checkpoint
    if ckpt is None:
        found = list((REPO / "runs").glob("**/generator_ema.pt"))
        if not found:
            raise SystemExit("no runs/**/generator_ema.pt: pass --checkpoint")
        ckpt = max(found, key=lambda p: torch.load(p, map_location="cpu", weights_only=False).get("step") or 0)
    step = torch.load(ckpt, map_location="cpu", weights_only=False).get("step")

    out = args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "soteria").mkdir(parents=True)
    for f in APP_FILES:
        shutil.copy2(REPO / "demo" / f, out / f)
    for d in APP_DIRS:
        if (REPO / "demo" / d).is_dir():
            shutil.copytree(REPO / "demo" / d, out / d)
    for m in MODULES:
        shutil.copy2(REPO / "soteria" / m, out / "soteria" / m)
    shutil.copy2(ckpt, out / "generator_ema.pt")
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "README.md").write_text(SPACE_README.format(gradio=GRADIO_VERSION, step=step), encoding="utf-8")
    print(f"built {out} from {ckpt} (step {step}):")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out)}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
