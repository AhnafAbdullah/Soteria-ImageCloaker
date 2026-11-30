"""Demo app: REST API, isolation between users, checkpoint choice. Skipped without gradio.

Uses a tiny untrained generator through $SOTERIA_CHECKPOINT, so no download.
"""
from __future__ import annotations

import importlib.util
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("gradio")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from soteria.generator import CloakGenerator  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "demo" / "app.py"


@pytest.fixture(scope="module")
def app_module(tmp_path_factory):
    ckpt = tmp_path_factory.mktemp("ckpt") / "generator_ema.pt"
    G = CloakGenerator(8 / 255, pretrained=False)
    torch.nn.init.normal_(G.net.segmentation_head[0].weight, std=1.0)
    torch.save({"state_dict": G.state_dict(), "eps": 8 / 255, "step": 42}, ckpt)
    mp = pytest.MonkeyPatch()
    mp.setenv("SOTERIA_CHECKPOINT", str(ckpt))
    spec = importlib.util.spec_from_file_location("soteria_demo_app", APP)
    module = importlib.util.module_from_spec(spec)
    sys.modules["soteria_demo_app"] = module
    spec.loader.exec_module(module)
    yield module
    mp.undo()


def jpeg(seed: int, size=(200, 150), gps=False) -> bytes:
    img = Image.fromarray(np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    exif = Image.Exif()
    if gps:
        exif[0x8825] = {2: (33.0, 41.0, 0.0), 1: "N"}
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95, exif=exif)
    return buf.getvalue()


def psnr(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return 10 * np.log10(255 ** 2 / max(((a - b) ** 2).mean(), 1e-10))


def test_health_and_cloak(app_module):
    client = TestClient(app_module.app)
    assert client.get("/api/health").json()["step"] == 42
    r = client.post("/api/cloak", params={"max_side": 100}, files={"file": ("p.jpg", jpeg(0, gps=True), "image/jpeg")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    out = Image.open(io.BytesIO(r.content))
    assert max(out.size) == 100 and not dict(out.getexif())                 # resized, metadata dropped
    assert client.post("/api/cloak", files={"file": ("x.jpg", b"nope", "image/jpeg")}).status_code == 400
    assert client.post("/api/cloak", params={"max_side": 5000},
                       files={"file": ("p.jpg", jpeg(0), "image/jpeg")}).status_code == 422


def test_concurrent_users_get_their_own_photo(app_module):
    client = TestClient(app_module.app)
    photos = [jpeg(seed) for seed in range(6)]
    originals = [Image.open(io.BytesIO(p)).convert("RGB") for p in photos]

    def call(i):
        return Image.open(io.BytesIO(client.post("/api/cloak", files={"file": (f"{i}.jpg", photos[i], "image/jpeg")}).content))

    with ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(call, range(6)))
    for i, out in enumerate(outs):
        own = psnr(out, originals[i])
        assert all(own > psnr(out, originals[j]) + 10 for j in range(6) if j != i)


def test_output_files_are_unique_per_request(app_module):
    img = Image.new("RGB", (64, 64), "white")
    paths = {app_module.save_output(img) for _ in range(5)}
    assert len(paths) == 5


def test_checkpoint_picks_most_trained(app_module, tmp_path, monkeypatch):
    # runs/ next to the demo folder holds a 300-step smoke run and the real run.
    demo_dir = tmp_path / "demo"
    demo_dir.mkdir()
    for name, step in (("smoke", 300), ("base_256", 18000)):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        torch.save({"step": step}, d / "generator_ema.pt")
    monkeypatch.delenv("SOTERIA_CHECKPOINT")
    monkeypatch.setattr(app_module, "HERE", demo_dir)
    assert app_module.find_checkpoint().parent.name == "base_256"
