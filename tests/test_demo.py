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
    mp.setenv("SOTERIA_AI_VIEW", "0")              # no big model downloads in tests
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


def test_root_and_page_aliases_navigate_to_gradio(app_module):
    client = TestClient(app_module.app)
    landing = client.get("/")
    assert landing.status_code == 200 and b'href="/protect"' in landing.content

    for alias, destination in (("protect", "protect"), ("editing", "editing"), ("limits", "limits")):
        response = client.get(f"/{alias}?lang=ur", follow_redirects=False)
        assert response.status_code == 307
        assert response.headers["location"] == f"/app/{destination}?lang=ur"
        assert client.get(response.headers["location"]).status_code == 200

    assert client.get("/protect?lang=unexpected", follow_redirects=False).headers["location"] == \
        "/app/protect?lang=en"


def test_rights_notice_metadata(app_module):
    import xml.etree.ElementTree as ET
    client = TestClient(app_module.app)
    r = client.post("/api/cloak", params={"max_side": 100}, files={"file": ("p.jpg", jpeg(1, gps=True), "image/jpeg")})
    out = Image.open(io.BytesIO(r.content))
    xmp = out.info["XML:com.adobe.xmp"]
    root = ET.fromstring(xmp[xmp.index("<x:xmpmeta"):xmp.index("</x:xmpmeta>") + len("</x:xmpmeta>")])  # well-formed
    ns = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "plus": "http://ns.useplus.org/ldf/xmp/1.0/",
          "xmpRights": "http://ns.adobe.com/xap/1.0/rights/"}
    desc = root.find("rdf:RDF/rdf:Description", ns)
    assert desc.get(f"{{{ns['plus']}}}DataMining") == "http://ns.useplus.org/ldf/vocab/DMI-PROHIBITED"
    langs = {li.get("{http://www.w3.org/XML/1998/namespace}lang"): li.text
             for li in desc.findall("plus:OtherConstraints/rdf:Alt/rdf:li", ns)}
    assert set(langs) == {"x-default", "ur"} and "not authorise" in langs["x-default"]
    assert desc.find("xmpRights:UsageTerms", ns) is not None
    assert "not authorise" in out.info["Disclaimer"]
    assert not dict(out.getexif())                                     # still no EXIF / GPS
    r = client.post("/api/cloak", params={"max_side": 100, "rights_notice": False},
                    files={"file": ("p.jpg", jpeg(1), "image/jpeg")})
    plain = Image.open(io.BytesIO(r.content))
    assert "XML:com.adobe.xmp" not in plain.info and "Disclaimer" not in plain.info


def test_ui_download_has_notice_only_when_ticked(app_module):
    img = Image.new("RGB", (64, 64), "white")
    with_notice = Image.open(app_module.save_output(img, True))
    without = Image.open(app_module.save_output(img, False))
    assert "XML:com.adobe.xmp" in with_notice.info and "XML:com.adobe.xmp" not in without.info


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


def test_instant_mode_streams_then_reports(app_module):
    img = Image.fromarray(np.random.default_rng(3).integers(0, 255, (96, 128, 3), dtype=np.uint8))
    steps = list(app_module.protect(img, 512, "en", True))
    (original, cloaked), path, text, _ = steps[0]
    assert original.size == cloaked.size == (128, 96) and Path(path).exists() and "PSNR" in text
    with pytest.raises(Exception, match="upload"):
        next(app_module.protect(None, 512, "en", True))


def test_maximum_mode_streams_scores_and_honours_the_decoy(app_module, monkeypatch):
    seen = {}

    def fake_strengthen(original, start, lm, *, decoy, steps, mask_min, step_lock):
        seen.update(decoy=decoy, lock=step_lock)
        for s in range(1, 10):
            yield s, start, {"face": 1 - s / 10, "decoy": s / 10}
    monkeypatch.setattr(app_module.VIEW, "strengthen", fake_strengthen)
    monkeypatch.setattr(app_module.VIEW, "landmarks", lambda img: None)
    img = Image.new("RGB", (64, 64), "gray")
    out = list(app_module.protect_max(img, 512, "ur", True, "cat"))
    assert seen["decoy"] == "cat" and seen["lock"] is app_module.LOCK     # instant requests can get in between steps
    assert "90%" in out[9][3] and "dir=\"rtl\"" in out[9][3]              # last live update, in Urdu
    assert Path(out[-2][1]).exists()


def test_every_language_has_every_text(app_module):
    ui = app_module.ui
    assert set(ui.T["en"]) == set(ui.T["ur"])
    assert all(len(ui.T[lang]["sizes"]) == len(ui.SIZES) for lang in ui.T)


def test_gallery_shows_every_image(app_module):
    import json
    g = json.loads((APP.parent / "gallery" / "gallery.json").read_text(encoding="utf-8"))
    html = app_module.ui.gallery_html("en")
    for part in g.values():
        for item in part["items"]:
            for f in item["files"].values():
                assert f"gallery/{f}" in html and (APP.parent / "gallery" / f).exists()


def test_report_names_a_missing_face_detector(app_module):
    from ai_view import Report
    html = app_module.ui.report_html(Report(missing=["face detector"], no_detector=True), "en", 0.3)
    assert "detector is not available" in html and "No face found" not in html


def test_identity_cloak_survives_downscaling_and_keeps_the_budget(app_module):
    """The bug: above 256 px the native cloak is averaged away by any model that shrinks the photo."""
    from soteria.infer import cloak_image
    from soteria.mask import texture_mask

    class FineDetail(torch.nn.Module):               # like the trained one: detail at the scale it is run at
        eps, mask_min = 8 / 255, 0.3

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, mask):
            ys, xs = torch.meshgrid(torch.arange(x.shape[-2]), torch.arange(x.shape[-1]), indexing="ij")
            out = (x + self.eps * (((ys // 2 + xs // 2) % 2) * 2 - 1) * mask).clamp(0, 1)
            return out, out - x
    G = FineDetail()
    base = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((768, 768), Image.BICUBIC)
    lm = torch.tensor([[[285., 354.], [483., 354.], [384., 450.], [303., 549.], [465., 549.]]])

    def small(im):
        return np.asarray(im.resize((256, 256), Image.BOX), np.float32)
    left = {}
    for target in ("native", "identity"):
        out = cloak_image(G, img, target=target, landmarks=lm if target == "identity" else None)
        d = torch.from_numpy(np.asarray(out, np.float32) - np.asarray(img, np.float32)).permute(2, 0, 1)[None]
        x = torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)[None]
        assert (d.abs() <= 8 * texture_mask(x, 0.3) + 0.51).all()             # 0.51: 8-bit rounding
        left[target] = np.abs(small(out) - small(img)).mean()
    assert left["identity"] > 3 * left["native"]
