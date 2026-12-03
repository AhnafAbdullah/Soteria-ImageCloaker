"""Soteria web demo and REST API: Gradio UI (English / Urdu) mounted on FastAPI.

    python demo/app.py                      # http://localhost:7860
    curl -F file=@photo.jpg "http://localhost:7860/api/cloak?max_side=1080" -o protected.png

The same file runs as a Hugging Face Space (see demo/build_space.py).

Checkpoint lookup: $SOTERIA_CHECKPOINT, then generator_ema.pt next to this
file (the Space layout), then the newest runs/**/generator_ema.pt in the repo.

Every request is independent: no shared per-user state, a unique output file
per request, and one cloak at a time (a lock), because a free CPU Space has
two cores and parallel cloaks would only make everyone slower.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):                    # Space: soteria/ next to app.py; repo: one level up
    if (p / "soteria").is_dir():
        sys.path.insert(0, str(p))
        break

import gradio as gr                               # noqa: E402
import torch                                      # noqa: E402
import uvicorn                                    # noqa: E402
from fastapi import FastAPI, File, HTTPException, Query, UploadFile   # noqa: E402
from fastapi.responses import Response, FileResponse, RedirectResponse   # noqa: E402
from fastapi.staticfiles import StaticFiles       # noqa: E402

from soteria.infer import cloak_image, load_generator   # noqa: E402

if str(HERE) not in sys.path:
    sys.path.insert(1, str(HERE))
import ui                                         # noqa: E402
from ai_view import DECOYS, MATCH_THRESHOLD, AIView       # noqa: E402

MAX_SIDE = 2048                  # hard cap: ~5 s on a 2-core CPU
MAX_UPLOAD_MB = 20
Image.MAX_IMAGE_PIXELS = 60_000_000              # refuse decompression bombs
OUT_DIR = Path(tempfile.gettempdir()) / "soteria_out"
OUT_DIR.mkdir(exist_ok=True)
KEEP_OUTPUT_S = 3600


def find_checkpoint() -> Path:
    for c in (os.environ.get("SOTERIA_CHECKPOINT"), HERE / "generator_ema.pt"):
        if c and Path(c).is_file():
            return Path(c)
    # In the repo, runs/ can hold several runs (e.g. a 300-step smoke run next to
    # the real one, downloaded at the same moment), so pick the most-trained.
    found = list((HERE.parent / "runs").glob("**/generator_ema.pt")) if (HERE.parent / "runs").is_dir() else []
    if found:
        return max(found, key=lambda p: torch.load(p, map_location="cpu", weights_only=False).get("step") or 0)
    raise FileNotFoundError("No generator_ema.pt: set SOTERIA_CHECKPOINT or put it next to app.py")


CHECKPOINT = find_checkpoint()
G = load_generator(str(CHECKPOINT), "cuda" if torch.cuda.is_available() else "cpu")
LOCK = threading.Lock()
TARGETS = ["identity", "native"]  # what the cloak is tuned for; see soteria.infer.cloak_image
VIEW = AIView()
AI_ON = os.environ.get("SOTERIA_AI_VIEW", "1") != "0"      # tests switch the big models off
STEP = torch.load(CHECKPOINT, map_location="cpu", weights_only=False).get("step")
print(f"Soteria: loaded {CHECKPOINT} (step {STEP}, eps {G.eps * 255:.0f}/255)", flush=True)


def prepare(img: Image.Image, max_side: int) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")      # apply rotation, drop alpha
    side = min(int(max_side), MAX_SIDE)
    if max(img.size) > side:
        img.thumbnail((side, side), Image.LANCZOS)
    return img


def psnr_db(a: Image.Image, b: Image.Image) -> float:
    d = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    return float(10 * np.log10(255 ** 2 / max(float((d ** 2).mean()), 1e-10)))


def run_cloak(img: Image.Image, max_side: int, target: str = "identity") -> tuple[Image.Image, Image.Image, dict]:
    """Returns (resized original, cloaked, stats). The output keeps no metadata."""
    original = prepare(img, max_side)
    if target not in TARGETS:
        target = TARGETS[0]
    lm = VIEW.landmarks(original) if AI_ON and target == "identity" else None
    with LOCK:
        t0 = time.perf_counter()
        cloaked = cloak_image(G, original, target=target, landmarks=lm)
        seconds = time.perf_counter() - t0
    return original, cloaked, {"seconds": round(seconds, 2), "width": cloaked.width, "height": cloaked.height,
                               "psnr_db": round(psnr_db(original, cloaked), 1)}


# ---------------------------------------------------------- rights notice
# Machine-readable "do not edit / do not mine" statement, written into the PNG
# as standard XMP. It is invisible and carries nothing about the person or the
# camera (no names, no GPS). It is a rights statement, not a technical block:
# many platforms strip metadata, and AI services generally do not show it to
# their models. Fields:
#   plus:DataMining       PLUS / IPTC Photo Metadata 2023.1+, value DMI-PROHIBITED
#                         ("Prohibited"; vocabulary prefix per ExifTool's PLUS table)
#   plus:OtherConstraints the notice in words (IPTC 2023.1+, lang-alt)
#   xmpRights:UsageTerms  the same notice, for tools that only read Adobe's rights schema
#   xmpRights:Marked      True = rights-managed
RIGHTS_NOTICE = {
    "x-default": "This photo was shared by its owner. The person shown does not authorise anyone to edit, "
                 "alter or manipulate it in any way, including with AI tools, or to use it for AI training, "
                 "face recognition or any other data mining.",
    "ur": "یہ تصویر اس کے مالک نے شیئر کی ہے۔ تصویر میں موجود شخص کسی کو بھی اسے کسی بھی طرح ایڈٹ کرنے، "
          "بدلنے یا اس میں ہیرا پھیری کرنے کی اجازت نہیں دیتا، بشمول اے آئی ٹولز کے، اور نہ ہی اسے اے آئی کی "
          "تربیت، چہرہ شناسی یا کسی اور ڈیٹا مائننگ کے لیے استعمال کرنے کی۔",
}
PLUS_NS = "http://ns.useplus.org/ldf/xmp/1.0/"
DMI_PROHIBITED = "http://ns.useplus.org/ldf/vocab/DMI-PROHIBITED"


def rights_xmp() -> str:
    from xml.sax.saxutils import escape

    alt = "".join(f'<rdf:li xml:lang="{lang}">{escape(text)}</rdf:li>' for lang, text in RIGHTS_NOTICE.items())
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description rdf:about="" xmlns:plus="{PLUS_NS}" '
        'xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/" '
        f'plus:DataMining="{DMI_PROHIBITED}" xmpRights:Marked="True">'
        f'<plus:OtherConstraints><rdf:Alt>{alt}</rdf:Alt></plus:OtherConstraints>'
        f'<xmpRights:UsageTerms><rdf:Alt>{alt}</rdf:Alt></xmpRights:UsageTerms>'
        '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    )


def png_bytes(img: Image.Image, rights_notice: bool = True) -> bytes:
    """The output PNG: no EXIF/GPS, optionally the rights notice as XMP."""
    from PIL.PngImagePlugin import PngInfo

    info = None
    if rights_notice:
        info = PngInfo()
        info.add_itxt("XML:com.adobe.xmp", rights_xmp())
        info.add_text("Disclaimer", RIGHTS_NOTICE["x-default"])      # standard PNG keyword, shown by more viewers
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def save_output(img: Image.Image, rights_notice: bool = True) -> str:
    """A unique file per request (never a shared name), old ones cleaned up."""
    now = time.time()
    for f in OUT_DIR.glob("*.png"):
        if now - f.stat().st_mtime > KEEP_OUTPUT_S:
            f.unlink(missing_ok=True)
    fd, path = tempfile.mkstemp(prefix="soteria_protected_", suffix=".png", dir=OUT_DIR)
    with os.fdopen(fd, "wb") as f:
        f.write(png_bytes(img, rights_notice))
    return path


# ------------------------------------------------------------------ UI
MAX_STEPS = int(os.environ.get("SOTERIA_MAX_STEPS", 40))
MAX_MODE_SIDE = 1080             # maximum mode optimises every pixel; larger photos are reduced to this


def stats_text(t: dict, key: str, seconds: float, original: Image.Image, protected: Image.Image, lang: str) -> str:
    return ui.rtl_md(t[key].format(seconds=round(seconds, 2), width=protected.width, height=protected.height,
                                   psnr_db=round(psnr_db(original, protected), 1)), lang)


def check_photo(img, lang):
    if img is None:
        raise gr.Error(ui.T[lang or "en"]["empty"])


def analyse(original, protected, lang):
    if not AI_ON:
        return ui.message("AI view is switched off.", lang)
    report = VIEW.report(original, protected, VIEW.landmarks(original))
    return ui.report_html(report, lang, MATCH_THRESHOLD)


def protect(img, max_side, lang, rights_notice=True, target="identity"):
    """Instant mode: the generator, then the real models' view of both photos."""
    lang = lang or "en"
    t = ui.T[lang]
    check_photo(img, lang)
    original, cloaked, stats = run_cloak(img, max_side or ui.DEFAULT_SIZE, target)
    path = save_output(cloaked, bool(rights_notice))
    text = stats_text(t, "stats", stats["seconds"], original, cloaked, lang)
    yield (original, cloaked), path, text, ui.message(t["loading"], lang, pulse=True)
    yield gr.skip(), gr.skip(), gr.skip(), analyse(original, cloaked, lang)


def protect_max(img, max_side, lang, rights_notice=True, decoy=DECOYS[0]):
    """Maximum mode: optimise this photo's cloak and stream the models' scores."""
    lang = lang or "en"
    decoy = decoy if decoy in DECOYS else DECOYS[0]
    t = ui.T[lang]
    check_photo(img, lang)
    original, cloaked, _ = run_cloak(img, min(int(max_side or ui.DEFAULT_SIZE), MAX_MODE_SIDE))
    yield (original, cloaked), None, "", ui.message(t["loading"], lang, pulse=True)
    lm = VIEW.landmarks(original)
    started, history, best = time.perf_counter(), [], cloaked
    try:
        for step, best, scores in VIEW.strengthen(original, cloaked, lm, decoy=decoy, steps=MAX_STEPS,
                                                  mask_min=getattr(G, "mask_min", 0.3), step_lock=LOCK):
            history.append(scores)
            # The photo is large: refresh it every 8 steps, the scores every step.
            yield ((original, best) if step % 8 == 0 else gr.skip(), gr.skip(), gr.skip(),
                   ui.live_html(step, MAX_STEPS, history, decoy, lang, MATCH_THRESHOLD))
    except RuntimeError as e:
        raise gr.Error(str(e))
    path = save_output(best, bool(rights_notice))
    text = stats_text(t, "stats_max", time.perf_counter() - started, original, best, lang)
    yield (original, best), path, text, ui.message(t["loading"], lang, pulse=True)
    yield gr.skip(), gr.skip(), gr.skip(), analyse(original, best, lang)


def switch_language(lang):
    t = ui.T[lang]
    return (ui.hero(lang), gr.update(label=t["image"]), gr.update(label=t["size"], choices=ui.size_choices(lang)),
            gr.update(label=t["target"], choices=ui.target_choices(lang)),
            gr.update(label=t["decoy"]), gr.update(label=t["notice"]), gr.update(value=t["fast"]), gr.update(value=t["max"]),
            gr.update(label=t["slider"]), gr.update(label=t["download"]), "", ui.message(t["idle"], lang),
            gr.update(label=t["tab_live"]), gr.update(label=t["tab_gallery"]), gr.update(label=t["tab_about"]),
            ui.gallery_html(lang), ui.rtl_md(t["about"], lang))


EN = ui.T["en"]
SAMPLES = sorted(str(p) for p in (HERE / "samples").glob("*.jpg"))
demo = gr.Blocks(title="Soteria", delete_cache=(600, KEEP_OUTPUT_S))


def switch_protect(lang):
    t = ui.T[lang]
    return (ui.nav(lang, "protect"), ui.page_header(lang, t["page_protect"], t["sub"]),
            ui.section_label(t["photo_step"], "01"), ui.section_label(t["settings_step"], "02"),
            ui.section_label(t["instant_title"], "02A"), ui.section_label(t["maximum_title"], "02B"),
            ui.section_label(t["result_step"], "03"),
            gr.update(label=t["image"]), gr.update(label=t["size"], choices=ui.size_choices(lang)),
            gr.update(label=t["target"], choices=ui.target_choices(lang)), gr.update(label=t["decoy"]),
            gr.update(label=t["notice"]), gr.update(value=t["fast"]), gr.update(value=t["max"]),
            gr.update(label=t["slider"]), gr.update(label=t["download"]), ui.message(t["idle"], lang))


with demo.route("Protect", "/protect"):
    lang_state = gr.BrowserState("en", storage_key="soteria_lang")
    with gr.Row(elem_classes=["sot-topbar"]):
        nav_html = gr.HTML(ui.nav("en", "protect"))
        lang = gr.Radio(ui.LANGS, value="en", label="Language / زبان", container=False,
                        elem_classes=["sot-lang-switch"])
    header = gr.HTML(ui.page_header("en", EN["page_protect"], EN["sub"]))
    photo_heading = gr.HTML(ui.section_label(EN["photo_step"], "01"))
    with gr.Row(elem_classes=["sot-workspace"]):
        with gr.Column(scale=5):
            with gr.Group(elem_classes=["sot-panel"]):
                image = gr.Image(type="pil", label=EN["image"], sources=["upload", "webcam", "clipboard"], height=330)
                if SAMPLES:
                    gr.Examples(SAMPLES, image, label=EN["samples"])
                with gr.Row():
                    size = gr.Dropdown(ui.size_choices("en"), value=ui.DEFAULT_SIZE, label=EN["size"])
                    notice = gr.Checkbox(value=True, label=EN["notice"])
            settings_heading = gr.HTML(ui.section_label(EN["settings_step"], "02"))
            with gr.Row():
                with gr.Group(elem_classes=["sot-mode-card", "sot-mode-fast"]):
                    fast_heading = gr.HTML(ui.section_label(EN["instant_title"], "02A"))
                    target = gr.Radio(ui.target_choices("en"), value="identity", label=EN["target"])
                    fast = gr.Button(EN["fast"], elem_classes="sot-fast")
                with gr.Group(elem_classes=["sot-mode-card", "sot-mode-max"]):
                    max_heading = gr.HTML(ui.section_label(EN["maximum_title"], "02B"))
                    decoy = gr.Dropdown(DECOYS, value=DECOYS[0], label=EN["decoy"])
                    maximum = gr.Button(EN["max"], elem_classes="sot-max")
        with gr.Column(scale=6):
            result_heading = gr.HTML(ui.section_label(EN["result_step"], "03"))
            with gr.Group(elem_classes=["sot-panel", "sot-result-panel"]):
                slider = gr.ImageSlider(type="pil", format="jpeg", label=EN["slider"], height=430)
                stats = gr.Markdown()
                download = gr.File(label=EN["download"])
    view = gr.HTML(ui.message(EN["idle"], "en"))

    protect_inputs = [image, size, lang, notice]
    protect_outputs = [slider, download, stats, view]
    fast.click(protect, [*protect_inputs, target], protect_outputs, api_name="cloak", concurrency_limit=2)
    maximum.click(protect_max, [*protect_inputs, decoy], protect_outputs, api_name="cloak_max", concurrency_limit=1)
    lang.change(switch_protect, lang,
                [nav_html, header, photo_heading, settings_heading, fast_heading, max_heading, result_heading,
                 image, size, target, decoy, notice, fast, maximum, slider, download, view],
                api_name=False)


def switch_editing(lang):
    t = ui.T[lang]
    return ui.nav(lang, "editing"), ui.page_header(lang, t["page_editing"], t["g_sub"].format(n=16)), ui.gallery_html(lang)


with demo.route("AI editing test", "/editing"):
    with gr.Row(elem_classes=["sot-topbar"]):
        edit_nav = gr.HTML(ui.nav("en", "editing"))
        edit_lang = gr.Radio(ui.LANGS, value="en", label="Language / زبان", container=False,
                             elem_classes=["sot-lang-switch"])
    edit_header = gr.HTML(ui.page_header("en", EN["page_editing"], EN["g_sub"].format(n=16)))
    edit_gallery = gr.HTML(ui.gallery_html("en"))
    edit_lang.change(switch_editing, edit_lang, [edit_nav, edit_header, edit_gallery], api_name=False)


def switch_limits(lang):
    t = ui.T[lang]
    return ui.nav(lang, "limits"), ui.page_header(lang, t["page_limits"], ""), ui.rtl_md(t["about"], lang)


with demo.route("What it can and cannot do", "/limits"):
    with gr.Row(elem_classes=["sot-topbar"]):
        limit_nav = gr.HTML(ui.nav("en", "limits"))
        limit_lang = gr.Radio(ui.LANGS, value="en", label="Language / زبان", container=False,
                              elem_classes=["sot-lang-switch"])
    limit_header = gr.HTML(ui.page_header("en", EN["page_limits"], ""))
    limit_summary = gr.HTML(ui.limits_summary("en"))
    with gr.Accordion(EN["limits_details"], open=False, elem_classes=["sot-details"]) as limit_details:
        limit_about = gr.Markdown(EN["about"], elem_classes=["sot-about"])

    def update_limits(lang):
        nav_html, page, about = switch_limits(lang)
        return nav_html, page, ui.limits_summary(lang), about, gr.update(label=ui.T[lang]["limits_details"])

    limit_lang.change(update_limits, limit_lang,
                      [limit_nav, limit_header, limit_summary, limit_about, limit_details], api_name=False)


# ------------------------------------------------------------------ REST API
api = FastAPI(title="Soteria API", description="Adversarial cloaking against deepfake abuse.")


@api.get("/api/health")
def health():
    return {"status": "ok", "checkpoint": CHECKPOINT.name, "step": STEP, "eps_255": round(G.eps * 255, 2),
            "max_side": MAX_SIDE, "device": str(next(G.parameters()).device)}


@api.post("/api/cloak", response_class=Response,
          responses={200: {"content": {"image/png": {}}, "description": "the protected photo"}})
def cloak_api(file: UploadFile = File(...),
              max_side: int = Query(1080, ge=64, le=MAX_SIDE, description="longest side of the output"),
              target: str = Query("identity", pattern="^(identity|native)$",
                                  description="identity: face recognition and CLIP; native: SD 1.x editors at 512 px"),
              rights_notice: bool = Query(True, description="embed the 'not authorised to edit' XMP notice")):
    data = file.file.read(MAX_UPLOAD_MB * 2**20 + 1)
    if len(data) > MAX_UPLOAD_MB * 2**20:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_MB} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "not a readable image")
    _, cloaked, stats = run_cloak(img, max_side, target)
    return Response(png_bytes(cloaked, rights_notice), media_type="image/png",
                    headers={"X-Soteria-Seconds": str(stats["seconds"]), "X-Soteria-PSNR": str(stats["psnr_db"])})


if (HERE / "gallery").is_dir():
    api.mount("/gallery", StaticFiles(directory=HERE / "gallery"), name="gallery")

static_dir = HERE / "static"
if static_dir.is_dir():
    api.mount("/static", StaticFiles(directory=static_dir), name="static")


@api.get("/")
def landing():
    return FileResponse(static_dir / "landing" / "index.html", media_type="text/html")


def gradio_page_redirect(page: str, lang: str) -> RedirectResponse:
    lang = lang if lang in {"en", "ur"} else "en"
    return RedirectResponse(f"/app/{page}?lang={lang}", status_code=307)


@api.get("/protect", include_in_schema=False)
def protect_page(lang: str = "en"):
    return gradio_page_redirect("protect", lang)


@api.get("/editing", include_in_schema=False)
def editing_page(lang: str = "en"):
    return gradio_page_redirect("editing", lang)


@api.get("/limits", include_in_schema=False)
def limits_page(lang: str = "en"):
    return gradio_page_redirect("limits", lang)


# Gradio 6 takes css/head/theme here rather than on Blocks.
app = gr.mount_gradio_app(api, demo, path="/app", max_file_size=f"{MAX_UPLOAD_MB}mb", theme=gr.themes.Base(), css=ui.CSS, head=ui.HEAD,
                          js="() => document.documentElement.classList.add('dark')",
                          allowed_paths=[str(OUT_DIR), str(HERE / "gallery")])

if __name__ == "__main__":
    if AI_ON:
        threading.Thread(target=VIEW.preload, daemon=True).start()     # ready before the first click
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", 7860)))
