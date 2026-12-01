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
from fastapi.responses import Response            # noqa: E402

from soteria.infer import cloak_image, load_generator   # noqa: E402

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
STEP = torch.load(CHECKPOINT, map_location="cpu", weights_only=False).get("step")
print(f"Soteria: loaded {CHECKPOINT} (step {STEP}, eps {G.eps * 255:.0f}/255)", flush=True)


def prepare(img: Image.Image, max_side: int) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")      # apply rotation, drop alpha
    side = min(int(max_side), MAX_SIDE)
    if max(img.size) > side:
        img.thumbnail((side, side), Image.LANCZOS)
    return img


def run_cloak(img: Image.Image, max_side: int) -> tuple[Image.Image, Image.Image, dict]:
    """Returns (resized original, cloaked, stats). The output keeps no metadata."""
    original = prepare(img, max_side)
    with LOCK:
        t0 = time.perf_counter()
        cloaked = cloak_image(G, original)
        seconds = time.perf_counter() - t0
    a = np.asarray(original, dtype=np.float32)
    b = np.asarray(cloaked, dtype=np.float32)
    mse = float(((a - b) ** 2).mean())
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-10))
    return original, cloaked, {"seconds": round(seconds, 2), "width": cloaked.width, "height": cloaked.height,
                               "psnr_db": round(float(psnr), 1)}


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


# ------------------------------------------------------------------ text
SIZES = [512, 1080, 1600, MAX_SIDE]
DEFAULT_SIZE = 1080
T = {
    "en": {
        "title": "# Soteria: protect your photos from deepfake abuse",
        "intro": "Upload a photo. Soteria adds a faint pattern (a *cloak*) that makes it harder for AI photo "
                 "editors, face recognition and image-understanding models to misuse it. Then share the "
                 "protected photo as usual.",
        "image": "Your photo", "size": "Output size",
        "sizes": ["512 px: strongest against AI editors (tested)", "1080 px: social-media size",
                  "1600 px", f"Original size (up to {MAX_SIDE} px)"],
        "button": "Protect photo", "slider": "Before / after (drag the slider)",
        "notice": "Embed a \"not authorised to edit\" notice in the file's metadata (invisible)",
        "download": "Download the protected photo (PNG)",
        "stats": "Done in {seconds} s · {width}×{height} px · PSNR {psnr_db} dB (higher = closer to the original)",
        "empty": "Please upload a photo first.", "bad": "That file is not a readable image.",
        "about": (
            "### What it does, and what it does not\n"
            "- **Tested on 400 held-out photos:** after JPEG compression the cloak lowered face-identity "
            "similarity from 0.99 to 0.68 and image-understanding (CLIP) similarity from 0.93 to 0.85. "
            "At 512 px it visibly spoiled about 6 of 16 Stable Diffusion 1.5 edits; the rest edited normally.\n"
            "- **It is not a guarantee.** Face recognition can still match most cloaked photos. The editing "
            "protection targets Stable Diffusion 1.x and does not carry over to SDXL-based editors, and "
            "newer models may ignore it too. Purification tricks (noise plus AI upscaling) remove most of "
            "the cloak. Use it as one layer of protection, not the only one.\n"
            "- **On close inspection the cloak is visible**, mostly as slightly rougher skin texture. "
            "Compare with the slider before you share.\n"
            "- **Rights notice (optional, on by default):** the file carries a standard, machine-readable "
            "statement (IPTC/PLUS \"data mining prohibited\" plus your \"not authorised to edit\" notice in "
            "English and Urdu). It is invisible and contains nothing about you. It is a rights statement, "
            "not a technical block: many platforms strip metadata when you upload.\n"
            "- **Privacy:** photos are not stored. Temporary files are deleted automatically within about "
            "an hour, and the output carries no camera or location data (EXIF, GPS).\n"
            "- **API:** `POST /api/cloak` with a `file` field (optional `max_side`, `rights_notice`) returns "
            "the protected PNG."
        ),
    },
    "ur": {
        "title": "# سوٹیریا: اپنی تصاویر کو ڈیپ فیک کے غلط استعمال سے بچائیں",
        "intro": "اپنی تصویر اپ لوڈ کریں۔ سوٹیریا اس میں ایک ہلکا سا پیٹرن (کلوک) شامل کرتا ہے جس سے اے آئی "
                 "فوٹو ایڈیٹرز، چہرہ شناسی اور تصویر سمجھنے والے ماڈلز کے لیے اس کا غلط استعمال مشکل ہو جاتا "
                 "ہے۔ پھر محفوظ تصویر معمول کے مطابق شیئر کریں۔",
        "image": "آپ کی تصویر", "size": "تصویر کا سائز",
        "sizes": ["512 پکسل: اے آئی ایڈیٹرز کے خلاف سب سے مضبوط (آزمودہ)", "1080 پکسل: سوشل میڈیا کا سائز",
                  "1600 پکسل", f"اصل سائز ({MAX_SIDE} پکسل تک)"],
        "button": "تصویر محفوظ کریں", "slider": "پہلے / بعد (سلائیڈر کھینچیں)",
        "notice": "فائل کے میٹا ڈیٹا میں \"ایڈٹ کرنے کی اجازت نہیں\" کا نوٹس شامل کریں (نظر نہیں آتا)",
        "download": "محفوظ تصویر ڈاؤن لوڈ کریں (PNG)",
        "stats": "{seconds} سیکنڈ میں مکمل · {width}×{height} پکسل · PSNR {psnr_db} dB (زیادہ = اصل کے قریب)",
        "empty": "براہ کرم پہلے تصویر اپ لوڈ کریں۔", "bad": "یہ فائل قابلِ پڑھائی تصویر نہیں ہے۔",
        "about": (
            "### یہ کیا کرتا ہے، اور کیا نہیں\n"
            "- **400 تصاویر پر آزمایا گیا:** جے پیگ کمپریشن کے بعد بھی کلوک نے چہرے کی شناخت کی مماثلت 0.99 سے "
            "0.68 اور تصویر سمجھنے والے ماڈل (CLIP) کی مماثلت 0.93 سے 0.85 تک کم کی۔ 512 پکسل پر اس نے "
            "اسٹیبل ڈفیوژن کی 16 میں سے تقریباً 6 ایڈٹس کو واضح طور پر خراب کیا؛ باقی معمول کے مطابق ایڈٹ ہوئیں۔\n"
            "- **یہ ضمانت نہیں ہے۔** چہرہ شناسی اب بھی زیادہ تر کلوک شدہ تصاویر پہچان سکتی ہے۔ ایڈیٹنگ کا تحفظ "
            "اسٹیبل ڈفیوژن 1.x کے لیے ہے اور SDXL پر مبنی ایڈیٹرز پر کام نہیں کرتا، اور نئے ماڈلز بھی اسے نظر "
            "انداز کر سکتے ہیں۔ کچھ طریقے (شور کے ساتھ اے آئی اپ اسکیلنگ) کلوک کا زیادہ تر حصہ ہٹا دیتے ہیں۔ "
            "اسے تحفظ کی ایک تہہ سمجھیں، واحد تحفظ نہیں۔\n"
            "- **غور سے دیکھنے پر کلوک نظر آتا ہے**، زیادہ تر جلد کی ہلکی سی کھردری ساخت کی صورت میں۔ "
            "شیئر کرنے سے پہلے سلائیڈر سے موازنہ کر لیں۔\n"
            "- **حقوق کا نوٹس (اختیاری، پہلے سے آن):** فائل میں ایک معیاری، مشین کے پڑھنے کے قابل بیان شامل ہوتا "
            "ہے (IPTC/PLUS \"ڈیٹا مائننگ ممنوع\" اور انگریزی و اردو میں \"ایڈٹ کرنے کی اجازت نہیں\" کا نوٹس)۔ یہ "
            "نظر نہیں آتا اور اس میں آپ کے بارے میں کچھ نہیں ہوتا۔ یہ حقوق کا بیان ہے، تکنیکی رکاوٹ نہیں: بہت سے "
            "پلیٹ فارم اپ لوڈ کرتے وقت میٹا ڈیٹا ہٹا دیتے ہیں۔\n"
            "- **رازداری:** تصاویر محفوظ نہیں کی جاتیں۔ عارضی فائلیں تقریباً ایک گھنٹے میں خود بخود حذف ہو "
            "جاتی ہیں، اور نتیجے میں کیمرے یا مقام کا کوئی ڈیٹا (EXIF، GPS) شامل نہیں ہوتا۔\n"
            "- **API:** `POST /api/cloak` پر `file` فیلڈ (اختیاری `max_side`، `rights_notice`) بھیجیں، محفوظ PNG "
            "واپس ملے گی۔"
        ),
    },
}
LANGS = [("English", "en"), ("اردو", "ur")]


def rtl(text: str, lang: str) -> str:
    return f'<div dir="rtl" class="urdu">\n\n{text}\n\n</div>' if lang == "ur" else text


def size_choices(lang: str) -> list[tuple[str, int]]:
    return list(zip(T[lang]["sizes"], SIZES))


CSS = """
.urdu, .urdu * { font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', serif; line-height: 2.1; }
.urdu { text-align: right; }
"""
HEAD = '<link href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap" rel="stylesheet">'


def protect(img, max_side, lang, rights_notice=True):
    t = T[lang or "en"]
    if img is None:
        raise gr.Error(t["empty"])
    original, cloaked, stats = run_cloak(img, max_side or DEFAULT_SIZE)
    return (original, cloaked), save_output(cloaked, bool(rights_notice)), rtl(t["stats"].format(**stats), lang)


def switch_language(lang):
    t = T[lang]
    return (rtl(t["title"], lang), rtl(t["intro"], lang), gr.update(label=t["image"]),
            gr.update(label=t["size"], choices=size_choices(lang)), gr.update(label=t["notice"]),
            gr.update(value=t["button"]), gr.update(label=t["slider"]), gr.update(label=t["download"]),
            rtl(t["about"], lang), "")


with gr.Blocks(title="Soteria", delete_cache=(600, KEEP_OUTPUT_S)) as demo:
    lang = gr.Radio(LANGS, value="en", label="Language / زبان", container=False)
    title = gr.Markdown(T["en"]["title"])
    intro = gr.Markdown(T["en"]["intro"])
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label=T["en"]["image"], sources=["upload", "clipboard"], height=420)
            size = gr.Dropdown(size_choices("en"), value=DEFAULT_SIZE, label=T["en"]["size"])
            notice = gr.Checkbox(value=True, label=T["en"]["notice"])
            button = gr.Button(T["en"]["button"], variant="primary")
        with gr.Column():
            slider = gr.ImageSlider(type="pil", label=T["en"]["slider"], height=420)
            stats = gr.Markdown()
            download = gr.File(label=T["en"]["download"])
    about = gr.Markdown(T["en"]["about"])

    button.click(protect, [image, size, lang, notice], [slider, download, stats], api_name="cloak",
                 concurrency_limit=1)
    lang.change(switch_language, lang, [title, intro, image, size, notice, button, slider, download, about, stats],
                api_name=False)


# ------------------------------------------------------------------ REST API
api = FastAPI(title="Soteria API", description="Adversarial cloaking against deepfake abuse.")


@api.get("/api/health")
def health():
    return {"status": "ok", "checkpoint": CHECKPOINT.name, "step": STEP, "eps_255": round(G.eps * 255, 2),
            "max_side": MAX_SIDE, "device": str(next(G.parameters()).device)}


@api.post("/api/cloak", response_class=Response,
          responses={200: {"content": {"image/png": {}}, "description": "the protected photo"}})
def cloak_api(file: UploadFile = File(...),
              max_side: int = Query(DEFAULT_SIZE, ge=64, le=MAX_SIDE, description="longest side of the output"),
              rights_notice: bool = Query(True, description="embed the 'not authorised to edit' XMP notice")):
    data = file.file.read(MAX_UPLOAD_MB * 2**20 + 1)
    if len(data) > MAX_UPLOAD_MB * 2**20:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_MB} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "not a readable image")
    _, cloaked, stats = run_cloak(img, max_side)
    return Response(png_bytes(cloaked, rights_notice), media_type="image/png",
                    headers={"X-Soteria-Seconds": str(stats["seconds"]), "X-Soteria-PSNR": str(stats["psnr_db"])})


# Gradio 6 takes css/head here rather than on Blocks.
app = gr.mount_gradio_app(api, demo, path="/", max_file_size=f"{MAX_UPLOAD_MB}mb", css=CSS, head=HEAD,
                          allowed_paths=[str(OUT_DIR)])

if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", 7860)))
