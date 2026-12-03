"""Text (English / Urdu), styling and the HTML pieces of the demo. No model code."""
from __future__ import annotations

import base64
import io
import json
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SIZES = [512, 768, 1080, 2048]
DEFAULT_SIZE = 768

T = {
    "en": {
        "tagline": "Protect a photo before you share it.",
        "nav_protect": "Protect", "nav_editing": "AI editing test", "nav_limits": "What it can and cannot do",
        "menu": "Menu",
        "enter": "Enter", "page_protect": "Protect a photo", "page_editing": "AI editing test",
        "page_limits": "What it can and cannot do",
        "photo_step": "01 / Add a photo", "settings_step": "02 / Set your cloak",
        "instant_title": "Instant cloak", "maximum_title": "Maximum cloak",
        "result_step": "Your protected photo", "g_case": "Test photo {i}",
        "limits_intro": "A concise view of the measured results. Open the full report for context and limitations.",
        "limits_details": "Full results and limitations",
        "stat_faces": "Held-out photos", "stat_arcface": "ArcFace similarity",
        "stat_adaface": "Unseen AdaFace similarity", "stat_clip": "CLIP similarity",
        "stat_speed": "Per photo on a T4",
        "sub": "Soteria adds a faint pattern to your photo that face recognition, image-understanding and "
               "AI-editing models see very differently from how you do.",
        "chips": ["One pass, no upload to third parties", "Survives JPEG and messaging apps", "English · اردو"],
        "tab_live": "Live demo", "tab_gallery": "AI editing test", "tab_about": "What it can and cannot do",
        "image": "Your photo", "samples": "Or try a sample (FFHQ test photos)",
        "size": "Output size",
        "sizes": ["512 px: the size the editing test used", "768 px: live demo", "1080 px: social media",
                  "Original size (up to 2048 px)"],
        "notice": "Embed a “not authorised to edit” notice in the file (invisible)",
        "target": "Instant mode: tune the cloak for",
        "targets": ["Face recognition and AI understanding", "AI photo editors (use 512 px)"],
        "decoy": "Maximum mode: make CLIP see a…",
        "fast": "Protect instantly", "max": "Maximum protection (live)",
        "slider": "Before / after: drag the handle", "download": "Download the protected photo (PNG)",
        "stats": "Cloaked in {seconds} s · {width}×{height} px · PSNR {psnr_db} dB",
        "stats_max": "Optimised for this photo in {seconds} s · {width}×{height} px · PSNR {psnr_db} dB",
        "empty": "Please upload a photo first.",
        "idle": "Protect a photo to see it through the eyes of the AI models we target.",
        "loading": "Running the real models on both photos…",
        "face": "Face recognition", "face_sub": "Is it still the same person?",
        "face_nodet": "The face detector is not available here.",
        "face_none": "No face found, so face recognition does not apply to this photo.",
        "same": "Still matched, {p}% similar", "diff": "Not matched any more",
        "threshold": "match threshold", "trained": "trained against", "unseen": "never seen in training",
        "shared": "after JPEG sharing", "orig": "Original", "prot": "Protected",
        "clip": "Image understanding", "clip_sub": "What does CLIP think this is?",
        "clip_flip": "CLIP now says “{b}” instead of “{a}”", "clip_same": "Still “{a}”, confidence {p0}% → {p1}%",
        "editor": "AI photo editor", "editor_sub": "How Stable Diffusion's encoder receives it",
        "editor_txt": "moved {v}× as far as random noise of the same strength moves it",
        "heat": "where the editor's view changed", "missing": "Not available here: ",
        "live_title": "Optimising against face recognition and CLIP, live", "step": "step",
        "live_face": "Face similarity", "live_clip": "CLIP sees “{d}”",
        "live_note": "Scores are measured on randomly compressed, resized and cropped copies, so they jitter.",
        "g_title": "The same edit, with and without Soteria",
        "g_sub": "Stable Diffusion edited each photo with the same prompt and the same random seed. Every one of "
                 "the {n} test photos is here, strongest effect first. These were run in advance on a GPU.",
        "g_in": "Original", "g_un": "AI edit, unprotected", "g_no": "AI edit, random noise", "g_pr": "AI edit, protected",
        "g_stat": "edit changed {a:.2f} (noise {b:.2f})",
        "g_sum": "The cloak changed the edit more than random noise of the same strength on {k} of {n} photos.",
        "about": (
            "### Measured on 400 held-out photos at 256 px\n"
            "| | unprotected | instant cloak |\n|---|---|---|\n"
            "| Face similarity (ArcFace), after JPEG | 0.99 | **0.68** |\n"
            "| Face similarity (AdaFace, never trained against) | 0.99 | **0.71** |\n"
            "| Image understanding (CLIP), after JPEG | 0.93 | **0.85** |\n"
            "| Time per photo on a T4 GPU | – | **16 ms** |\n\n"
            "### What it does not do\n"
            "- **Larger photos get somewhat less.** At 512 to 1080 px, face similarity was about 0.75 on a few samples, "
            "and tuning for face recognition or for AI editors are two different cloaks.\n"
            "- **It is not a guarantee.** With the instant cloak, face recognition would still match most photos: "
            "similarity drops, but stays above usual thresholds. Maximum mode goes much further against the models "
            "it optimises for, but takes longer and is more tuned to those models.\n"
            "- **Editing protection is for Stable Diffusion 1.x.** About 6 of 16 test edits were visibly spoiled. The "
            "instant cloak did not carry over to SDXL's encoder, and closed models such as ChatGPT and Gemini are untested.\n"
            "- **It can be removed.** Adding noise and AI-upscaling strips half to three quarters of the effect.\n"
            "- **It is subtle, not invisible.** Skin can look slightly rougher up close.\n"
            "- **The rights notice is a statement, not a lock.** It is a standard “data mining prohibited” field "
            "(IPTC/PLUS) in the file. Many platforms strip it on upload.\n\n"
            "### Privacy\nPhotos are not kept. Temporary files are deleted within about an hour, and the download "
            "carries no camera or location data.\n\n"
            "### API\n`POST /api/cloak` with a `file` field (optional `max_side`, `rights_notice`) returns the protected PNG.\n\n"
            "Sample and gallery photos: FFHQ (CC BY-NC-SA 4.0, NVIDIA) and COCO, used for non-commercial research."
        ),
    },
    "ur": {
        "tagline": "تصویر شیئر کرنے سے پہلے محفوظ کریں۔",
        "nav_protect": "محفوظ کریں", "nav_editing": "اے آئی ایڈیٹنگ ٹیسٹ",
        "nav_limits": "کیا کر سکتا ہے اور کیا نہیں", "enter": "داخل ہوں",
        "menu": "مینو",
        "page_protect": "تصویر محفوظ کریں", "page_editing": "اے آئی ایڈیٹنگ ٹیسٹ",
        "page_limits": "کیا کر سکتا ہے اور کیا نہیں",
        "photo_step": "01 / تصویر شامل کریں", "settings_step": "02 / کلوک منتخب کریں",
        "instant_title": "فوری کلوک", "maximum_title": "زیادہ سے زیادہ کلوک",
        "result_step": "محفوظ تصویر", "g_case": "ٹیسٹ تصویر {i}",
        "limits_intro": "ناپے گئے نتائج کا مختصر جائزہ۔ مکمل سیاق اور حدود کے لیے رپورٹ کھولیں۔",
        "limits_details": "مکمل نتائج اور حدود",
        "stat_faces": "الگ رکھی گئی تصاویر", "stat_arcface": "ArcFace مماثلت",
        "stat_adaface": "غیر تربیت یافتہ AdaFace مماثلت", "stat_clip": "CLIP مماثلت",
        "stat_speed": "T4 پر فی تصویر",
        "sub": "سوٹیریا آپ کی تصویر میں ایک ہلکا سا پیٹرن شامل کرتا ہے جسے چہرہ شناسی، تصویر سمجھنے اور اے آئی "
               "ایڈیٹنگ کے ماڈل آپ سے بہت مختلف دیکھتے ہیں۔",
        "chips": ["ایک ہی مرحلے میں", "جے پیگ اور میسجنگ ایپس کے بعد بھی", "English · اردو"],
        "tab_live": "براہِ راست ڈیمو", "tab_gallery": "اے آئی ایڈیٹنگ ٹیسٹ", "tab_about": "کیا کر سکتا ہے اور کیا نہیں",
        "image": "آپ کی تصویر", "samples": "یا نمونہ آزمائیں (FFHQ)",
        "size": "تصویر کا سائز",
        "sizes": ["512 پکسل: ایڈیٹنگ ٹیسٹ کا سائز", "768 پکسل: ڈیمو", "1080 پکسل: سوشل میڈیا",
                  "اصل سائز (2048 پکسل تک)"],
        "notice": "فائل میں \"ایڈٹ کرنے کی اجازت نہیں\" کا نوٹس شامل کریں (نظر نہیں آتا)",
        "target": "فوری موڈ: کلوک کس کے لیے؟",
        "targets": ["چہرہ شناسی اور اے آئی کی سمجھ", "اے آئی فوٹو ایڈیٹرز (512 پکسل)"],
        "decoy": "زیادہ سے زیادہ موڈ: CLIP کو کیا نظر آئے؟",
        "fast": "فوراً محفوظ کریں", "max": "زیادہ سے زیادہ تحفظ (براہِ راست)",
        "slider": "پہلے / بعد: ہینڈل کھینچیں", "download": "محفوظ تصویر ڈاؤن لوڈ کریں (PNG)",
        "stats": "{seconds} سیکنڈ · {width}×{height} پکسل · PSNR {psnr_db} dB",
        "stats_max": "اس تصویر کے لیے {seconds} سیکنڈ میں بہتر بنایا · {width}×{height} پکسل · PSNR {psnr_db} dB",
        "empty": "براہ کرم پہلے تصویر اپ لوڈ کریں۔",
        "idle": "تصویر محفوظ کریں اور دیکھیں کہ اے آئی ماڈل اسے کیسے دیکھتے ہیں۔",
        "loading": "اصل ماڈل دونوں تصاویر پر چل رہے ہیں…",
        "face": "چہرہ شناسی", "face_sub": "کیا یہ اب بھی وہی شخص ہے؟",
        "face_nodet": "چہرہ تلاش کرنے والا ماڈل یہاں دستیاب نہیں۔",
        "face_none": "کوئی چہرہ نہیں ملا، اس لیے چہرہ شناسی اس تصویر پر لاگو نہیں۔",
        "same": "اب بھی شناخت، {p}% مماثلت", "diff": "اب شناخت نہیں",
        "threshold": "شناخت کی حد", "trained": "تربیت میں شامل", "unseen": "تربیت میں شامل نہیں",
        "shared": "جے پیگ شیئرنگ کے بعد", "orig": "اصل", "prot": "محفوظ",
        "clip": "تصویر کی سمجھ", "clip_sub": "CLIP کے خیال میں یہ کیا ہے؟",
        "clip_flip": "CLIP اب “{a}” کے بجائے “{b}” کہتا ہے", "clip_same": "اب بھی “{a}”، یقین {p0}% سے {p1}%",
        "editor": "اے آئی فوٹو ایڈیٹر", "editor_sub": "اسٹیبل ڈفیوژن کا انکوڈر اسے کیسے دیکھتا ہے",
        "editor_txt": "اتنی ہی طاقت کے بے ترتیب شور سے {v} گنا تبدیلی",
        "heat": "ایڈیٹر کی نظر میں تبدیلی کہاں آئی", "missing": "یہاں دستیاب نہیں: ",
        "live_title": "چہرہ شناسی اور CLIP کے خلاف براہِ راست بہتری", "step": "مرحلہ",
        "live_face": "چہرے کی مماثلت", "live_clip": "CLIP کو “{d}” نظر آتا ہے",
        "live_note": "اسکور کمپریس اور کراپ شدہ نقول پر ناپے جاتے ہیں، اس لیے اوپر نیچے ہوتے ہیں۔",
        "g_title": "ایک ہی ایڈٹ، سوٹیریا کے ساتھ اور بغیر",
        "g_sub": "اسٹیبل ڈفیوژن نے ہر تصویر کو ایک ہی پرامپٹ اور سیڈ سے ایڈٹ کیا۔ تمام {n} ٹیسٹ تصاویر یہاں ہیں، "
                 "سب سے زیادہ اثر پہلے۔ یہ پہلے سے GPU پر چلائی گئیں۔",
        "g_in": "اصل", "g_un": "ایڈٹ، بغیر تحفظ", "g_no": "ایڈٹ، بے ترتیب شور", "g_pr": "ایڈٹ، محفوظ",
        "g_stat": "تبدیلی {a:.2f} (شور {b:.2f})",
        "g_sum": "{n} میں سے {k} تصاویر پر کلوک نے ایڈٹ کو اتنی ہی طاقت کے شور سے زیادہ بدلا۔",
        "about": (
            "### 400 الگ رکھی گئی تصاویر پر نتائج (256 پکسل)\n"
            "| | بغیر تحفظ | فوری کلوک |\n|---|---|---|\n"
            "| چہرے کی مماثلت (ArcFace)، جے پیگ کے بعد | 0.99 | **0.68** |\n"
            "| چہرے کی مماثلت (AdaFace، تربیت میں شامل نہیں) | 0.99 | **0.71** |\n"
            "| تصویر کی سمجھ (CLIP)، جے پیگ کے بعد | 0.93 | **0.85** |\n"
            "| T4 GPU پر فی تصویر وقت | – | **16 ms** |\n\n"
            "### یہ کیا نہیں کرتا\n"
            "- **بڑی تصاویر پر اثر کچھ کم ہے۔** 512 سے 1080 پکسل پر چند نمونوں میں چہرے کی مماثلت تقریباً 0.75 رہی۔ چہرہ شناسی "
            "اور اے آئی ایڈیٹرز کے لیے الگ الگ کلوک درکار ہیں۔\n"
            "- **یہ ضمانت نہیں۔** فوری کلوک کے بعد بھی چہرہ شناسی زیادہ تر تصاویر پہچان لے گی۔ زیادہ سے زیادہ موڈ "
            "اپنے ہدف ماڈلز کے خلاف کہیں آگے جاتا ہے مگر وقت لیتا ہے۔\n"
            "- **ایڈیٹنگ کا تحفظ اسٹیبل ڈفیوژن 1.x کے لیے ہے۔** 16 میں سے تقریباً 6 ایڈٹس واضح طور پر خراب ہوئیں۔ "
            "SDXL پر اثر منتقل نہیں ہوا، اور ChatGPT اور Gemini پر آزمایا نہیں گیا۔\n"
            "- **اسے ہٹایا جا سکتا ہے۔** شور اور اے آئی اپ اسکیلنگ آدھے سے تین چوتھائی اثر ختم کر دیتی ہے۔\n"
            "- **یہ ہلکا ہے، غیر مرئی نہیں۔** قریب سے جلد کچھ کھردری لگ سکتی ہے۔\n"
            "- **حقوق کا نوٹس بیان ہے، تالا نہیں۔** بہت سے پلیٹ فارم اسے ہٹا دیتے ہیں۔\n\n"
            "### رازداری\nتصاویر محفوظ نہیں رکھی جاتیں۔ عارضی فائلیں تقریباً ایک گھنٹے میں حذف ہو جاتی ہیں۔\n\n"
            "### API\n`POST /api/cloak` پر `file` بھیجیں (اختیاری `max_side`، `rights_notice`)۔\n\n"
            "نمونہ تصاویر: FFHQ (CC BY-NC-SA 4.0, NVIDIA) اور COCO، غیر تجارتی تحقیق کے لیے۔"
        ),
    },
}
LANGS = [("English", "en"), ("اردو", "ur")]

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500&family=Orbitron:wght@700;900'
        '&family=Space+Grotesk:wght@400;500;600&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap" rel="stylesheet">')

CSS = """
:root, .dark {
  --sot-bg:#0a0f1f; --sot-card:#121a30; --sot-line:#243052; --sot-ink:#eef2ff; --sot-dim:#9fb0d6;
  --sot-safe:#2dd4bf; --sot-warn:#fbbf24; --sot-risk:#fb7185;
}
body, gradio-app, .gradio-container { background:
  radial-gradient(1100px 520px at 12% -8%, #17345a 0%, transparent 60%),
  radial-gradient(900px 480px at 96% 0%, #14403f 0%, transparent 55%), var(--sot-bg) !important; }
.gradio-container { max-width:1180px !important; margin:0 auto !important; color:var(--sot-ink);
  font-family:'Sora', system-ui, sans-serif !important; }
.sot-hero { display:flex; gap:22px; align-items:center; padding:22px 4px 8px; }
.sot-hero svg { flex:none; width:76px; height:76px; filter:drop-shadow(0 0 22px rgba(45,212,191,.45)); }
.sot-hero h1 { font-size:clamp(30px,5vw,50px); font-weight:800; line-height:1.05; margin:0; color:var(--sot-ink);
  letter-spacing:-.02em; }
.sot-hero .tag { font-size:clamp(17px,2.4vw,23px); font-weight:600; color:var(--sot-safe); margin:4px 0 6px; }
.sot-hero p { color:var(--sot-dim); margin:0; max-width:760px; font-size:15px; line-height:1.55; }
.sot-chips { display:flex; flex-wrap:wrap; gap:8px; margin:12px 0 4px; }
.sot-chips span { border:1px solid var(--sot-line); background:rgba(18,26,48,.7); color:var(--sot-dim);
  padding:5px 12px; border-radius:999px; font-size:12.5px; }
.sot-scan { position:relative; overflow:hidden; border-radius:16px; }
button.sot-fast { background:linear-gradient(100deg,#14b8a6,#2dd4bf) !important; color:#04201d !important;
  font-weight:700 !important; border:0 !important; }
button.sot-max { background:linear-gradient(100deg,#f43f5e,#fb923c) !important; color:#250307 !important;
  font-weight:700 !important; border:0 !important; }
button.sot-fast:hover, button.sot-max:hover { filter:brightness(1.1); }
.sot-cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:16px; margin-top:6px; }
.sot-card { background:linear-gradient(180deg,#141d37,#0f1730); border:1px solid var(--sot-line); border-radius:18px;
  padding:18px; animation:sotIn .5s ease both; min-width:0; }
.sot-card:nth-child(2){animation-delay:.08s} .sot-card:nth-child(3){animation-delay:.16s}
@keyframes sotIn { from{opacity:0; transform:translateY(10px)} to{opacity:1; transform:none} }
.sot-card h3 { margin:0; font-size:16px; font-weight:700; color:var(--sot-ink); }
.sot-card .sub { color:var(--sot-dim); font-size:13px; margin:2px 0 14px; }
.sot-verdict { font-weight:700; font-size:15px; padding:9px 12px; border-radius:12px; margin-bottom:12px; }
.sot-verdict.safe { background:rgba(45,212,191,.14); color:var(--sot-safe); }
.sot-verdict.part { background:rgba(251,191,36,.13); color:var(--sot-warn); }
.sot-verdict.risk { background:rgba(251,113,133,.13); color:var(--sot-risk); }
.sot-row { margin:10px 0; } .sot-row .lab { display:flex; justify-content:space-between; gap:8px; font-size:12.5px;
  color:var(--sot-dim); margin-bottom:4px; } .sot-row .lab b { color:var(--sot-ink); font-variant-numeric:tabular-nums; }
.sot-bar { position:relative; height:10px; border-radius:99px; background:#0a1124; }
.sot-bar i { position:absolute; inset-block:0; inset-inline-start:0; border-radius:99px; animation:sotGrow .9s cubic-bezier(.2,.8,.2,1); }
.sot-bar em { position:absolute; top:-4px; bottom:-4px; width:2px; background:#fff; opacity:.75; }
@keyframes sotGrow { from{width:0} }
.sot-two { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
.sot-two h4 { margin:0 0 6px; font-size:11.5px; text-transform:uppercase; letter-spacing:.07em; color:var(--sot-dim); }
.sot-two .w { overflow-wrap:anywhere; }
.sot-heat { width:100%; border-radius:12px; display:block; image-rendering:auto; }
.sot-big { font-size:40px; font-weight:800; letter-spacing:-.03em; line-height:1; color:var(--sot-safe);
  font-variant-numeric:tabular-nums; }
.sot-cap { color:var(--sot-dim); font-size:12.5px; margin-top:6px; line-height:1.5; }
.sot-empty { border:1px dashed var(--sot-line); border-radius:18px; padding:30px; text-align:center; color:var(--sot-dim); }
.sot-pulse::before { content:""; display:inline-block; width:9px; height:9px; border-radius:9px; margin-inline-end:9px;
  background:var(--sot-risk); animation:sotPulse 1s infinite; }
@keyframes sotPulse { 50% { opacity:.25 } }
.sot-live svg { width:100%; height:150px; display:block; }
.sot-live .nums { display:flex; gap:34px; flex-wrap:wrap; margin-bottom:6px; }
.sot-live .nums b { display:block; font-size:38px; font-weight:800; font-variant-numeric:tabular-nums; line-height:1.1; }
.sot-live .nums span { color:var(--sot-dim); font-size:13px; }
.sot-g { display:grid; gap:14px; }
.sot-g .row { background:#0f1730; border:1px solid var(--sot-line); border-radius:16px; padding:12px; }
.sot-g .pics { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }
.sot-g figure { margin:0; } .sot-g img { width:100%; border-radius:11px; display:block; aspect-ratio:1; object-fit:cover; }
.sot-g figcaption { font-size:12px; color:var(--sot-dim); margin-top:6px; text-align:center; }
.sot-g .pr img { outline:3px solid var(--sot-safe); } .sot-g .un img { outline:3px solid rgba(251,113,133,.6); }
.sot-g .st { font-size:12px; color:var(--sot-dim); margin-top:8px; }
.sot-h2 { font-size:24px; font-weight:800; margin:8px 0 4px; color:var(--sot-ink); }
.sot-p { color:var(--sot-dim); margin:0 0 14px; line-height:1.55; }
.urdu, .urdu * { font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif !important; line-height:2.1 !important; letter-spacing:0 !important; }
.urdu { text-align:right; }
.urdu .sot-hero h1 { line-height:1.6 !important; }
footer { opacity:.65; }
@media (max-width:640px) { .sot-hero { gap:14px } .sot-hero svg { width:52px; height:52px }
  .sot-g .pics { grid-template-columns:repeat(2,1fr) } }
@media (prefers-reduced-motion: reduce) { .sot-card, .sot-bar i, .sot-pulse::before { animation:none } }
:root,.dark{--bg:#000;--surface:#07090f;--surface-2:#0d1220;--line:#1b2438;--ink:#f2f6ff;--dim:#8a97b8;
  --sot-bg:#000;--sot-card:#07090f;--sot-line:#1b2438;--sot-ink:#f2f6ff;--sot-dim:#8a97b8}
body,gradio-app,.gradio-container{background:#000!important}
.gradio-container{max-width:1320px!important;color:var(--sot-ink)!important;
  font-family:"Space Grotesk",system-ui,sans-serif!important}
.block,.panel{background:rgba(7,9,15,.82)!important;border:1px solid var(--sot-line)!important;border-radius:16px!important}
button:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid var(--sot-safe)!important;outline-offset:3px!important}
.sot-nav{position:sticky;top:0;z-index:30;display:flex;align-items:center;justify-content:space-between;gap:16px;
  margin:-18px -18px 24px;padding:12px 18px;border-bottom:1px solid var(--sot-line);background:rgba(0,0,0,.82);backdrop-filter:blur(14px)}
.sot-nav a{color:var(--sot-dim);text-decoration:none;font-size:14px}.sot-nav a:hover,.sot-nav .active{color:var(--sot-ink)}
.sot-nav-links{display:flex;align-items:center;gap:clamp(10px,2vw,28px)}
.sot-brand{font-family:"Orbitron",sans-serif;font-weight:900;letter-spacing:.08em;color:var(--sot-ink)}
.sot-page-title{font-family:"Orbitron",sans-serif;font-size:clamp(28px,4vw,46px);margin:0 0 6px;color:var(--sot-ink)}
.sot-page-title:after{content:"";display:block;width:86px;height:2px;margin-top:12px;background:linear-gradient(90deg,var(--sot-safe),#6366f1)}
.sot-page-sub{color:var(--sot-dim);margin:0 0 22px}
.sot-card{background:linear-gradient(180deg,rgba(13,18,32,.96),rgba(7,9,15,.96));border-radius:17px;border:1px solid var(--sot-line)!important}
.sot-row .lab b,.sot-big,.sot-g .st,.sot-live .nums b{font-family:"JetBrains Mono",monospace!important}
table{border:1px solid var(--sot-line);border-radius:14px;overflow:hidden}th,td{padding:12px;border-bottom:1px solid var(--sot-line)}td{font-family:"JetBrains Mono",monospace}
button.sot-fast{background:linear-gradient(100deg,#14b8a6,#2dd4bf)!important}
button.sot-max{background:linear-gradient(100deg,#f43f5e,#fb923c)!important}
.sot-g .pr img{outline:3px solid var(--sot-safe)}.sot-g .un img{outline:3px solid rgba(251,113,133,.6)}
.urdu .sot-page-title{font-family:"Noto Nastaliq Urdu",serif!important}
@media(max-width:820px){.sot-nav-links{display:none!important}.sot-nav-menu{display:block}
  .sot-g .pics{grid-template-columns:repeat(2,1fr)}.sot-cards{grid-template-columns:1fr}}
button,.gradio-container button{border-radius:0!important;background:#10252b!important;color:var(--sot-ink)!important;
  border:1px solid #2dd4bf!important;box-shadow:none!important;
  transition:background-color .18s ease,color .18s ease,border-color .18s ease,transform .18s ease!important}
button:hover,.gradio-container button:hover{background:#2dd4bf!important;color:#001b19!important;
  border-color:#2dd4bf!important;transform:translateY(-1px)}
button:disabled,.gradio-container button:disabled{opacity:.5;transform:none}
button.sot-fast,.gradio-container button.sot-fast{background:#2dd4bf!important;color:#001b19!important}
button.sot-fast:hover,.gradio-container button.sot-fast:hover{background:#22d3ee!important;border-color:#22d3ee!important}
button.sot-max,.gradio-container button.sot-max{background:#8c263b!important;color:#fff!important;border-color:#fb7185!important}
button.sot-max:hover,.gradio-container button.sot-max:hover{background:#fb7185!important;color:#24050c!important}
.gradio-container{max-width:1460px!important;padding-inline:clamp(16px,3vw,48px)!important;
  background:radial-gradient(ellipse at 10% 0%,rgba(24,62,69,.20),transparent 34%),#000!important}
.sot-nav{margin-inline:calc(-1 * clamp(16px,3vw,48px));padding-inline:clamp(16px,3vw,48px)}
.sot-topbar{display:flex!important;align-items:center!important;gap:12px!important;margin-bottom:8px}
.sot-topbar>div:first-child{flex:1;min-width:0}
.sot-topbar .sot-nav{margin:0;padding:12px 0;border:0;background:transparent}
.sot-nav-menu{display:none;position:relative}
.sot-nav-menu summary{cursor:pointer;list-style:none;padding:8px 12px;border:1px solid var(--sot-line);color:var(--sot-ink)}
.sot-nav-menu summary::-webkit-details-marker{display:none}
.sot-nav-menu nav{position:absolute;inset-inline-end:0;top:calc(100% + 6px);display:grid;min-width:210px;
  padding:8px;background:#080b12;border:1px solid var(--sot-line);z-index:40}
.sot-nav-menu nav a{padding:10px}
.sot-lang-switch{flex:none!important;width:auto!important;min-width:180px;padding:7px 10px!important;
  border:1px solid rgba(138,151,184,.2)!important;border-radius:4px!important;background:#080b12!important}
.sot-lang-switch label{font-size:11px!important;color:var(--sot-dim)!important}
.sot-lang-switch [role="radiogroup"]{gap:4px}
.sot-lang-switch [role="radio"]{padding:5px 8px!important;border-radius:2px!important}
.sot-nav .sot-brand{font-size:15px;text-decoration:none}
.sot-page-head{position:relative;margin:24px 0 30px;padding:24px 28px 22px;
  border:1px solid rgba(45,212,191,.18);border-radius:4px;
  background:linear-gradient(110deg,rgba(13,25,34,.95),rgba(7,9,15,.78) 58%,rgba(25,20,45,.60));
  box-shadow:inset 0 1px rgba(255,255,255,.035),0 18px 48px rgba(0,0,0,.24);overflow:hidden}
.sot-page-head:after{content:"";position:absolute;inset-inline-end:0;inset-block:0;width:3px;
  background:linear-gradient(180deg,#2dd4bf,#6366f1)}
.sot-kicker{display:block;color:#2dd4bf;font:500 10px "JetBrains Mono",monospace;letter-spacing:.18em;margin-bottom:12px}
.sot-page-title{font-size:clamp(28px,3.8vw,42px);letter-spacing:-.035em;margin:0}
.sot-page-title:after{width:54px;margin-top:10px}
.sot-page-sub{max-width:760px;margin:12px 0 0;line-height:1.65}
.sot-section-label{display:flex;align-items:center;gap:12px;margin:4px 0 12px;color:var(--sot-ink)}
.sot-section-label span{font:500 10px "JetBrains Mono",monospace;color:#2dd4bf;letter-spacing:.08em}
.sot-section-label strong{font-size:13px;font-weight:600;letter-spacing:.015em}
.sot-workspace{align-items:flex-start!important;gap:24px!important}
.sot-panel{padding:18px!important;border:1px solid rgba(138,151,184,.18)!important;
  border-radius:4px!important;background:linear-gradient(145deg,rgba(12,17,28,.98),rgba(5,7,12,.98))!important;
  box-shadow:0 16px 42px rgba(0,0,0,.22)}
.sot-mode-card{padding:14px!important;align-self:stretch;border:1px solid rgba(138,151,184,.17)!important;
  border-radius:4px!important;background:rgba(9,13,22,.86)!important}
.sot-mode-fast{border-top:2px solid rgba(45,212,191,.75)!important}
.sot-mode-max{border-top:2px solid rgba(251,113,133,.65)!important}
.sot-mode-card button{width:100%;margin-top:8px}
.sot-result-panel{min-height:500px}
.sot-result-panel .image-container{min-height:400px}
.sot-stat-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:8px 0 24px}
.sot-stat{min-height:118px;padding:18px 16px;display:flex;flex-direction:column;justify-content:space-between;
  border:1px solid rgba(45,212,191,.18);border-radius:4px;
  background:linear-gradient(145deg,rgba(11,24,29,.92),rgba(7,9,15,.98))}
.sot-stat span{color:var(--sot-dim);font-size:12px;line-height:1.5}
.sot-stat strong{font:500 clamp(24px,3vw,34px) "JetBrains Mono",monospace;color:#f2f6ff;letter-spacing:-.04em}
.sot-details{margin-top:28px!important;border:1px solid rgba(138,151,184,.18)!important;border-radius:4px!important;
  background:#07090f!important}
.sot-details summary{padding:18px 20px!important;color:#f2f6ff!important;font-weight:600}
.sot-about{padding:4px 24px 24px!important;color:#b9c3d6!important;line-height:1.8}
.sot-about h3{margin-top:28px!important;color:#f2f6ff!important}
.sot-about table{margin:14px 0 26px;background:#090e18}
.sot-about th{background:#101a25;color:#b9c3d6}
.sot-about th:last-child,.sot-about td:last-child{background:rgba(45,212,191,.045)}
.sot-about li{margin-block:10px}
.sot-g-title{margin:0 0 10px}
.sot-g>div>p{max-width:850px;margin-bottom:22px}
.sot-g .row{padding:0!important;border-radius:4px!important;background:#080b12!important}
.sot-g .row summary{display:flex;justify-content:space-between;align-items:center;gap:18px;cursor:pointer;
  padding:15px 18px;color:#e8eefb;font-weight:600;list-style:none}
.sot-g .row summary::-webkit-details-marker{display:none}
.sot-g .row summary:after{content:"+";font:500 20px "JetBrains Mono",monospace;color:#2dd4bf}
.sot-g .row[open] summary:after{content:"−"}
.sot-g .row .pics{padding:0 16px 16px}
.sot-g .row .st{margin:0;color:#8a97b8;font-weight:400}
.sot-g .pr img{outline:2px solid #2dd4bf;outline-offset:1px}
.sot-g .un img{outline:2px solid rgba(251,113,133,.72);outline-offset:1px}
.sot-g .figcaption,.sot-g figcaption{line-height:1.45}
.sot-page-head .urdu{line-height:2.1}
.urdu .sot-stat strong{direction:ltr;text-align:right}
@media(max-width:980px){.sot-stat-grid{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:700px){.sot-topbar{align-items:flex-start!important;flex-direction:column!important}
  .sot-topbar .sot-nav{padding-inline:0}.sot-lang-switch{min-width:0!important;width:100%!important}
  .sot-page-head{padding:18px;margin-block:16px 22px}.sot-workspace{gap:12px!important}
  .sot-panel{padding:12px!important}.sot-stat-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
  .sot-stat{min-height:96px;padding:13px}.sot-g .row summary{align-items:flex-start;flex-direction:column;gap:5px}
  .sot-g .row .pics{padding:0 10px 12px}}
"""

SHIELD = ('<svg viewBox="0 0 64 64" fill="none" aria-hidden="true"><path d="M32 4l22 8v17c0 15-9.5 25.500-22 31C19.500 54.500 10 44 '
          '10 29V12l22-8z" fill="#0e2a33" stroke="#2dd4bf" stroke-width="3"/><circle cx="32" cy="27" r="8" stroke="#2dd4bf" '
          'stroke-width="3"/><path d="M18 45c3-7 8-10 14-10s11 3 14 10" stroke="#2dd4bf" stroke-width="3" stroke-linecap="round"/>'
          '<path d="M14 20h36M13 32h38" stroke="#2dd4bf" stroke-opacity=".35" stroke-width="2" stroke-dasharray="3 4"/></svg>')


def wrap(html: str, lang: str) -> str:
    return f'<div dir="rtl" class="urdu">{html}</div>' if lang == "ur" else f'<div dir="ltr">{html}</div>'


def rtl_md(text: str, lang: str) -> str:
    return f'<div dir="rtl" class="urdu">\n\n{text}\n\n</div>' if lang == "ur" else text


def size_choices(lang: str) -> list[tuple[str, int]]:
    return list(zip(T[lang]["sizes"], SIZES))


def target_choices(lang: str) -> list[tuple[str, str]]:
    return list(zip(T[lang]["targets"], ("identity", "native")))


def hero(lang: str) -> str:
    t = T[lang]
    name = "سوٹیریا" if lang == "ur" else "Soteria"
    chips = "".join(f"<span>{escape(c)}</span>" for c in t["chips"])
    return wrap(f'<div class="sot-hero">{SHIELD}<div><h1>{name}</h1><div class="tag">{escape(t["tagline"])}</div>'
                f'<p>{escape(t["sub"])}</p><div class="sot-chips">{chips}</div></div></div>', lang)


def nav(lang: str, active: str) -> str:
    t = T[lang]
    links = (
        ("protect", "/protect", t["nav_protect"]),
        ("editing", "/editing", t["nav_editing"]),
        ("limits", "/limits", t["nav_limits"]),
    )
    items = "".join(
        f'<a class="{("active" if key == active else "")}" href="{href}?lang={lang}" target="_top">{escape(label)}</a>'
        for key, href, label in links
    )
    return wrap(
        f'<header class="sot-nav"><a class="sot-brand" href="/?lang={lang}" target="_top"><span>SOTERIA</span></a>'
        f'<nav class="sot-nav-links" aria-label="Primary navigation">{items}</nav>'
        f'<details class="sot-nav-menu"><summary>{escape(t["menu"])}</summary><nav>{items}</nav></details>'
        '</header>',
        lang,
    )


def page_header(lang: str, title: str, description: str) -> str:
    return wrap(
        f'<header class="sot-page-head"><span class="sot-kicker">SOTERIA / {escape(title.upper())}</span>'
        f'<h1 class="sot-page-title">{escape(title)}</h1><p class="sot-page-sub">{escape(description)}</p></header>',
        lang,
    )


def section_label(text: str, number: str) -> str:
    return f'<div class="sot-section-label"><span>{escape(number)}</span><strong>{escape(text)}</strong></div>'


def limits_summary(lang: str) -> str:
    t = T[lang]
    cards = (
        (t["stat_faces"], "400"),
        (t["stat_arcface"], "0.68"),
        (t["stat_adaface"], "0.71"),
        (t["stat_clip"], "0.85"),
        (t["stat_speed"], "16 ms"),
    )
    markup = "".join(
        f'<article class="sot-stat"><span>{escape(label)}</span><strong dir="ltr">{value}</strong></article>'
        for label, value in cards
    )
    return wrap(f'<section class="sot-stat-grid" aria-label="{escape(t["limits_intro"])}">{markup}</section>', lang)


def message(text: str, lang: str, pulse: bool = False) -> str:
    cls = "sot-empty sot-pulse" if pulse else "sot-empty"
    return wrap(f'<div class="{cls}">{escape(text)}</div>', lang)


def _bar(value: float, color: str, tick: float | None = None) -> str:
    w = max(0.0, min(1.0, value)) * 100
    mark = f'<em style="inset-inline-start:{tick * 100:.0f}%"></em>' if tick is not None else ""
    return f'<div class="sot-bar"><i style="width:{w:.1f}%;background:{color}"></i>{mark}</div>'


def _tone(cos: float, threshold: float) -> str:
    return "safe" if cos < threshold else "part" if cos < 0.75 else "risk"


COLOR = {"safe": "var(--sot-safe)", "part": "var(--sot-warn)", "risk": "var(--sot-risk)"}


def face_card(face: dict | None, t: dict, threshold: float, no_detector: bool = False) -> str:
    head = f'<div class="sot-card"><h3>{t["face"]}</h3><div class="sub">{t["face_sub"]}</div>'
    if not face:
        return head + f'<div class="sot-cap">{t["face_nodet" if no_detector else "face_none"]}</div></div>'
    main = face.get("arcface") or next(iter(face.values()))
    tone = _tone(main["plain"], threshold)
    verdict = t["diff"] if main["plain"] < threshold else t["same"].format(p=round(main["plain"] * 100))
    rows = ""
    for key, name, note in (("arcface", "ArcFace", t["trained"]), ("adaface", "AdaFace", t["unseen"])):
        if key in face:
            for field, extra in (("plain", note), ("shared", t["shared"])):
                v = face[key][field]
                rows += (f'<div class="sot-row"><div class="lab"><span>{name} · {extra}</span><b>{v:+.2f}</b></div>'
                         f'{_bar(v, COLOR[_tone(v, threshold)], threshold)}</div>')
    return (head + f'<div class="sot-verdict {tone}">{verdict}</div>{rows}'
            f'<div class="sot-cap">{t["threshold"]} {threshold:.1f} · {t["orig"]} = +1.00</div></div>')


def clip_card(clip: dict, t: dict) -> str:
    (a, p0), (b, _) = clip["before"][0], clip["after"][0]
    if a != b:
        tone, verdict = "safe", t["clip_flip"].format(a=escape(a), b=escape(b))
    else:
        p1 = dict(clip["after"]).get(a, 0.0)
        tone, verdict = "part", t["clip_same"].format(a=escape(a), p0=round(p0 * 100), p1=round(p1 * 100))

    def col(title, items, color):
        rows = "".join(f'<div class="sot-row"><div class="lab"><span class="w">{escape(w)}</span><b>{p * 100:.0f}%</b></div>'
                       f'{_bar(p, color)}</div>' for w, p in items)
        return f"<div><h4>{title}</h4>{rows}</div>"
    return (f'<div class="sot-card"><h3>{t["clip"]}</h3><div class="sub">{t["clip_sub"]}</div>'
            f'<div class="sot-verdict {tone}">{verdict}</div><div class="sot-two">'
            f'{col(t["orig"], clip["before"], "var(--sot-risk)")}{col(t["prot"], clip["after"], "var(--sot-safe)")}</div>'
            f'<div class="sot-cap">CLIP cos {clip["cos"]:.2f} · {t["shared"]} {clip["cos_shared"]:.2f}: '
            f'“{escape(clip["shared"][0][0])}” {clip["shared"][0][1] * 100:.0f}%</div></div>')


def heat_uri(heat: np.ndarray) -> str:
    """Dark-blue to teal to white heat map as a data URI."""
    stops = np.array([[10, 17, 36], [20, 90, 110], [45, 212, 191], [255, 255, 255]], dtype=np.float32)
    v = np.clip(heat, 0, 1) * 3
    i = np.minimum(v.astype(int), 2)
    rgb = stops[i] + (stops[i + 1] - stops[i]) * (v - i)[..., None]
    img = Image.fromarray(rgb.astype(np.uint8)).resize((heat.shape[1] * 5, heat.shape[0] * 5), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def editor_card(editor: dict, t: dict) -> str:
    v = editor["vs_noise"]
    color = "var(--sot-safe)" if v >= 1.15 else "var(--sot-warn)" if v >= 1.0 else "var(--sot-risk)"
    return (f'<div class="sot-card"><h3>{t["editor"]}</h3><div class="sub">{t["editor_sub"]}</div>'
            f'<div class="sot-big" style="color:{color}">{v:.1f}×</div>'
            f'<div class="sot-cap">{t["editor_txt"].format(v=f"{v:.1f}")}</div>'
            f'<img class="sot-heat" style="margin-top:10px" src="{heat_uri(editor["heat"])}" alt="{t["heat"]}">'
            f'<div class="sot-cap">{t["heat"]}</div></div>')


def report_html(r, lang: str, threshold: float) -> str:
    t = T[lang]
    cards = face_card(r.face, t, threshold, r.no_detector)
    if r.clip:
        cards += clip_card(r.clip, t)
    if r.editor:
        cards += editor_card(r.editor, t)
    missing = f'<div class="sot-cap">{t["missing"]}{", ".join(r.missing)}</div>' if r.missing else ""
    return wrap(f'<div class="sot-cards">{cards}</div>{missing}', lang)


def live_html(step: int, steps: int, history: list[dict], decoy: str, lang: str, threshold: float) -> str:
    """Scores so far as two lines; history holds {'face': cos|None, 'decoy': probability|None}."""
    t = T[lang]
    w, h = 600, 150

    def y(v):
        return h - 12 - (max(-0.6, min(1.0, v)) + 0.6) / 1.6 * (h - 24)

    def line(key, color):
        pts = [(i, d[key]) for i, d in enumerate(history) if d[key] is not None]
        if not pts:
            return ""
        n = max(1, steps - 1)
        path = " ".join(f"{i / n * w:.0f},{y(v):.0f}" for i, v in pts)
        x, v = pts[-1][0] / n * w, pts[-1][1]
        return (f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>'
                f'<circle cx="{x:.0f}" cy="{y(v):.0f}" r="5" fill="{color}"/>')
    last = history[-1] if history else {"face": None, "decoy": None}
    nums = "".join(f'<div><b style="color:{c}">{f(last[k])}</b><span>{t[n].format(d=escape(decoy))}</span></div>'
                   for k, n, c, f in (("face", "live_face", "#fb7185", "{:+.2f}".format),
                                      ("decoy", "live_clip", "#2dd4bf", "{:.0%}".format)) if last[k] is not None)
    return wrap(
        f'<div class="sot-card sot-live" style="animation:none"><h3 class="sot-pulse">{t["live_title"]}</h3>'
        f'<div class="sub">{t["step"]} {step} / {steps}</div><div class="nums">{nums}</div>'
        f'<div dir="ltr"><svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img" aria-label="{t["live_title"]}">'
        f'<line x1="0" x2="{w}" y1="{y(threshold):.0f}" y2="{y(threshold):.0f}" stroke="#fff" stroke-opacity=".35" stroke-dasharray="5 6"/>'
        f'{line("face", "#fb7185")}{line("decoy", "#2dd4bf")}</svg></div>{_bar(step / steps, "var(--sot-safe)")}'
        f'<div class="sot-cap">{t["live_note"]}</div></div>', lang)


def gallery_html(lang: str) -> str:
    t = T[lang]
    index = HERE / "gallery" / "gallery.json"
    if not index.exists():
        return message("–", lang)
    out = ""
    for key, g in json.loads(index.read_text(encoding="utf-8")).items():
        items = sorted(g["items"], key=lambda i: -i["change_protected"])
        k = sum(i["change_protected"] > i["change_noise"] for i in items)
        rows = ""
        for case_index, i in enumerate(items, start=1):
            f = i["files"]
            pics = "".join(f'<figure class="{c}"><img loading="lazy" src="/gallery/{f[name]}" alt="{escape(t[cap])}">'
                           f'<figcaption>{t[cap]}</figcaption></figure>'
                           for name, cap, c in (("input", "g_in", ""), ("unprotected", "g_un", "un"), ("noise", "g_no", ""),
                                                ("protected", "g_pr", "pr")) if name in f)
            stat = t["g_stat"].format(a=i["change_protected"], b=i["change_noise"])
            opened = " open" if case_index == 1 else ""
            rows += (f'<details class="row"{opened}><summary><span>{escape(t["g_case"].format(i=case_index))}</span>'
                     f'<span class="st">{stat}</span></summary><div class="pics">{pics}</div></details>')
        out += (f'<div class="sot-h2">{escape(g["title"])}</div><p class="sot-p">{t["g_sub"].format(n=len(items))} '
                f'<b style="color:var(--sot-safe)">{t["g_sum"].format(k=k, n=len(items))}</b></p><div class="sot-g">{rows}</div>')
    return wrap(f'<div class="sot-h2">{t["g_title"]}</div>{out}', lang)
