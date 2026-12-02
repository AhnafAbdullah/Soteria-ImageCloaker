"""What the AI sees: run the real targeted models on a photo before and after cloaking.

Nothing here is simulated. Each number comes from a forward pass of a real
model on the two photos the visitor sees:

    face recognition     ArcFace IR-101 (trained against), AdaFace IR-101 (never trained against)
    image understanding  OpenCLIP ViT-B/16 (trained against), zero-shot over a fixed label list
    AI photo editors     the Stable Diffusion 1.x VAE encoder (trained against)

Two ways to cloak:
    instant   the trained generator, one forward pass (demo/app.py)
    maximum   strengthen(): per-photo optimisation that starts from the generator's
              cloak and keeps the same 8/255 texture-masked budget. Pushes ArcFace
              away from the person and steers CLIP towards a decoy label the visitor
              picks. Slower (~30 s on a laptop CPU), and it needs the models below.

Models load on first use (about 1.5 GB of downloads once) and are optional: if
one cannot be loaded the app still cloaks, and says which model is missing.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

EPS = 8 / 255
# ArcFace-style cosine above which two photos are usually accepted as one person.
MATCH_THRESHOLD = 0.3
YUNET = ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")

# Fixed before any result was seen, the same for every photo, broad on purpose.
LABELS = [
    "man", "woman", "child", "baby", "group of people", "person wearing glasses", "person with a beard",
    "person wearing a hat", "person wearing a headscarf", "bride", "athlete", "musician", "soldier", "doctor",
    "dog", "cat", "bird", "horse", "fish", "insect", "reptile", "flower", "tree", "fruit", "cake", "plate of food",
    "car", "bicycle", "airplane", "boat", "building", "kitchen", "beach", "mountain", "city street", "night sky",
    "painting", "cartoon", "statue", "mask", "doll", "poster", "book", "screenshot", "map", "fabric", "carpet", "toy",
]


DECOYS = ["dog", "cat", "plate of food", "car", "statue", "cartoon", "tree", "horse"]


@dataclass
class Report:
    face: dict | None = None            # {"arcface": {"plain", "shared"}, "adaface": {...}}; None = no face
    clip: dict | None = None            # {"before": [(label, p)], "after": [...], "shared": [...], "cos"}
    editor: dict | None = None          # {"vs_noise": latent change / that of equal-budget noise, "heat": HxW}
    missing: list = field(default_factory=list)
    no_detector: bool = False


def to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)[None]


def to_image(x: torch.Tensor) -> Image.Image:
    return Image.fromarray((x[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8))


class AIView:
    def __init__(self):
        self._models: dict = {}
        self._errors: dict = {}
        self._load_lock = threading.Lock()

    # ------------------------------------------------------------- models
    def get(self, name: str):
        """A model by name, loaded once; None (and remembered) if it cannot be loaded."""
        with self._load_lock:
            if name not in self._models and name not in self._errors:
                try:
                    self._models[name] = getattr(self, f"_load_{name}")()
                except Exception as e:             # offline, no disk, missing package
                    self._errors[name] = f"{type(e).__name__}: {e}"
                    print(f"[ai_view] {name} unavailable: {self._errors[name][:200]}", flush=True)
            return self._models.get(name)

    def preload(self) -> None:
        for name in ("detector", "arcface", "adaface", "clip", "vae"):
            self.get(name)

    @staticmethod
    def _load_detector():
        import cv2
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(*YUNET)
        return cv2.FaceDetectorYN.create(path, "", (320, 320), 0.7, 0.3, 50)

    @staticmethod
    def _load_arcface():
        from soteria.surrogates import REGISTRY
        return REGISTRY["arcface_ir101"]().freeze()

    @staticmethod
    def _load_adaface():
        from soteria.surrogates import FaceSurrogate, cvlface_ir101
        return FaceSurrogate(cvlface_ir101("minchul/cvlface_adaface_ir101_webface12m")).freeze()

    @staticmethod
    def _load_clip():
        import open_clip

        from soteria.surrogates import CLIPSurrogate

        arch, tag = "ViT-B-16", "laion2b_s34b_b88k"
        model = open_clip.create_model(arch, pretrained=tag).eval()
        tok = open_clip.get_tokenizer(arch)
        with torch.no_grad():
            text = F.normalize(model.encode_text(tok([f"a photo of a {w}" for w in LABELS])), dim=-1)
        # Reuse the image tower that was just loaded instead of loading it twice.
        sur = CLIPSurrogate.__new__(CLIPSurrogate)
        torch.nn.Module.__init__(sur)
        sur.ghost_std, sur._hooks = 0.0, []
        sur.visual = model.visual
        size = sur.visual.image_size
        sur.size = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        cfg = getattr(sur.visual, "preprocess_cfg", {}) or {}
        sur.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        sur.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)
        return sur.freeze(), text, float(model.logit_scale.detach().exp())

    @staticmethod
    def _load_vae():
        from soteria.surrogates import REGISTRY
        return REGISTRY["sd15"]().freeze()

    # ---------------------------------------------------------- detection
    def landmarks(self, img: Image.Image) -> torch.Tensor | None:
        """(1, 5, 2) landmarks of the largest face in pixels of img, or None."""
        det = self.get("detector")
        if det is None:
            return None
        scale = min(1.0, 640 / max(img.size))
        small = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
        bgr = np.asarray(small.convert("RGB"))[:, :, ::-1].copy()
        with self._load_lock:                      # cv2's detector keeps its input size as state
            det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = det.detect(bgr)
        if faces is None or not len(faces):
            return None
        best = max(faces, key=lambda f: f[2] * f[3])
        # YuNet's order (right eye, left eye, nose, right and left mouth corner, all
        # from the person's side) is image-left first: the ArcFace template's order.
        return torch.tensor(best[4:14].reshape(5, 2) / scale, dtype=torch.float32)[None]

    # ------------------------------------------------------------- report
    @torch.no_grad()
    def report(self, original: Image.Image, protected: Image.Image, lm: torch.Tensor | None) -> Report:
        from soteria.augment import real_jpeg

        r = Report()
        if self.get("detector") is None:
            r.missing.append("face detector")
            r.no_detector = True
        x, xp = to_tensor(original), to_tensor(protected)
        xs = real_jpeg(xp, [75])                   # the protected photo after a messaging-app style JPEG

        if lm is not None:
            r.face = {}
            for key in ("arcface", "adaface"):
                m = self.get(key)
                if m is None:
                    r.missing.append(key)
                    continue
                e = m(x, landmarks=lm)
                r.face[key] = {"plain": float((m(xp, landmarks=lm) * e).sum()),
                               "shared": float((m(xs, landmarks=lm) * e).sum())}
        clip = self.get("clip")
        if clip is None:
            r.missing.append("clip")
        else:
            m, text, scale = clip
            embs = [m(v) for v in (x, xp, xs)]

            def top(e, k=4):
                p = (scale * e @ text.T).softmax(-1)[0]
                i = p.topk(k).indices.tolist()
                return [(LABELS[j], float(p[j])) for j in i]
            r.clip = {"before": top(embs[0]), "after": top(embs[1]), "shared": top(embs[2]),
                      "cos": float((embs[0] * embs[1]).sum()), "cos_shared": float((embs[0] * embs[2]).sum())}
        vae = self.get("vae")
        if vae is None:
            r.missing.append("vae")
        else:
            from soteria.mask import texture_mask

            # A control: random noise with the same budget. JPEG alone moves the latent by a
            # third, so "how far it moved" only means something relative to that.
            g = torch.Generator().manual_seed(0)
            sign = torch.randint(0, 2, x.shape, generator=g).float() * 2 - 1
            xn = (x + EPS * texture_mask(x, 0.3) * sign).clamp(0, 1)
            z, zp, zn = (vae(self.editor_input(v)) for v in (x, xp, xn))
            heat = (zp - z).pow(2).mean(1)[0].sqrt()
            r.editor = {"vs_noise": float((zp - z).norm() / (zn - z).norm()),
                        "heat": (heat / heat.max().clamp_min(1e-6)).numpy()}
        return r

    @staticmethod
    def editor_input(x: torch.Tensor, side: int = 512) -> torch.Tensor:
        """The photo as an SD 1.x editor receives it: long side 512, multiples of 64."""
        h, w = x.shape[-2:]
        s = min(1.0, side / max(h, w))
        nh, nw = max(64, round(h * s / 64) * 64), max(64, round(w * s / 64) * 64)
        if (nh, nw) == (h, w):
            return x
        return F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)

    # ------------------------------------------------------------- maximum
    def strengthen(self, original: Image.Image, start: Image.Image, lm: torch.Tensor | None, *, decoy: str = "dog",
                   mask_min: float = 0.3, steps: int = 40, step_lock=None, seed: int = 0):
        """Yield (step, protected image, {"face", "decoy"}) while optimising this photo's cloak.

        Minimises ArcFace similarity plus CLIP's cross-entropy towards the decoy label,
        on randomly compressed / resized / blurred / cropped copies (the training EOT), within
        the generator's budget (8/255 times the texture mask). step_lock is held only
        during a step, so instant requests get in between.
        """
        import contextlib

        from soteria.augment import EOT
        from soteria.config import Config
        from soteria.mask import texture_mask

        clip = self.get("clip")
        arc = self.get("arcface") if lm is not None else None
        if clip is None and arc is None:
            raise RuntimeError("Maximum protection needs the face or CLIP model, and neither could be loaded.")
        lock = step_lock or contextlib.nullcontext()
        x, x0 = to_tensor(original), to_tensor(start)
        eot = EOT(Config(p_real_jpeg=0.7))
        h, w = x.shape[-2:]
        bound = EPS * texture_mask(x, mask_min)
        delta = torch.maximum(torch.minimum(x0 - x, bound), -bound).requires_grad_(True)
        target = torch.tensor([LABELS.index(decoy)])
        with torch.no_grad():
            a0 = arc(x, landmarks=lm) if arc else None
        for s in range(1, steps + 1):
            with lock:
                xa, crop = eot((x + delta).clamp(0, 1), 1.0)
                loss, face, prob = 0.0, None, None
                if arc:
                    cos = (arc(xa, landmarks=crop.apply_to_landmarks(lm, w, h)) * a0).sum()
                    loss, face = loss + cos, float(cos.detach())
                if clip:
                    model, text, scale = clip
                    logits = scale * model(xa) @ text.T
                    # The label's share of the loss fades once CLIP is convinced, leaving the budget to the face.
                    loss = loss + 0.15 * F.cross_entropy(logits, target)
                    prob = float(logits.detach().softmax(-1)[0, target])
                (g,) = torch.autograd.grad(loss, delta)
                with torch.no_grad():
                    # Step size decays, so the last steps settle instead of bouncing.
                    delta -= EPS * 0.10 * (1 - 0.7 * s / steps) * g.sign()
                    delta.copy_(torch.maximum(torch.minimum(delta, bound), -bound))
            yield s, to_image((x + delta.detach()).clamp(0, 1)), {"face": face, "decoy": prob}
