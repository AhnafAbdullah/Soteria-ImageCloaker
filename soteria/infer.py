"""Cloak a single photo with a trained generator.

    python -m soteria.infer runs/base/generator_ema.pt photo.jpg out.png --max-side 1600

--max-side resizes before cloaking. Set it to the target platform's upload
size so the platform re-encodes the photo but does not downscale it:
downscaling averages neighbouring pixels and with them most of the cloak.
The output is a PNG with no metadata (EXIF, GPS) carried over.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .generator import CloakGenerator
from .mask import texture_mask


def load_generator(path: str, device="cpu", mask_min: float = 0.3) -> CloakGenerator:
    ck = torch.load(path, map_location=device, weights_only=False)
    G = CloakGenerator(ck["eps"], pretrained=False)
    G.load_state_dict(ck["state_dict"])
    G.mask_min = mask_min
    return G.to(device).eval()


TRAIN_SIZE = 256                 # the scale the generator was trained at
# Where a face's landmarks sit in an FFHQ-256 photo, i.e. how faces were framed in training.
FFHQ_LANDMARKS = torch.tensor([[95., 118.], [161., 118.], [128., 150.], [101., 183.], [155., 183.]])


def _delta_native(G, x: torch.Tensor, mask_min: float) -> torch.Tensor:
    h, w = x.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32
    xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if ph or pw else x
    return (G(xp, texture_mask(xp, mask_min))[0] - xp)[..., :h, :w]


def _delta_at_training_scale(G, x: torch.Tensor, mask_min: float) -> torch.Tensor:
    """Cloak a 256 px copy and enlarge the pattern (not the photo)."""
    h, w = x.shape[-2:]
    s = TRAIN_SIZE / min(h, w)
    if s >= 1:
        return _delta_native(G, x, mask_min)
    nh, nw = max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)
    small = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    d = G(small, texture_mask(small, mask_min))[0] - small
    return F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)


def _delta_face(G, x: torch.Tensor, lm: torch.Tensor, mask_min: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Cloak the face as framed in training; returns (delta, soft mask) on the photo."""
    from .surrogates import similarity_transform

    h, w = x.shape[-2:]
    n = TRAIN_SIZE
    a, t = similarity_transform(lm, FFHQ_LANDMARKS[None].to(x.device))      # photo px -> crop px

    def pixels(hh, ww):
        ys, xs = torch.meshgrid(torch.arange(float(hh), device=x.device), torch.arange(float(ww), device=x.device),
                                indexing="ij")
        return torch.stack([xs, ys], -1).reshape(1, -1, 2)

    def norm(q, ww, hh):
        return torch.stack([(q[..., 0] + 0.5) / ww * 2 - 1, (q[..., 1] + 0.5) / hh * 2 - 1], -1)
    scale = float(torch.det(a).abs().sqrt())
    src = F.interpolate(x, scale_factor=scale, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1) \
        if scale < 1 else x                                                  # antialias before the crop shrinks it
    q = (pixels(n, n) - t[:, None]) @ torch.linalg.inv(a).transpose(1, 2)
    crop = F.grid_sample(src, norm(q, w, h).view(1, n, n, 2), mode="bilinear", padding_mode="border", align_corners=False)
    d = G(crop, texture_mask(crop, mask_min))[0] - crop
    ramp = torch.linspace(0, 1, 24, device=x.device)
    edge = torch.ones(n, device=x.device)
    edge[:24], edge[-24:] = ramp, ramp.flip(0)
    soft = (edge[:, None] * edge[None]).view(1, 1, n, n)
    back = norm(pixels(h, w) @ a.transpose(1, 2) + t[:, None], n, n).view(1, h, w, 2)
    kw = dict(mode="bilinear", padding_mode="zeros", align_corners=False)
    return F.grid_sample(d, back, **kw), F.grid_sample(soft, back, **kw)


@torch.no_grad()
def cloak_image(G: CloakGenerator, img: Image.Image, max_side: int | None = None, target: str = "native",
                landmarks: torch.Tensor | None = None) -> Image.Image:
    """Cloak one photo.

    target="native":   the generator at the photo's own size. Strongest against an SD 1.x
                       editor that works at that size (512 px), but above ~256 px face and
                       CLIP models shrink the photo and average the fine pattern away.
    target="identity": the pattern is made at the training scale and enlarged, so it survives
                       that shrinking. With landmarks (1, 5, 2) in pixels of the (resized)
                       photo, the face is cloaked as it was framed in training.
    Both stay within eps times the texture mask of the full-size photo.
    """
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    device = next(G.parameters()).device
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)[None].to(device)
    mask_min = getattr(G, "mask_min", 0.3)
    if target == "native":
        delta = _delta_native(G, x, mask_min)
    elif target == "identity":
        delta = _delta_at_training_scale(G, x, mask_min)
        if landmarks is not None and min(x.shape[-2:]) > TRAIN_SIZE:
            face, soft = _delta_face(G, x, landmarks.to(device), mask_min)
            delta = delta * (1 - soft) + face * soft
        bound = G.eps * texture_mask(x, mask_min)
        delta = torch.maximum(torch.minimum(delta, bound), -bound)
    else:
        raise ValueError(f"unknown target {target!r}")
    arr = ((x + delta).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max-side", type=int, default=None)
    ap.add_argument("--target", choices=["identity", "native"], default="identity")
    args = ap.parse_args(argv)
    G = load_generator(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    cloak_image(G, Image.open(args.src), args.max_side, args.target).save(args.dst)


if __name__ == "__main__":
    main()
