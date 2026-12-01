"""Transfer to held-out models, and robustness to purification.

    python -m soteria.eval.heldout --checkpoint <run>/generator_ema.pt --out <root>/eval/<run>/heldout \
        [data_root=...] [--upscale-n 48]

Models the generator never trained against, next to the three it did, all
scored with the same metrics as soteria.metrics (lower = better protection):

    family  trained on (seen)        held out
    vae     sd15 (SD 1.x VAE)        sdxl_vae (SDXL VAE: different weights)
    clip    vit_b16_laion            openai_vit_l14, openai_vit_b32, siglip_b16
    face    arcface_ir101            adaface_ir101 (other loss + data), cosface_convnext_nano
                                     (other loss, data and architecture)

The script refuses to run if a "held-out" model was among the run's training
surrogates (its config.json), which is what keeps these numbers honest.

Conditions (applied to the clean photo and to the cloak alike):
    none, jpeg75, platform (0.75x + JPEG q80)   as in the main evaluation
    jpeg30, blur (Gaussian, sigma 1.5)           cheap purification
    noisy_upscale                                Honig et al. (ICLR 2025): Gaussian noise
                                                 (sigma 0.05), the SD x4 upscaler, back to
                                                 the original size. Slow, so on a subset
                                                 (--upscale-n, stratified like the others).

Sanity checks on clean images guard against a misconfigured held-out model
(wrong normalisation or alignment gives meaningless numbers): face models must
match a face to its mirror and not to other people, CLIP-type models must
match an image to a mildly blurred copy.

Writes: long.csv (one row per image, method, condition, model, metric),
summary.csv, transfer.csv (each model's protection relative to the seen model
of its family), sanity.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d
from torch.utils.data import DataLoader, Subset

from ..config import Config
from ..data import FLIP_ORDER, CloakDataset
from ..infer import load_generator
from ..losses import load_lpips
from ..metrics import protection_metrics
from ..pgd import stratified_indices
from ..surrogates import (REGISTRY, CLIPSurrogate, FaceSurrogate, VAESurrogate, cvlface_ir101,
                          timm_face)
from .generator import cloak

SEEN = {"vae": "sd15", "clip": "vit_b16_laion", "face": "arcface_ir101"}
# name -> (loader, the equivalent REGISTRY key if there is one, for the training check)
HELDOUT = {
    "sdxl_vae": (lambda: VAESurrogate("madebyollin/sdxl-vae-fp16-fix"), "sdxl"),
    # OpenAI weights need the QuickGELU variants: plain "ViT-L-14" builds GELU and only warns.
    "openai_vit_l14": (lambda: CLIPSurrogate("ViT-L-14-quickgelu", "openai"), None),
    "openai_vit_b32": (lambda: CLIPSurrogate("ViT-B-32-quickgelu", "openai"), "vit_b32_openai"),
    "siglip_b16": (lambda: CLIPSurrogate("ViT-B-16-SigLIP", "webli"), None),
    "adaface_ir101": (lambda: FaceSurrogate(cvlface_ir101("minchul/cvlface_adaface_ir101_webface12m")), None),
    "cosface_convnext_nano": (lambda: FaceSurrogate(timm_face("gaunernst/convnext_nano.cosface_ms1mv3")),
                              "cosface_convnext_nano"),
}
MAIN_CONDITIONS = ("none", "jpeg75", "platform", "jpeg30", "blur")


def blur(x: torch.Tensor) -> torch.Tensor:
    return gaussian_blur2d(x, (9, 9), (1.5, 1.5), border_type="reflect")


def jpeg30(x: torch.Tensor) -> torch.Tensor:
    from ..augment import real_jpeg
    return real_jpeg(x, [30] * x.shape[0])


class NoisyUpscale:
    """Noisy upscaling (Honig et al., ICLR 2025): noise, SD x4 upscaler, resize back.

    Seeded on every call, so the clean photo and its cloak get the same noise
    and the same sampler randomness: only the cloak differs.
    """

    def __init__(self, device, sigma: float = 0.05, steps: int = 25, seed: int = 0, pipe=None):
        self.device, self.sigma, self.steps, self.seed = device, sigma, steps, seed
        if pipe is None:
            from diffusers import StableDiffusionUpscalePipeline
            dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
            pipe = StableDiffusionUpscalePipeline.from_pretrained("stabilityai/stable-diffusion-x4-upscaler",
                                                                  torch_dtype=dtype).to(device)
            pipe.set_progress_bar_config(disable=True)
            # The upscaler decodes 1024 px images in fp32: a 4 GB activation per image on a 15 GB T4
            # that also holds nine evaluation models. Tiled, sliced decoding keeps it to a fraction.
            pipe.vae.enable_tiling()
            pipe.vae.enable_slicing()
        self.pipe = pipe

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.Generator(x.device).manual_seed(self.seed)
        noisy = (x + self.sigma * torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)).clamp(0, 1)
        gens = [torch.Generator(self.device).manual_seed(self.seed + i) for i in range(x.shape[0])]
        # An empty prompt makes classifier-free guidance a no-op, so guidance 1 = same output, half the cost.
        up = self.pipe(prompt=[""] * x.shape[0], image=noisy, num_inference_steps=self.steps, guidance_scale=1.0,
                       generator=gens, output_type="pt").images.float().to(x.device)
        return F.interpolate(up, size=x.shape[-2:], mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)


def load_models(device, trained: dict) -> dict[str, list]:
    """Seen + held-out surrogates by family, with .key and .seen set.

    Seen = every surrogate the run trained against (its config.json). A model
    from HELDOUT that the run trained against (e.g. the SDXL VAE after the
    SD1.5 + SDXL fine-tune) is reported as seen, never as held-out.
    """
    out = {"vae": [], "clip": [], "face": []}
    for fam in out:
        for key in trained.get(fam) or [SEEN[fam]]:
            m = REGISTRY[key]().freeze().to(device)
            m.key, m.seen = key, True
            out[fam].append(m)
    trained_keys = {m.key for ms in out.values() for m in ms}
    for name, (make, reg) in HELDOUT.items():
        if reg in trained_keys:
            print(f"[seen] {name} was trained against in this run; reported as '{reg}' (seen), not held-out")
            continue
        try:
            m = make().freeze().to(device)
        except Exception as e:                       # one bad download must not sink the whole run
            print(f"[SKIPPED] held-out model {name} failed to load: {type(e).__name__}: {str(e)[:200]}")
            continue
        m.key, m.seen = name, False
        out[m.family].append(m)
    return out


@torch.no_grad()
def sanity(models: dict, ds, device, n: int = 16) -> dict:
    faces = [i for i in range(len(ds)) if ds.df.has_face[i]][:n]
    batch = torch.utils.data.default_collate([ds[i] for i in faces])
    x, lm = batch["image"].to(device), batch["landmarks"].to(device)
    w = x.shape[-1]
    lm_flip = lm[:, FLIP_ORDER].clone()
    lm_flip[..., 0] = w - 1 - lm_flip[..., 0]

    def off_diag(e):
        s = e @ e.T
        return float((s.sum() - s.diag().sum()) / (len(e) * (len(e) - 1)))

    report = {}
    for m in models["face"]:
        e, e_flip = m(x, landmarks=lm), m(x.flip(-1), landmarks=lm_flip)
        same, other = float(torch.cosine_similarity(e, e_flip).mean()), off_diag(e)
        report[m.key] = {"mirror_cos": round(same, 3), "other_people_cos": round(other, 3),
                         "ok": same > 0.5 and other < 0.3}
    for m in models["clip"]:
        e = m(x)
        same = float(torch.cosine_similarity(e, m(gaussian_blur2d(x, (5, 5), (0.8, 0.8)))).mean())
        other = off_diag(e)
        report[m.key] = {"blurred_copy_cos": round(same, 3), "other_images_cos": round(other, 3),
                         "ok": same > 0.9 and same - other > 0.05}
    for m in models["vae"]:
        z = m(x.float())
        report[m.key] = {"latent_shape": list(z.shape[1:]), "ok": bool(torch.isfinite(z).all())}
    return report


def to_long(rows: list[dict], meta: list[dict], models: dict) -> list[dict]:
    """protection_metrics rows ('cond/model_metric' columns) -> one row per value."""
    info = {m.key: (fam, m.seen) for fam, ms in models.items() for m in ms}
    out = []
    for r, mt in zip(rows, meta):
        for col, v in r.items():
            if "/" not in col:
                continue
            cond, rest = col.split("/", 1)
            key, metric = rest.rsplit("_", 1)
            fam, seen = info[key]
            out.append({**mt, "condition": cond, "model": key, "family": fam, "seen": seen,
                        "metric": metric, "value": v})
    return out


def run_pass(G, mask_min, loader, ds, models, lpips_model, device, conditions, fns) -> list[dict]:
    long = []
    for batch in loader:
        x = batch["image"].to(device)
        has_face, lm = batch["has_face"].to(device), batch["landmarks"].to(device)
        x_cloak = cloak(G, x, mask_min)
        for method, xc in (("clean", x), ("generator", x_cloak)):
            rows = protection_metrics(models, x, xc, has_face, lm, lpips_model, conditions=conditions,
                                      condition_fns=fns)
            meta = [{"index": int(i), "source": ds.df.source[int(i)], "method": method} for i in batch["index"]]
            long += to_long(rows, meta, models)
        print(f"  {len({r['index'] for r in long})} images", flush=True)
    return long


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/pgd.yaml")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--upscale-n", type=int, default=48, help="images for noisy upscaling (0 = skip)")
    ap.add_argument("--upscale-batch", type=int, default=1, help="1: the x4 output is 1024 px per image")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, args.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    run_cfg = Path(args.checkpoint).with_name("config.json")
    trained = json.loads(run_cfg.read_text()) if run_cfg.exists() else {
        "vae": cfg.vae, "clip": cfg.clip, "face": cfg.face}
    mask_min = trained.get("mask_min", cfg.mask_min)
    G = load_generator(args.checkpoint, device, mask_min)
    ds = CloakDataset(cfg.data_root, "eval", cfg.image_size)
    models = load_models(device, trained)
    lpips_model = load_lpips(device)

    checks = sanity(models, ds, device)
    (out / "sanity.json").write_text(json.dumps(checks, indent=2))
    for key, c in checks.items():
        print(f"[{'ok' if c['ok'] else 'CHECK'}] {key}: {c}")

    fns = {"jpeg30": jpeg30, "blur": blur}
    print(f"conditions {MAIN_CONDITIONS} on {len(ds)} images", flush=True)
    long = run_pass(G, mask_min, DataLoader(ds, batch_size=args.batch, num_workers=cfg.num_workers),
                    ds, models, lpips_model, device, MAIN_CONDITIONS, fns)
    write_tables(long, checks, out)                  # saved now: the upscale pass below is the risky part
    if args.upscale_n:
        picked = stratified_indices(ds.df.source, args.upscale_n)
        print(f"\nnoisy_upscale on {len(picked)} images", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            fns["noisy_upscale"] = NoisyUpscale(device)
            long += run_pass(G, mask_min, DataLoader(Subset(ds, picked), batch_size=args.upscale_batch),
                             ds, models, lpips_model, device, ("noisy_upscale",), fns)
        except torch.OutOfMemoryError as e:
            print(f"[SKIPPED] noisy_upscale ran out of GPU memory ({str(e)[:120]}); the other conditions are "
                  "saved. Rerun with a smaller --upscale-batch.")
        else:
            write_tables(long, checks, out)


def write_tables(long: list[dict], checks: dict, out: Path) -> None:
    df = pd.DataFrame(long)
    df.to_csv(out / "long.csv", index=False)
    # The protection metric per family: VAE ratio, embedding cosine (lower = better).
    df = df[df.metric.isin(["ratio", "cos"])]
    summary = (df.groupby(["family", "model", "seen", "metric", "condition", "method"])["value"].mean()
               .unstack("method").reset_index())
    summary["drop"] = summary["clean"] - summary["generator"]
    summary.to_csv(out / "summary.csv", index=False)

    # Reference: the family's main training model (SEEN), even if the run trained on more than one.
    ref = summary[summary.model == summary.family.map(SEEN)].set_index(["family", "condition"])["drop"]
    summary["transfer_vs_seen"] = [r["drop"] / ref[(r["family"], r["condition"])]
                                   if (r["family"], r["condition"]) in ref.index
                                   and abs(ref[(r["family"], r["condition"])]) > 1e-6 else float("nan")
                                   for _, r in summary.iterrows()]
    summary["sanity_ok"] = [checks[m]["ok"] for m in summary.model]
    summary.to_csv(out / "transfer.csv", index=False)

    pd.set_option("display.width", 220)
    table = summary.pivot_table(index=["family", "model", "seen"], columns="condition",
                                values=["clean", "generator"]).round(3)
    print("\nclean -> generator (lower = better protection):")
    print(table.to_string())
    print("\nprotection kept vs the seen model of the same family (1.0 = as strong as on the training model):")
    print(summary[~summary.seen].pivot_table(index=["family", "model"], columns="condition",
                                             values="transfer_vs_seen").round(2).to_string())


if __name__ == "__main__":
    main()
