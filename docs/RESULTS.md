# Soteria: results

Everything measured so far, in the order it was done, with the decision each
result led to. Numbers come from the run outputs (`runs/` locally, the Kaggle
version outputs remotely); nothing here is estimated unless it says so.
Lower is better protection for every similarity (`cos`) and VAE `ratio`.

## Summary

| Claim from the proposal | Result | Verdict |
|---|---|---|
| Cloaks a photo in a single forward pass | **16 ms** per 256–512 px image on a T4 (PGD: ~25 s), ~1.2 s at 1024 px on a 2-core CPU | ✅ about 1,500× faster than PGD |
| Imperceptible | PSNR 35.9 dB, LPIPS 0.033, L∞ 8/255; visible on close inspection as rougher skin | ⚠️ subtle, not invisible |
| Survives sharing (JPEG, messaging apps) | Protection almost unchanged after JPEG q90/75/50/30, half-size resize, 0.75× + JPEG q80 | ✅ |
| Protects identity, incl. unseen face models | ArcFace 0.99 → 0.68 on 256 px photos (about 0.75 at larger sizes after a fix, see section 5); transfers to AdaFace (~90%) and CosFace ConvNeXt (~75%) | ✅ transfers, ⚠️ weak in absolute terms (recognition would usually still match) |
| Affects vision-language models | CLIP-type similarity 0.93 → 0.85; transfers to OpenAI ViT-L/14 (fully), B/32, SigLIP (partly) | ⚠️ small effect |
| Disrupts diffusion editing | SD1.5 img2img at 512 px: edits spoiled more than by random noise on **16/16** images, visibly on ~6/16 | ✅ for SD1.x |
| …including unseen editors | SDXL VAE: no transfer | ❌ |
| Retains a substantial part of PGD's protection | VAE ~75%, face ~33%, CLIP ~17% of per-image PGD | ⚠️ partly |
| Robust to purification | Noisy upscaling (Hönig et al., 2025) removes ~50% (face) to ~75% (VAE, CLIP) of the effect | ❌ as the literature predicts |

## 1. Data

FFHQ-256 (70,000 aligned faces) and COCO val2017 (5,000 scenes, centre-cropped
to 256 px). Fixed held-out split (seed 42): 300 FFHQ + 100 COCO for evaluation,
69,700 + 4,900 for training. 5-point landmarks from InsightFace RetinaFace:
faces found in 300/300 FFHQ eval images, 5/100 COCO eval images.
(`colab/01_data.ipynb`, `scripts/prepare_data.py`)

## 2. Surrogates and the PGD gate

**Surrogate sanity check** (16 FFHQ eval faces): ArcFace matches a face to its
mirror (cos 0.94) and not to other people (−0.002); CLIP matches an image to a
blurred copy (0.94) vs other face photos (0.425). These two "unrelated" levels
set the loss floors used later.

**Per-image PGD+EOT** (100 steps, 200 eval images, after real JPEG q75):

| | VAE ratio | CLIP cos | ArcFace cos | LPIPS | PSNR |
|---|---|---|---|---|---|
| clean | 0.985 | 0.934 | 0.989 | – | – |
| PGD 8/255 | 0.897 | 0.293 | −0.015 | 0.026 | 37.3 |
| PGD 16/255 | 0.825 | −0.032 | −0.589 | 0.043 | 32.0 |

CLIP and face broke at 8/255; the VAE barely moved. ~25 s per image on a T4.

**VAE ablation** (64 images, 8/255, after JPEG q75):

| | VAE ratio | CLIP cos | ArcFace cos |
|---|---|---|---|
| clean | 0.983 | 0.932 | 0.989 |
| baseline loss | 0.894 | 0.288 | −0.048 |
| VAE term only | **0.759** | 0.896 | 0.970 |
| rebalanced (floors 0.3 / −0.1, w_vae 4) | 0.813 | 0.452 | 0.064 |

Decision: the VAE objective itself caps out (0.76 even with the whole budget),
and the terms compete. The rebalanced loss recovers ~60% of the VAE gap while
keeping identity broken, so the generator was trained with it.

## 3. First edit check (PGD cloaks)

SD1.5 img2img (strength 0.5, same seed for every column), 16 eval images.
Cloaks were made at 256 px and upscaled to 512 px. LPIPS of each edit vs the
edit of the clean photo (higher = more disruption):

| | random 8/255 | PGD 8/255 | VAE only | rebalanced | PGD 16/255 |
|---|---|---|---|---|---|
| 512 px | 0.127 | **0.081** | 0.113 | 0.101 | 0.189 |

At SD's native size every 8/255 PGD cloak disrupted the edit *less* than random
noise, and the grid showed no visible damage. (SD1.5 at 256 px wrecks every
edit, cloaked or not, so 256 px results are not meaningful.) Hypothesis: the
cloak only works at the resolution it was made at, and upscaling smooths it
away. The generator, being fully convolutional, can cloak at 512 px directly,
which section 5 tests.

## 4. Training

U-Net (EfficientNet-B0 encoder), δ = ε·tanh(G(x))·M, ε = 8/255, texture mask
floor 0.3; rebalanced loss (w_vae 4, CLIP floor 0.3, face floor −0.1, LPIPS
hinge at 0.05); EOT with real and differentiable JPEG, platform round trips,
crop, blur, resize; batch 8 (batch 16 ran out of memory on a 15 GB T4),
18,000 steps, AdamW 2e-4 with warm-up and cosine decay, EMA 0.999.
596 GPU-minutes on one Kaggle T4 at 4.05 img/s. (`configs/base_256.yaml`,
`colab/03_train.ipynb`)

Validation (16 fixed eval images, EMA weights, after JPEG q75):

| step | 2,000 | 6,500 | 10,500 | 18,000 |
|---|---|---|---|---|
| VAE ratio | 0.894 | 0.859 | 0.856 | 0.851 |
| CLIP cos | 0.921 | 0.887 | 0.854 | 0.847 |
| ArcFace cos | 0.944 | 0.737 | 0.678 | 0.660 |
| LPIPS | 0.022 | 0.027 | 0.029 | 0.030 |

Flat after ~10,000 steps: the run converged rather than being cut short.

## 5. Trained generator (400 held-out images)

**Protection under post-processing** (clean → cloaked):

| condition | VAE ratio | CLIP cos | ArcFace cos |
|---|---|---|---|
| none | 1.000 → 0.813 | 1.000 → 0.822 | 1.000 → 0.685 |
| JPEG q90 | 1.043 → 0.875 | 0.957 → 0.863 | 0.996 → 0.686 |
| JPEG q75 | 0.985 → 0.858 | 0.933 → 0.851 | 0.989 → 0.682 |
| JPEG q50 | 0.966 → 0.854 | 0.914 → 0.838 | 0.975 → 0.686 |
| half-size resize | 0.898 → 0.794 | 0.877 → 0.817 | 0.976 → 0.691 |
| messaging app (0.75× + q80) | 0.947 → 0.848 | 0.887 → 0.817 | 0.979 → 0.686 |

Identity similarity stays at 0.68–0.69 under every condition: the compression
training worked. Per image (JPEG q75): median ArcFace cos 0.70; 9.5% of faces
fall below 0.5 and 0.3% below 0.3, a common verification threshold, so face
recognition would still usually match the person.

**Compared with per-image PGD** (JPEG q75; PGD on 64 of these images): the
generator keeps ~75% of PGD's VAE effect, ~33% of its face effect and ~17% of
its CLIP effect.

**Quality**: PSNR 35.9 dB (min 34.0), LPIPS 0.033 (max 0.059), L∞ exactly
8/255. The perturbation concentrates on eyes, mouth and nose in a near-identical
face-shaped pattern across people (not on hair and backgrounds as the proposal
anticipated), and shows as slightly rougher, older-looking skin up close.

**Speed**: T4 fp16, 16.2 ms per image at 256 px (2.6 ms batched, 386 img/s),
16.6 ms at 512 px, 40 ms at 1024 px. CPU (2 threads, as on a free Hugging Face
Space): 0.3 s at 512 px, 1.2 s at 1024 px, 5.2 s at 2048 px.

**Edit check** (16 images, SD1.5 img2img, "bright pink hair" / "at night"
prompts that keep the face visible; the generator's 512 px column uses cloaks
made at 512 px):

| 512 px | change vs clean edit (LPIPS) | identity of the edit (ArcFace, 12 faces) |
|---|---|---|
| clean | 0 | 0.292 |
| random 8/255 | 0.192 | 0.260 |
| PGD 8/255 (256 px, upscaled) | 0.077 | 0.226 |
| PGD rebalanced (upscaled) | 0.098 | 0.227 |
| **generator (made at 512 px)** | **0.309** | **0.154** |

The generator's cloak changed the edit more than random noise on 16/16 images
and lowered the edit's identity on 12/12 faces. By eye, about 6 of 16 edits are
visibly spoiled (mosaic or speckle artefacts, smeared faces); the rest look
normal. This supports the resolution hypothesis from section 3. Caveat: SD1.5
encodes with the VAE the generator was trained against ("unseen pipeline, seen
encoder"), and 16 images is a small sample.

### Correction: the 256 px face and CLIP numbers do not hold at larger sizes

All face, CLIP and VAE numbers above, and all of section 6, are for 256 px photos (the edit checks are not), the
training size. Run directly on a larger photo, the generator's fine pattern is
averaged away when a face or CLIP model shrinks the photo. Found on 2 December
2026 while building the live demo; 3 sample faces (FFHQ, enlarged), ArcFace
cosine to the original / CLIP cosine:

| photo size | generator run at full size (what the demo did) | pattern made at 256 px and enlarged (the fix) |
|---|---|---|
| 256 px | 0.68 / 0.79 | same |
| 512 px | **0.97** / 0.91 | 0.75 / 0.85 |
| 768 px | **0.99** / 0.95 | 0.73-0.75 / 0.82-0.87 |
| 1080 px | **1.00** / 0.96 | 0.77 / 0.84 |

So until then the demo and API, whose default was 1080 px, gave essentially no
face protection. `cloak_image(target="identity")` fixes it and is now the
default; it survives JPEG q75 like before. It does not help against editors:
at 512 px it moves the SD encoder 0.88x as far as random noise of the same
budget, against 1.17x for `target="native"`. The two goals need different
cloaks. A small face in a large photo is protected less (0.84 against 0.92).
These are few, enlarged photos: a full-resolution evaluation is still to do.

### Maximum mode (per-photo optimisation, demo)

40 steps from the instant cloak, against ArcFace and CLIP (towards a decoy label
the visitor picks), same 8/255 budget; about 33 s on a 16-thread CPU. Five
sample faces at 768 px:

| | before | after | after JPEG q75 |
|---|---|---|---|
| ArcFace cosine | 1.00 | -0.21 to 0.07 | -0.15 to 0.15 |
| CLIP's label | man, woman, bride... | the chosen decoy, 5 of 5, >=99% | the chosen decoy, 5 of 5, >=99% |
| AdaFace (not optimised against) | 1.00 | 0.43 to 0.72 | - |

It fully fools the two models it optimises for, and carries over only in part:
AdaFace would still match. Not tested on closed models.

## 6. Held-out models and purification

Models never trained against, next to the three that were. Every model passed a
sanity check on clean faces first (face: mirror vs other people; CLIP: blurred
copy). Share of the effect relative to the trained-on model of the same family
(1.0 = as strong):

| model | none | JPEG q75 | messaging app | JPEG q30 | blur | noisy upscaling |
|---|---|---|---|---|---|---|
| AdaFace IR-101 (other loss and data) | 0.90 | 0.91 | 0.92 | 0.89 | 1.01 | 0.98 |
| CosFace ConvNeXt (other loss, data, architecture) | 0.73 | 0.75 | 0.73 | 0.81 | 0.66 | 0.96 |
| OpenAI CLIP ViT-L/14 | 1.17 | 1.38 | 0.70 | 0.91 | 0.77 | 1.06 |
| OpenAI CLIP ViT-B/32 | 0.62 | 0.81 | 0.74 | 0.99 | 0.42 | 0.64 |
| SigLIP B/16 | 0.39 | 0.64 | 0.63 | 0.41 | 0.48 | 0.54 |
| SDXL VAE | −0.10 | −0.01 | 0.11 | 0.14 | 0.14 | 0.16 |

Absolute values after JPEG q75 (clean → cloaked): AdaFace 0.991 → 0.713,
CosFace 0.995 → 0.767, ViT-L/14 0.943 → 0.831, ViT-B/32 0.962 → 0.895,
SigLIP 0.917 → 0.865, SDXL VAE 0.993 → 0.994.

**Purification.** How much of each trained-on model's effect (clean − cloaked)
survives, relative to no processing:

| | none | JPEG q30 | blur (σ 1.5) | noisy upscaling* |
|---|---|---|---|---|
| ArcFace | 0.315 | 0.256 (81%) | 0.265 (84%) | 0.162 (51%) |
| CLIP ViT-B/16 | 0.178 | 0.059 (33%) | 0.057 (32%) | 0.041 (23%) |
| SD1.5 VAE | 0.187 | 0.094 (50%) | 0.085 (45%) | 0.046 (25%) |

\* Gaussian noise σ 0.05, the SD ×4 upscaler (25 steps), resized back; 48
images; clean and cloaked get identical noise.

Reading: identity protection transfers across face models and is the most
robust part. Image-understanding effects transfer but are small. Editing
protection does not reach SDXL's encoder, so SDXL-based editors (and likely
SD3 / FLUX) are not covered. Strong purification removes most of the effect,
as Hönig et al. (2025) found for perturbation-based protections in general.

## 7. Limitations and what is not done

- **Editing protection is SD 1.x-specific** and was measured on 16 images.
- **Identity protection is partial**: similarity drops to ~0.7, not below
  typical match thresholds; PGD reaches ~0 but takes 25 s per image.
- **Not invisible**: subtle texture on skin; no human study yet.
- **Not evaluated**: SSIM; the human perceptibility study; captioning with a
  VLM (e.g. BLIP-2); editing with SDXL / FLUX pipelines; diffusion-based
  purification beyond noisy upscaling (e.g. DiffPure); real WhatsApp /
  Instagram round trips (the platform settings are simulated); photos of
  consenting South Asian participants (the proposal's local-relevance goal).
- **Training resolution** is 256 px; the proposal's optional 512 px
  fine-tuning was not done.

## 8. Reproduce

| step | notebook | output |
|---|---|---|
| data | `colab/01_data.ipynb` | `soteria/data/prepared.tar` |
| surrogate check, PGD gate, ablation, first edit check | `colab/02_pgd.ipynb`, `colab/02b_edit_check.ipynb` | `soteria/pgd/`, `soteria/edit_check/` |
| training | `colab/03_train.ipynb` | `soteria/runs/base_256/` |
| main evaluation, edit check | `colab/04_eval.ipynb` | `soteria/eval/base_256/` |
| held-out models, purification | `colab/05_heldout.ipynb` | `soteria/eval/base_256/heldout/` |
| demo and API | `demo/app.py` | see `demo/README.md` |

Each Kaggle version's first log line names the code commit it ran.
