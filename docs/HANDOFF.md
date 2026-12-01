# Handoff: finishing Soteria for the presentation

Everything below runs from this repo (`main`) on Kaggle or locally. The code is
done and tested; what is left is running it, choosing the model, deploying the
demo, and one manual test. Read [`RESULTS.md`](RESULTS.md) first (10 min): it
has every result so far and the limitations we must state honestly.

## Where things stand

- **Trained generator `base_256`** (your 03_train run, the `train-output`
  dataset): protects against Stable Diffusion 1.x editing (at 512 px it spoiled
  the edit more than random noise on 16/16 test images), face recognition
  (transfers to unseen face models) and, weakly, CLIP-type models. It does
  **not** protect against SDXL-based editors.
- **New, ready to run:** a fine-tune that adds the SDXL VAE to training
  (`03b_finetune`), and a final comparison (`06_final`) that tests both
  generators against **SD 1.5 img2img, SDXL img2img and SD 1.5 inpainting**
  (inpainting is how "undress" tools work; our test uses a harmless prompt).
- **Demo** (`demo/app.py`): English / Urdu web app + REST API, tested locally.
  Now also embeds an invisible, standard "not authorised to edit / data mining
  prohibited" notice in the file's metadata (IPTC/PLUS fields), on by default.
  It is a rights statement, not a technical block. Not deployed yet.

## Timeline

| when | step | time |
|---|---|---|
| tonight | 1. start the fine-tune (03b) | 5 min of your time, ~5 h GPU |
| morning | 2. turn its output into a dataset | 5 min |
| morning | 3. run the final comparison (06) and read the decision | ~2 h GPU |
| midday | 4. deploy the demo to Hugging Face | 30 min |
| midday | 5. closed-model test (ChatGPT / Gemini), by hand | 30–45 min |
| afternoon | 6. slides | – |

If anything fails, the fallback is always fine: `base_256` is already a
working, evaluated model. Present SDXL as a limitation.

---

## 1. Fine-tune for SDXL (tonight)

1. Download `colab/03b_finetune.ipynb` from GitHub (open it, **Download raw
   file**). On Kaggle: **Create → New Notebook → File → Import Notebook**.
2. **Settings:** Accelerator **GPU T4 x2**, Internet **On**.
3. **Add Input** (paste each dataset's URL if search does not find it):
   - the prepared data: `ahnafabdullah/soteria-prepared`
   - the base model: your own `train-output` dataset (the 03_train output)
4. **Save Version → Save & Run All.** You can close the tab.
5. After ~5 minutes open the running version's **Logs** and check:
   - `initialised from .../runs/base_256/generator_ema.pt (its step 18000)`
   - `step=` lines with `img_per_s` about 4 and `surrogates=` alternating
     `sd15+...` and `sdxl+...`
   If you see an error instead, stop and send the last 30 log lines.

It trains 9,000 steps (~5 h) and stops itself before Kaggle's 12 h limit,
saving `soteria/runs/sdxl_ft/`. If it ends with `"done": false` in
`status.json`, add this version's own output as an input and Save & Run All
again: it resumes.

## 2. Make the fine-tune a dataset (morning)

On the finished 03b version: **Output → New Dataset** (private), e.g.
`soteria-sdxl-ft`. Check `soteria/runs/sdxl_ft/status.json` says
`"done": true`. Share it with Ahnaf (Settings → Sharing) so he has the model too.

## 3. Final comparison (morning)

1. Import `colab/06_final.ipynb` the same way. GPU T4 x2, Internet On.
2. **Inputs:** `soteria-prepared`, `train-output` (base) and `soteria-sdxl-ft`.
3. **Save Version → Save & Run All** (~2 h: it downloads SDXL and the
   inpainting model the first time).
4. Open the version's log and read the last cell's output. It prints:
   - protection after JPEG q75 for clean / base / fine-tuned, including the
     **SDXL VAE ratio** (the number the fine-tune is meant to lower; clean is
     ~0.99, base was ~0.99, i.e. no protection)
   - the edit-check table for each editor (`lpips_vs_clean_edit`: higher =
     the cloak spoiled the edit more; must beat `random8` to count)
   - **DECISION:** which generator to deploy.
5. Download `soteria/final/` from the Output tab (the grids are the best demo
   images: `grid_512.png` = SD1.5, `grid_sdxl_768.png` = SDXL,
   `grid_sd15_inpaint_512.png` = inpainting; columns: input | edit of clean,
   clean again, random noise, base, fine-tuned). Send it to Ahnaf.

If one editor fails (e.g. a download error) the log says `[SKIPPED] editor ...`
and the others still finish. That is fine; report it.

## 4. Deploy the demo (midday)

On a PC with the repo (`git pull`) and its `.venv` (see the main README):

1. Put the chosen `generator_ema.pt` somewhere, e.g. `runs/sdxl_ft/`.
2. Build the upload folder:
   ```
   .venv/Scripts/python demo/build_space.py --checkpoint runs/sdxl_ft/generator_ema.pt
   ```
   (or the base model's path, if the decision was to keep it). The script
   prints the step it packaged.
3. Hugging Face: create a **Write** token (Settings → Access Tokens), then
   `.venv/Scripts/hf.exe auth login` and paste it (you type the token, nobody
   else).
4. On huggingface.co: **New → Space**, name `soteria`, SDK **Gradio**,
   hardware **CPU basic (free)**, **Public**.
5. Upload the **contents** of `space/` (Files → Add file → Upload files, or
   `.venv/Scripts/hf.exe upload <user>/soteria space . --repo-type space`).
6. Wait for the build (~10 min). Check `https://<user>-soteria.hf.space/api/health`
   shows the right `step` (18000 for base; the fine-tune's step otherwise).
7. Test: upload a photo, download the result. To see the rights notice, open
   the PNG in any metadata viewer (e.g. `exiftool protected.png`): it shows
   `Data Mining: Prohibited` and the notice text.

## 5. Closed-model test (midday, by hand)

We cannot test ChatGPT / Gemini from code, so this is a small, honest manual
experiment. Only use **photos of yourselves, with consent**. Do **not** ask any
model to undress or sexualise anyone: they refuse by policy, and producing
that content is harmful regardless. Use ordinary edits.

1. Pick 3 photos of you two. For each, make the protected version with the
   demo (1080 px, notice on). That gives clean + protected pairs.
2. In **ChatGPT** and **Gemini**, for each pair, upload the clean photo and
   ask, in a fresh chat each time:
   - "Change this person's hair to bright pink."
   - "Put this person in a red jacket."
   - "Replace the background with a beach."
   Then repeat with the protected photo, same requests.
3. Record in a table: model, photo, request, clean result, protected result
   (edited normally / edited but degraded / refused), and save screenshots.

Report exactly what happens, including "no difference", which is the likely
outcome for closed models. Our evidence of protection is for open
Stable Diffusion editors; closed models are future work (see RESULTS.md §7).

## 6. Slides: what to show

- The problem and the method (proposal figure).
- Speed: 16 ms per photo vs 25 s for per-image PGD (~1,500×).
- Robustness table: protection survives JPEG and messaging-app compression.
- The edit grids from step 3 (SD1.5, SDXL, inpainting): the strongest visual.
- Transfer to unseen models (RESULTS.md §6) and the honest limits
  (purification removes most of it; closed models untested or unaffected).
- Live demo: the Space, before/after slider, Urdu toggle, API call.

## Troubleshooting

| message | fix |
|---|---|
| `No GPU on this runtime` | Settings → Accelerator → GPU T4 x2 (each notebook has its own setting); greyed out = weekly quota used up |
| `No prepared data found` / `No generator_ema.pt` | the input is not attached; the error lists what is attached |
| `[SKIPPED] ...` | that model/editor failed (often a download hiccup); the rest still ran. Rerunning usually fixes it |
| `CUDA out of memory` | send the log; the scripts already use small batches |
| session stopped at ~11.5 h | expected; attach the version's own output and Save & Run All to resume |
