"""Cut an edit-check grid (soteria.eval.edit) into the tiles the demo's gallery shows.

    python demo/make_gallery.py --grid <eval>/edit_check/grid_512.png \
        --columns clean clean_again random8 pgd8 rebalanced generator \
        --protected generator --key sd15 --title "Stable Diffusion 1.5 · image-to-image"

Every row of the grid is kept, in order: the gallery must not cherry-pick.
Per-image scores are read from metrics.csv next to the grid. Run it once per
editor; each run replaces only its own key in gallery/gallery.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent / "gallery"
TILE, PAD = 256, 2               # torchvision.save_image(padding=2) over 256 px tiles


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--columns", nargs="+", required=True, help="the grid's edit columns, after the input column")
    ap.add_argument("--protected", required=True, help="the column that is our cloak")
    ap.add_argument("--key", required=True, help="editor key, e.g. sd15, sdxl, sd15_inpaint")
    ap.add_argument("--title", required=True)
    ap.add_argument("--size", type=int, default=512, help="edit size, to pick the metrics rows")
    ap.add_argument("--quality", type=int, default=86)
    args = ap.parse_args(argv)

    grid = Image.open(args.grid).convert("RGB")
    cols = ["input", *args.columns]
    step = TILE + PAD
    n_cols, n_rows = (grid.width - PAD) // step, (grid.height - PAD) // step
    if n_cols != len(cols):
        raise SystemExit(f"{args.grid} has {n_cols} columns, expected {len(cols)}: {cols}")

    m = pd.read_csv(args.grid.with_name("metrics.csv"))
    m = m[m["size"] == args.size]
    if "editor" in m:
        m = m[m.editor == args.key]
    order = list(dict.fromkeys(m["index"]))          # rows of the grid, in run order
    if len(order) != n_rows:
        raise SystemExit(f"{n_rows} grid rows but {len(order)} images in metrics.csv")
    lp = m.pivot_table(index="index", columns="method", values="lpips_vs_clean_edit")

    OUT.mkdir(exist_ok=True)
    shown = {"input": "input", "clean": "unprotected", "random8": "noise", args.protected: "protected"}
    items = []
    for r, idx in enumerate(order):
        files = {}
        for c, name in enumerate(cols):
            if name in shown:
                fn = f"{args.key}_{r:02d}_{shown[name]}.jpg"
                x, y = PAD + c * step, PAD + r * step
                grid.crop((x, y, x + TILE, y + TILE)).save(OUT / fn, quality=args.quality)
                files[shown[name]] = fn
        items.append({"files": files, "change_protected": round(float(lp.loc[idx, args.protected]), 3),
                      "change_noise": round(float(lp.loc[idx, "random8"]), 3)})
    index = OUT / "gallery.json"
    data = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    data[args.key] = {"title": args.title, "items": items}
    index.write_text(json.dumps(data, indent=1), encoding="utf-8")
    beat = sum(i["change_protected"] > i["change_noise"] for i in items)
    print(f"{args.key}: {len(items)} images -> {OUT}; cloak beats random noise on {beat}/{len(items)}")


if __name__ == "__main__":
    main()
