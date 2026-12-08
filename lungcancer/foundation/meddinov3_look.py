#!/usr/bin/env python3
"""First look at MedDINOv3 on NLST: token PCA maps beside Meta's DINOv3, per axial slice.

A qualitative check before any GPU run. Does the CT-pretrained ViT-B/16 make
sense of NLST chest CT, and does it separate lung structures? For a few
train-split patients (never test), the S8-full input is built: the 400 x 320 x 320 mm
box around the lungs, 1 x 1 x 2 mm, outside the body set to -1000 HU. Three
axial slices are taken at 25 / 50 / 75 % of the lung's S-I extent. Each slice
goes through:
  DINOv3-L 1 mm      Meta ViT-L/16, lung window (the S8-full/S10 input), 16 mm tokens
  MedDINOv3 1 mm     ViT-B/16, MedDINOv3 normalisation (HU clamp [-1000, 1000],
                     z-score 65.1 / 178.0), 16 mm tokens
  MedDINOv3 0.5 mm   the same slice upsampled 2x (bilinear), 8 mm tokens; MedDINOv3
                     was adapted to 512-896 px slices (~0.45 mm pixels)
A 3-component PCA is fitted to the body tokens of each patient's 3 slices, per model,
and shown as RGB. The lung outline (S2 mask) is drawn on top. CPU seconds per slice
are printed for planning the GPU run.

Usage:
    env/.venv/bin/python -m lungcancer.foundation.meddinov3_look                    # 3 random train patients
    env/.venv/bin/python -m lungcancer.foundation.meddinov3_look --pids 100002,100004
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lungcancer.foundation.convert_meddinov3 import ct_normalise
from lungcancer.nlst import COHORT_CSV, FIGS
from lungcancer.foundation.s8_embed_dinov3 import PATCH, forward_layers
from lungcancer.foundation.s8_embed_fullct import FullCT, load_cohort, to_slices, window_images

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", default="")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--meta-dir", default=str(ROOT / "models" / "dinov3-vitl16-pretrain-lvd1689m"))
    ap.add_argument("--med-dir", default=str(ROOT / "models" / "meddinov3-vitb16-ct3m"))
    ap.add_argument("--out", default=str(FIGS / "meddinov3_pca.png"))
    a = ap.parse_args()
    a.pixel_mm, a.slice_mm, a.box_mm = 1.0, 2.0, (400.0, 320.0, 320.0)   # the S8-full / S10 grid
    a.cohort = str(COHORT_CSV)
    return a


@torch.no_grad()
def tokens(model, x: torch.Tensor) -> np.ndarray:
    """(S, 3, H, W) -> (S, H/16, W/16, D) last-layer normed patch tokens."""
    n_reg = model.config.num_register_tokens
    h = forward_layers(model, x, n_last=1)[-1][:, 1 + n_reg:]
    return h.reshape(x.shape[0], x.shape[2] // PATCH, x.shape[3] // PATCH, -1).numpy()


def pca_rgb(tok: np.ndarray, body: np.ndarray) -> np.ndarray:
    """PCA(3) fitted on body tokens, applied to all, robustly scaled to [0, 1]."""
    X = tok.reshape(-1, tok.shape[-1])
    m = body.reshape(-1)
    mu = X[m].mean(0)
    _, _, vt = np.linalg.svd(X[m] - mu, full_matrices=False)
    p = (X - mu) @ vt[:3].T
    lo, hi = np.percentile(p[m], 1, axis=0), np.percentile(p[m], 99, axis=0)
    rgb = np.clip((p - lo) / (hi - lo), 0, 1)
    rgb[~m] = 0
    return rgb.reshape(*tok.shape[:-1], 3)


def main() -> None:
    a = parse_args()
    from transformers import DINOv3ViTModel
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cohort = load_cohort(a)
    if a.pids:
        cohort = cohort[cohort["pid"].isin(a.pids.split(","))]
    else:
        cohort = cohort[cohort["split"] == "train"].sample(a.n, random_state=a.seed)
    ds = FullCT(cohort["pid"].tolist(), cohort["row"].to_numpy(),
                cohort[["centre_x", "centre_y", "centre_z"]].to_numpy(float), a)
    models = {"DINOv3-L 1 mm (lung window)": DINOv3ViTModel.from_pretrained(a.meta_dir).eval(),
              "MedDINOv3-B 1 mm": DINOv3ViTModel.from_pretrained(a.med_dir).eval()}
    models["MedDINOv3-B 0.5 mm (2x)"] = models["MedDINOv3-B 1 mm"]
    cols = ["CT (lung window)"] + list(models)
    fig, axes = plt.subplots(3 * len(ds), len(cols), figsize=(4.2 * len(cols), 3.5 * 3 * len(ds)))
    for i in range(len(ds)):
        _, hu, body, lung, _ = ds[i]
        hu, body, lung = to_slices(hu.float()), to_slices(body).float(), to_slices(lung).float()
        zs = torch.nonzero(lung.flatten(1).sum(1) > 0).squeeze(1)
        pick = zs[(np.array([0.25, 0.5, 0.75]) * (len(zs) - 1)).round().astype(int)]
        h, b, l = hu[pick], body[pick], lung[pick]
        inputs = {cols[1]: window_images(h, "lung"), cols[2]: ct_normalise(h)}
        up = F.interpolate(h[:, None], scale_factor=2, mode="bilinear", align_corners=False)[:, 0]
        inputs[cols[3]] = ct_normalise(up)
        maps = {}
        for name, model in models.items():
            t = time.time()
            tok = tokens(model, inputs[name])
            sec = (time.time() - t) / len(pick)
            bm = F.interpolate(b[:, None], scale_factor=2, mode="nearest") if "0.5" in name else b[:, None]
            bp = F.avg_pool2d(bm, PATCH)[:, 0].numpy() >= 0.5
            maps[name] = pca_rgb(tok, bp)
            print(f"{cohort['pid'].iloc[i]} {name}: {tok.shape[1]}x{tok.shape[2]} tokens, "
                  f"{sec:.2f} s/slice on CPU", flush=True)
        for r in range(3):
            ax = axes[3 * i + r]
            ax[0].imshow(h[r].numpy(), cmap="gray", vmin=-1350, vmax=150)
            ax[0].set_ylabel(f"pid {cohort['pid'].iloc[i]}\nslice {int(pick[r])}")
            for c, name in enumerate(models, start=1):
                ax[c].imshow(maps[name][r], interpolation="nearest",
                             extent=(0, h.shape[2], h.shape[1], 0))
            for c in range(len(cols)):
                ax[c].contour(l[r].numpy(), levels=[0.5], colors="w", linewidths=0.6)
                ax[c].set_xticks([]), ax[c].set_yticks([])
                if 3 * i + r == 0:
                    ax[c].set_title(cols[c])
    fig.suptitle("Token PCA (3 components -> RGB, fitted per patient and model on body tokens); "
                 "white = S2 lung mask", y=0.995)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=80)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
