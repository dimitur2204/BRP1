#!/usr/bin/env python3
"""Do the frozen tokens see NLST anatomy beyond their position? Leave-one-patient-out probes.

The PCA look (meddinov3_look.py) suggested that MedDINOv3's leading token components
mostly follow position in the slice. PCA shows only the largest variance, so this
script measures directly what a linear readout can get from each token:

  anatomy   token -> TotalSegmentator class (lung, heart, great vessels, bone,
            airway/oesophagus, upper abdomen, other body); tokens whose majority class
            covers < 50 % of the token are left out. Multinomial logistic regression,
            balanced accuracy.
  content   lung tokens (>= 50 % lobe voxels) -> mean HU and the share of voxels above
            -500 HU (vessels, nodules, scars). Ridge regression, R^2 inside the held-out
            patient.
  position  the same readouts from the token's position alone (row, column, slice
            height; cubic polynomial). A model is only useful beyond position if it
            clearly beats this.

Input: the S8-full box (400 x 320 x 320 mm, 1 x 1 x 2 mm, outside the body -1000 HU),
--slices axial slices evenly spaced over each patient's lungs, --n train-split
patients (never val or test). Each patient is held out once (patient-level folds).

Usage:
    env/.venv/bin/python -m lungcancer.foundation.meddinov3_token_probe           # 5 patients x 6 slices, ~25 min CPU
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from lungcancer.foundation.convert_meddinov3 import ct_normalise
from lungcancer.nlst import COHORT_CSV, FIGS, SEG_DIR
from lungcancer.foundation.s8_embed_dinov3 import PATCH, forward_layers
from lungcancer.foundation.s8_embed_fullct import FullCT, load_cohort, resample_box, to_slices, window_images

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {"lung": range(10, 15), "heart": [51], "vessels": range(52, 69),
          "bone": list(range(25, 51)) + list(range(69, 79)) + list(range(92, 118)),
          "airway_oesoph": [15, 16], "abdomen": range(1, 10)}       # other in-body voxels: "other"
NAMES = list(GROUPS) + ["other"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--slices", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--meta-dir", default=str(ROOT / "models" / "dinov3-vitl16-pretrain-lvd1689m"))
    ap.add_argument("--med-dir", default=str(ROOT / "models" / "meddinov3-vitb16-ct3m"))
    ap.add_argument("--out", default=str(FIGS / "meddinov3_token_probe.json"))
    a = ap.parse_args()
    a.pixel_mm, a.slice_mm, a.box_mm, a.cohort = 1.0, 2.0, (400.0, 320.0, 320.0), str(COHORT_CSV)
    return a


def group_map(seg: np.ndarray, body: np.ndarray) -> np.ndarray:
    """TotalSegmentator labels -> group index (0..6), -1 outside the body."""
    lut = np.full(256, len(GROUPS), np.int64)                  # default: other
    for g, labs in enumerate(GROUPS.values()):
        lut[list(labs)] = g
    out = lut[seg.clip(0, 255)]
    out[~body] = -1
    return out


def token_targets(grp: torch.Tensor, hu: torch.Tensor, lung: torch.Tensor, k: int) -> dict:
    """Per k x k-pixel token: group fractions, mean HU and share > -500 HU of lung voxels."""
    oh = torch.stack([(grp == g).float() for g in range(len(NAMES))], 1)          # (S, G, H, W)
    frac = F.avg_pool2d(oh, k)                                                      # (S, G, h, w)
    lf = F.avg_pool2d(lung[:, None], k)[:, 0]
    hu_l = F.avg_pool2d((hu * lung)[:, None], k)[:, 0] / lf.clamp_min(1e-6)
    dense = F.avg_pool2d(((hu > -500) & (lung > 0)).float()[:, None], k)[:, 0] / lf.clamp_min(1e-6)
    S, _, h, w = frac.shape
    z = torch.linspace(0, 1, S)[:, None, None].expand(S, h, w)
    r = torch.linspace(0, 1, h)[None, :, None].expand(S, h, w)
    c = torch.linspace(0, 1, w)[None, None, :].expand(S, h, w)
    best, cls = frac.max(1)
    return dict(cls=torch.where(best >= 0.5, cls, torch.full_like(cls, -1)).flatten().numpy(),
                lung=(frac[:, 0] >= 0.5).flatten().numpy(), hu=hu_l.flatten().numpy(),
                dense=dense.flatten().numpy(), pos=torch.stack([r, c, z], -1).reshape(-1, 3).numpy())


@torch.no_grad()
def tokens(model, x: torch.Tensor) -> np.ndarray:
    n_reg = model.config.num_register_tokens
    outs = []
    for i in range(0, len(x), 4):
        outs.append(forward_layers(model, x[i:i + 4], n_last=1)[-1][:, 1 + n_reg:].float())
    h = torch.cat(outs)
    return h.reshape(-1, h.shape[-1]).numpy()


def probe(X: np.ndarray, data: list, kind: str) -> dict:
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import balanced_accuracy_score, r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    pid = np.concatenate([np.full(len(d["cls"]), i) for i, d in enumerate(data)])
    y_cls = np.concatenate([d["cls"] for d in data])
    lung = np.concatenate([d["lung"] for d in data])
    if kind == "position":
        X = PolynomialFeatures(3).fit_transform(np.concatenate([d["pos"] for d in data]))
    res = {"bal_acc": [], "r2_hu": [], "r2_dense": []}
    for k in range(len(data)):
        tr, te = pid != k, pid == k
        m = tr & (y_cls >= 0)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        clf.fit(X[m], y_cls[m])
        mt = te & (y_cls >= 0)
        res["bal_acc"].append(balanced_accuracy_score(y_cls[mt], clf.predict(X[mt])))
        for t in ("hu", "dense"):
            y = np.concatenate([d[t] for d in data])
            reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13)))
            reg.fit(X[tr & lung], y[tr & lung])
            res[f"r2_{t}"].append(r2_score(y[te & lung], reg.predict(X[te & lung])))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}


def main() -> None:
    a = parse_args()
    from transformers import DINOv3ViTModel
    cohort = load_cohort(a)
    cohort = cohort[cohort["split"] == "train"].sample(a.n, random_state=a.seed)
    ds = FullCT(cohort["pid"].tolist(), cohort["row"].to_numpy(),
                cohort[["centre_x", "centre_y", "centre_z"]].to_numpy(float), a)
    meta = DINOv3ViTModel.from_pretrained(a.meta_dir).eval()
    med = DINOv3ViTModel.from_pretrained(a.med_dir).eval()
    runs = {"DINOv3-L 1 mm lung window": (meta, 1, "lung"), "MedDINOv3-B 1 mm": (med, 1, "med"),
            "MedDINOv3-B 0.5 mm": (med, 2, "med")}
    feats = {r: [] for r in runs}
    data = {r: [] for r in runs}
    secs = {r: 0.0 for r in runs}
    for i in range(len(ds)):
        pid = cohort["pid"].iloc[i]
        _, hu, body, lung, _ = ds[i]
        img = nib.as_closest_canonical(nib.load(SEG_DIR / f"{pid}_yr0" / "seg.nii.gz"))
        seg = np.asanyarray(img.dataobj).astype(np.int16)
        vox = np.array(img.header.get_zooms()[:3], dtype=np.float64)
        seg, _ = resample_box(seg, vox, ds.centres[i], ds.spacing, ds.shape)   # 1 mm: a plain crop
        grp = group_map(np.where(seg < 0, 0, seg), body.numpy())
        hu, lung = to_slices(hu.float()), to_slices(lung).float()
        grp = to_slices(torch.from_numpy(grp))
        zs = torch.nonzero(lung.flatten(1).sum(1) > 0).squeeze(1)
        pick = zs[(np.linspace(0.1, 0.9, a.slices) * (len(zs) - 1)).round().astype(int)]
        h, g, l = hu[pick], grp[pick], lung[pick]
        for r, (model, up, norm) in runs.items():
            x = window_images(h, "lung") if norm == "lung" else ct_normalise(h)
            if up > 1:
                x = F.interpolate(x, scale_factor=up, mode="bilinear", align_corners=False)
            t = time.time()
            feats[r].append(tokens(model, x))
            secs[r] += time.time() - t
            data[r].append(token_targets(g, h, l, PATCH // up))
        print(f"{pid}: done ({i + 1}/{len(ds)})", flush=True)
    out = {"patients": cohort["pid"].tolist(), "slices_per_patient": a.slices, "groups": NAMES}
    for r in runs:
        X = np.concatenate(feats[r])
        d = data[r]
        counts = np.bincount(np.concatenate([x["cls"] for x in d]) + 1, minlength=len(NAMES) + 1)
        out[r] = {"tokens": int(len(X)), "class_counts(mixed,...)": counts.tolist(),
                  "cpu_s_per_slice": secs[r] / (a.n * a.slices),
                  "features": probe(X, d, "features"), "position_only": probe(X, d, "position")}
        f, p = out[r]["features"], out[r]["position_only"]
        print(f"{r:28s} anatomy bal.acc {f['bal_acc'][0]:.3f} (position {p['bal_acc'][0]:.3f}) | "
              f"lung mean HU R2 {f['r2_hu'][0]:.3f} ({p['r2_hu'][0]:.3f}) | "
              f">-500 HU share R2 {f['r2_dense'][0]:.3f} ({p['r2_dense'][0]:.3f})", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
