#!/usr/bin/env python3
"""S16a -- axial full-CT slices of a small train-split sample, for continued SSL of MedDINOv3.

S16 asks whether a short in-domain self-supervised run on NLST improves MedDINOv3's
frozen features (docs/pipeline.md section 15). Reading CTs on the fly is too slow for
the GPU (~4 s per CT per worker), so this CPU job writes the training slices once:

  patients  --n-patients random train-split patients (seed --seed). Only images are
            used, never outcomes, and never val/test patients.
  volume    exactly the S8-full input (s8_embed_fullct.FullCT): fixed 400 x 320 x 320 mm
            box centred on the lungs, native 1 x 1 x 2 mm grid, outside the body -1000 HU,
            radiological view (rows anterior -> posterior, cols patient right -> left).
  slices    --slices-per-patient axial slices per patient, one at a random height inside
            each of that many equal bands of the lung's axial extent (slices with
            >= 2 % lung), so apex to base are all covered.
  stored    <out>/slices.npy   (M, 320, 400) int16 HU
            <out>/lung16.npy   (M, 20, 25) bool, >= 50 % lung per 16-px patch (as patch_lung)
            <out>/index.csv    slice -> pid, z (slice index in the box), lung fraction,
                               lung bounding box in px (y0, y1, x0, x1)
            <out>/slices.npy.json  provenance sidecar (lungcancer/store.py)
  Write-once: an existing <out> stops the job.

Usage (CPU job; ~10 min with 16 workers for 1,000 patients, ~8 GB):
    sbatch slurm/submit_s16_slices.sh --n-patients 1000 --out runs/s16_slices_n1000
    env/.venv/bin/python -m lungcancer.foundation.s16_ssl_slices --n-patients 4 --out <scratch>/sl   # smoke
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lungcancer.nlst import COHORT_CSV
from lungcancer.foundation.s8_embed_fullct import FullCT, grid_shape, load_cohort, to_slices
from lungcancer.store import register

PATCH = 16
MIN_LUNG_FRAC = 0.02


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="new directory (write-once)")
    ap.add_argument("--n-patients", type=int, default=1000)
    ap.add_argument("--slices-per-patient", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1)
    a = ap.parse_args()
    # the S8-full grid, fixed: S16 trains at the scale the features are embedded at
    a.pixel_mm, a.slice_mm, a.box_mm, a.upsample = 1.0, 2.0, (400.0, 320.0, 320.0), 1
    return a


def pick_slices(lung_frac: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """One random slice in each of k equal bands of the lung's axial extent."""
    z = np.nonzero(lung_frac >= MIN_LUNG_FRAC)[0]
    if len(z) == 0:
        return z
    if len(z) <= k:
        return z
    edges = np.linspace(0, len(z), k + 1).astype(int)
    return np.array([z[rng.integers(lo, hi)] for lo, hi in zip(edges[:-1], edges[1:])])


def main() -> None:
    a = parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; outputs are write-once -- choose a new --out")
    cohort = load_cohort(a)
    train = cohort[cohort["split"] == "train"]
    pick = np.sort(np.random.default_rng(a.seed).choice(len(train), size=min(a.n_patients, len(train)),
                                                        replace=False))
    sample = train.iloc[pick].reset_index(drop=True)
    shape = grid_shape(a)                                  # (400, 320, 160) = X, Y, Z
    H, W = int(shape[1]), int(shape[0])
    k = a.slices_per_patient
    print(f"{len(sample)} of {len(train)} train patients, {k} slices each, slices {H} x {W} px at 1 mm; "
          f"{a.workers} workers", flush=True)

    out.mkdir(parents=True)
    n_max = len(sample) * k
    slices = np.lib.format.open_memmap(out / "slices.npy.tmp", mode="w+", dtype=np.int16, shape=(n_max, H, W))
    lung16 = np.zeros((n_max, H // PATCH, W // PATCH), bool)
    rows = []
    ds = FullCT(sample["pid"].tolist(), sample["row"].to_numpy(),
                sample[["centre_x", "centre_y", "centre_z"]].to_numpy(float), a)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=max(a.workers, 0))
    rng = np.random.default_rng(a.seed + 1)
    m, t0 = 0, time.time()
    for done, (i, hu, body, lung, _) in enumerate(dl):
        hu, lung = to_slices(hu).numpy(), to_slices(lung).numpy()            # (Z, Y, X)
        frac = lung.reshape(len(lung), -1).mean(1)
        zs = pick_slices(frac, k, rng)
        if len(zs) == 0:
            print(f"  {sample['pid'][i]}: no lung slice, skipped", flush=True)
            continue
        lp = F.avg_pool2d(torch.from_numpy(lung[zs]).float().unsqueeze(1), PATCH).squeeze(1) >= 0.5
        for j, z in enumerate(zs):
            ys, xs = np.nonzero(lung[z])
            slices[m] = hu[z].astype(np.int16)
            lung16[m] = lp[j].numpy()
            rows.append(dict(pid=sample["pid"][i], z=int(z), lung_frac=float(frac[z]),
                             y0=int(ys.min()), y1=int(ys.max()) + 1, x0=int(xs.min()), x1=int(xs.max()) + 1))
            m += 1
        if done % 100 == 0 or done == len(sample) - 1:
            print(f"{done + 1}/{len(sample)}  {time.time() - t0:.0f} s  {m} slices", flush=True)
    slices.flush()
    del slices
    if m < n_max:                                            # patients with < k lung slices: trim
        full = np.load(out / "slices.npy.tmp", mmap_mode="r")
        np.save(out / "slices.npy", full[:m])
        del full
        (out / "slices.npy.tmp").unlink()
    else:
        os.rename(out / "slices.npy.tmp", out / "slices.npy")
    np.save(out / "lung16.npy", lung16[:m])
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    register(out / "slices.npy", notes="S16a SSL training slices (train split only, no outcomes)",
             extra=dict(n_patients=int(len(sample)), slices_per_patient=k, seed=a.seed,
                        grid_mm=[a.pixel_mm, a.pixel_mm, a.slice_mm], box_mm=list(a.box_mm)))
    print(f"wrote {out}: {m} slices of {len(set(r['pid'] for r in rows))} patients, "
          f"{(m * H * W * 2) / 1e9:.1f} GB; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
