#!/usr/bin/env python3
"""S8-full -- frozen DINOv3 on every axial slice of the FULL baseline CT, pooled.

S8 (s8_embed_dinov3.py) read the lung-only S2 cache: 2.5 mm, everything outside
the dilated lung mask set to air. This script reads the original CT instead
(derived/ct_1x1x2mm, int16 HU, 1 x 1 x 2 mm) so DINOv3 also sees the heart,
mediastinum, chest wall, bone and upper abdomen. Same model, same cohort and
split, same axial slices and radiological view, same pooled-feature format, so
S7 and S5 run unchanged.

Input, per patient (cohort row -> data/cache/lungs_index.csv, which holds the
S2 lung-bounding-box centre in native voxels):
  box     fixed physical box --box-mm (default 400 L-R x 320 A-P x 320 S-I mm)
          centred on the lungs, as S2 but 40 mm wider so the chest wall fits.
          Outside the scanned volume = -1024 HU.
  grid    --pixel-mm in-plane, --slice-mm between axial slices.
            1 x 1 x 2 mm  native: a whole-voxel crop, no interpolation
                          (400 x 320 px = 25 x 20 = 500 patches, 160 slices)
            --upsample 2  the 1 mm slices upsampled 2x in-plane (bilinear) on the GPU:
                          0.5 mm pixels, 50 x 40 = 2,000 patches of 8 mm. Same sample
                          positions as --pixel-mm 0.5, without the CPU-side resampling
                          (~60 s/patient/worker at 0.5 mm)
            2.5 mm        trilinear, exactly as S2 (160 x 128 px = 80 patches,
                          128 slices); the resolution of the old S8 --scale 1
  body    per axial slice: HU > -500, opened by 3 mm (cuts the curved table
          top where it touches the back), largest connected region, grown back
          to the skin, holes filled (so lungs and airways are inside). Removes
          the table, clothing and outside air; outside the body -> -1000 HU.
  slices  axial slices with >= --min-body-frac body are embedded.
  window  --window lung  lung window [-1350, 150] HU in grey, uint8-quantised
                         exactly like the S2 cache, copied to 3 channels
                         (= the old S8 input, minus the lung mask)
          --window 3win  R lung [-1350, 150], G soft tissue [-160, 240]
                         (WL 40 / WW 400), B bone [-500, 1300] (WL 400 / WW 1800)
          then ImageNet mean/std (DINOv3's preprocessing).
          --window ct    MedDINOv3's own CT normalisation (convert_meddinov3.py):
                         HU clamped to [-1000, 1000], (HU - 65.1) / 178.0, grey x3;
                         use with --weights-dir models/meddinov3-vitb16-ct3m
                         (docs/pipeline.md section 14)
  lung    the dilated S2 lung mask, mapped from the 2.5 mm cache by nearest
          neighbour (same centre); used only for the patch_lung pooling.
Pooled features (layer-normed, last layer unless stated):
  cls         (N, 1024)  mean over slices of [CLS]
  patch       (N, 1024)  mean of patch tokens over all >= 50 %-body patches
  patch_lung  (N, 1024)  mean of patch tokens over >= 50 %-lung patches
                         (the old S8 "patch" region, but the model saw the
                         whole slice)
  last4       (N, 4096)  mean over slices of the [CLS] of the last 4 layers
  n_slices    (N,)       slices used per patient

The CTs are read and cropped by --workers CPU processes while the GPU runs the
model. The cohort can be split over a Slurm array (--n-shards, --shard; read
from SLURM_ARRAY_TASK_* when not given); --merge joins the shards, checks the result
and deletes them. Outputs are write-once with a provenance sidecar (lungcancer/store.py).

Usage:
    sbatch --array=0-5 slurm/submit_s8_fullct.sh --pixel-mm 1 --slice-mm 2 --window 3win \\
        --out data/embeddings/dinov3_fullct_3win_1mm.npz
    env/.venv/bin/python -m lungcancer.foundation.s8_embed_fullct --merge --n-shards 6 \\
        --out data/embeddings/dinov3_fullct_3win_1mm.npz
    env/.venv/bin/python -m lungcancer.foundation.s8_embed_fullct --qc --pids 100002,100004   # input figure
    env/.venv/bin/python -m lungcancer.foundation.s8_embed_fullct --limit 2 --device cpu --out <scratch>/x.npz  # smoke
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage

from lungcancer.nlst import AIR_HU, CACHE_INDEX, CACHE_NPY, COHORT_CSV, CT_DIR, DATA, FIGS, GRID, HU_HI, HU_LO, SPACING_MM
from lungcancer.foundation.s8_embed_dinov3 import IMAGENET_MEAN, IMAGENET_STD, PATCH, forward_layers, load_model
from lungcancer.foundation.convert_meddinov3 import ct_normalise
from lungcancer.store import save_npz, sidecar

EMB_DIR = DATA / "embeddings"
BODY_HU = -500.0
BODY_OPEN_MM = 3.0           # opening radius of the body mask (removes the table top)
OUTSIDE_HU = -1000.0           # air: outside the body after masking (lung window -> uint8 60, as S8)
WINDOWS = {"lung": [(HU_LO, HU_HI)],
           "3win": [(HU_LO, HU_HI), (-160.0, 240.0), (-500.0, 1300.0)],
           "ct": []}                  # MedDINOv3: HU clamp + z-score, no ImageNet stats


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=str(Path(__file__).resolve().parents[2] / "models"
                                                 / "dinov3-vitl16-pretrain-lvd1689m"))
    ap.add_argument("--random-init", action="store_true", help="ViT-L/16 with random weights (smoke test)")
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--out", default=str(EMB_DIR / "dinov3_fullct_3win_1mm.npz"))
    ap.add_argument("--pixel-mm", type=float, default=1.0)
    ap.add_argument("--slice-mm", type=float, default=2.0)
    ap.add_argument("--box-mm", type=float, nargs=3, default=(400.0, 320.0, 320.0), help="L-R A-P S-I")
    ap.add_argument("--window", choices=sorted(WINDOWS), default="3win")
    ap.add_argument("--upsample", type=int, default=1, choices=(1, 2, 4),
                    help="in-plane bilinear upsampling on the GPU (2 at --pixel-mm 1 -> 0.5 mm pixels)")
    ap.add_argument("--min-body-frac", type=float, default=0.05)
    ap.add_argument("--slices-per-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 2)
    ap.add_argument("--n-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--merge", action="store_true", help="join the --n-shards shard files into --out")
    ap.add_argument("--qc", action="store_true", help="input figure for --pids -> results/figs/s8_fullct_inputs.png")
    ap.add_argument("--pids", help="comma-separated pids (--qc, smoke tests)")
    ap.add_argument("--limit", type=int, default=0, help="first N cohort rows only (smoke test)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


# ── CPU side: CT -> HU box, body mask, lung mask ─────────────────────────────

def grid_shape(a) -> np.ndarray:
    spacing = np.array([a.pixel_mm, a.pixel_mm, a.slice_mm])
    shape = np.rint(np.array(a.box_mm) / spacing).astype(int)
    assert np.allclose(shape * spacing, a.box_mm), "box must be a whole number of voxels"
    assert shape[0] % PATCH == 0 and shape[1] % PATCH == 0, f"slice {shape[:2]} px must tile into {PATCH}-px patches"
    return shape


def resample_box(ct: np.ndarray, vox: np.ndarray, centre: np.ndarray, spacing: np.ndarray,
                 shape: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fixed physical box centred on `centre` (native voxels). Output voxel o samples native
    coordinate offset + o * step (as S2). When the output grid is the native grid (whole-voxel
    steps), the offset is rounded and the box is a plain crop in the CT's own dtype (int16);
    otherwise trilinear in float32, exactly as S2. Returns HU and the native coordinate of
    output voxel 0 (for mapping the lung mask)."""
    step = spacing / vox
    offset = centre - (shape - 1) / 2.0 * step
    if np.allclose(step, 1.0):
        offset = np.rint(offset)
        out = np.full(shape, AIR_HU, ct.dtype)
        lo = offset.astype(int)
        src = tuple(slice(max(l, 0), min(l + n, s)) for l, n, s in zip(lo, shape, ct.shape))
        dst = tuple(slice(sl.start - l, sl.stop - l) for sl, l in zip(src, lo))
        if all(sl.stop > sl.start for sl in src):
            out[dst] = ct[src]
        return out, offset
    hu = ndimage.affine_transform(ct.astype(np.float32), np.diag(step), offset=offset, output_shape=tuple(shape),
                                  order=1, mode="constant", cval=AIR_HU)
    return hu.astype(np.float32), offset


def body_mask(hu: np.ndarray, pixel_mm: float) -> np.ndarray:
    """Per axial slice: HU > -500, opened by ~3 mm (cuts thin bridges such as the curved
    table top touching the back), largest 2D component, grown back by the same amount
    within the threshold (restores the skin edge), holes filled (lungs, airways)."""
    r = max(1, int(round(BODY_OPEN_MM / pixel_mm)))
    st = ndimage.generate_binary_structure(2, 1)
    thr = hu > BODY_HU
    m = np.zeros_like(thr)
    for k in range(thr.shape[2]):
        s = thr[:, :, k]
        if not s.any():
            continue
        lab, n = ndimage.label(ndimage.binary_opening(s, st, iterations=r))
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        keep = ndimage.binary_dilation(lab == sizes.argmax(), st, iterations=r) & s
        m[:, :, k] = ndimage.binary_fill_holes(keep)
    return m


def lung_mask(cache_vol: np.ndarray, vox: np.ndarray, centre: np.ndarray, offset: np.ndarray,
              spacing: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """S2 dilated lung mask (cache > 0, 2.5 mm, centred on `centre`) on the output grid,
    nearest neighbour, per axis (both grids are axis-aligned RAS)."""
    idx = []
    for ax in range(3):
        native = offset[ax] + np.arange(shape[ax]) * spacing[ax] / vox[ax]        # native voxel coord
        mm_from_centre = (native - centre[ax]) * vox[ax]
        c = np.rint((GRID[ax] - 1) / 2.0 + mm_from_centre / SPACING_MM).astype(int)
        idx.append(c)
    valid = [(c >= 0) & (c < g) for c, g in zip(idx, GRID)]
    sub = cache_vol[np.ix_(*[np.clip(c, 0, g - 1) for c, g in zip(idx, GRID)])] > 0
    return sub & valid[0][:, None, None] & valid[1][None, :, None] & valid[2][None, None, :]


class FullCT(torch.utils.data.Dataset):
    """One item per patient: (i, HU (X, Y, Z) with outside-body = -1000, body, lung, seconds).
    HU is int16 on the native grid (a crop) and float32 when resampled (as S2)."""

    def __init__(self, pids, cache_rows, centres, a):
        self.pids, self.cache_rows, self.centres, self.a = pids, cache_rows, centres, a
        self.spacing = np.array([a.pixel_mm, a.pixel_mm, a.slice_mm])
        self.shape = grid_shape(a)
        self.cache = None

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, i):
        if self.cache is None:                       # opened per worker process
            self.cache = np.load(CACHE_NPY, mmap_mode="r")
        t = time.time()
        img = nib.as_closest_canonical(nib.load(CT_DIR / f"{self.pids[i]}_yr0.nii.gz"))
        ct = np.asanyarray(img.dataobj)                  # HU (int16; nibabel applies any scl_slope)
        vox = np.array(img.header.get_zooms()[:3], dtype=np.float64)
        hu, offset = resample_box(ct, vox, self.centres[i], self.spacing, self.shape)
        body = body_mask(hu, self.spacing[0])
        hu[~body] = OUTSIDE_HU
        lung = lung_mask(np.asarray(self.cache[self.cache_rows[i]]), vox, self.centres[i], offset,
                         self.spacing, self.shape) & body
        return (i, torch.from_numpy(hu), torch.from_numpy(body),
                torch.from_numpy(lung), time.time() - t)


# ── GPU side: slices -> DINOv3 -> pooled features ────────────────────────────

def window_images(hu: torch.Tensor, window: str) -> torch.Tensor:
    """(Z, Y, X) HU -> (Z, 3, Y, X) ImageNet-normalised images (MedDINOv3's own
    normalisation for --window ct)."""
    if window == "ct":
        return ct_normalise(hu)
    chans = []
    for lo, hi in WINDOWS[window]:
        v = ((hu - lo) / (hi - lo)).clamp(0.0, 1.0)
        if window == "lung":                         # the S2 uint8 encoding, then /255 as in S8
            v = (1.0 + torch.round(v * 254.0)) / 255.0
        chans.append(v)
    x = torch.stack(chans, 1)
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def to_slices(vol: torch.Tensor) -> torch.Tensor:
    """(X, Y, Z) -> (Z, Y, X) radiological view: rows anterior -> posterior, cols patient
    right -> left (as S8)."""
    return vol.permute(2, 1, 0).flip(1, 2)


@torch.no_grad()
def embed_patient(model, hu, body, lung, a, n_reg: int):
    hu, body, lung = to_slices(hu.float()), to_slices(body).float(), to_slices(lung).float()
    idx = torch.nonzero(body.flatten(1).mean(1) >= a.min_body_frac).squeeze(1)
    if len(idx) == 0:
        raise ValueError("no slice with enough body")
    imgs = window_images(hu[idx], a.window)
    kp = PATCH // a.upsample                     # a patch of the upsampled image = kp x kp input pixels
    body_p = (F.avg_pool2d(body[idx].unsqueeze(1), kp) >= 0.5).flatten(1).float()   # (S, P)
    lung_p = (F.avg_pool2d(lung[idx].unsqueeze(1), kp) >= 0.5).flatten(1).float()
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if imgs.is_cuda
           else torch.autocast("cpu", enabled=False))
    cls, last4 = [], []
    sums = {"body": 0.0, "lung": 0.0, "all": 0.0}
    cnts = {"body": 0.0, "lung": 0.0, "all": 0.0}
    for s in range(0, len(idx), a.slices_per_batch):
        b = slice(s, s + a.slices_per_batch)
        x = imgs[b]
        if a.upsample > 1:                     # same sample positions as resampling to pixel/upsample
            x = F.interpolate(x, scale_factor=a.upsample, mode="bilinear", align_corners=False)
        with amp:
            hs = forward_layers(model, x)                       # 4 x (S, 1 + n_reg + P, D), normed
        cls.append(hs[-1][:, 0].float())
        last4.append(torch.cat([h[:, 0].float() for h in hs], dim=1))
        tok = hs[-1][:, 1 + n_reg:].float()                     # (S, P, D), row-major patch grid
        for k, pm in (("body", body_p[b]), ("lung", lung_p[b]), ("all", torch.ones_like(body_p[b]))):
            sums[k] = sums[k] + (tok * pm.unsqueeze(2)).sum((0, 1))
            cnts[k] = cnts[k] + pm.sum()
    pool = {k: sums[k] / cnts[k] if float(cnts[k]) > 0 else None for k in sums}
    patch = pool["body"] if pool["body"] is not None else pool["all"]
    patch_lung = pool["lung"] if pool["lung"] is not None else patch
    return (torch.cat(cls).mean(0), patch, patch_lung, torch.cat(last4).mean(0), len(idx),
            int(cnts["lung"]))


def shard_path(out: str, shard: int, n_shards: int) -> Path:
    return Path(out).with_suffix(f".shard{shard:02d}of{n_shards:02d}.npz")


def load_cohort(a) -> pd.DataFrame:
    cohort = pd.read_csv(a.cohort, dtype={"pid": str})
    index = pd.read_csv(CACHE_INDEX, dtype={"pid": str})
    assert (index.loc[cohort["row"], "pid"].to_numpy() == cohort["pid"].to_numpy()).all(), \
        "cohort row -> lungs_index pid mismatch"
    return cohort.assign(**{c: index.loc[cohort["row"], c].to_numpy() for c in ("centre_x", "centre_y", "centre_z")})


def main_embed(a) -> None:
    cohort = load_cohort(a)
    if a.pids:
        cohort = cohort[cohort["pid"].isin(a.pids.split(","))]
    if a.limit:
        cohort = cohort.head(a.limit)
    part = np.array_split(np.arange(len(cohort)), a.n_shards)[a.shard]
    cohort = cohort.iloc[part]
    out = shard_path(a.out, a.shard, a.n_shards) if a.n_shards > 1 else Path(a.out)
    for p in (out, Path(a.out)):              # fail before the GPU hour, not after it
        if p.exists():
            raise SystemExit(f"{p} exists; outputs are write-once (lungcancer/store.py) -- choose a new --out")
    shape = grid_shape(a)
    device = torch.device(a.device)
    model = load_model(a, device)
    n_reg = model.config.num_register_tokens
    print(f"DINOv3 {'random-init' if a.random_init else a.weights_dir} on {device}; shard {a.shard + 1}/"
          f"{a.n_shards}: {len(cohort)} patients; grid {tuple(shape)} at {a.pixel_mm}x{a.pixel_mm}x"
          f"{a.slice_mm} mm, slices {shape[1]}x{shape[0]} px x{a.upsample} = "
          f"{(shape[0] * a.upsample // PATCH) * (shape[1] * a.upsample // PATCH)} "
          f"patches; window {a.window}; {a.workers} loader workers", flush=True)

    ds = FullCT(cohort["pid"].tolist(), cohort["row"].to_numpy(),
                cohort[["centre_x", "centre_y", "centre_z"]].to_numpy(float), a)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=max(a.workers, 0),
                                     prefetch_factor=4 if a.workers > 0 else None,
                                     persistent_workers=False)
    n, dim = len(cohort), model.config.hidden_size
    feats = {"cls": np.zeros((n, dim), np.float32), "patch": np.zeros((n, dim), np.float32),
             "patch_lung": np.zeros((n, dim), np.float32), "last4": np.zeros((n, 4 * dim), np.float32),
             "n_slices": np.zeros(n, np.int32), "n_lung_patches": np.zeros(n, np.int32)}
    t0, t_load, t_gpu, wait = time.time(), 0.0, 0.0, time.time()
    for done, (i, hu, body, lung, sec) in enumerate(dl):
        t_load += sec
        t = time.time()
        r = embed_patient(model, hu.to(device), body.to(device), lung.to(device), a, n_reg)
        for k, v in zip(("cls", "patch", "patch_lung", "last4"), r[:4]):
            feats[k][i] = v.cpu().numpy()
        feats["n_slices"][i], feats["n_lung_patches"][i] = r[4], r[5]
        t_gpu += time.time() - t
        if done % 250 == 0 or done == n - 1:
            el = time.time() - t0
            print(f"{done + 1}/{n}  {el:.0f} s  ({el / (done + 1):.2f} s/patient; per patient: load "
                  f"{t_load / (done + 1):.2f} s on a worker, model {t_gpu / (done + 1):.2f} s)  "
                  f"{r[4]} slices, {r[5]} lung patches", flush=True)

    for k in ("cls", "patch", "patch_lung", "last4"):
        assert np.isfinite(feats[k]).all(), f"non-finite {k}"
    save_npz(out, pid=cohort["pid"].to_numpy(str), row=cohort["row"].to_numpy(), **feats,
             config=np.array(str({k: v for k, v in vars(a).items() if k not in ("merge", "qc")})))
    print(f"wrote {out} (+ provenance {out.name}.json): " + ", ".join(f"{k} {v.shape}" for k, v in feats.items())
          + f"; slices/patient median {int(np.median(feats['n_slices']))}; {time.time() - t0:.0f} s", flush=True)


def main_merge(a) -> None:
    cohort = pd.read_csv(a.cohort, dtype={"pid": str})
    if a.limit:
        cohort = cohort.head(a.limit)
    parts = [shard_path(a.out, s, a.n_shards) for s in range(a.n_shards)]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        raise SystemExit(f"missing shards {missing} -- resubmit those array tasks")
    zs = [np.load(p) for p in parts]
    configs = {str(z["config"]).replace(f"'shard': {s}", "'shard': *") for s, z in enumerate(zs)}
    assert len(configs) == 1, f"shards were run with different settings: {configs}"
    merged = {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files if k != "config"}
    assert merged["pid"].astype(str).tolist() == cohort["pid"].tolist(), "merged pids != cohort.csv order"
    for k in ("cls", "patch", "patch_lung", "last4"):
        assert np.isfinite(merged[k]).all(), f"non-finite {k}"
    shards = [json.loads(sidecar(p).read_text()) if sidecar(p).exists() else {"file": p.name} for p in parts]
    save_npz(a.out, **merged, config=zs[0]["config"],
             extra={"shards": [{k: s.get(k) for k in ("file", "sha256", "written", "producer")} for s in shards]})
    print(f"wrote {a.out} (+ provenance {Path(a.out).name}.json): "
          + ", ".join(f"{k} {v.shape}" for k, v in merged.items()))
    for p in parts:                           # merged file checked above; the shards are redundant
        p.unlink()
        sidecar(p).unlink(missing_ok=True)
    print("deleted the shards:", " ".join(p.name for p in parts))


def main_qc(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cohort = load_cohort(a)
    cohort = cohort[cohort["pid"].isin(a.pids.split(","))]
    ds = FullCT(cohort["pid"].tolist(), cohort["row"].to_numpy(),
                cohort[["centre_x", "centre_y", "centre_z"]].to_numpy(float), a)
    fig, axes = plt.subplots(len(ds), 4, figsize=(16, 3.6 * len(ds)), squeeze=False)
    for r in range(len(ds)):
        _, hu, body, lung, sec = ds[r]
        hu, body, lung = to_slices(hu.float()), to_slices(body).float(), to_slices(lung).float()
        used = torch.nonzero(body.flatten(1).mean(1) >= a.min_body_frac).squeeze(1)
        z_lung = int(lung.flatten(1).sum(1).argmax())
        for c, (z, name) in enumerate([(int(used[2]), "inferior end"), (z_lung, "most lung"),
                                        ((z_lung + int(used[-3])) // 2, "upper lung"), (int(used[-3]), "superior end")]):
            img = window_images(hu[z:z + 1], "lung" if a.window == "ct" else a.window)[0]
            img = img * torch.tensor(IMAGENET_STD).view(3, 1, 1) + torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
            axes[r, c].imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
            axes[r, c].contour(lung[z].numpy(), levels=[0.5], colors="lime", linewidths=0.6)
            axes[r, c].contour(body[z].numpy(), levels=[0.5], colors="orange", linewidths=0.6)
            axes[r, c].set_title(f"{ds.pids[r]} z={z} {name} (load {sec:.1f} s)", fontsize=8)
            axes[r, c].axis("off")
    fig.suptitle(f"S8-full inputs: {a.window}, {a.pixel_mm} mm px, {a.slice_mm} mm slices, box "
                 f"{a.box_mm} mm; orange body, green S2 lung mask; anterior up, patient right on the left")
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    out = FIGS / f"s8_fullct_inputs_{a.window}_{a.pixel_mm:g}mm.png"
    fig.savefig(out, dpi=90)
    print("wrote", out)


def main() -> None:
    a = parse_args()
    if a.merge:
        return main_merge(a)
    if a.qc:
        return main_qc(a)
    assert 0 <= a.shard < a.n_shards, (a.shard, a.n_shards)
    main_embed(a)


if __name__ == "__main__":
    main()
