#!/usr/bin/env python3
"""S10 -- frozen DINOv3 lung TOKENS of the full CT, kept per token for anomaly pooling.

S8-full averaged every lung token of a patient into one vector (patch_lung). Anomaly
pooling (S11, docs/pipeline.md section 13) needs the tokens themselves, with where they are.
Same input as S8-full: the full CT in a fixed 400 x 320 x 320 mm box, body mask, axial
slices in radiological view, frozen DINOv3 ViT-L/16. Defaults follow the S9 CV results:
native 1 mm pixels / 2 mm slices (smaller patches helped, +0.019) and the grey lung window
(3 windows were worse, -0.011).

Per patient, every token with >= 50 % (dilated S2) lung is kept:
  token      last-layer patch token (layer-normed, 1024-d), projected on the first --dim
             principal components of a PCA fitted on train-split patients (--fit-pca),
             stored float16. 16 x 16 px = 16 x 16 mm, one 2 mm slice thick.
  z, r, c    slice index in the box (0 = inferior) and patch row / column in the slice
             (rows anterior -> posterior, columns patient right -> left)
  lobe       majority TotalSegmentator lobe among the token's pixels (native grid, no
             resampling): 0 none (dilated rim), 1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL
  lung_pct   share of the token's pixels inside the dilated lung mask (50-100)
  edge_mm    mean 3D distance of the token's pixels to the edge of the dilated lung mask
             (2.5 mm EDT on the S2 cache, nearest-neighbour mapped; clipped at 255)
Per patient: patch_lung (mean of the full 1024-d tokens = S8-full's patch_lung), cls_lung
(mean [CLS] over the embedded slices), n_tok, n_slices, ok, qc (lung_ml, lung_z_mm, clipped_frac,
lung_mean_hu; NaN for T0, whose QC is in cohort.csv). Only slices with a lung token are embedded.
--year 1/2 embeds the T1/T2 screen of the cohort patients that have that CT and segmentation, with
the S2 mask and centre rebuilt from that round's segmentation (s2_lung_mask, identical to S2) and
the T0 PCA basis (--pca), so tokens of all rounds live in one space.

Outputs (write-once, provenance sidecars, lungcancer/store.py):
  --fit-pca : <out stem>.pca.npz   mean, components (eigenvectors, columns, descending),
                                   eigenvalues -- from all lung tokens of --pca-patients
                                   random train-split patients (exact covariance, no subsample)
  embed     : per Slurm array task <out stem>.shardKKofNN.npz + .shardKKofNN.tokens.bin
  --merge   : <out>             (pid, row, offsets, per-token z/r/c/lobe/lung_pct/edge_mm,
                                 per-patient patch_lung, cls_lung, n_slices, config)
              <out stem>.tokens.npy  (n_tokens_total, dim) float16; patient i's tokens are
                                     rows offsets[i]:offsets[i+1]
Usage:
    sbatch slurm/submit_s10_tokens.sh --fit-pca --out data/embeddings/dinov3_tokens_lung_1mm.npz
    sbatch --array=0-5 slurm/submit_s10_tokens.sh --out data/embeddings/dinov3_tokens_lung_1mm.npz
    sbatch ... --wrap "env/.venv/bin/python -m lungcancer.anomaly.s10_embed_tokens --merge --n-shards 6 --out ..."
"""
from __future__ import annotations

import argparse
import ast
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

from lungcancer.nlst import CACHE_NPY, COHORT_CSV, CT_DIR, DATA, GRID, LUNG_LABELS, MASK_DILATE_VOX, SEG_DIR, SPACING_MM
from lungcancer.foundation.s8_embed_dinov3 import PATCH, forward_layers, load_model
from lungcancer.foundation.s8_embed_fullct import (OUTSIDE_HU, WINDOWS, body_mask, grid_shape, load_cohort, lung_mask,
                             resample_box, to_slices, window_images)
from lungcancer.store import register, save_npz, sidecar

EMB_DIR = DATA / "embeddings"
LOBE_LUT = np.zeros(256, np.uint8)
LOBE_LUT[[10, 11, 12, 13, 14]] = [1, 2, 3, 4, 5]     # TotalSegmentator v2 "total" lobe labels
LOBE_NAMES = ("none", "LUL", "LLL", "RUL", "RML", "RLL")
TOKEN_KEYS = ("z", "r", "c", "lobe", "lung_pct", "edge_mm")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=str(Path(__file__).resolve().parents[2] / "models"
                                                 / "dinov3-vitl16-pretrain-lvd1689m"))
    ap.add_argument("--random-init", action="store_true", help="ViT-L/16 with random weights (smoke test)")
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--out", default=str(EMB_DIR / "dinov3_tokens_lung_1mm.npz"))
    ap.add_argument("--year", type=int, choices=(0, 1, 2), default=0,
                    help="screening round: 0 uses the S2 cache; 1/2 rebuild the same mask from that round's seg")
    ap.add_argument("--pca", help="PCA file (default: <out stem>.pca.npz)")
    ap.add_argument("--dim", type=int, default=128, help="principal components kept per token")
    ap.add_argument("--pixel-mm", type=float, default=1.0)
    ap.add_argument("--slice-mm", type=float, default=2.0)
    ap.add_argument("--box-mm", type=float, nargs=3, default=(400.0, 320.0, 320.0), help="L-R A-P S-I")
    ap.add_argument("--window", choices=sorted(WINDOWS), default="lung")
    ap.add_argument("--slices-per-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 2)
    ap.add_argument("--n-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--fit-pca", action="store_true", help="fit the token PCA on train-split patients")
    ap.add_argument("--pca-patients", type=int, default=256)
    ap.add_argument("--merge", action="store_true", help="join the --n-shards shards into --out")
    ap.add_argument("--pids", help="comma-separated pids (smoke tests)")
    ap.add_argument("--limit", type=int, default=0, help="first N cohort rows only (smoke test)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def stem(out) -> Path:
    return Path(out).with_suffix("")


def pca_path(a) -> Path:
    return Path(a.pca) if a.pca else stem(a.out).with_suffix(".pca.npz")


def shard_files(out, shard: int, n_shards: int) -> tuple[Path, Path]:
    s = stem(out).with_suffix(f".shard{shard:02d}of{n_shards:02d}")
    return s.with_suffix(s.suffix + ".npz"), s.with_suffix(s.suffix + ".tokens.bin")


# ── CPU side: CT box, body, lung, lobes, distance to the lung edge ───────────

def cache_to_grid(arr: np.ndarray, vox, centre, offset, spacing, shape, fill=0) -> np.ndarray:
    """A 2.5 mm S2-cache-grid array on the output grid, nearest neighbour (as lung_mask)."""
    idx, valid = [], []
    for ax in range(3):
        native = offset[ax] + np.arange(shape[ax]) * spacing[ax] / vox[ax]
        c = np.rint((GRID[ax] - 1) / 2.0 + (native - centre[ax]) * vox[ax] / SPACING_MM).astype(int)
        idx.append(np.clip(c, 0, GRID[ax] - 1))
        valid.append((c >= 0) & (c < GRID[ax]))
    out = arr[np.ix_(*idx)]
    inside = valid[0][:, None, None] & valid[1][None, :, None] & valid[2][None, None, :]
    return np.where(inside, out, fill)


def crop_native(vol: np.ndarray, offset: np.ndarray, shape: np.ndarray, fill=0) -> np.ndarray:
    """Whole-voxel crop of a native-grid volume (the same crop resample_box makes)."""
    out = np.full(shape, fill, vol.dtype)
    lo = offset.astype(int)
    src = tuple(slice(max(l, 0), min(l + n, s)) for l, n, s in zip(lo, shape, vol.shape))
    dst = tuple(slice(sl.start - l, sl.stop - l) for sl, l in zip(src, lo))
    if all(sl.stop > sl.start for sl in src):
        out[dst] = vol[src]
    return out


def s2_lung_mask(seg: np.ndarray, ct: np.ndarray, vox: np.ndarray):
    """The S2 cache's lung mask (2.5 mm GRID, centred on the lung bounding box, trilinear >= 0.5,
    dilated MASK_DILATE_VOX voxels) and centre, built from any round's segmentation exactly as
    s2_preprocess.preprocess builds it for T0; plus QC values as in S2/S3."""
    lung = np.isin(seg, LUNG_LABELS)
    if not lung.any():
        raise ValueError("empty lung mask")
    idx = np.argwhere(lung)
    lo, hi = idx.min(0), idx.max(0)
    centre = (lo + hi) / 2.0
    grid = np.array(GRID)
    step = SPACING_MM / vox
    offset = centre - (grid - 1) / 2.0 * step
    m = ndimage.affine_transform(lung.astype(np.float32), np.diag(step), offset=offset, output_shape=GRID,
                                 order=1, mode="constant", cval=0.0) >= 0.5
    m = ndimage.binary_dilation(m, iterations=MASK_DILATE_VOX)
    box_lo, box_hi = offset - 0.5 * step, offset + (grid - 0.5) * step
    qc = np.array([lung.sum() * vox.prod() / 1000.0, (hi[2] - lo[2] + 1) * vox[2],
                   ((idx < box_lo) | (idx > box_hi)).any(1).mean(), ct[lung].mean()], np.float32)
    return m, centre, qc


QC_NAMES = ("lung_ml", "lung_z_mm", "clipped_frac", "lung_mean_hu")


class TokenCT(torch.utils.data.Dataset):
    """(i, HU, body, lung, lobe, edge_mm, qc, seconds), all on the native-grid box. An empty lung
    mask gives empty tensors (recorded as ok = False)."""

    def __init__(self, pids, cache_rows, centres, a):
        self.pids, self.cache_rows, self.centres, self.a = pids, cache_rows, centres, a
        self.spacing = np.array([a.pixel_mm, a.pixel_mm, a.slice_mm])
        self.shape = grid_shape(a)
        self.cache = None

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, i):
        t, y = time.time(), self.a.year
        img = nib.as_closest_canonical(nib.load(CT_DIR / f"{self.pids[i]}_yr{y}.nii.gz"))
        seg = nib.as_closest_canonical(nib.load(SEG_DIR / f"{self.pids[i]}_yr{y}" / "seg.nii.gz"))
        assert seg.shape == img.shape and np.allclose(seg.affine, img.affine), "seg grid != CT grid"
        ct = np.asanyarray(img.dataobj)
        vox = np.array(img.header.get_zooms()[:3], dtype=np.float64)
        assert np.allclose(self.spacing, vox), "lobe labels need the native grid (--pixel-mm/--slice-mm)"
        segv = np.asarray(seg.dataobj, dtype=np.uint8)
        if y == 0:                                   # the S2 cache itself (as S8-full and the T0 run)
            if self.cache is None:
                self.cache = np.load(CACHE_NPY, mmap_mode="r")
            cache, centre = np.asarray(self.cache[self.cache_rows[i]]) > 0, self.centres[i]
            qc = np.full(len(QC_NAMES), np.nan, np.float32)
        else:                                        # the same mask, rebuilt from this round's seg
            try:
                cache, centre, qc = s2_lung_mask(segv, ct, vox)
            except ValueError:
                e = torch.empty(0)
                return i, e, e, e, e, e, torch.full((len(QC_NAMES),), float("nan")), time.time() - t
        hu, offset = resample_box(ct, vox, centre, self.spacing, self.shape)
        body = body_mask(hu, self.spacing[0])
        hu[~body] = OUTSIDE_HU
        lung = lung_mask(cache, vox, centre, offset, self.spacing, self.shape) & body
        lobe = LOBE_LUT[crop_native(segv, offset, self.shape)]
        edge = ndimage.distance_transform_edt(cache, sampling=SPACING_MM)
        edge = cache_to_grid(np.minimum(edge, 255.0).astype(np.uint8), vox, centre, offset,
                             self.spacing, self.shape)
        return (i, torch.from_numpy(hu), torch.from_numpy(body), torch.from_numpy(lung),
                torch.from_numpy(lobe), torch.from_numpy(edge), torch.from_numpy(qc), time.time() - t)


# ── GPU side: lung slices -> DINOv3 -> lung tokens ───────────────────────────

@torch.no_grad()
def embed_tokens(model, hu, lung, lobe, edge, a, n_reg: int, pca=None):
    """Lung tokens of one patient. Returns full-dim tokens (fp32, for the PCA fit) or
    projected ones (fp16), their per-token metadata, patch_lung, cls_lung, n_slices."""
    hu, lung = to_slices(hu.float()), to_slices(lung).float()
    lobe, edge = to_slices(lobe).long(), to_slices(edge).float()
    lung_p = F.avg_pool2d(lung.unsqueeze(1), PATCH).squeeze(1)                    # (Z, R, C) share
    keep = lung_p >= 0.5
    idx = torch.nonzero(keep.flatten(1).any(1)).squeeze(1)                         # slices with a lung token
    if len(idx) == 0:
        raise ValueError("no lung token")
    lobe_p = F.avg_pool2d(F.one_hot(lobe[idx], 6).permute(0, 3, 1, 2).float(), PATCH)  # (S, 6, R, C)
    lobe_id = torch.where(lobe_p[:, 1:].sum(1) > 0, lobe_p[:, 1:].argmax(1) + 1, 0)            # 0 = no lobe pixel
    edge_p = F.avg_pool2d(edge[idx].unsqueeze(1), PATCH).squeeze(1)
    imgs = window_images(hu[idx], a.window)
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if imgs.is_cuda else torch.autocast("cpu", enabled=False))
    toks, cls = [], []
    for s in range(0, len(idx), a.slices_per_batch):
        b = slice(s, s + a.slices_per_batch)
        with amp:
            h = forward_layers(model, imgs[b], n_last=1)[-1]                       # (S, 1 + n_reg + P, D)
        cls.append(h[:, 0].float())
        tok = h[:, 1 + n_reg:].float().reshape(h.shape[0], *keep.shape[1:], -1)   # (S, R, C, D)
        toks.append(tok[keep[idx[b]]])
    tok = torch.cat(toks)                                                          # (n, D), slice-major order
    zz, rr, cc = torch.nonzero(keep[idx], as_tuple=True)                           # same order as tok
    meta = {"z": idx[zz], "r": rr, "c": cc, "lobe": lobe_id[zz, rr, cc],
            "lung_pct": torch.round(lung_p[idx][zz, rr, cc] * 100), "edge_mm": torch.round(edge_p[zz, rr, cc])}
    meta = {k: v.clamp(0, 255).to(torch.uint8).cpu().numpy() for k, v in meta.items()}
    patch_lung, cls_lung = tok.mean(0), torch.cat(cls).mean(0)
    if pca is not None:
        tok = ((tok - pca["mean"]) @ pca["W"]).half()
    return tok, meta, patch_lung, cls_lung, len(idx)


def loader(cohort, a):
    ds = TokenCT(cohort["pid"].tolist(), cohort["row"].to_numpy(),
                 cohort[["centre_x", "centre_y", "centre_z"]].to_numpy(float), a)
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=max(a.workers, 0),
                                       prefetch_factor=4 if a.workers > 0 else None)


def select(a) -> pd.DataFrame:
    cohort = load_cohort(a)
    if a.year > 0:                                   # patients with this round's CT and segmentation
        has = [(CT_DIR / f"{p}_yr{a.year}.nii.gz").exists() and (SEG_DIR / f"{p}_yr{a.year}" / "seg.nii.gz").exists()
               for p in cohort["pid"]]
        cohort = cohort[np.array(has, bool)]
    if a.pids:
        cohort = cohort[cohort["pid"].isin(a.pids.split(","))]
    if a.limit:
        cohort = cohort.head(a.limit)
    return cohort


def main_fit_pca(a) -> None:
    assert a.year == 0, "the token PCA is fitted on T0 scans only"
    out = pca_path(a)
    if out.exists():
        raise SystemExit(f"{out} exists; outputs are write-once -- choose a new --out / --pca")
    cohort = select(a)
    train = cohort[cohort["split"] == "train"]
    pick = train.sample(min(a.pca_patients, len(train)), random_state=0).sort_values("row")
    device = torch.device(a.device)
    model = load_model(a, device)
    n_reg = model.config.num_register_tokens
    s1 = torch.zeros(model.config.hidden_size, dtype=torch.float64, device=device)
    s2 = torch.zeros(model.config.hidden_size, model.config.hidden_size, dtype=torch.float64, device=device)
    n, t0 = 0, time.time()
    for done, (i, hu, body, lung, lobe, edge, qc, sec) in enumerate(loader(pick, a)):
        tok = embed_tokens(model, hu.to(device), lung.to(device), lobe.to(device), edge.to(device), a, n_reg)[0]
        tok = tok.double()
        s1 += tok.sum(0)
        s2 += tok.T @ tok
        n += len(tok)
        if done % 25 == 0 or done == len(pick) - 1:
            print(f"{done + 1}/{len(pick)} patients, {n} tokens, {time.time() - t0:.0f} s", flush=True)
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    evals, evecs = torch.linalg.eigh(cov)                                         # ascending
    evals, evecs = evals.flip(0).clamp_min(0), evecs.flip(1)
    ratio = (evals / evals.sum()).cumsum(0).cpu().numpy()
    print("variance explained by the first 32/64/128/256 PCs: "
          + " / ".join(f"{ratio[k - 1]:.3f}" for k in (32, 64, 128, 256)), flush=True)
    save_npz(out, mean=mean.float().cpu().numpy(), components=evecs.float().cpu().numpy(),
             eigenvalues=evals.float().cpu().numpy(), pids=pick["pid"].to_numpy(str), n_tokens=np.int64(n),
             config=np.array(str({k: v for k, v in vars(a).items() if k not in ("merge",)})),
             notes=f"token PCA, {len(pick)} train patients, {n} lung tokens")
    print(f"wrote {out}")


def main_embed(a) -> None:
    cohort = select(a)
    part = np.array_split(np.arange(len(cohort)), a.n_shards)[a.shard]
    cohort = cohort.iloc[part]
    meta_out, bin_out = shard_files(a.out, a.shard, a.n_shards)
    for p in (meta_out, bin_out, Path(a.out)):
        if p.exists():
            raise SystemExit(f"{p} exists; outputs are write-once (lungcancer/store.py) -- choose a new --out")
    device = torch.device(a.device)
    z = np.load(pca_path(a))
    pca = {"mean": torch.from_numpy(z["mean"]).to(device),
           "W": torch.from_numpy(np.ascontiguousarray(z["components"][:, :a.dim])).to(device)}
    pca_sha = json.loads(sidecar(pca_path(a)).read_text())["sha256"] if sidecar(pca_path(a)).exists() else None
    model = load_model(a, device)
    n_reg = model.config.num_register_tokens
    print(f"shard {a.shard + 1}/{a.n_shards}: {len(cohort)} patients; grid {tuple(grid_shape(a))}; window "
          f"{a.window}; PCA {pca_path(a).name} -> {a.dim} dims; {a.workers} loader workers", flush=True)

    n, dim = len(cohort), model.config.hidden_size
    per_pat = {"patch_lung": np.zeros((n, dim), np.float32), "cls_lung": np.zeros((n, dim), np.float32),
               "n_tok": np.zeros(n, np.int64), "n_slices": np.zeros(n, np.int32),
               "ok": np.zeros(n, bool), "qc": np.full((n, len(QC_NAMES)), np.nan, np.float32)}
    metas = [None] * n
    tmp_bin = bin_out.with_name(f"{bin_out.name}.tmp-{os.getpid()}")
    t0, t_load, t_gpu = time.time(), 0.0, 0.0
    with open(tmp_bin, "wb") as fbin:
        # tokens must be written in cohort order: the loader yields in order (shuffle=False)
        for done, (i, hu, body, lung, lobe, edge, qc, sec) in enumerate(loader(cohort, a)):
            assert i == done, "loader out of order"
            t_load += sec
            t = time.time()
            per_pat["qc"][i] = qc.numpy()
            try:
                if hu.numel() == 0:
                    raise ValueError("empty lung mask")
                tok, meta, patch_lung, cls_lung, n_sl = embed_tokens(model, hu.to(device), lung.to(device),
                                                                     lobe.to(device), edge.to(device), a, n_reg, pca)
            except ValueError as err:                  # recorded, not fatal: ok = False, no tokens
                print(f"{cohort['pid'].iloc[i]}: {err}", flush=True)
                metas[i] = {k: np.zeros(0, np.uint8) for k in TOKEN_KEYS}
                per_pat["patch_lung"][i] = per_pat["cls_lung"][i] = np.nan
                continue
            per_pat["ok"][i] = True
            fbin.write(tok.cpu().numpy().astype(np.float16, copy=False).tobytes())
            metas[i] = meta
            per_pat["patch_lung"][i], per_pat["cls_lung"][i] = patch_lung.cpu().numpy(), cls_lung.cpu().numpy()
            per_pat["n_tok"][i], per_pat["n_slices"][i] = len(tok), n_sl
            t_gpu += time.time() - t
            if done % 250 == 0 or done == n - 1:
                el = time.time() - t0
                print(f"{done + 1}/{n}  {el:.0f} s  ({el / (done + 1):.2f} s/patient; load {t_load / (done + 1):.2f} s"
                      f" on a worker, model {t_gpu / (done + 1):.2f} s)  {n_sl} slices, {len(tok)} tokens", flush=True)
    ok = per_pat["ok"]
    assert np.isfinite(per_pat["patch_lung"][ok]).all() and np.isfinite(per_pat["cls_lung"][ok]).all()
    if not ok.all():
        print(f"{int((~ok).sum())} patients without lung tokens (ok = False)", flush=True)
    os.rename(tmp_bin, bin_out)
    register(bin_out, notes=f"raw float16 ({int(per_pat['n_tok'].sum())}, {a.dim}) lung tokens, shard {a.shard}")
    tokmeta = {k: np.concatenate([m[k] for m in metas]) for k in TOKEN_KEYS}
    save_npz(meta_out, pid=cohort["pid"].to_numpy(str), row=cohort["row"].to_numpy(), **per_pat, **tokmeta,
             config=np.array(str({**{k: v for k, v in vars(a).items() if k not in ("merge", "fit_pca")},
                                  "pca_sha256": pca_sha})))
    print(f"wrote {meta_out.name} + {bin_out.name}: {n} patients, {int(per_pat['n_tok'].sum())} tokens "
          f"(median {int(np.median(per_pat['n_tok']))}/patient); {time.time() - t0:.0f} s", flush=True)


def main_merge(a) -> None:
    out, tok_out = Path(a.out), stem(a.out).with_suffix(".tokens.npy")
    for p in (out, tok_out):
        if p.exists():
            raise SystemExit(f"{p} exists; outputs are write-once -- choose a new --out")
    cohort = select(a)
    parts = [shard_files(a.out, s, a.n_shards) for s in range(a.n_shards)]
    missing = [p.name for pair in parts for p in pair if not p.exists()]
    if missing:
        raise SystemExit(f"missing shard files {missing} -- resubmit those array tasks")
    zs = [np.load(m) for m, _ in parts]
    configs = {str(z["config"]).replace(f"'shard': {s}", "'shard': *") for s, z in enumerate(zs)}
    assert len(configs) == 1, f"shards were run with different settings: {configs}"
    dim = ast.literal_eval(str(zs[0]["config"]))["dim"]
    n_tok = np.concatenate([z["n_tok"] for z in zs])
    pid = np.concatenate([z["pid"] for z in zs])
    assert pid.astype(str).tolist() == cohort["pid"].tolist(), "merged pids != cohort.csv order"
    total = int(n_tok.sum())
    for (m, b), z in zip(parts, zs):
        assert b.stat().st_size == int(z["n_tok"].sum()) * dim * 2, f"{b.name}: size != tokens x dim x 2 bytes"
    tmp = tok_out.with_name(f"{tok_out.name}.tmp-{os.getpid()}")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(total, dim))
    pos, t0 = 0, time.time()
    for (m, b), z in zip(parts, zs):
        src = np.memmap(b, dtype=np.float16, mode="r", shape=(int(z["n_tok"].sum()), dim))
        for s in range(0, len(src), 1 << 22):
            mm[pos + s: pos + min(s + (1 << 22), len(src))] = src[s: s + (1 << 22)]
        pos += len(src)
        print(f"copied {b.name} ({time.time() - t0:.0f} s)", flush=True)
    mm.flush()
    del mm
    assert pos == total
    os.rename(tmp, tok_out)
    shards = [json.loads(sidecar(m).read_text()) if sidecar(m).exists() else {"file": m.name} for m, _ in parts]
    register(tok_out, notes=f"float16 ({total}, {dim}) PCA lung tokens; rows offsets[i]:offsets[i+1] of {out.name}",
             extra={"shards": [{k: s.get(k) for k in ("file", "sha256", "producer")} for s in shards]})
    merged = {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files if k != "config"}
    merged["offsets"] = np.concatenate([[0], np.cumsum(n_tok)]).astype(np.int64)
    save_npz(out, **merged, config=zs[0]["config"],
             notes=f"S10 lung-token metadata + pooled features; tokens in {tok_out.name}",
             extra={"tokens_file": tok_out.name, "shards": [{k: s.get(k) for k in ("file", "sha256", "producer")}
                                                            for s in shards]})
    print(f"wrote {out.name} and {tok_out.name}: {len(pid)} patients, {total} tokens x {dim}", flush=True)
    for m, b in parts:
        for p in (m, b):
            p.unlink()
            sidecar(p).unlink(missing_ok=True)
    print("deleted the shards")


def main() -> None:
    a = parse_args()
    if a.merge:
        return main_merge(a)
    if a.fit_pca:
        return main_fit_pca(a)
    assert 0 <= a.shard < a.n_shards, (a.shard, a.n_shards)
    main_embed(a)


if __name__ == "__main__":
    main()
