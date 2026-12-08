#!/usr/bin/env python3
"""S15 -- pilot: does anomaly pooling see lesions once the lung mask stops dropping them?

S11/S12 scored only tokens >= 50 % inside the dilated TotalSegmentator lung mask. A large
tumour is left out of the lobes, so its interior was never scored (results/figs/anomaly_viz/102806_*).
This pilot embeds every body token of a small set of patients once and scores three versions,
each against nodule-free reference patients of the same scanner group:

  lung   tokens >= 50 % in the dilated lung mask (as S10/S11; the baseline)
  hull   tokens >= 50 % inside the per-side convex hull of the lung on each slice: the lung's
         outline with holes and indentations filled, so tumours (and some heart/hilum) are in
  body   every token >= 50 % inside the body (the whole CT)

Same encoder and input as S10 (DINOv3 ViT-L/16, lung window, 1 mm pixels, 2 mm slices, fixed
400 x 320 x 320 mm box), so only the token set changes. Tokens are compared only within a cell
= scanner group x position (z by the patient's lung extent, 16 bands; rows 4 and columns 6 bands
by the lung's in-plane extent), with d1 = 1 - cosine to the nearest reference token (256 PCA dims,
PCA fitted here on body tokens of reference patients). Reference patients are also scored
leave-own-patient-out, which gives the normal distribution (thr99 per group and version).

Patients (--select, login node): train patients of the S11 reference (no T0 nodule >= 4 mm) as
the bank: 300 GE soft + 150 Toshiba sharp; queries: GE soft val patients, up to 10 each with a
largest T0 nodule >= 15 mm / single 8-14 mm / single 4-7 mm, 10 healthy (screen negative, no
significant abnormality, no T0 finding, no cancer); plus 102806 (73 mm LLL tumour, Toshiba sharp)
and 3 healthy Toshiba-sharp val patients.

Outputs (runs/s15_pilot/, refuses to overwrite): pilot.csv, pca.npz, tokens.npy (float16, n x 256),
meta.npz (per token z/r/c/lobe/flags/cell/d1_{lung,hull,body}; per patient offsets; thr99).

    env/.venv/bin/python -m lungcancer.anomaly.s15_pilot_full --select          # login node, seconds
    sbatch slurm/submit_s15_pilot.sh                                # 1 GPU, ~30-45 min
    env/.venv/bin/python -m lungcancer.anomaly.s15_pilot_full --smoke --device cpu --out <scratch>   # CPU smoke
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.path import Path as MPath
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from lungcancer.nlst import COHORT_CSV, DATA
from lungcancer.foundation.s8_embed_dinov3 import PATCH, forward_layers, load_model
from lungcancer.foundation.s8_embed_fullct import load_cohort, to_slices, window_images
import nibabel as nib
from lungcancer.nlst import CACHE_NPY, CT_DIR, SEG_DIR
from lungcancer.foundation.s8_embed_fullct import OUTSIDE_HU, body_mask, lung_mask, resample_box
from lungcancer.anomaly.s10_embed_tokens import LOBE_LUT, TokenCT, crop_native
from lungcancer.anomaly.s11_anomaly import scanner_group

REPO = Path(__file__).resolve().parents[2]
EXT = DATA / "external" / "nlst_780" / "nlst_780"
PILOT_CSV = DATA / "pilot_s15.csv"
FLAGS = ("lung", "hull", "body")
GROUP_GE_SOFT, GROUP_TOSH_SHARP = 0, 7
Z_EDGES = np.linspace(-0.3, 1.3, 17)[1:-1]      # 16 bands over the lung's z extent (+30 % margin)
R_EDGES = np.array([0.25, 0.5, 0.75])            # 4 row bands over the lung's A-P extent
C_EDGES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])  # 6 column bands over its R-L extent (outside = arms)
N_POS = 16 * 4 * 6


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true", help="write data/pilot_s15.csv and stop")
    ap.add_argument("--weights-dir", default=str(REPO / "models" / "dinov3-vitl16-pretrain-lvd1689m"))
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--out", default=str(REPO / "runs" / "s15_pilot"))
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--pca-patients", type=int, default=48)
    ap.add_argument("--pca-per-patient", type=int, default=6000)
    ap.add_argument("--slices-per-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 2)
    ap.add_argument("--query-chunk", type=int, default=4096)
    ap.add_argument("--smoke", action="store_true", help="4 patients, every 20th slice, random weights ok")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


# ── patient selection (login node) ────────────────────────────────────────────

def select(seed: int) -> pd.DataFrame:
    c = pd.read_csv(COHORT_CSV, dtype={"pid": str})
    c["group"] = [scanner_group(m, k) for m, k in zip(c["manufacturer"], c["kernel"])]
    ab = pd.read_csv(EXT / "nlst_780_ctab_idc_20210527.csv", dtype={"pid": str})
    ab0 = ab[ab.study_yr == 0]
    n51 = ab0[ab0.sct_ab_desc == 51]
    prsn = pd.read_csv(EXT / "nlst_780_prsn_idc_20210527.csv", usecols=["pid", "scr_res0"], dtype={"pid": str})
    c = c.merge(prsn, on="pid", how="left")
    c["max_nodule_mm"] = c.pid.map(n51.groupby("pid").sct_long_dia.max())
    c["n_nodules"] = c.pid.map(n51.groupby("pid").size()).fillna(0).astype(int)
    c["any_t0_finding"] = c.pid.isin(ab0.pid)
    rng = np.random.default_rng(seed)

    def take(df, n, role, stratum):
        df = df.iloc[rng.permutation(len(df))[:n]]
        return df.assign(role=role, stratum=stratum)

    an = np.load(DATA / "embeddings" / "dinov3_tokens_lung_1mm.anomaly.npz")
    ref = c.pid.map(dict(zip(an["pid"], an["ref"]))).fillna(False).astype(bool)   # S11's own reference set
    healthy = (c.event == 0) & (c.scr_res0 == 1) & ~c.any_t0_finding
    val = c.split == "val"
    ge, ts = c.group == GROUP_GE_SOFT, c.group == GROUP_TOSH_SHARP
    parts = [
        take(c[ref & ge], 300, "ref", "ref"),
        take(c[ref & ts], 150, "ref", "ref"),
        take(c[val & ge & (c.max_nodule_mm >= 15)], 10, "query", "nodule >=15 mm"),
        take(c[val & ge & (c.n_nodules == 1) & c.max_nodule_mm.between(8, 14)], 10, "query", "nodule 8-14 mm"),
        take(c[val & ge & (c.n_nodules == 1) & c.max_nodule_mm.between(4, 7)], 10, "query", "nodule 4-7 mm"),
        take(c[val & ge & healthy], 10, "query", "healthy"),
        c[c.pid == "102806"].assign(role="query", stratum="nodule >=15 mm"),
        take(c[val & ts & healthy], 3, "query", "healthy"),
    ]
    sel = pd.concat(parts, ignore_index=True)
    assert not sel.pid.duplicated().any()
    cols = ["pid", "row", "split", "role", "stratum", "group", "event", "time", "max_nodule_mm", "n_nodules",
            "manufacturer", "kernel", "slice_thickness_mm", "lung_ml"]
    return sel[cols]


# ── CPU loader: TokenCT + the per-side convex hull of the lung ────────────────

def hull_mask(lung: np.ndarray, lobe: np.ndarray) -> np.ndarray:
    """(X, Y, Z) bool. On each slice, every lung pixel is given the side (left lobes 1-2 / right
    lobes 3-5) of its nearest lobe pixel; each side's pixels are replaced by their convex hull."""
    out = np.zeros_like(lung)
    for k in np.flatnonzero(lung.any((0, 1))):
        lu, lb = lung[:, :, k], lobe[:, :, k]
        if not (lb > 0).any():
            continue
        _, (ix, iy) = ndimage.distance_transform_edt(lb == 0, return_indices=True)
        side = np.where(lb[ix, iy] <= 2, 1, 2)
        for s in (1, 2):
            pts = np.argwhere(lu & (side == s))
            if len(pts) < 10:
                continue
            try:
                hull = ConvexHull(pts)
            except QhullError:
                continue
            lo, hi = pts.min(0), pts.max(0) + 1
            gx, gy = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
            inside = MPath(pts[hull.vertices]).contains_points(np.c_[gx.ravel(), gy.ravel()], radius=0.5)
            out[lo[0]:hi[0], lo[1]:hi[1], k] |= inside.reshape(gx.shape)
    return out


class PilotCT(TokenCT):
    """TokenCT (year 0) plus the hull mask: the per-side convex hull of the lung on each slice,
    minus every voxel TotalSegmentator labels as another structure (heart, vessels, spine, liver,
    ...). What stays inside the lung's outline is lung or unlabelled tissue, e.g. a tumour."""

    def __getitem__(self, i):
        t = time.time()
        img = nib.as_closest_canonical(nib.load(CT_DIR / f"{self.pids[i]}_yr0.nii.gz"))
        seg = nib.as_closest_canonical(nib.load(SEG_DIR / f"{self.pids[i]}_yr0" / "seg.nii.gz"))
        assert seg.shape == img.shape and np.allclose(seg.affine, img.affine), "seg grid != CT grid"
        ct = np.asanyarray(img.dataobj)
        vox = np.array(img.header.get_zooms()[:3], dtype=np.float64)
        segv = np.asarray(seg.dataobj, dtype=np.uint8)
        if self.cache is None:
            self.cache = np.load(CACHE_NPY, mmap_mode="r")
        cache, centre = np.asarray(self.cache[self.cache_rows[i]]) > 0, self.centres[i]
        hu, offset = resample_box(ct, vox, centre, self.spacing, self.shape)
        body = body_mask(hu, self.spacing[0])
        hu[~body] = OUTSIDE_HU
        lung = lung_mask(cache, vox, centre, offset, self.spacing, self.shape) & body
        segb = crop_native(segv, offset, self.shape)
        lobe = LOBE_LUT[segb]
        other = (segb > 0) & (lobe == 0)                        # labelled, and not a lung lobe
        hull = (hull_mask(lung, lobe) & ~other & body) | lung
        return (i, torch.from_numpy(hu), torch.from_numpy(body), torch.from_numpy(lung),
                torch.from_numpy(hull), torch.from_numpy(lobe), time.time() - t)


def loader(sel: pd.DataFrame, a):
    cohort = load_cohort(argparse.Namespace(cohort=str(COHORT_CSV))).set_index("pid")
    centres = cohort.loc[sel.pid, ["centre_x", "centre_y", "centre_z"]].to_numpy(float)
    ta = argparse.Namespace(pixel_mm=1.0, slice_mm=2.0, box_mm=(400.0, 320.0, 320.0), year=0)
    ds = PilotCT(sel.pid.tolist(), sel.row.to_numpy(), centres, ta)
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=max(a.workers, 0),
                                       prefetch_factor=2 if a.workers > 0 else None)


# ── GPU: body tokens of one patient ───────────────────────────────────────────

@torch.no_grad()
def embed_body(model, hu, body, lung, hull, lobe, a, n_reg, pca=None):
    hu = to_slices(hu.float())
    sl = {k: to_slices(v).float() for k, v in (("body", body), ("lung", lung), ("hull", hull))}
    lobe = to_slices(lobe).long()
    p = {k: F.avg_pool2d(v.unsqueeze(1), PATCH).squeeze(1) for k, v in sl.items()}       # (Z, R, C) shares
    keep = p["body"] >= 0.5
    idx = torch.nonzero(keep.flatten(1).any(1)).squeeze(1)
    if a.smoke:
        idx = idx[::20]
    lobe_p = F.avg_pool2d(F.one_hot(lobe[idx], 6).permute(0, 3, 1, 2).float(), PATCH)
    lobe_id = torch.where(lobe_p[:, 1:].sum(1) > 0, lobe_p[:, 1:].argmax(1) + 1, 0)
    imgs = window_images(hu[idx], "lung")
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if imgs.is_cuda else torch.autocast("cpu", enabled=False))
    toks = []
    for s in range(0, len(idx), a.slices_per_batch):
        b = slice(s, s + a.slices_per_batch)
        with amp:
            h = forward_layers(model, imgs[b], n_last=1)[-1]
        tok = h[:, 1 + n_reg:].float().reshape(h.shape[0], *keep.shape[1:], -1)
        toks.append(tok[keep[idx[b]]])
    tok = torch.cat(toks)
    zz, rr, cc = torch.nonzero(keep[idx], as_tuple=True)
    meta = {"z": idx[zz], "r": rr, "c": cc, "lobe": lobe_id[zz, rr, cc],
            "lung": p["lung"][idx][zz, rr, cc] >= 0.5, "hull": p["hull"][idx][zz, rr, cc] >= 0.5}
    meta = {k: v.cpu().numpy() for k, v in meta.items()}
    for k in ("z", "r", "c", "lobe"):
        meta[k] = meta[k].astype(np.uint8)
    if pca is not None:
        tok = ((tok - pca["mean"]) @ pca["W"]).half()
    return tok, meta


def position_cells(meta: dict, group: int) -> np.ndarray:
    """Scanner group x (z band, row band, column band), relative to this patient's lung extent."""
    lz, lr, lc = meta["z"][meta["lung"]], meta["r"][meta["lung"]], meta["c"][meta["lung"]]
    rel = lambda v, lo, hi: (v.astype(np.float32) - lo) / max(float(hi - lo), 1.0)
    zb = np.digitize(rel(meta["z"], lz.min(), lz.max()), Z_EDGES)
    rb = np.digitize(rel(meta["r"], lr.min(), lr.max()), R_EDGES)
    cb = np.digitize(rel(meta["c"], lc.min(), lc.max()), C_EDGES)
    return (group * N_POS + zb * 24 + rb * 6 + cb).astype(np.int32)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    a = parse_args()
    if a.select:
        sel = select(a.seed)
        sel.to_csv(PILOT_CSV, index=False)
        print(sel.groupby(["role", "stratum", "group"]).size().to_string())
        print(f"wrote {PILOT_CSV} ({len(sel)} patients)")
        return
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(PILOT_CSV, dtype={"pid": str})
    if a.smoke:
        sel = pd.concat([sel[sel.role == "ref"].head(2), sel[sel.role == "query"].head(2)], ignore_index=True)
        a.pca_patients, a.pca_per_patient, a.dim = 2, 2000, 32
    device = torch.device(a.device)
    model = load_model(a, device)
    n_reg = model.config.num_register_tokens
    t0 = time.time()

    # 1. PCA on body tokens of the first reference patients (GE soft and Toshiba sharp alternate)
    refs = sel[sel.role == "ref"]
    pca_sel = pd.concat([refs[refs.group == GROUP_GE_SOFT].head((a.pca_patients + 1) // 2),
                         refs[refs.group == GROUP_TOSH_SHARP].head(a.pca_patients // 2)])
    rng = np.random.default_rng(a.seed)
    sample = []
    for i, hu, body, lung, hull, lobe, sec in loader(pca_sel, a):
        tok, _ = embed_body(model, hu.to(device), body.to(device), lung.to(device), hull.to(device),
                            lobe.to(device), a, n_reg)
        sample.append(tok[torch.from_numpy(rng.permutation(len(tok))[:a.pca_per_patient]).to(device)])
    X = torch.cat(sample).double()
    mean = X.mean(0)
    evals, evecs = torch.linalg.eigh(torch.cov((X - mean).T))
    order = torch.argsort(evals, descending=True)[:a.dim]
    W = evecs[:, order].float()
    expl = float(evals[order].sum() / evals.sum())
    pca = {"mean": mean.float(), "W": W}
    np.savez(out / "pca.npz", mean=mean.float().cpu().numpy(), components=W.cpu().numpy(), explained=expl)
    print(f"PCA on {len(X):,} body tokens of {len(pca_sel)} reference patients: {a.dim} dims explain {expl:.3f} "
          f"({time.time() - t0:.0f} s)", flush=True)
    del X, sample

    # 2. every patient's body tokens, projected
    toks, metas, n_tok = [], [], np.zeros(len(sel), np.int64)
    for done, (i, hu, body, lung, hull, lobe, sec) in enumerate(loader(sel, a)):
        tok, meta = embed_body(model, hu.to(device), body.to(device), lung.to(device), hull.to(device),
                               lobe.to(device), a, n_reg, pca)
        meta["cell"] = position_cells(meta, int(sel.group.iloc[i]))
        toks.append(F.normalize(tok.float(), dim=1).half().cpu())           # unit length: dot = cosine
        metas.append(meta)
        n_tok[i] = len(tok)
        if done % 25 == 0 or done == len(sel) - 1:
            print(f"  embedded {done + 1}/{len(sel)} ({sel.pid.iloc[i]}: {len(tok):,} body tokens, "
                  f"{meta['hull'].sum():,} hull, {meta['lung'].sum():,} lung; load {sec:.1f} s) "
                  f"{time.time() - t0:.0f} s", flush=True)
    T = torch.cat(toks)
    offsets = np.concatenate([[0], np.cumsum(n_tok)])
    M = {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}
    M["body"] = np.ones(len(T), bool)
    owner = np.repeat(np.arange(len(sel)), n_tok)
    is_ref = (sel.role == "ref").to_numpy()[owner]

    # 3. d1 per version: queries and reference patients (leave own patient out) vs reference tokens
    TD = T.to(device)
    owner_t = torch.from_numpy(owner).to(device)
    d1 = {}
    for v in FLAGS:
        res = np.full(len(T), np.nan, np.float16)
        flag = M[v]
        for cell in np.unique(M["cell"][flag]):
            in_cell = flag & (M["cell"] == cell)
            bank = np.flatnonzero(in_cell & is_ref)
            qry = np.flatnonzero(in_cell)
            if len(bank) == 0:
                continue
            B = TD[torch.from_numpy(bank).to(device)]
            bo = owner_t[torch.from_numpy(bank).to(device)]
            for s in range(0, len(qry), a.query_chunk):
                qi = torch.from_numpy(qry[s:s + a.query_chunk]).to(device)
                sim = TD[qi] @ B.T                                          # fp16, cosine
                sim[owner_t[qi][:, None] == bo[None, :]] = -2.0            # never the patient's own tokens
                best = sim.max(1).values.float()
                d = torch.where(best > -1.5, 1.0 - best, torch.full_like(best, float("nan")))  # no other patient in cell
                res[qry[s:s + a.query_chunk]] = d.cpu().numpy().astype(np.float16)
        d1[v] = res
        print(f"  scored version {v}: {np.isfinite(res).sum():,} tokens ({time.time() - t0:.0f} s)", flush=True)

    # 4. normal reference: 99th percentile of reference patients' d1, per scanner group and version
    thr99 = {}
    for v in FLAGS:
        for g in sorted(sel.group.unique()):
            m = is_ref & M[v] & (sel.group.to_numpy()[owner] == g) & np.isfinite(d1[v])
            thr99[f"{v}_{g}"] = float(np.percentile(d1[v][m].astype(np.float32), 99)) if m.any() else float("nan")
    np.save(out / "tokens.npy", T.numpy())
    np.savez(out / "meta.npz", pid=sel.pid.to_numpy().astype("U6"), offsets=offsets,
             **{k: M[k] for k in ("z", "r", "c", "lobe", "lung", "hull", "cell")},
             **{f"d1_{v}": d1[v] for v in FLAGS})
    sel.to_csv(out / "pilot.csv", index=False)
    (out / "run.json").write_text(json.dumps({
        "thr99": thr99, "pca_explained": expl, "dim": a.dim, "n_tokens": int(len(T)),
        "weights_dir": a.weights_dir, "random_init": a.random_init, "smoke": a.smoke,
        "seconds": round(time.time() - t0)}, indent=1))
    print(f"done: {len(T):,} tokens, thr99 {json.dumps({k: round(v, 3) for k, v in thr99.items()})}; "
          f"{time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
