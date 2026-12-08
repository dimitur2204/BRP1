#!/usr/bin/env python3
"""S11 -- anomaly score of every lung token (AnomalyDINO-style, matched by zone and scanner).

Input: the S10 tokens (128 PCA dims, float16) and their metadata. Every token gets the cosine
distance to its nearest tokens in a reference ("memory bank") of normal tokens:
  reference  tokens of train-split patients whose T0 read has no non-calcified nodule
             >= 4 mm (ctab code 51). Radiology reads only, no cancer outcome. Val and test
             patients are never in it.
  cell       a token is only compared with reference tokens of the same cell:
               zone   lobe (1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL; rim tokens without a lobe take
                      the lobe of the patient's nearest lobed token) x edge / inner
                      (edge_mm <= --edge-mm: next to the lung surface, incl. the hilum)
               scanner manufacturer x kernel family (soft / sharp), 8 groups
             Cells with more than --bank-max reference tokens are randomly subsampled.
  distance   1 - cosine similarity on L2-normalised PCA tokens; never against the
             patient's own tokens (leave-own-patient-out for reference patients).
             d1 = to the nearest token (AnomalyDINO), dk = mean over the k nearest.
Writes <tokens stem>.anomaly.npz (write-once, provenance sidecar, lungcancer/store.py):
  per token  d1, dk (float16), zone (uint8 0-9), cell (uint8)
  per patient group (scanner group index), ref (in the reference)
  per cell   bank_size, thr99 (99th percentile of d1 over reference patients' tokens)

Usage:
    sbatch slurm/submit_s11_anomaly.sh                        # 1 GPU, ~15-30 min
    env/.venv/bin/python -m lungcancer.anomaly.s11_anomaly --limit 40 --device cpu --out <scratch>/a.npz   # smoke
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from lungcancer.nlst import COHORT_CSV, DATA, PRSN_CSV
from lungcancer.store import save_npz

EMB_DIR = DATA / "embeddings"
CTAB_CSV = PRSN_CSV.parent / "nlst_780_ctab_idc_20210527.csv"
N_ZONES = 10                        # 5 lobes x (edge, inner)
GROUPS = ("GE soft", "GE sharp", "Siemens soft", "Siemens sharp", "Philips soft", "Philips sharp",
          "Toshiba soft", "Toshiba sharp")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default=str(EMB_DIR / "dinov3_tokens_lung_1mm.npz"), help="S10 metadata file")
    ap.add_argument("--out", help="default: <tokens stem>.anomaly.npz")
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--bank-max", type=int, default=300_000, help="max reference tokens per cell")
    ap.add_argument("--edge-mm", type=float, default=10.0, help="edge zone: distance to the lung surface <= this")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-bank-patients", type=int, default=20,
                    help="a cell with fewer reference patients uses its zone over all scanner groups")
    ap.add_argument("--query-chunk", type=int, default=4096)
    ap.add_argument("--patients-per-batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N patients only (smoke test)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def scanner_group(manufacturer: str, kernel: str) -> int:
    """Manufacturer x kernel family. Soft: GE STANDARD; Siemens B <= 40 (and plain "B");
    Philips A/B; Toshiba FC01-FC20. Everything else of that manufacturer is sharp."""
    m, k = manufacturer.upper(), kernel.upper()
    if m.startswith("GE"):
        return 0 if k in ("STANDARD", "SOFT") else 1
    if m.startswith("SIEMENS"):
        num = "".join(ch for ch in k if ch.isdigit())
        return 2 if (not num or int(num) <= 40) else 3
    if m.startswith("PHILIPS"):
        return 4 if k in ("A", "B") else 5
    if m.startswith("TOSHIBA"):
        num = "".join(ch for ch in k if ch.isdigit())
        return 6 if (num and int(num) <= 20) else 7
    raise ValueError(f"unknown manufacturer {manufacturer!r}")


def fill_rim_lobes(lobe: np.ndarray, z, r, c, offsets: np.ndarray) -> np.ndarray:
    """Tokens without a lobe (the dilated rim) take the lobe of the patient's nearest lobed token."""
    lobe = lobe.copy()
    for p in range(len(offsets) - 1):
        s, e = offsets[p], offsets[p + 1]
        lb = lobe[s:e]
        miss = lb == 0
        if not miss.any():
            continue
        xyz = np.stack([z[s:e] * 2.0, r[s:e] * 16.0, c[s:e] * 16.0], 1)        # mm
        if (~miss).any():
            _, j = cKDTree(xyz[~miss]).query(xyz[miss])
            lb[miss] = lb[~miss][j]
        else:
            lb[miss] = 1
        lobe[s:e] = lb
    return lobe


def main() -> None:
    a = parse_args()
    tok_meta = Path(a.tokens)
    out = Path(a.out) if a.out else tok_meta.with_suffix("").with_suffix(".anomaly.npz")
    if out.exists():
        raise SystemExit(f"{out} exists; outputs are write-once -- choose a new --out")
    t0 = time.time()
    m = np.load(tok_meta)
    offsets, pid = m["offsets"], m["pid"].astype(str)
    tokens = np.load(tok_meta.with_suffix("").with_suffix(".tokens.npy"), mmap_mode="r")
    n_pat = len(pid) if not a.limit else a.limit
    n_tok = int(offsets[n_pat])
    offsets = offsets[: n_pat + 1]
    print(f"{n_pat} patients, {n_tok} tokens x {tokens.shape[1]}", flush=True)

    cohort = pd.read_csv(a.cohort, dtype={"pid": str}).set_index("pid").loc[pid[:n_pat]]
    ctab = pd.read_csv(CTAB_CSV, dtype={"pid": str})
    nodule_t0 = set(ctab.loc[(ctab["study_yr"] == 0) & (ctab["sct_ab_desc"] == 51), "pid"])
    group = np.array([scanner_group(mf, k) for mf, k in zip(cohort["manufacturer"], cohort["kernel"])], np.uint8)
    ref = ((cohort["split"] == "train") & ~cohort.index.isin(nodule_t0)).to_numpy()
    print(f"reference patients {ref.sum()}; scanner groups (patients / reference): "
          + ", ".join(f"{g} {int((group == i).sum())}/{int((ref & (group == i)).sum())}" for i, g in enumerate(GROUPS)),
          flush=True)

    lobe = fill_rim_lobes(m["lobe"][:n_tok], m["z"][:n_tok], m["r"][:n_tok], m["c"][:n_tok], offsets)
    zone = ((lobe.astype(np.int64) - 1) * 2 + (m["edge_mm"][:n_tok] > a.edge_mm)).astype(np.uint8)
    pat_of_tok = np.repeat(np.arange(n_pat), np.diff(offsets))
    cell = (group[pat_of_tok].astype(np.int64) * N_ZONES + zone).astype(np.uint8)
    n_cells = len(GROUPS) * N_ZONES
    print(f"zones and cells assigned ({time.time() - t0:.0f} s)", flush=True)

    # ── reference bank per cell (cells with too few reference patients fall back to their zone) ──
    device = torch.device(a.device)
    dt = torch.float16 if device.type == "cuda" else torch.float32
    rng = np.random.default_rng(a.seed)
    is_ref_tok = ref[pat_of_tok]
    order = np.argsort(cell, kind="stable")                    # token indices grouped by cell, sorted within
    bounds = np.searchsorted(cell[order], np.arange(n_cells + 1))
    zone_pick, pick, fallback = {}, {}, np.zeros(n_cells, bool)
    for k in range(n_cells):                                   # 1. choose the bank rows (metadata only)
        members = order[bounds[k]:bounds[k + 1]]
        if len(members) == 0:
            continue
        idx = members[is_ref_tok[members]]
        if len(np.unique(pat_of_tok[idx])) < a.min_bank_patients:
            zk = k % N_ZONES
            if zk not in zone_pick:
                zidx = np.flatnonzero(is_ref_tok & (zone == zk))
                if len(zidx) > a.bank_max:
                    zidx = np.sort(rng.choice(zidx, a.bank_max, replace=False))
                zone_pick[zk] = zidx
            pick[k], fallback[k] = zone_pick[zk], True
        else:
            pick[k] = np.sort(rng.choice(idx, a.bank_max, replace=False)) if len(idx) > a.bank_max else idx
    rows = np.unique(np.concatenate(list(pick.values())))      # 2. read them in one sequential pass
    vec = np.empty((len(rows), tokens.shape[1]), np.float16)
    chunk = 1 << 22
    for c0 in range(0, n_tok, chunk):
        lo, hi = np.searchsorted(rows, c0), np.searchsorted(rows, min(c0 + chunk, n_tok))
        if hi > lo:
            vec[lo:hi] = np.asarray(tokens[c0:min(c0 + chunk, n_tok)])[rows[lo:hi] - c0]
    bank, bank_pat, bank_size = {}, {}, np.zeros(n_cells, np.int64)
    for k, idx in pick.items():                                # 3. per-cell normalised banks on the device
        v = torch.from_numpy(vec[np.searchsorted(rows, idx)].astype(np.float32))
        bank[k] = torch.nn.functional.normalize(v, dim=1).to(device, dt)
        bank_pat[k] = pat_of_tok[idx]                          # sorted (idx sorted)
        bank_size[k] = len(idx)
    del vec
    if fallback.any():
        print(f"WARNING: {int(fallback.sum())} cells had < {a.min_bank_patients} reference patients and use "
              f"their zone over all scanner groups: {np.flatnonzero(fallback).tolist()}", flush=True)
    print(f"bank: {int(bank_size.sum())} tokens in {len(bank)} cells (max {int(bank_size.max())}, "
          f"min non-empty {int(bank_size[bank_size > 0].min())}) ({time.time() - t0:.0f} s)", flush=True)

    # ── score every token ────────────────────────────────────────────────────
    d1 = np.zeros(n_tok, np.float16)
    dk = np.zeros(n_tok, np.float16)
    for p0 in range(0, n_pat, a.patients_per_batch):
        p1 = min(p0 + a.patients_per_batch, n_pat)
        s, e = int(offsets[p0]), int(offsets[p1])
        q_all = torch.nn.functional.normalize(torch.from_numpy(np.asarray(tokens[s:e], dtype=np.float32)), dim=1)
        q_all = q_all.to(device, dt)
        cells_b, pats_b = cell[s:e], pat_of_tok[s:e]
        for k in np.unique(cells_b):
            rows = np.flatnonzero(cells_b == k)                         # patient order
            B, bp = bank[k], bank_pat[k]
            for c0 in range(0, len(rows), a.query_chunk):
                rr = rows[c0: c0 + a.query_chunk]
                sim = q_all[torch.from_numpy(rr).to(device)] @ B.T            # (q, bank)
                qp = pats_b[rr]
                for p in np.unique(qp):                                 # leave own patient out
                    if not ref[p]:
                        continue
                    lo, hi = np.searchsorted(bp, p), np.searchsorted(bp, p, side="right")
                    if hi > lo:
                        qi = np.flatnonzero(qp == p)
                        sim[qi[0]: qi[-1] + 1, lo:hi] = -2.0
                top = sim.topk(a.k, dim=1).values.float()                # (q, k), descending
                if bool((top[:, -1] < -1.5).any()):
                    raise SystemExit(f"cell {k}: fewer than k={a.k} reference tokens from other patients")
                d1[s + rr] = (1.0 - top[:, 0]).cpu().numpy()
                dk[s + rr] = (1.0 - top.mean(1)).cpu().numpy()
        if (p0 // a.patients_per_batch) % 25 == 0 or p1 == n_pat:
            print(f"{p1}/{n_pat} patients ({time.time() - t0:.0f} s)", flush=True)

    assert np.isfinite(d1).all() and np.isfinite(dk).all() and d1.max() <= 2.0
    thr99 = np.full(n_cells, np.nan, np.float32)
    for k in range(n_cells):
        sel = is_ref_tok & (cell == k)
        if sel.any():
            thr99[k] = np.percentile(d1[sel].astype(np.float32), 99)
    save_npz(out, d1=d1, dk=dk, zone=zone, cell=cell, lobe_filled=lobe, group=group, ref=ref,
             pid=pid[:n_pat], bank_size=bank_size, bank_fallback=fallback, thr99=thr99, groups=np.array(GROUPS),
             config=np.array(str(vars(a))),
             notes=f"S11 anomaly distances of {n_tok} tokens; reference {int(ref.sum())} patients")
    print(f"wrote {out} ({time.time() - t0:.0f} s); d1 median {np.median(d1):.3f}, 99th pct "
          f"{np.percentile(d1, 99):.3f}", flush=True)


if __name__ == "__main__":
    main()
