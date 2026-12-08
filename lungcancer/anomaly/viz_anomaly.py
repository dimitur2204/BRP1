"""Show the S11 anomaly scores of one patient on their CT, to see where anomaly pooling looks.

Uses the stored S10 lung tokens (DINOv3 ViT-L/16, 1 mm pixels, 2 mm slices, 16 mm patches) and
their S11 nearest-neighbour distances `d1` (1 - cosine to the closest token of nodule-free train
patients in the same lobe/edge zone and scanner group). The CT is rebuilt with S10's own loader,
so the slices are exactly the ones the model saw (radiological view: rows anterior -> posterior,
columns patient right -> left; slice 0 = inferior).

  --mode overview   montage of axial slices with d1 on every scored patch (find the lesion here)
  --mode detail     one slice (--slice): CT, which patches were scored, d1 per patch, and where
                    this patient's d1 sits against the whole cohort's distribution

Example (login node, ~2 min, most of it importing torch):
  env/.venv/bin/python -m lungcancer.anomaly.viz_anomaly --pid 102806 --mode overview
  env/.venv/bin/python -m lungcancer.anomaly.viz_anomaly --pid 102806 --mode detail --slice 80
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from lungcancer.nlst import COHORT_CSV, DATA, FIGS                                        # noqa: E402
from lungcancer.foundation.s8_embed_dinov3 import PATCH                                               # noqa: E402
from lungcancer.foundation.s8_embed_fullct import load_cohort, to_slices                              # noqa: E402
from lungcancer.anomaly.s10_embed_tokens import LOBE_NAMES, TokenCT                                # noqa: E402

EMB = DATA / "embeddings"
OUT = FIGS / "anomaly_viz"
LUNG_WIN = (-1350.0, 150.0)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", required=True)
    ap.add_argument("--mode", choices=("overview", "detail", "neighbours", "compare"), default="overview")
    ap.add_argument("--n-query", type=int, default=3, help="solid patches queried in --mode neighbours")
    ap.add_argument("--rc", help="query patches 'r,c;r,c' on --slice (default: solid patches near their centroid)")
    ap.add_argument("--label", help="title of the patient row in --mode compare")
    ap.add_argument("--pid2", help="healthy comparison for --mode compare (default: auto-picked)")
    ap.add_argument("--n-nn", type=int, default=4, help="neighbours shown per query")
    ap.add_argument("--n-bank", type=int, default=1000, help="reference patients searched")
    ap.add_argument("--slice", type=int, help="slice index for --mode detail")
    ap.add_argument("--n-panels", type=int, default=20)
    ap.add_argument("--vmax", type=float, default=0.25, help="top of the d1 colour scale")
    return ap.parse_args()


def load_patient(pid: str):
    """Per-token z/r/c/lobe/d1 of one patient, the cohort's d1 quantiles, and its CT box."""
    meta = np.load(EMB / "dinov3_tokens_lung_1mm.npz")
    pids = meta["pid"]
    i = int(np.flatnonzero(pids == pid)[0])
    off = meta["offsets"]
    sl = slice(int(off[i]), int(off[i + 1]))
    tok = {k: meta[k][sl] for k in ("z", "r", "c", "lobe", "edge_mm")}
    an = np.load(EMB / "dinov3_tokens_lung_1mm.anomaly.npz")
    assert an["pid"][i] == pid
    d1_all = an["d1"]
    tok["d1"] = d1_all[sl].astype(np.float32)
    rng = np.random.default_rng(0)
    sample = d1_all[rng.integers(0, len(d1_all), 2_000_000)].astype(np.float32)
    q = {p: float(np.quantile(sample, p / 100)) for p in (50, 90, 99, 99.9)}

    a = argparse.Namespace(cohort=str(COHORT_CSV), pixel_mm=1.0, slice_mm=2.0,
                           box_mm=(400.0, 320.0, 320.0), year=0)
    cohort = load_cohort(a).set_index("pid")
    row = cohort.loc[pid]
    ds = TokenCT([pid], np.array([row["row"]]), row[["centre_x", "centre_y", "centre_z"]].to_numpy(float)[None], a)
    _, hu, body, lung, lobe, edge, qc, _ = ds[0]
    ct = {"hu": to_slices(hu).numpy(), "lung": to_slices(lung).numpy().astype(bool),
          "lobe": to_slices(lobe).numpy()}
    return tok, q, ct, row


def d1_map(tok, shape) -> np.ndarray:
    """(Z, R, C) d1 per patch; NaN = not scored (< 50 % lung)."""
    Z, Y, X = shape
    m = np.full((Z, Y // PATCH, X // PATCH), np.nan, np.float32)
    m[tok["z"], tok["r"], tok["c"]] = tok["d1"]
    return m


def show_slice(ax, hu, dmap_s, lung_s, vmax, top=None, numbers=False, alpha=0.55):
    ax.imshow(hu, cmap="gray", vmin=LUNG_WIN[0], vmax=LUNG_WIN[1], interpolation="nearest")
    up = np.kron(dmap_s, np.ones((PATCH, PATCH)))
    im = ax.imshow(np.ma.masked_invalid(up), cmap="inferno", vmin=0.0, vmax=vmax, alpha=alpha,
                   interpolation="nearest")
    ax.contour(lung_s, levels=[0.5], colors="cyan", linewidths=0.6)
    if top is not None:
        for r, c in zip(*np.nonzero(top)):
            ax.add_patch(Rectangle((c * PATCH - 0.5, r * PATCH - 0.5), PATCH, PATCH, fill=False,
                                   ec="lime", lw=1.2))
    if numbers:
        for r, c in zip(*np.nonzero(~np.isnan(dmap_s))):
            ax.text(c * PATCH + PATCH / 2, r * PATCH + PATCH / 2, f"{dmap_s[r, c] * 100:.0f}",
                    ha="center", va="center", fontsize=4.5, color="white")
    ax.set_xticks([]), ax.set_yticks([])
    return im


def overview(pid, tok, q, ct, row, a):
    dmap = d1_map(tok, ct["hu"].shape)
    thr = np.quantile(tok["d1"], 0.99)                       # this patient's top 1 % (AnomalyDINO's score)
    zs = np.unique(tok["z"])
    pick = zs[np.linspace(0, len(zs) - 1, a.n_panels).round().astype(int)]
    ncol = 5
    fig, axes = plt.subplots(int(np.ceil(len(pick) / ncol)), ncol, figsize=(ncol * 3.6, np.ceil(len(pick) / ncol) * 3.1))
    for ax, z in zip(axes.flat, pick):
        im = show_slice(ax, ct["hu"][z], dmap[z], ct["lung"][z], a.vmax, top=dmap[z] >= thr)
        n_top = int(np.nansum(dmap[z] >= thr))
        ax.set_title(f"slice {z}  (top-1% patches: {n_top})", fontsize=8)
    for ax in axes.flat[len(pick):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label="d1 = distance to nearest normal patch")
    fig.suptitle(f"{pid}: anomaly d1 per scored lung patch (green = this patient's top 1 %, cyan = lung mask)\n"
                 f"event {int(row['event'])}, time {int(row['time'])} d; patient top-1% threshold {thr:.3f}; "
                 f"cohort median {q[50]:.3f}, 99th pct {q[99]:.3f}", fontsize=10)
    return fig


def detail(pid, tok, q, ct, row, a):
    z = a.slice
    dmap = d1_map(tok, ct["hu"].shape)
    thr = np.quantile(tok["d1"], 0.99)
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.6), gridspec_kw={"width_ratios": [1, 1, 1, 0.8]})
    ax[0].imshow(ct["hu"][z], cmap="gray", vmin=LUNG_WIN[0], vmax=LUNG_WIN[1])
    ax[0].contour(ct["lung"][z], levels=[0.5], colors="cyan", linewidths=0.7)
    ax[0].set_title(f"CT slice {z}, lung window; cyan = dilated lung mask", fontsize=9)
    ax[0].set_xticks([]), ax[0].set_yticks([])
    # which patches were scored at all
    ax[1].imshow(ct["hu"][z], cmap="gray", vmin=LUNG_WIN[0], vmax=LUNG_WIN[1])
    lung_frac = ct["lung"][z].reshape(dmap.shape[1], PATCH, dmap.shape[2], PATCH).mean((1, 3))
    for r in range(dmap.shape[1]):
        for c in range(dmap.shape[2]):
            if lung_frac[r, c] > 0:
                scored = lung_frac[r, c] >= 0.5
                ax[1].add_patch(Rectangle((c * PATCH - 0.5, r * PATCH - 0.5), PATCH, PATCH, fill=False,
                                          ec="lime" if scored else "red", lw=0.8 if scored else 1.2))
    ax[1].set_title("16 mm patches: green = scored (>= 50 % lung), red = dropped", fontsize=9)
    ax[1].set_xticks([]), ax[1].set_yticks([])
    im = show_slice(ax[2], ct["hu"][z], dmap[z], ct["lung"][z], a.vmax, top=dmap[z] >= thr, numbers=True)
    ax[2].set_title("d1 x 100 per scored patch (green box = patient's top 1 %)", fontsize=9)
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    # distribution
    ax[3].hist(tok["d1"], bins=80, color="0.6", density=True, label=f"all {len(tok['d1']):,} patches of {pid}")
    sl = dmap[z][~np.isnan(dmap[z])]
    for v in sl:
        ax[3].axvline(v, color="tab:orange", lw=0.4, alpha=0.6)
    for p, ls in ((50, ":"), (99, "--"), (99.9, "-.")):
        ax[3].axvline(q[p], color="k", ls=ls, lw=1, label=f"cohort {p}th pct {q[p]:.3f}")
    ax[3].axvline(thr, color="lime", lw=1.5, label=f"patient top-1% cut {thr:.3f}")
    ax[3].set_xlabel("d1"), ax[3].set_ylabel("density")
    ax[3].set_title(f"orange = the {len(sl)} scored patches on this slice", fontsize=9)
    ax[3].legend(fontsize=7)
    lobes = ", ".join(f"{LOBE_NAMES[l]}" for l in np.unique(ct["lobe"][z]) if l)
    fig.suptitle(f"{pid}, slice {z} (lobes here: {lobes}); event {int(row['event'])}, time {int(row['time'])} d",
                 fontsize=10)
    return fig


def load_ct(pid: str, cohort):
    a = argparse.Namespace(pixel_mm=1.0, slice_mm=2.0, box_mm=(400.0, 320.0, 320.0), year=0)
    row = cohort.loc[pid]
    ds = TokenCT([pid], np.array([row["row"]]), row[["centre_x", "centre_y", "centre_z"]].to_numpy(float)[None], a)
    return to_slices(ds[0][1]).numpy()


def crop(hu, z, r, c, half=40):
    """A 2*half px window of slice z centred on patch (r, c), padded with air."""
    cy, cx = r * PATCH + PATCH // 2, c * PATCH + PATCH // 2
    pad = np.pad(hu[z], half, constant_values=-1000)
    return pad[cy:cy + 2 * half, cx:cx + 2 * half]


def neighbours(pid, tok, q, ct, row, a):
    """Nearest reference patches (same S11 cell, nodule-free train patients) of the solid patches
    on --slice and of that slice's highest-d1 patch, shown as CT crops."""
    meta = np.load(EMB / "dinov3_tokens_lung_1mm.npz")
    an = np.load(EMB / "dinov3_tokens_lung_1mm.anomaly.npz")
    off, pids = meta["offsets"], meta["pid"]
    i = int(np.flatnonzero(pids == pid)[0])
    cell_all = an["cell"]
    zall, rall, call = meta["z"], meta["r"], meta["c"]
    X = np.load(EMB / "dinov3_tokens_lung_1mm.tokens.npy", mmap_mode="r")

    # queries: solid patches on the slice (mean HU > -300), closest to their centroid, + the top-d1 patch
    z = a.slice
    on = np.flatnonzero(tok["z"] == z)
    hu_p = ct["hu"][z].reshape(ct["hu"].shape[1] // PATCH, PATCH, ct["hu"].shape[2] // PATCH, PATCH).mean((1, 3))
    solid = on[hu_p[tok["r"][on], tok["c"][on]] > -300]
    if a.rc:
        want_rc = {tuple(int(v) for v in x.split(",")) for x in a.rc.split(";")}
        solid = np.array([k for k in on if (tok["r"][k], tok["c"][k]) in want_rc], int)
    elif len(solid):
        cen = np.array([tok["r"][solid].mean(), tok["c"][solid].mean()])
        dist = np.hypot(tok["r"][solid] - cen[0], tok["c"][solid] - cen[1])
        solid = solid[np.argsort(dist)[:a.n_query]]
    hot = on[np.argmax(tok["d1"][on])]
    queries = list(solid) + [hot]
    labels = ["chosen" if a.rc else "solid"] * len(solid) + ["slice max d1"]

    rng = np.random.default_rng(1)
    ref = np.flatnonzero(an["ref"])
    bank_p = rng.choice(ref, min(a.n_bank, len(ref)), replace=False)
    print(f"bank: {len(bank_p)} reference patients (of {len(ref)}); reading their tokens ...", flush=True)
    qrows = off[i] + np.array(queries)
    qcell = cell_all[qrows]
    want = set(qcell.tolist())
    bx, bid = [], []
    for p in np.sort(bank_p):
        rows = np.arange(off[p], off[p + 1])
        keep = rows[np.isin(cell_all[rows], list(want))]
        if len(keep):
            bx.append(np.asarray(X[keep[0]:keep[-1] + 1], np.float32)[keep - keep[0]])
            bid.append(keep)
    bx, bid = np.concatenate(bx), np.concatenate(bid)
    bx /= np.linalg.norm(bx, axis=1, keepdims=True)
    qx = np.asarray(X[qrows], np.float32)
    qx /= np.linalg.norm(qx, axis=1, keepdims=True)
    tok_pid = np.searchsorted(off, bid, side="right") - 1

    results = []
    for k, (qi, qc) in enumerate(zip(queries, qcell)):
        m = cell_all[bid] == qc
        d = 1 - bx[m] @ qx[k]
        nn = np.argsort(d)[:a.n_nn]
        results.append([(int(tok_pid[m][j]), int(bid[m][j]), float(d[j])) for j in nn])

    from lungcancer.foundation.s8_embed_fullct import load_cohort as _lc
    cohort = _lc(argparse.Namespace(cohort=str(COHORT_CSV))).set_index("pid")
    ct_cache = {}
    fig, axes = plt.subplots(len(queries), 1 + a.n_nn, figsize=(2.6 * (1 + a.n_nn), 2.8 * len(queries)))
    axes = np.atleast_2d(axes)
    for k, qi in enumerate(queries):
        ax = axes[k, 0]
        ax.imshow(crop(ct["hu"], z, tok["r"][qi], tok["c"][qi]), cmap="gray", vmin=-1000, vmax=200)
        ax.add_patch(Rectangle((40 - PATCH / 2 - .5, 40 - PATCH / 2 - .5), PATCH, PATCH, fill=False, ec="lime", lw=1.5))
        ax.set_title(f"{pid} query ({labels[k]})\nstored d1 {tok['d1'][qi]:.3f}, "
                     f"{LOBE_NAMES[tok['lobe'][qi]]}, edge {tok['edge_mm'][qi]} mm", fontsize=7)
        for j, (p, rowid, d) in enumerate(results[k]):
            pp = str(pids[p])
            if pp not in ct_cache:
                ct_cache[pp] = load_ct(pp, cohort)
            ax = axes[k, 1 + j]
            ax.imshow(crop(ct_cache[pp], zall[rowid], rall[rowid], call[rowid]), cmap="gray", vmin=-1000, vmax=200)
            ax.add_patch(Rectangle((40 - PATCH / 2 - .5, 40 - PATCH / 2 - .5), PATCH, PATCH, fill=False, ec="cyan", lw=1.5))
            ax.set_title(f"normal {pp}, slice {zall[rowid]}\n1 - cos = {d:.3f}", fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{pid} slice {z}: each row = one patch (green) and its nearest patches (cyan) among "
                 f"{len(bank_p)} nodule-free reference patients, same lobe/edge zone and scanner group\n"
                 f"80 mm crops, window -1000..200 HU", fontsize=9)
    return fig


def pick_healthy(pid: str, row) -> str:
    """A val patient read 'negative, no significant abnormalities' at T0, never diagnosed, with no
    T0 ctab finding, in the same S11 scanner group, with the closest lung volume."""
    import pandas as pd
    d = DATA / "external/nlst_780/nlst_780"
    prsn = pd.read_csv(d / "nlst_780_prsn_idc_20210527.csv", usecols=["pid", "scr_res0"], dtype={"pid": str})
    ab = pd.read_csv(d / "nlst_780_ctab_idc_20210527.csv", usecols=["pid", "study_yr"], dtype={"pid": str})
    an = np.load(EMB / "dinov3_tokens_lung_1mm.anomaly.npz")
    group = dict(zip(an["pid"], an["group"]))
    c = pd.read_csv(COHORT_CSV, dtype={"pid": str}).merge(prsn, on="pid")
    c = c[(c.split == "val") & (c.event == 0) & (c.scr_res0 == 1)
          & ~c.pid.isin(ab.loc[ab.study_yr == 0, "pid"]) & (c.pid.map(group) == group[pid])]
    return c.iloc[(c.lung_ml - row["lung_ml"]).abs().argsort().iloc[0]]["pid"]


def compare(pid, tok, q, ct, row, a):
    """Two rows, same layout: the patient at --slice and a healthy patient at the same relative
    height in the lung. Plain CT | colour = how unusual each patch is | all patches' scores."""
    pid2 = a.pid2 or pick_healthy(pid, row)
    tok2, _, ct2, row2 = load_patient(pid2)
    # same height = same share of the lung below the slice (lung bases are thin, so not a plain z ratio)
    cum1 = np.cumsum(np.bincount(tok["z"], minlength=256)) / len(tok["z"])
    cum2 = np.cumsum(np.bincount(tok2["z"], minlength=256)) / len(tok2["z"])
    z2 = int(np.searchsorted(cum2, cum1[a.slice]))
    cut = q[99]
    fig, ax = plt.subplots(2, 3, figsize=(18, 11), gridspec_kw={"width_ratios": [1, 1, 0.9]}, layout="constrained")
    bins = np.linspace(0, 0.42, 85)
    rows = ((pid, tok, ct, row, a.slice, a.label or f"patient {pid}"),
            (pid2, tok2, ct2, row2, z2, "healthy patient (screen negative, no findings, no cancer)"))
    for k, (p, t, c, rw, z, who) in enumerate(rows):
        dm = d1_map(t, c["hu"].shape)
        ax[k, 0].imshow(c["hu"][z], cmap="gray", vmin=-1000, vmax=200)
        ax[k, 0].set_title(f"{who}\n{p}, slice {z}: the CT", fontsize=10)
        im = show_slice(ax[k, 1], c["hu"][z], dm[z], c["lung"][z], a.vmax, top=dm[z] >= cut, alpha=0.6)
        ax[k, 1].set_title("unusualness of each 16 mm square\n(green box = past the cohort's top-1 % line)",
                           fontsize=9)
        score = float(np.sort(t["d1"])[-max(1, len(t["d1"]) // 100):].mean())
        share = float((t["d1"] >= cut).mean())
        ax[k, 2].hist(t["d1"], bins=bins, color="0.6", label="all lung squares")
        ymax = ax[k, 2].get_ylim()[1]
        on = dm[z][~np.isnan(dm[z])]
        ax[k, 2].plot(on, np.full(len(on), -0.04 * ymax), "|", color="tab:orange", ms=10,
                      label="squares on the slice shown")
        if k == 0 and a.rc:
            rr, cc = zip(*[(int(v.split(",")[0]), int(v.split(",")[1])) for v in a.rc.split(";")])
            box = dm[z][min(rr):max(rr) + 1, min(cc):max(cc) + 1]
            tum = box[~np.isnan(box)]                        # scored squares in the marked box
            ax[k, 2].plot(tum, np.full(len(tum), -0.10 * ymax), "|", color="red", ms=10, mew=2,
                          label="scored squares in the lesion box")
        ax[k, 2].set_ylim(-0.14 * ymax, ymax)
        ax[k, 2].axvline(cut, color="lime", lw=2, label=f"cohort top-1 % line ({cut:.3f})")
        ax[k, 2].set_title(f"all {len(t['d1']):,} lung squares of this patient\n"
                           f"patient score (mean of its top 1 %) = {score:.3f}; {share:.1%} of squares past the line",
                           fontsize=9)
        ax[k, 2].set_xlabel("unusualness d1 (distance to the closest normal square)")
        ax[k, 2].legend(fontsize=8)
        for x in ax[k, :2]:
            x.set_xticks([]), x.set_yticks([])
    if a.rc:                                                   # mark the lesion on the top row
        rr = [int(x.split(",")[0]) for x in a.rc.split(";")]
        cc = [int(x.split(",")[1]) for x in a.rc.split(";")]
        for x in ax[0, :2]:
            x.add_patch(Rectangle((min(cc) * PATCH - 12, min(rr) * PATCH - 12), (max(cc) - min(cc) + 1) * PATCH + 24,
                                  (max(rr) - min(rr) + 1) * PATCH + 24, fill=False, ec="red", lw=1.5, ls="--"))
            x.text(min(cc) * PATCH - 12, min(rr) * PATCH - 18, "tumour", color="red", fontsize=9)
    fig.colorbar(im, ax=ax[:, 1], shrink=0.5, location="left", label="d1 (dark = normal-looking, bright = unusual)")
    fig.suptitle("How to read: each scored lung square (>= 50 % inside the lung mask) is coloured by how far it is from the closest "
                 "square of a nodule-free person\n(dark = a normal-looking match exists, bright = unusual). Squares outside the "
                 "lung mask are not scored at all. Red box = the lesion the radiologist reported.", fontsize=10.5)
    return fig


def main() -> None:
    a = parse_args()
    if a.mode in ("detail", "neighbours", "compare") and a.slice is None:
        raise SystemExit(f"--mode {a.mode} needs --slice")
    tok, q, ct, row = load_patient(a.pid)
    print(f"{a.pid}: {len(tok['d1']):,} scored patches; d1 median {np.median(tok['d1']):.3f}, "
          f"top-1% cut {np.quantile(tok['d1'], 0.99):.3f}; cohort quantiles {q}", flush=True)
    fig = {"overview": overview, "detail": detail, "neighbours": neighbours, "compare": compare}[a.mode](a.pid, tok, q, ct, row, a)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / {"overview": f"{a.pid}_overview.png", "detail": f"{a.pid}_slice{a.slice:03d}.png",
                 "neighbours": f"{a.pid}_slice{a.slice:03d}_neighbours.png",
                 "compare": f"{a.pid}_slice{a.slice:03d}_vs_healthy.png"}[a.mode]
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
