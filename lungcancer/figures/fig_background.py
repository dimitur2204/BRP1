#!/usr/bin/env python3
"""Background-chapter figures for the bachelor report (CPU, a few minutes).

One train-split control (event = 0) is used for every CT figure, so the reader
sees the same person throughout. The figures are sized for one A4 column
(16 cm), use 8 pt fonts, Okabe-Ito colours and no titles (captions live in the
report). Each is saved as PNG (300 dpi) and PDF in --out, and --out/README.md
gets the suggested captions and the provenance (pid, slices, windows, seeds).

  1 ct_views       axial / coronal / sagittal lung-window slices, 2 cm scale bar
  2 ct_windows     one axial slice: full HU range, soft tissue (W400/L40), our lung window
  3 hu_histogram   HU histogram of the whole scan, lung voxels overlaid
  4 lung_mask      (a) the axial slice; (b) TotalSegmentator lobes + the 5 mm-dilated S2 mask outline;
                   (c) the model input itself (S2 cache, 2.5 mm voxels)
  5 ssl_views      DINO-style global / local augmented crops of one slice
  6 vit_patches    16-px patch grid: S8-full 1 mm/px vs S8 masked 1.25 mm/px (scale 2)
  7 censoring      swimmer plot of 15 sampled participants
  8 km_cohort      Kaplan-Meier cumulative incidence, whole cohort, numbers at risk
  9 pipeline       schematic of the frozen-encoder + Cox-probe approach

The images show one NLST participant's CT and individual follow-up times. They are
committed to the public repo by the user's decision (2026-12-07; NLST CT is public on TCIA).

Usage:
    env/.venv/bin/python -m lungcancer.figures.fig_background                 # all figures -> results/figs/background/
    env/.venv/bin/python -m lungcancer.figures.fig_background --only 4 6      # a subset
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402
from scipy import ndimage  # noqa: E402

from lungcancer.nlst import (AIR_HU, CACHE_INDEX, CACHE_NPY, COHORT_CSV, CT_DIR, FIGS, GRID, HU_HI, HU_LO,  # noqa: E402
                  LUNG_LABELS, MASK_DILATE_VOX, SEG_DIR, SPACING_MM)

# ── defaults ─────────────────────────────────────────────────────────────────
PID = 213085                  # train control: Siemens B30f, 1 mm slices, typical lung volume/density
EXCLUDE_PIDS = {107725, 133764}   # known duplicate scans
SEED = 20261207               # every random choice in this script

# ── style ────────────────────────────────────────────────────────────────────
CM = 1 / 2.54
WIDTH = 16 * CM
# Okabe-Ito (colour-blind safe)
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", vermillion="#D55E00", purple="#CC79A7", black="#000000", grey="#999999")
# TotalSegmentator "total" lobe labels (nlst.LUNG_LABELS)
LOBES = {12: ("right upper lobe", OI["orange"]), 13: ("right middle lobe", OI["yellow"]),
         14: ("right lower lobe", OI["purple"]), 10: ("left upper lobe", OI["sky"]),
         11: ("left lower lobe", OI["green"])}
SOFT_W, SOFT_L = 400.0, 40.0
EMPH_HU = -950.0
BONE_HU = (300.0, 1900.0)     # approximate: cancellous bone ~300+, cortical bone up to ~1900
PATCH = 16                    # DINOv3 ViT-L/16
FULLCT_BOX_MM = (400.0, 320.0)  # S8-full box L-R x A-P (S-I 320 mm not needed for one slice)
BODY_HU, BODY_OPEN_MM, OUTSIDE_HU = -500.0, 3.0, -1000.0  # S8-full body mask
AIR_U8 = float(1 + round((-1000.0 - HU_LO) / (HU_HI - HU_LO) * 254))  # S8: outside-mask -> 60


def set_style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  wrote {name}.png/.pdf", flush=True)


def panel_label(ax, s: str, x: float = 0.0, y: float = 1.0, color: str = "black") -> None:
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom",
            ha="left", color=color)


def off(ax) -> None:
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scale_bar(ax, mm: float, px_per_mm: float, color: str = "white", label: str | None = None) -> None:
    """Horizontal bar in data (pixel) coordinates, bottom-right of an imshow axis."""
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    L = mm * px_per_mm
    xe = x1 - 0.05 * (x1 - x0)
    yb = y1 - 0.06 * (y1 - y0)            # imshow: larger y is lower on screen
    ax.plot([xe - L, xe], [yb, yb], color=color, lw=2.0, solid_capstyle="butt")
    ax.text(xe - L / 2, yb - 0.025 * (y1 - y0), label or f"{mm / 10:g} cm", color=color,
            ha="center", va="bottom", fontsize=8)


def orient(ax, left: str, right: str, top: str, bottom: str, color: str = "white") -> None:
    kw = dict(transform=ax.transAxes, color=color, fontsize=8, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
    ax.text(0.025, 0.5, left, ha="left", va="center", **kw)
    ax.text(0.975, 0.5, right, ha="right", va="center", **kw)
    ax.text(0.5, 0.97, top, ha="center", va="top", **kw)
    ax.text(0.5, 0.03, bottom, ha="center", va="bottom", **kw)


# ── data ─────────────────────────────────────────────────────────────────────
class Scan:
    """CT + lobe mask of one participant, RAS canonical, with display helpers.
    Radiological axial view: rows anterior -> posterior, columns patient right -> left
    (in RAS +x is the patient's right, so the column axis is x reversed)."""

    def __init__(self, pid: int, cohort: pd.DataFrame):
        r = cohort.loc[cohort.pid == pid].iloc[0]
        assert r.split == "train" and r.event == 0, "the CT participant must be a train-split control"
        assert pid not in EXCLUDE_PIDS
        self.pid, self.row, self.meta = pid, int(r.row), r
        ct = nib.as_closest_canonical(nib.load(CT_DIR / f"{pid}_yr0.nii.gz"))
        seg = nib.as_closest_canonical(nib.load(SEG_DIR / f"{pid}_yr0" / "seg.nii.gz"))
        assert nib.aff2axcodes(ct.affine) == ("R", "A", "S")
        self.hu = np.asanyarray(ct.dataobj).astype(np.int16)
        self.seg = np.asanyarray(seg.dataobj).astype(np.uint8)
        assert self.hu.shape == self.seg.shape
        self.vox = np.array(ct.header.get_zooms()[:3], dtype=float)
        assert np.allclose(self.vox, (1.0, 1.0, 2.0)), self.vox
        self.lung = np.isin(self.seg, LUNG_LABELS)
        idx = np.argwhere(self.lung)
        self.centre = (idx.min(0) + idx.max(0)) / 2.0        # S2 lung-bbox centre (native voxels)
        ix = pd.read_csv(CACHE_INDEX).set_index("row").loc[self.row]
        assert int(ix.pid) == pid
        assert np.allclose(self.centre, [ix.centre_x, ix.centre_y, ix.centre_z])
        # mid-lung axial slice: closest to the lung-bbox centre with all 5 lobes >= 300 px
        areas = np.stack([(self.seg == lab).sum((0, 1)) for lab in LUNG_LABELS], 1)
        ok = np.where((areas >= 300).all(1))[0]
        self.z = int(ok[np.argmin(np.abs(ok - self.centre[2]))])
        self.y = int(round(np.argwhere(self.lung)[:, 1].mean()))          # coronal: lung centroid
        rl = np.argwhere(np.isin(self.seg, (12, 13, 14)))
        self.x = int(round(rl[:, 0].mean()))                               # sagittal: right-lung centroid
        self.check_orientation()

    # display transforms (all return arrays ready for imshow with origin="upper")
    def axial(self, a, z=None):
        return a[:, :, self.z if z is None else z].T[::-1, ::-1]           # rows A->P, cols R->L

    def coronal(self, a):
        return a[:, self.y, :].T[::-1, ::-1]                               # rows S->I, cols R->L

    def sagittal(self, a):
        return a[self.x, :, :].T[::-1, ::-1]                               # rows S->I, cols A->P

    def check_orientation(self) -> None:
        """Radiological convention: the right lung (3 lobes) must be on the image's left."""
        sl = self.axial(self.seg)
        cols = {lab: np.argwhere(sl == lab)[:, 1].mean() for lab in LUNG_LABELS}
        right = max(cols[12], cols[13], cols[14])
        left = min(cols[10], cols[11])
        assert right < left, f"orientation check failed: {cols}"
        n_right = len({12, 13, 14} & set(np.unique(self.seg)))
        n_left = len({10, 11} & set(np.unique(self.seg)))
        assert (n_right, n_left) == (3, 2)
        print(f"  orientation ok: right-lobe columns {[round(cols[k]) for k in (12, 13, 14)]} < "
              f"left-lobe columns {[round(cols[k]) for k in (10, 11)]}", flush=True)

    def cache_volume(self) -> tuple[np.ndarray, np.ndarray]:
        """The S2 uint8 input volume (2.5 mm) and the native coordinate of its voxel 0."""
        vol = np.asarray(np.load(CACHE_NPY, mmap_mode="r")[self.row])
        step = SPACING_MM / self.vox
        offset = self.centre - (np.array(GRID) - 1) / 2.0 * step
        return vol, offset

    def cache_mask_on_native_slice(self) -> np.ndarray:
        """S2 dilated lung mask (cache > 0) on the native axial slice self.z, nearest
        neighbour (as S8-full's lung_mask). Returns (X, Y) bool."""
        vol, _ = self.cache_volume()
        idx = []
        for ax, n in ((0, self.hu.shape[0]), (1, self.hu.shape[1])):
            mm = (np.arange(n) - self.centre[ax]) * self.vox[ax]
            idx.append(np.rint((GRID[ax] - 1) / 2.0 + mm / SPACING_MM).astype(int))
        cz = int(np.rint((GRID[2] - 1) / 2.0 + (self.z - self.centre[2]) * self.vox[2] / SPACING_MM))
        valid = (idx[0][:, None] >= 0) & (idx[0][:, None] < GRID[0]) & (idx[1][None] >= 0) & (idx[1][None] < GRID[1])
        sub = vol[np.ix_(np.clip(idx[0], 0, GRID[0] - 1), np.clip(idx[1], 0, GRID[1] - 1), [cz])][:, :, 0] > 0
        return sub & valid


def lung_window(a: np.ndarray) -> np.ndarray:
    return np.clip((a.astype(np.float32) - HU_LO) / (HU_HI - HU_LO), 0, 1)


def body_crop(s: Scan, margin: int = 8):
    """Row/col slices of the axial display that contain the body (HU > -500) of slice z."""
    b = s.axial(s.hu) > BODY_HU
    b = ndimage.binary_opening(b, iterations=3)
    r, c = np.where(b)
    return (slice(max(r.min() - margin, 0), r.max() + margin + 1),
            slice(max(c.min() - margin, 0), c.max() + margin + 1))


# ── figures ──────────────────────────────────────────────────────────────────
def fig1_views(s: Scan, out: Path) -> dict:
    ax_img = s.axial(s.hu)
    cor = s.coronal(s.hu)
    sag = s.sagittal(s.hu)
    # crop coronal/sagittal to the lungs +- 30 mm in z (avoid empty FOV)
    lz = np.where(s.lung.any((0, 1)))[0]
    zlo, zhi = max(lz.min() - 15, 0), min(lz.max() + 15, s.hu.shape[2] - 1)
    rows = slice(s.hu.shape[2] - 1 - zhi, s.hu.shape[2] - zlo)              # display rows are z reversed
    rr, cc = body_crop(s)
    ax_img = ax_img[rr, cc]
    cor = cor[rows, cc]
    sag = sag[rows, :]
    yb = np.where((s.hu[s.x] > BODY_HU).any(1))[0]                          # A-P body extent at x
    sag = sag[:, max(s.hu.shape[1] - 1 - yb.max() - 8, 0): s.hu.shape[1] - yb.min() + 8]

    # widths proportional to physical width, common physical height scaling
    h_mm = [ax_img.shape[0] * 1.0, cor.shape[0] * 2.0, sag.shape[0] * 2.0]
    w_mm = [ax_img.shape[1] * 1.0, cor.shape[1] * 1.0, sag.shape[1] * 1.0]
    H = max(h_mm)
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, WIDTH * H / sum(w_mm) * 1.02),
                            gridspec_kw=dict(width_ratios=w_mm, wspace=0.03))
    kw = dict(cmap="gray", vmin=HU_LO, vmax=HU_HI, interpolation="lanczos")
    axs[0].imshow(ax_img, aspect=1.0, **kw)
    axs[1].imshow(cor, aspect=2.0, **kw)
    axs[2].imshow(sag, aspect=2.0, **kw)
    # where the other two planes cut the axial slice
    xcol = (s.hu.shape[0] - 1 - s.x) - cc.start
    yrow = (s.hu.shape[1] - 1 - s.y) - rr.start
    axs[0].axvline(xcol, color=OI["yellow"], lw=0.7, ls=(0, (3, 2)))
    axs[0].axhline(yrow, color=OI["sky"], lw=0.7, ls=(0, (3, 2)))
    zrow = (s.hu.shape[2] - 1 - s.z) - rows.start
    for a in axs[1:]:
        a.axhline(zrow, color=OI["orange"], lw=0.7, ls=(0, (3, 2)))
    for a, lab, o, col in zip(axs, "abc", [("R", "L", "A", "P"), ("R", "L", "S", "I"), ("A", "P", "S", "I")],
                              (OI["orange"], OI["sky"], OI["yellow"])):
        off(a)
        orient(a, *o)
        panel_label(a, lab)
        for sp in a.spines.values():
            sp.set_visible(True), sp.set_color(col), sp.set_linewidth(1.2)
    scale_bar(axs[0], 20, 1.0)
    save(fig, out, "ct_views")
    return dict(axial_z=s.z, coronal_y=s.y, sagittal_x=s.x)


def fig2_windows(s: Scan, out: Path) -> dict:
    rr, cc = body_crop(s)
    sl = s.axial(s.hu)[rr, cc].astype(np.float32)
    full = (float(s.hu.min()), float(s.hu.max()))
    wins = [full, (SOFT_L - SOFT_W / 2, SOFT_L + SOFT_W / 2), (HU_LO, HU_HI)]
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, WIDTH / 3 * sl.shape[0] / sl.shape[1] + 0.75),
                            gridspec_kw=dict(wspace=0.04))
    for a, (lo, hi), lab in zip(axs, wins, "abc"):
        im = a.imshow(sl, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
        off(a)
        panel_label(a, lab)
        cax = inset_axes(a, width="100%", height="5%", loc="lower center",
                         bbox_to_anchor=(0, -0.13, 1, 1), bbox_transform=a.transAxes, borderpad=0)
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_ticks([lo, (lo + hi) / 2, hi])
        cb.set_ticklabels([f"{lo:.0f}", f"{(lo + hi) / 2:.0f}", f"{hi:.0f}"])
        tl = cax.get_xticklabels()
        tl[0].set_horizontalalignment("left"), tl[-1].set_horizontalalignment("right")
        cb.outline.set_linewidth(0.5)
        cb.set_label("HU", labelpad=1)
    axs[0].text(0.5, -0.42, f"full range [{full[0]:.0f}, {full[1]:.0f}] HU", transform=axs[0].transAxes,
                ha="center", va="top", fontsize=8)
    axs[1].text(0.5, -0.42, f"soft tissue W {SOFT_W:.0f} / L {SOFT_L:.0f}", transform=axs[1].transAxes,
                ha="center", va="top", fontsize=8)
    axs[2].text(0.5, -0.42, f"lung W {HU_HI - HU_LO:.0f} / L {(HU_HI + HU_LO) / 2:.0f} (ours)",
                transform=axs[2].transAxes, ha="center", va="top", fontsize=8)
    save(fig, out, "ct_windows")
    return dict(full_range=full)


def fig3_histogram(s: Scan, out: Path) -> dict:
    lo, hi, bw = -1400, 2000, 10
    bins = np.arange(lo, hi + bw, bw)
    all_hu = s.hu.ravel()
    n_below = int((all_hu < lo).sum())
    lung_hu = s.hu[s.lung]
    fig, ax = plt.subplots(figsize=(WIDTH, 0.42 * WIDTH))
    ax.axvspan(HU_LO, HU_HI, color=OI["sky"], alpha=0.13, lw=0)
    ax.axvspan(*BONE_HU, color=OI["grey"], alpha=0.15, lw=0)
    ax.hist(all_hu, bins=bins, histtype="stepfilled", color=OI["grey"], alpha=0.55, label="whole scan")
    ax.hist(all_hu, bins=bins, histtype="step", color="#555555", lw=0.6)
    ax.hist(lung_hu, bins=bins, histtype="stepfilled", color=OI["blue"], alpha=0.55, label="lung voxels (lobe mask)")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Hounsfield units (HU)")
    ax.set_ylabel("voxels per 10 HU bin")
    tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    marks = [(HU_LO, "", OI["blue"], ":", 0), (-1000, "air −1000", OI["black"], "-", 1),
             (EMPH_HU, "emphysema −950", OI["vermillion"], "--", 2), (0, "water 0", OI["black"], "-", 1),
             (HU_HI, "", OI["blue"], ":", 0)]
    for x, t, col, ls, row in marks:
        ax.axvline(x, color=col, lw=0.9, ls=ls)
        if t:
            ax.plot([x, x], [1.0, 1.0 + 0.085 * row - 0.02], color=col, lw=0.6, ls=ls, transform=tr, clip_on=False)
            ax.text(x, 1.0 + 0.085 * row, t, color=col, fontsize=8, ha="center", va="bottom", transform=tr)
    ax.text((HU_LO + HU_HI) / 2, 0.03, "lung window [−1350, 150]", color=OI["blue"], fontsize=8,
            ha="center", va="bottom", transform=tr,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.text(sum(BONE_HU) / 2, 1.0 + 0.085, "bone ≈ 300 to 1900", color="#444444", fontsize=8,
            ha="center", va="bottom", transform=tr)
    ax.legend(loc="upper right", frameon=False)
    ax.set_xticks(np.arange(-1250, 2001, 250), minor=True)
    ax.set_xticks(np.arange(-1000, 2001, 500))
    save(fig, out, "hu_histogram")
    return dict(bins=f"[{lo}, {hi}] HU, {bw} HU wide", n_voxels=int(all_hu.size), n_lung=int(lung_hu.size),
                n_below=n_below, hu_min=int(all_hu.min()), hu_max=int(all_hu.max()))


def cache_slice_display(s: Scan, rr: slice, cc: slice, up: int = 10):
    """The S2 model input (cache, 2.5 mm) at the cache z nearest to the native slice s.z,
    radiological view, upscaled `up` x by nearest neighbour (np.kron: blocks, no smoothing),
    with its imshow extent in the cropped native display's pixel coordinates (1 px = 1 mm)."""
    vol, offset = s.cache_volume()
    step = SPACING_MM / s.vox                                  # native voxels per cache voxel
    cz = int(np.rint((s.z - offset[2]) / step[2]))             # as masked_s2_slice (fig 6)
    dz_mm = abs(offset[2] + cz * step[2] - s.z) * s.vox[2]
    v = vol[:, :, cz].T[::-1, ::-1]                            # (Y, X) = (128, 144), rows A->P, cols R->L
    big = np.kron(v, np.ones((up, up), dtype=np.uint8))
    nx, ny = s.hu.shape[:2]
    # native x -> display col nx-1-x; cache voxel i centres on native x = offset_x + i * step_x
    left = (nx - 1 - offset[0] - (GRID[0] - 1) * step[0]) - step[0] / 2 - cc.start
    right = (nx - 1 - offset[0]) + step[0] / 2 - cc.start
    top = (ny - 1 - offset[1] - (GRID[1] - 1) * step[1]) - step[1] / 2 - rr.start
    bottom = (ny - 1 - offset[1]) + step[1] / 2 - rr.start
    return big, (left, right, bottom, top), cz, dz_mm


def fig4_mask(s: Scan, out: Path) -> dict:
    rr, cc = body_crop(s)
    img = lung_window(s.axial(s.hu))[rr, cc]
    seg = s.axial(s.seg)[rr, cc]
    dil = s.axial(s.cache_mask_on_native_slice()[:, :, None], z=0)[rr, cc]
    rgba = np.zeros(seg.shape + (4,))
    for lab, (_, col) in LOBES.items():
        rgba[seg == lab] = (*matplotlib.colors.to_rgb(col), 0.45)
    inp, ext, cz, dz_mm = cache_slice_display(s, rr, cc)
    # check (c)'s placement: sampling the placed input at every native pixel centre must give
    # the same "inside the mask" pixels as the outline in (b). The only allowed differences are
    # pixels whose centre lies exactly on a 2.5 mm voxel edge (a tie: (b) rounds half to even)
    hgt, wid = img.shape
    fc = (np.arange(wid) - ext[0]) / (ext[1] - ext[0]) * GRID[0]          # position in cache voxels
    fr = (np.arange(hgt) - ext[3]) / (ext[2] - ext[3]) * GRID[1]
    up = inp.shape[1] // GRID[0]                                         # display upscale factor
    ci, ri = np.floor(fc + 1e-9).astype(int) * up, np.floor(fr + 1e-9).astype(int) * up
    okc, okr = (ci >= 0) & (ci < inp.shape[1]), (ri >= 0) & (ri < inp.shape[0])
    placed = np.zeros_like(dil)
    placed[np.ix_(okr, okc)] = inp[np.ix_(ri[okr], ci[okc])] > 0
    on_edge = (np.abs(fr - np.rint(fr)) < 1e-6)[:, None] | (np.abs(fc - np.rint(fc)) < 1e-6)[None, :]
    agree = float((placed == dil).mean())
    assert not (placed != dil)[~on_edge].any(), "panel (c) is misplaced relative to (b)'s mask outline"
    # (a) the lung-window slice alone, (b) the same slice with lobes + model input outline,
    # (c) the model input itself (S2 cache); the legend (for b) sits below the three panels
    gap, top_in, leg_in = 0.03, 0.18, 0.48          # panel gap (fraction of a panel), label + legend space (in)
    h_img = WIDTH / (3 + 2 * gap) * hgt / wid
    H = h_img + top_in + leg_in
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, H))
    fig.subplots_adjust(left=0, right=1, top=1 - top_in / H, bottom=leg_in / H, wspace=gap)
    a, b, c = axs
    for ax in (a, b):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    c.set_facecolor("black")                        # outside the cache box: also "0 = outside the mask"
    c.imshow(inp, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=ext)
    for ax in axs:
        ax.set_xlim(-0.5, wid - 0.5), ax.set_ylim(hgt - 0.5, -0.5)
        off(ax)
    b.imshow(rgba, interpolation="nearest")
    b.contour(dil.astype(float), levels=[0.5], colors=[OI["blue"]], linewidths=1.0)
    # thin outlines of each lobe so boundaries remain visible under the overlay
    b.contour(np.isin(seg, LUNG_LABELS).astype(float), levels=[0.5], colors="white", linewidths=0.4)
    orient(a, "R", "L", "A", "P")
    scale_bar(a, 20, 1.0)
    for ax, k in zip(axs, "abc"):
        panel_label(ax, k)
    handles = [Patch(facecolor=LOBES[k][1], alpha=0.7, label=LOBES[k][0]) for k in (12, 13, 14, 10, 11)]
    handles.append(matplotlib.lines.Line2D([], [], color=OI["blue"], lw=1.0, label="model input region (lungs + 5 mm)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, (leg_in - 0.06) / H), ncol=3, frameon=False,
               borderaxespad=0, handlelength=1.4, columnspacing=1.2)
    save(fig, out, "lung_mask")
    print(f"  (c): cache row {s.row}, z-index {cz}, {dz_mm:.2f} mm from native z {s.z}; "
          f"placement agrees with (b) on {agree:.2%} of pixels (the rest are voxel-edge ties); panel {WIDTH / (3 + 2 * gap) / CM:.2f} x "
          f"{h_img / CM:.2f} cm, crop {wid} x {hgt} mm", flush=True)
    return dict(dilated_px=int(dil.sum()), lobe_px=int(np.isin(seg, LUNG_LABELS).sum()), cache_row=s.row,
                cache_z=cz, cache_dz_mm=round(dz_mm, 2), crop_mm=(wid, hgt), agree=agree)


def random_view(img: np.ndarray, rng: np.random.Generator, scale: tuple, out_px: int):
    """RandomResizedCrop (area fraction `scale`, aspect 3/4..4/3) + rotation +-10 deg +
    brightness/contrast jitter (as the DINO recipe, plus a small rotation)."""
    H, W = img.shape
    for _ in range(100):
        area = rng.uniform(*scale) * H * W
        ar = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
        w, h = int(round(np.sqrt(area * ar))), int(round(np.sqrt(area / ar)))
        if w <= W and h <= H:
            break
    r0, c0 = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
    crop = img[r0:r0 + h, c0:c0 + w]
    crop = ndimage.zoom(crop, (out_px / h, out_px / w), order=1)
    ang = rng.uniform(-10, 10)
    crop = ndimage.rotate(crop, ang, reshape=False, order=1, mode="reflect")
    b, c = rng.uniform(-0.12, 0.12), rng.uniform(0.75, 1.25)
    crop = np.clip((crop - 0.5) * c + 0.5 + b, 0, 1)
    return crop, (r0, c0, h, w), dict(angle=round(ang, 1), brightness=round(b, 2), contrast=round(c, 2))


def fig5_ssl(s: Scan, out: Path) -> dict:
    rr, cc = body_crop(s)
    img = lung_window(s.axial(s.hu))[rr, cc]
    rng = np.random.default_rng(SEED)
    views = []
    for kind, scale, px in (("global", (0.32, 1.0), 224), ("global", (0.32, 1.0), 224),
                            ("local", (0.05, 0.32), 96), ("local", (0.05, 0.32), 96)):
        v, box, p = random_view(img, rng, scale, px)
        views.append((kind, v, box, p))
    cols = [OI["orange"], OI["vermillion"], OI["sky"], OI["green"]]
    fig = plt.figure(figsize=(WIDTH, 0.40 * WIDTH))
    # left: original with crop boxes
    a0 = fig.add_axes([0.0, 0.08, 0.36, 0.84])
    a0.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    for (kind, _, (r0, c0, h, w), _), col in zip(views, cols):
        a0.add_patch(Rectangle((c0, r0), w, h, fill=False, ec=col, lw=1.2,
                               ls="-" if kind == "global" else "--"))
    off(a0)
    a0.text(0.5, -0.04, "one CT slice", transform=a0.transAxes, ha="center", va="top")
    # right: two global (big) and two local (small) views; physical size ~ 224 vs 96 px
    G = 0.25                                              # global view width (fig fraction)
    Lw = G * 96 / 224
    fh = fig.get_size_inches()[1] / fig.get_size_inches()[0]
    gh = G / fh
    lh = Lw / fh
    xs = [0.45, 0.45 + G + 0.015]
    pos = [(xs[0], 0.92 - gh, G, gh), (xs[1], 0.92 - gh, G, gh)]
    xl = 0.45 + 2 * G + 0.015 + 0.03
    pos += [(xl, 0.92 - lh, Lw, lh), (xl, 0.92 - 2 * lh - 0.12, Lw, lh)]
    for (kind, v, _, p), col, ps, i in zip(views, cols, pos, (1, 2, 1, 2)):
        a = fig.add_axes(ps)
        a.imshow(v, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        off(a)
        for sp in a.spines.values():
            sp.set_visible(True), sp.set_color(col), sp.set_linewidth(1.6)
            sp.set_linestyle("-" if kind == "global" else "--")
        a.text(0.5, -0.03, f"{kind} {i}", transform=a.transAxes, ha="center", va="top", fontsize=8)
    arr = FancyArrowPatch((0.365, 0.55), (0.44, 0.55), transform=fig.transFigure, arrowstyle="-|>",
                          mutation_scale=12, lw=1.0, color="black")
    fig.patches.append(arr)
    fig.text(0.6875, 0.15, "different views of the same image\n→ the encoder is trained to give them the same embedding",
             ha="center", va="center", fontsize=8)
    save(fig, out, "ssl_views")
    return dict(views=[dict(kind=k, crop_rc_hw=[int(x) for x in b], **p) for k, _, b, p in views])


def fullct_slice(s: Scan):
    """S8-full input slice (1 x 1 mm, 400 x 320 mm box centred on the lungs, outside body
    -1000 HU) and its >= 50 %-lung patches. Display orientation (rows A->P, cols R->L)."""
    w, h = int(FULLCT_BOX_MM[0]), int(FULLCT_BOX_MM[1])            # 400 x 320 px at 1 mm
    off_xy = np.rint(s.centre[:2] - (np.array([w, h]) - 1) / 2.0).astype(int)
    box = np.full((w, h), AIR_HU, np.float32)
    src = tuple(slice(max(o, 0), min(o + n, N)) for o, n, N in zip(off_xy, (w, h), s.hu.shape[:2]))
    dst = tuple(slice(sl.start - o, sl.stop - o) for sl, o in zip(src, off_xy))
    box[dst] = s.hu[src[0], src[1], s.z]
    # body mask (S8-full body_mask on one slice)
    r = int(round(BODY_OPEN_MM / 1.0))
    st = ndimage.generate_binary_structure(2, 1)
    thr = box > BODY_HU
    lab, _ = ndimage.label(ndimage.binary_opening(thr, st, iterations=r))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    body = ndimage.binary_fill_holes(ndimage.binary_dilation(lab == sizes.argmax(), st, iterations=r) & thr)
    box[~body] = OUTSIDE_HU
    lung_full = s.cache_mask_on_native_slice()
    lung = np.zeros((w, h), bool)
    lung[dst] = lung_full[src]
    lung &= body
    img = lung_window(box.T[::-1, ::-1])
    lung = lung.T[::-1, ::-1]
    frac = lung.reshape(h // PATCH, PATCH, w // PATCH, PATCH).mean((1, 3))
    return img, frac


def masked_s2_slice(s: Scan):
    """S8 (masked lungs, --scale 2) input slice: the S2 cache slice nearest to self.z,
    radiological view, outside mask -> uint8 air (60), bilinear x2 -> 1.25 mm px."""
    vol, offset = s.cache_volume()
    step_z = SPACING_MM / s.vox[2]
    cz = int(np.rint((s.z - offset[2]) / step_z))
    v = vol[:, :, cz].T[::-1, ::-1].astype(np.float32)          # (Y, X) = (128, 144), rows A->P, cols R->L
    lung = v > 0
    v = np.where(lung, v, AIR_U8) / 255.0
    import torch
    import torch.nn.functional as F
    x = F.interpolate(torch.from_numpy(np.ascontiguousarray(v))[None, None], scale_factor=2, mode="bilinear",
                      align_corners=False)[0, 0].numpy()
    m = np.kron(lung, np.ones((2, 2))).astype(bool)
    H, W = x.shape
    frac = m.reshape(H // PATCH, PATCH, W // PATCH, PATCH).mean((1, 3))
    return x, frac, cz, abs(offset[2] + cz * step_z - s.z) * s.vox[2]


def fig6_patches(s: Scan, out: Path) -> dict:
    a_img, a_frac = fullct_slice(s)
    b_img, b_frac, cz, dz_mm = masked_s2_slice(s)
    specs = [(a_img, a_frac, 1.0, "1 mm per pixel → 16 mm patches"),
             (b_img, b_frac, 1.25, "1.25 mm per pixel → 20 mm patches")]
    widths = [im.shape[1] * mm for im, _, mm, _ in specs]
    hmax = max(im.shape[0] * mm for im, _, mm, _ in specs)
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, WIDTH * hmax / sum(widths) + 0.35),
                            gridspec_kw=dict(width_ratios=widths, wspace=0.05))
    info = {}
    for a, (im, frac, mm, txt), lab in zip(axs, specs, "ab"):
        H, W = im.shape
        a.imshow(im, cmap="gray", vmin=0, vmax=1, extent=(0, W * mm, H * mm, 0), interpolation="lanczos")
        sel = frac >= 0.5
        P = PATCH * mm
        for i, j in zip(*np.where(sel)):
            a.add_patch(Rectangle((j * P, i * P), P, P, fc=OI["orange"], alpha=0.38, lw=0))
        for k in range(W // PATCH + 1):
            a.axvline(k * P, color=OI["sky"], lw=0.35, alpha=0.9)
        for k in range(H // PATCH + 1):
            a.axhline(k * P, color=OI["sky"], lw=0.35, alpha=0.9)
        a.set_xlim(0, W * mm)
        a.set_ylim(H * mm, 0)
        off(a)
        panel_label(a, lab)
        a.text(0.5, -0.02, f"{txt}\n{W // PATCH} × {H // PATCH} patches, {sel.sum()} ≥ 50 % lung",
               transform=a.transAxes, ha="center", va="top", fontsize=8)
        info[lab] = dict(px=f"{W} x {H}", mm_per_px=mm, patch_mm=PATCH * mm, grid=f"{W // PATCH} x {H // PATCH}",
                         lung_patches=int(sel.sum()))
    scale_bar(axs[0], 20, 1.0)
    scale_bar(axs[1], 20, 1.0)
    axs[1].legend(handles=[Patch(fc=OI["orange"], alpha=0.5, label="≥ 50 % lung (patch_lung)")],
                  loc="upper right", bbox_to_anchor=(1.0, 1.10), frameon=False, borderaxespad=0)
    save(fig, out, "vit_patches")
    info["b"].update(cache_z=cz, dz_mm=round(float(dz_mm), 2))
    return info


def fig7_swimmer(cohort: pd.DataFrame, out: Path) -> dict:
    rng = np.random.default_rng(SEED)
    ev = cohort[cohort.event == 1]
    ce = cohort[cohort.event == 0]
    pick = pd.concat([ev.iloc[rng.choice(len(ev), 4, replace=False)],
                      ce.iloc[rng.choice(len(ce), 11, replace=False)]])
    pick = pick.assign(yr=pick.time / 365.25).sort_values("yr", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(WIDTH, 0.42 * WIDTH))
    for i, r in pick.iterrows():
        col = OI["vermillion"] if r.event else OI["blue"]
        ax.plot([0, r.yr], [i, i], color=col, lw=1.4, solid_capstyle="butt")
        if r.event:
            ax.plot(r.yr, i, marker="x", ms=7, mew=1.6, color=col, ls="")
        else:
            ax.plot(r.yr, i, marker="o", ms=5.5, mfc="white", mew=1.2, color=col, ls="")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("years since the baseline (T0) CT")
    ax.set_xlim(-0.1, 7.75)                       # ~ km_cohort (7.5 y), room for the markers
    ax.set_ylim(-0.8, len(pick) - 0.2)
    ax.set_ylabel("participants", labelpad=4)
    h = [matplotlib.lines.Line2D([], [], color=OI["vermillion"], marker="x", ms=7, mew=1.6, lw=1.4,
                                 label="lung cancer diagnosed (event)"),
         matplotlib.lines.Line2D([], [], color=OI["blue"], marker="o", ms=5.5, mfc="white", mew=1.2, lw=1.4,
                                 label="censored (follow-up ends without cancer)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, frameon=False)
    save(fig, out, "censoring")
    return dict(n=len(pick), events=int(pick.event.sum()), years=[round(y, 2) for y in pick.yr])


def fig8_km(cohort: pd.DataFrame, out: Path) -> dict:
    from lifelines import KaplanMeierFitter
    t = cohort.time / 365.25
    kmf = KaplanMeierFitter().fit(t, cohort.event)
    sf = kmf.survival_function_.iloc[:, 0]
    ci = kmf.confidence_interval_
    inc, lo, hi = 1 - sf, 1 - ci.iloc[:, 1], 1 - ci.iloc[:, 0]
    tmax = 7                                     # x-axis to 7.5 y: beyond that < 2 % of the cohort is at risk
    xmax = tmax + 0.5
    fig = plt.figure(figsize=(WIDTH, 0.52 * WIDTH))
    ax = fig.add_axes([0.11, 0.33, 0.86, 0.64])
    ax.fill_between(inc.index, lo.values, hi.values, step="post", color=OI["blue"], alpha=0.22, lw=0,
                    label="95 % CI")
    ax.step(inc.index, inc.values, where="post", color=OI["blue"], lw=1.3, label="1 − Kaplan–Meier")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("cumulative lung-cancer incidence")
    ax.set_xticks(range(tmax + 1))
    ax.set_xticklabels([])
    n_ev = int(cohort.event.sum())
    n_1y = int(((cohort.event == 1) & (cohort.time <= 365.25)).sum())
    y1 = float(1 - kmf.predict(1.0))
    ax.axvline(1.0, color=OI["vermillion"], lw=0.8, ls="--")
    ax.plot(1.0, y1, "o", color=OI["vermillion"], ms=4)
    ax.text(1.08, 0.045, f"1 year: {y1:.1%}\n{n_1y} of {n_ev:,} cancers ({n_1y / n_ev:.0%})\ndiagnosed in year 1",
            fontsize=8, color=OI["vermillion"], ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.10), frameon=False)
    ax.text(0.99, 0.03, f"n = {len(cohort):,}, events = {n_ev:,}", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=8)
    # numbers at risk
    at = fig.add_axes([0.11, 0.06, 0.86, 0.07], sharex=ax)
    at.set_xlim(0, xmax)
    at.set_ylim(0, 1)
    for k in range(tmax + 1):
        n = int((t >= k).sum())
        at.text(k, 0.5, f"{n:,}", ha="center", va="center", fontsize=8)
    at.set_yticks([]), at.tick_params(axis="x", length=0, labelbottom=False)
    for sp in at.spines.values():
        sp.set_visible(False)
    at.text(0.0, 1.05, "number at risk", transform=at.transAxes, ha="left", va="bottom", fontsize=8,
            fontweight="bold")
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelbottom=True)
    ax.set_xticklabels(range(tmax + 1))
    ax.set_xlabel("years since the baseline (T0) CT", labelpad=2)
    save(fig, out, "km_cohort")
    risk = {k: int((t >= k).sum()) for k in range(tmax + 1)}
    return dict(n=len(cohort), events=n_ev, inc_1y=round(y1, 4), events_1y=n_1y, at_risk=risk,
                inc_end=round(float(inc.iloc[-1]), 4), t_end=round(float(inc.index[-1]), 2),
                inc_7y=round(float(1 - kmf.predict(7.0)), 4), t_max=round(float(t.max()), 2))


def fig9_pipeline(out: Path) -> None:
    fig = plt.figure(figsize=(WIDTH, 0.36 * WIDTH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100), ax.set_ylim(0, 36)
    ax.axis("off")
    Y, H = 16, 12                                               # main row
    boxes = [  # (x, y, w, h, text, colour)
        (0.5, Y, 11, H, "CT\n(baseline,\nT0)", OI["grey"]),
        (14.5, Y, 17, H, "lung mask\n(or whole chest)\n+ lung window\n[−1350, 150] HU", OI["sky"]),
        (35, Y, 16, H, "frozen encoder\nDINOv3 / 3DINO /\nMedDINOv3", OI["blue"]),
        (54, Y, 12, H, "embedding\nvector", OI["sky"]),
        (69.5, Y, 15, H, "elastic-net\nCox probe", OI["orange"]),
        (88, Y, 11.5, H, "risk\nscore", OI["orange"]),
        (66.5, 1.0, 21, 10.5, "clinical variables\n(age, sex, smoking;\n+ lung volume,\nlung density)", OI["grey"]),
        (90, 1.0, 9.5, 10.5, "C-index", OI["green"]),
    ]
    for x, y, w, h, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc=matplotlib.colors.to_rgba(col, 0.18), ec=col, lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8)

    def arrow(p, q, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=0.9, color="black", ls=ls,
                                     shrinkA=2, shrinkB=2))
    row = [b for b in boxes if b[1] == Y]
    for a, b in zip(row[:-1], row[1:]):
        arrow((a[0] + a[2] + 0.3, Y + H / 2), (b[0] - 0.3, Y + H / 2))
    arrow((77, 11.8), (77, Y - 0.3), ls="--")                  # clinical -> probe (optional)
    arrow((94.75, Y - 0.3), (94.75, 11.8))                      # risk -> C-index
    ax.text(43, 32, "self-supervised, no cancer labels;\nweights fixed while the probe is fitted",
            ha="center", va="center", fontsize=8, color=OI["blue"], style="italic")
    ax.text(77, 32, "fitted on the train split,\npenalty chosen on val", ha="center", va="center",
            fontsize=8, color="#8a5a00", style="italic")
    save(fig, out, "pipeline")


# ── README ───────────────────────────────────────────────────────────────────
def write_readme(out: Path, s: Scan, info: dict) -> None:
    v = info.get(1, {})
    h = info.get(3, {})
    p6 = info.get(6, {})
    k = info.get(8, {})
    sw = info.get(7, {})
    ss = info.get(5, {})
    m4 = info.get(4, {})
    lines = [
        "# Background-chapter figures",
        "",
        "Made by `lungcancer/figures/fig_background.py` (`env/.venv/bin/python -m lungcancer.figures.fig_background`, CPU, ~2 min).",
        "Each figure is here as `.png` (300 dpi) and `.pdf`, sized for one 16 cm column with 8 pt text.",
        "The images are committed (user decision 2026-12-07; NLST CT is public on TCIA). They show one",
        "participant's CT and individual follow-up, so regenerate rather than hand-edit them.",
        "",
        "## Common provenance",
        "",
        f"- CT participant: pid **{s.pid}** (train split, control: event = 0), cache row {s.row}.",
        f"  {s.meta.manufacturer} {s.meta.model}, {s.meta.kernel} kernel, {s.meta.slice_thickness_mm:g} mm "
        f"reconstructed slices; lung volume "
        f"{s.lung.sum() * s.vox.prod() / 1e6:.2f} L.",
        "  Chosen as a typical lung: train control, not clipped, lungs fully scanned, lung volume",
        "  5–6 L and mean lung HU −850 to −825 (near the train median), kernel B30f/STANDARD,",
        "  ≤ 2 mm slices; picked by eye from 6 random candidates. Not 107725 / 133764 (duplicate scans).",
        f"- CT: `derived/ct_1x1x2mm/{s.pid}_yr0.nii.gz`, voxel size **1 × 1 × 2 mm** (L-R × A-P × S-I),",
        f"  {s.hu.shape[0]} × {s.hu.shape[1]} × {s.hu.shape[2]} voxels, RAS-reoriented with nibabel.",
        f"- Mask: `derived/totalseg_fullres/{s.pid}_yr0/seg.nii.gz` (TotalSegmentator `total`; lobe labels",
        "  10 left upper, 11 left lower, 12 right upper, 13 right middle, 14 right lower).",
        f"- Axial slice used in figures 2, 4, 5, 6: native index **z = {s.z}** (0-based, RAS, inferior → superior),",
        "  the slice closest to the lung bounding-box centre in which all five lobes are visible (≥ 300 px each).",
        "- Orientation: radiological convention (patient's right on the image's left; anterior at the top).",
        "  Checked in code: on the axial slice, the three right-lobe labels (12–14) lie in image columns",
        "  left of the two left-lobe labels (10, 11).",
        f"- Lung window everywhere: [{HU_LO:.0f}, {HU_HI:.0f}] HU (W {HU_HI - HU_LO:.0f} / L {(HU_HI + HU_LO) / 2:.0f}),",
        "  from `lungcancer/nlst.py` (`HU_LO`, `HU_HI`).",
        f"- Random seed for figures 5 and 7: `{SEED}` (numpy `default_rng`).",
        "- Colours: Okabe–Ito palette. No pid appears in any figure.",
        "",
        "## Figures",
        "",
        "### 1. `ct_views` — the CT as a 3D volume",
        "",
        "Suggested caption: *A low-dose chest CT is a 3D volume. (a) Axial, (b) coronal and (c) sagittal",
        "slices through the lungs of one participant, lung window. Voxel size 1 × 1 × 2 mm; scale bar 2 cm.",
        "Dashed lines show where the other planes cut each slice.*",
        "",
        f"Provenance: axial z = {v.get('axial_z')}, coronal y = {v.get('coronal_y')} (lung centroid),",
        f"sagittal x = {v.get('sagittal_x')} (centroid of the right lung, so the three right lobes show).",
        "Coronal/sagittal are shown with 2:1 pixel aspect (2 mm slices). Window [−1350, 150] HU.",
        "Frame colours match the dashed cut lines (orange = axial, blue = coronal, yellow = sagittal).",
        "",
        "### 2. `ct_windows` — display windows",
        "",
        "Suggested caption: *The same axial slice shown with three display windows: (a) the full HU range",
        "of the scan, (b) a soft-tissue window (W 400 / L 40) and (c) the lung window used as model input",
        "(W 1500 / L −600, i.e. [−1350, 150] HU). Lung texture is visible only in (c).*",
        "",
        f"Provenance: z = {s.z}; (a) [{info.get(2, {}).get('full_range', ('?', '?'))[0]:.0f}, "
        f"{info.get(2, {}).get('full_range', ('?', '?'))[1]:.0f}] HU = min/max of this scan;",
        "(b) [−160, 240]; (c) [−1350, 150].",
        "",
        "### 3. `hu_histogram` — HU distribution",
        "",
        "Suggested caption: *Histogram of the HU values of the whole scan (grey) and of the lung voxels",
        "(blue, TotalSegmentator lobes), log scale. Air is at −1000 HU, water at 0; the shaded bands are the",
        "lung window and the approximate bone range; −950 HU is the usual emphysema threshold.*",
        "",
        f"Provenance: all {h.get('n_voxels', 0):,} voxels of the scan, {h.get('n_lung', 0):,} lung voxels "
        f"(undilated lobe mask); bins {h.get('bins')}.",
        f"Scan range {h.get('hu_min')} to {h.get('hu_max')} HU ({h.get('n_below', 0):,} voxels below −1400; the",
        "spike at −1024 HU is the padding outside the reconstruction circle).",
        f"Bone band {BONE_HU[0]:.0f}–{BONE_HU[1]:.0f} HU is a textbook approximation, not measured here.",
        "",
        "### 4. `lung_mask` — lobe segmentation and model input",
        "",
        "Suggested caption: *Lung segmentation and model input. (a) Axial slice in the lung window",
        "([−1350, 150] HU). (b) The same slice with the TotalSegmentator lobe segmentation overlaid (right",
        "lung: upper, middle, lower lobe; left lung: upper, lower lobe). The blue outline is the lung mask",
        "dilated by 5 mm, the region the models see. (c) What the model actually receives at this position:",
        "the CT resampled to 2.5 mm voxels and set to 0 (black) outside the dilated mask.*",
        "",
        f"Provenance: z = {s.z}, the same slice in (a) and (b), cropped to the body; window [−1350, 150] HU.",
        "Orientation labels and the 2 cm scale bar are on (a) only; all three panels have the same scale",
        "and the same radiological orientation (rows anterior → posterior, columns patient right → left).",
        "(b): lobe overlay alpha 0.45, thin white outline of the undilated lobes. The blue outline is the real S2 model input mask",
        "(`data/cache/lungs_u8.npy` > 0: lobes resampled to 2.5 mm, ≥ 0.5, binary dilation 2 voxels = 5 mm",
        f"with the 6-connected element), mapped back to the native slice by nearest neighbour (as in S8-full).",
        f"(c): `data/cache/lungs_u8.npy` row {m4.get('cache_row')} (this participant's `row` in `data/cohort.csv`),",
        f"cache z-index {m4.get('cache_z')} of 0–{GRID[2] - 1}: the 2.5 mm slice whose centre is nearest to native slice",
        f"z = {s.z} (index = round((z − offset_z) / 1.25), offset = lung-bbox centre − (grid − 1) / 2 × step, as in",
        f"S2), {m4.get('cache_dz_mm')} mm from it. Shown as stored: uint8 0–255 on a linear grey scale, 0 (outside the",
        "mask, and outside the 360 × 320 mm box) black, 1–255 = [−1350, 150] HU. Upscaled ×10 by nearest",
        "neighbour (np.kron), no smoothing, and placed by its physical extent on the same 1 mm display grid",
        f"as (a)/(b). Check: sampling (c) at every display pixel gives (b)'s mask on {m4.get('agree', 0):.2%} of pixels;",
        "the script asserts the rest are pixels exactly on a 2.5 mm voxel edge (rounding ties).",
        f"At 16 cm each panel is {WIDTH / (3 + 2 * 0.03) / CM:.1f} cm wide (a {m4.get('crop_mm', ('?',))[0]} mm wide field), so one 2.5 mm voxel prints",
        "at about 0.4 mm: visible as steps along the mask edge rather than as a grid.",
        "",
        "### 5. `ssl_views` — self-supervised views",
        "",
        "Suggested caption: *Self-supervised learning (DINO): one image is turned into several randomly",
        "augmented views — two large \"global\" crops and smaller \"local\" crops — and the network is trained",
        "to produce the same representation for all views of the same image, without any labels.*",
        "",
        f"Provenance: lung-window slice z = {s.z} (cropped to the body). Seed {SEED}. Global crops: area",
        "32–100 % of the slice, resized to 224 px; local: 5–32 %, 96 px (shown at their relative pixel size);",
        "aspect 3/4–4/3; rotation ±10°; brightness ±0.12, contrast ×0.75–1.25 (on the [0, 1] lung-window scale). Drawn crops (row, col, h, w):",
    ]
    for vv in ss.get("views", []):
        lines.append(f"  {vv['kind']}: {vv['crop_rc_hw']}, rotation {vv['angle']}°, brightness {vv['brightness']},"
                     f" contrast {vv['contrast']}")
    lines += [
        "Note: DINO's own recipe has no rotation (it uses flips, colour jitter, blur, solarisation);",
        "rotation was added here as requested, to illustrate the idea.",
        "",
        "### 6. `vit_patches` — how a ViT sees a slice",
        "",
        "Suggested caption: *A vision transformer cuts each slice into 16 × 16-pixel patches. (a) Full-CT input",
        "at 1 mm per pixel: each patch covers 16 × 16 mm. (b) Lung-masked input upsampled to 1.25 mm per",
        "pixel: each patch covers 20 × 20 mm. Shaded patches are ≥ 50 % lung; their tokens are averaged into",
        "the patch_lung feature.*",
        "",
        f"Provenance (a): S8-full grid (`s8_embed_fullct.py`, branch `ssl-dinov3-fullct`), `--pixel-mm 1",
        f"--slice-mm 2`: 400 × 320 mm box centred on the lung bounding box, native crop, outside body −1000 HU,",
        f"lung window; {p6.get('a', {}).get('grid')} patches, {p6.get('a', {}).get('lung_patches')} ≥ 50 % lung",
        "(S2 dilated mask, nearest neighbour, within the body).",
        f"(b): S8 masked lungs at `--scale 2` (`s8_embed_dinov3.py`, branch `ssl-dinov3-slices`; the \"s2\" run):",
        "the S2 cache slice (2.5 mm, 144 × 128 px) bilinearly upsampled ×2 to 288 × 256 px, outside mask = uint8",
        f"air (60); {p6.get('b', {}).get('grid')} patches, {p6.get('b', {}).get('lung_patches')} ≥ 50 % lung.",
        f"Cache slice {p6.get('b', {}).get('cache_z')}, {p6.get('b', {}).get('dz_mm')} mm from the native slice.",
        "Both panels are drawn on the same mm scale (2 cm bars). The scale-1 run (\"s1\") would be 2.5 mm px,",
        "40 mm patches, 9 × 8 grid.",
        "",
        "### 7. `censoring` — follow-up and censoring",
        "",
        "Suggested caption: *Follow-up of 15 randomly chosen participants. Each line runs from the baseline CT",
        "(T0) to lung-cancer diagnosis (×) or to the end of follow-up without cancer (○, censored). For",
        "censored participants we only know that no cancer was diagnosed before that time.*",
        "",
        f"Provenance: `data/cohort.csv` (all splits), seed {SEED}: 4 events + 11 censored drawn at random,",
        f"sorted by time. Times (years): {sw.get('years')}.",
        "Three of the four sampled cancers fall at ~2 y; NLST's third screen (T2) was at ~2 y, so",
        "screen-detected cancers cluster there. No sampled cancer falls in year 1 (27 % of all cancers do).",
        "",
        "### 8. `km_cohort` — cumulative incidence",
        "",
        f"Suggested caption: *Cumulative incidence of lung cancer after the baseline CT in the study cohort",
        f"(n = {k.get('n', 0):,}, {k.get('events', 0):,} cancers), estimated as 1 − Kaplan–Meier with 95 % CI;",
        f"numbers at risk below. {k.get('events_1y')} of the cancers ({k.get('events_1y', 0) / max(k.get('events', 1), 1):.0%})",
        "are diagnosed within the first year (dashed line), many of them likely already present at T0.*",
        "",
        f"Provenance: `data/cohort.csv`, all splits; lifelines KaplanMeierFitter, time = days / 365.25,",
        f"Greenwood (log-log) 95 % CI. Incidence at 1 y {k.get('inc_1y', 0):.2%}; at the last event time",
        f"({k.get('t_end')} y) {k.get('inc_end', 0):.2%}; at 7 y {k.get('inc_7y', 0):.2%}. At risk by year: {k.get('at_risk')}.",
        f"The x-axis stops at 7.5 y (longest follow-up {k.get('t_max')} y; < 2 % of the cohort is at risk after 7.5 y).",
        "Death from other causes is treated as censoring, so 1 − KM slightly overestimates the cumulative",
        "incidence (no competing-risk adjustment).",
        "",
        "### 9. `pipeline` — our approach (schematic)",
        "",
        "Suggested caption: *Overview of the approach. The lung-windowed, lung-masked CT is passed through a",
        "frozen, self-supervised image encoder; the resulting embedding (optionally with clinical variables)",
        "feeds an elastic-net Cox model, whose risk score is evaluated with Harrell's C-index.*",
        "",
        "No data. The preprocessing box covers both input settings: lung-masked (S2/S8) and whole chest",
        "(S8-full). The clinical box lists the clinical-5 set: age, sex, smoking, lung volume, lung density.",
        "The encoders were trained self-supervised (no cancer labels); their weights stay fixed while the",
        "Cox probe is fitted.",
        "Checked at 16 cm: 1901 × 692 px at 300 dpi (16.1 cm with the 0.02 in save padding, so 99 % scale in a",
        "16 cm column), 8 pt text, no labels overlap or leave their boxes.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))
    print("  wrote README.md", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=PID)
    ap.add_argument("--out", default=str(FIGS / "background"))
    ap.add_argument("--only", type=int, nargs="*", help="figure numbers (default: all)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    cohort = pd.read_csv(COHORT_CSV)
    todo = set(a.only or range(1, 10))
    s = Scan(a.pid, cohort)
    print(f"pid {s.pid}: shape {s.hu.shape}, axial z {s.z}, coronal y {s.y}, sagittal x {s.x}", flush=True)
    funcs = {1: lambda: fig1_views(s, out), 2: lambda: fig2_windows(s, out), 3: lambda: fig3_histogram(s, out),
             4: lambda: fig4_mask(s, out), 5: lambda: fig5_ssl(s, out), 6: lambda: fig6_patches(s, out),
             7: lambda: fig7_swimmer(cohort, out), 8: lambda: fig8_km(cohort, out), 9: lambda: fig9_pipeline(out)}
    info = {k: (funcs[k]() or {}) for k in sorted(todo)}
    if todo == set(range(1, 10)):
        write_readme(out, s, info)


if __name__ == "__main__":
    main()
