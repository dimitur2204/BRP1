"""Shared paths and constants for the NLST lungs 3D CNN pipeline.

Every stage script (s1_ ... s5_) imports from here, so the input definition
(which voxels the network sees, at what resolution and intensity scaling)
is written down exactly once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# ── source data (read-only, shared project tree) ─────────────────────────────
ROOT = Path("/faststorage/project/aura_thymus")
CT_DIR = ROOT / "derived" / "ct_1x1x2mm"             # {pid}_yr0.nii.gz, int16 HU, 1x1x2 mm
SEG_DIR = ROOT / "derived" / "totalseg_fullres"      # {pid}_yr0/seg.nii.gz, same grid as CT
SCAN_LIST = ROOT / "experiments" / "lcrisk_discovery" / "data" / "manifest.csv"  # pid -> series of the CT on disk
SERIES_CSV = ROOT / "nlst.csv"                       # IDC series metadata (SeriesDescription codes)

# ── this project ─────────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
PRSN_CSV = DATA / "external" / "nlst_780" / "nlst_780" / "nlst_780_prsn_idc_20210527.csv"
# AIM-Harvard thymic-health percentile per NLST participant (Zenodo 10.5281/zenodo.18306999)
THYMUS_SCORE_CSV = ROOT / "discovery_pipeline" / "NLST_thymic_health_scores_published.csv"
CANDIDATES_CSV = DATA / "candidates.csv"             # s1 output
CACHE_DIR = DATA / "cache"                           # s2 output
CACHE_NPY = CACHE_DIR / "lungs_u8.npy"               # (N, X, Y, Z) uint8
CACHE_INDEX = CACHE_DIR / "lungs_index.csv"          # row -> pid + QC
COHORT_CSV = DATA / "cohort.csv"                     # s3 output: the training cohort
RUNS_DIR = PROJECT / "runs"
FIGS = PROJECT / "results" / "figs"

# ── input definition ─────────────────────────────────────────────────────────
# TotalSegmentator "total" task labels 10-14 = the five lung lobes.
LUNG_LABELS = (10, 11, 12, 13, 14)

# Fixed physical grid: 2.5 mm isotropic, 144 x 128 x 128 voxels
# = 360 (L-R) x 320 (A-P) x 320 (S-I) mm, centred on the lung bounding box.
# Covers the largest lungs seen in a 30-patient sample (353 x 286 x 308 mm)
# without rescaling, so organ size and shape are preserved.
SPACING_MM = 2.5
GRID = (144, 128, 128)          # RAS order (x, y, z)

# The same physical box can be sampled on a finer grid (--input in s2/s4):
#   "2p5mm"  2.5 mm isotropic, 144 x 128 x 128 -- the original input, used by s3/s6/s8
#   "sybil"  1.40625 x 1.40625 x 2.5 mm, 256 x 228 x 128 -- Sybil's resolution
#            (Mikhael et al., JCO 2023; github.com/reginabarzilaygroup/Sybil):
#            each 512-px axial slice is resized to 256 px and resampled to
#            VOXEL_SPACING (0.703125, 0.703125, 2.5), i.e. 2 x 0.703125 mm
#            in-plane, with 2.5 mm slices. 228 x 1.40625 = 320.6 mm (A-P).
# Both share candidates.csv's row order, so cohort.csv's `row` indexes either cache.
INPUTS = {
    "2p5mm": {"spacing": (SPACING_MM,) * 3, "grid": GRID, "cache": CACHE_NPY,
              "index": CACHE_INDEX, "chunks": CACHE_DIR / "chunks"},
    "sybil": {"spacing": (1.40625, 1.40625, 2.5), "grid": (256, 228, 128),
              "cache": CACHE_DIR / "lungs_1p4mm_u8.npy", "index": CACHE_DIR / "lungs_1p4mm_index.csv",
              "chunks": CACHE_DIR / "chunks_1p4mm"},
}

# The lung mask is dilated by 5 mm (L1 distance, so 2 voxels on the 2.5 mm grid)
# so that juxtapleural nodules that TotalSegmentator leaves out of the lobes are kept.
MASK_DILATE_MM = 5.0
MASK_DILATE_VOX = 2              # the same 5 mm on the 2.5 mm grid (scripts that work on that grid)

# Intensity: lung window WL -600 / WW 1500 -> [-1350, 150] HU, stored as uint8.
#   0        = outside the (dilated) lung mask
#   1 .. 255 = HU inside the mask, linearly mapped from [-1350, 150]
# Outside-mask voxels therefore get a value no real lung voxel can have
# (air at -1000 HU maps to ~60), so the network can tell "not lung" from
# emphysema.
HU_LO, HU_HI = -1350.0, 150.0
AIR_HU = -1024.0                # fill value outside the scanned volume

# ── cohort / split ───────────────────────────────────────────────────────────
SPLIT_FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_SEED = 20261005
MIN_LUNG_Z_MM = 200.0           # lungs shorter than this are not fully scanned
MIN_LUNG_ML = 1500.0            # implausibly small lung mask -> segmentation failure
MAX_CLIPPED_FRAC = 0.02         # max share of lung-mask voxels outside the fixed grid


def dilation_element(spacing_mm, radius_mm: float = MASK_DILATE_MM) -> np.ndarray:
    """Voxels within radius_mm (L1, physical) of the centre. On the 2.5 mm grid this is
    the cross iterated twice, i.e. the original binary_dilation(iterations=2)."""
    r = [int(radius_mm // s) for s in spacing_mm]
    g = np.ogrid[tuple(slice(-k, k + 1) for k in r)]
    return sum(np.abs(gi) * s for gi, s in zip(g, spacing_mm)) <= radius_mm + 1e-6


def encode_hu(hu: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """HU volume + bool mask -> uint8 network input (see the table above)."""
    v = np.clip((hu - HU_LO) / (HU_HI - HU_LO), 0.0, 1.0)
    out = (1.0 + np.rint(v * 254.0)).astype(np.uint8)
    out[~mask] = 0
    return out

# ── self-supervised pretraining (s7+, branch ssl-dino) ───────────────────────
# Pretraining scans: every QC-passing yr0/yr1/yr2 scan of train + val patients.
# Test patients are never in it (asserted in s7 and dino_data).
SSL_ROUNDS = ("yr1", "yr2")                          # later rounds added by s7 (yr0 = S2 cache)
SSL_SPLITS = ("train", "val")
SSL_CACHE_NPY = CACHE_DIR / "rounds_u8.npy"          # s7 output: yr1/yr2 volumes, same encoding
SSL_CACHE_INDEX = CACHE_DIR / "rounds_index.csv"     # row -> scan + QC
SSL_SCANS_CSV = DATA / "ssl_scans.csv"               # s7 output: the pretraining scan list

# ── labelled training scans from every round (s14, branch joint-multiround) ──
ROUNDS_COHORT_CSV = DATA / "rounds_cohort.csv"       # s14 output: train + val scans, time from each scan
