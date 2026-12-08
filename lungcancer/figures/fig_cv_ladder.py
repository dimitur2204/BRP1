#!/usr/bin/env python3
"""CV ladder figure: added value of each frozen foundation model over clinical-5.

Reads the S9 cross-validation outputs (runs/{cv_compare, cv_compare_meddinov3,
cv_compare_medssl}/{pairs,summary}.csv) and plots, per image model, the C-index gain
over the clinical-5 Cox model (age, sex, smoking, lung volume, lung density) with
its 95 % bootstrap CI: image features alone and image + clinical-5.

pairs.csv holds delta = C(a) - C(b) with a = cv_clinical5, so the gain of model b is
-delta and its CI is [-d_hi, -d_lo].

Usage:
    env/.venv/bin/python -m lungcancer.figures.fig_cv_ladder   # -> results/figs/cv_foundation_ladder.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from lungcancer.nlst import FIGS, RUNS_DIR  # noqa: E402

CV_DIRS = ["cv_compare", "cv_compare_meddinov3", "cv_compare_medssl"]
REFERENCE = "cv_clinical5"
ROWS = [  # (label, S9 run name)
    ("3DINO (3D CT ViT), lung mask, 2.5 mm", "cv_3dino"),
    ("DINOv3-L 2D, lung mask, coarse patches", "cv_dinov3s1"),
    ("DINOv3-L 2D, lung mask, fine patches", "cv_dinov3"),
    ("DINOv3-L, full chest, lung window, 2.5 mm", "cv_fct_lung_2p5mm"),
    ("DINOv3-L, full chest, 3 windows, 2.5 mm", "cv_fct_3win_2p5mm"),
    ("DINOv3-L, full chest, 3 windows, 1 mm", "cv_fct_3win_1mm"),
    ("MedDINOv3 (CT-pretrained), full chest, 1 mm", "cv_med_1mm"),
    ("MedDINOv3, full chest, 0.5 mm", "cv_med_0p5mm"),
    ("MedDINOv3 + our NLST SSL, full chest, 1 mm", "cv_medssl_1mm"),
]
SERIES = [("", "#2a6fdb", 0.13, "image only"), ("_clin5", "#e07b24", -0.13, "image + clinical-5")]


def main() -> None:
    pairs = pd.concat([pd.read_csv(RUNS_DIR / d / "pairs.csv") for d in CV_DIRS])
    summary = pd.concat([pd.read_csv(RUNS_DIR / d / "summary.csv") for d in CV_DIRS])
    summary = summary.drop_duplicates("run").set_index("run")
    pairs = pairs[(pairs.a == REFERENCE) & (pairs.metric == "c")].drop_duplicates("b").set_index("b")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (_, run) in enumerate(ROWS[::-1]):
        for suffix, colour, offset, label in SERIES:
            q = pairs.loc[run + suffix]
            gain, lo, hi = -q.delta, -q.d_hi, -q.d_lo
            ax.errorbar(gain, i + offset, xerr=[[gain - lo], [hi - gain]], fmt="o", color=colour, ms=5,
                        capsize=0, lw=2, label=None if i else label)
            ax.text(0.091, i + offset, f"C {summary.loc[run + suffix, 'c']:.3f}", va="center", fontsize=8,
                    color=colour)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([label for label, _ in ROWS[::-1]], fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(0, 0.1)
    ax.set_xlabel(f"ΔC over clinical-5 (C {summary.loc[REFERENCE, 'c']:.3f}), 95% bootstrap CI")
    ax.set_title("Frozen foundation models + linear Cox probe, 5-fold CV (16,345 patients, 1,034 cancers)",
                 fontsize=10)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "cv_foundation_ladder.png", dpi=150)
    for _, run in ROWS:
        print(f"{run:20s} {summary.loc[run, 'c']:.3f} {summary.loc[run + '_clin5', 'c']:.3f}"
              f"  d={-pairs.loc[run, 'delta']:+.3f}")


if __name__ == "__main__":
    main()
