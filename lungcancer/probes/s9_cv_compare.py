#!/usr/bin/env python3
"""S9 -- compare cross-validated probes (s9_cv_probe.py) on the same patients.

Per run: Harrell C within each test fold, averaged over folds (each fold has its
own model, so etas are only compared within a fold), plus the same for patients
still event-free and in follow-up at 1 year. Pairs: delta C = C(a) - C(b).
CIs and two-sided p from one bootstrap shared by all runs: patients are
resampled within each fold, and every run is scored on the same resample.
Writes runs/{name}/summary.csv (per run) and runs/{name}/pairs.csv (every pair).

Usage:
    env/.venv/bin/python -m lungcancer.probes.s9_cv_compare --runs cv_clinical cv_3dino cv_dinov3 ...
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from lungcancer.model import harrell_c_fast as harrell_c
from lungcancer.nlst import RUNS_DIR


def fold_mean_c(df: pd.DataFrame, etas: np.ndarray, idx_by_fold: list) -> np.ndarray:
    """Mean over folds of Harrell C, one value per run (rows of etas)."""
    t, e = df["time"].to_numpy(), df["event"].to_numpy()
    return np.array([np.nanmean([harrell_c(eta[i], t[i], e[i]) for i in idx_by_fold]) for eta in etas])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", default="cv_compare")
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()

    oofs = [pd.read_csv(Path(a.runs_dir) / r / "oof.csv", dtype={"pid": str}) for r in a.runs]
    df = oofs[0][["pid", "time", "event", "fold"]]
    for r, o in zip(a.runs, oofs):
        assert o[["pid", "time", "event", "fold"]].equals(df), f"{r}: patients or folds differ from {a.runs[0]}"
    etas = np.stack([o["eta"].to_numpy() for o in oofs])
    folds = [np.flatnonzero(df["fold"].to_numpy() == k) for k in sorted(df["fold"].unique())]
    late = df["time"].to_numpy() > 365
    folds_late = [i[late[i]] for i in folds]

    c, c_late = fold_mean_c(df, etas, folds), fold_mean_c(df, etas, folds_late)
    rng = np.random.default_rng(0)
    boot, boot_late = [], []
    for _ in range(a.n_boot):
        rs = [rng.choice(i, len(i)) for i in folds]
        boot.append(fold_mean_c(df, etas, rs))
        boot_late.append(fold_mean_c(df, etas, [i[late[i]] for i in rs]))
    boot, boot_late = np.array(boot), np.array(boot_late)

    summary = pd.DataFrame({"run": a.runs, "n": len(df), "events": int(df["event"].sum()),
                            "c": c, "c_lo": np.percentile(boot, 2.5, 0), "c_hi": np.percentile(boot, 97.5, 0),
                            "c_after_1y": c_late})
    pairs = []
    for i, j in itertools.combinations(range(len(a.runs)), 2):
        for metric, point, bt in (("c", c, boot), ("c_after_1y", c_late, boot_late)):
            d = bt[:, i] - bt[:, j]
            pairs.append({"a": a.runs[i], "b": a.runs[j], "metric": metric, "delta": point[i] - point[j],
                          "d_lo": np.percentile(d, 2.5), "d_hi": np.percentile(d, 97.5),
                          "p_boot": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
    pairs = pd.DataFrame(pairs)

    out = Path(a.runs_dir) / a.name
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 500):
        print(summary.round(4).to_string(index=False))
        print(f"\npaired delta = a - b, {a.n_boot} bootstrap resamples within folds")
        print(pairs[pairs.metric == "c"].round(4).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
