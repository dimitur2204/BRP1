#!/usr/bin/env python3
"""S9 -- cross-validated linear Cox probe over the whole cohort (frozen features).

S7/S5 test on 2,452 patients with 155 events: too few to tell encoders 0.02 C
apart. The encoders are frozen and never saw an NLST label, so the probe can be
cross-validated over all 16,345 patients (~1,034 events) instead:
  folds      5 folds stratified by event, seeded with SPLIT_SEED; the same folds
             for every run (they depend only on cohort.csv). The S3 split is not
             used here.
  per fold   test = fold k, val = fold k+1, train = the other 3 (60/20/20, as S7).
             Features standardised with the train folds' mean/SD. For every
             feature set in --feature-sets, the S7 elastic-net Cox path is fitted
             on train; the (feature set, penalty) with the best val C predicts
             the test fold. The test fold is never used for any choice.
Every patient gets exactly one out-of-fold eta. s9_cv_compare.py compares runs.
Writes runs/{run_name}/: config.json, cv_choice.csv (choice per fold),
cv_grid.csv (val C per fold, feature set and penalty), oof.csv (pid, fold, time,
event, eta).

Usage (CPU job, ~10-40 min):
    sbatch slurm/submit_s9_cv.sh --features data/embeddings/3dino.npz --run-name cv_3dino
    sbatch slurm/submit_s9_cv.sh --feature-sets none --clinical --run-name cv_clinical
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lungcancer.model import harrell_c_fast as harrell_c
from lungcancer.nlst import COHORT_CSV, DATA, RUNS_DIR, SPLIT_SEED
from lungcancer.probes.s7_probe import FEATURE_SETS, design, fit_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(DATA / "embeddings" / "3dino.npz"))
    ap.add_argument("--feature-sets", nargs="+", choices=FEATURE_SETS, default=["cls", "patch", "cls_patch", "last4"])
    ap.add_argument("--clinical", action="store_true", help="append age, sex, current smoking")
    ap.add_argument("--clinical5", action="store_true", help="--clinical + lung volume and mean lung HU")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--l1-ratio", type=float, default=0.5)
    ap.add_argument("--n-alphas", type=int, default=50)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    return ap.parse_args()


def make_folds(event: np.ndarray, k: int, seed: int = SPLIT_SEED) -> np.ndarray:
    """Fold index per patient (cohort order), events and non-events dealt out evenly."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(event), int)
    for ev in (0, 1):
        idx = np.flatnonzero(event == ev)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def main() -> None:
    a = parse_args()
    cohort = pd.read_csv(a.cohort, dtype={"pid": str})
    t, e = cohort["time"].to_numpy(float), cohort["event"].to_numpy(int)
    fold = make_folds(e, a.n_folds)
    Xs = {fs: design(cohort, argparse.Namespace(features=a.features, feature_set=fs, clinical=a.clinical,
                                           clinical5=a.clinical5))[0]
          for fs in a.feature_sets}
    print(f"{len(cohort)} patients, {e.sum()} events, {a.n_folds} folds; feature sets "
          + ", ".join(f"{fs} ({X.shape[1]})" for fs, X in Xs.items()), flush=True)

    oof = np.full(len(cohort), np.nan)
    grid, choice, t0 = [], [], time.time()
    for k in range(a.n_folds):
        te, va = fold == k, fold == (k + 1) % a.n_folds
        tr = ~(te | va)
        best = None
        for fs, X in Xs.items():
            mu, sd = X[tr].mean(0), X[tr].std(0)
            Z = (X - mu) / np.where(sd > 0, sd, 1.0)
            m = fit_path(Z[tr], t[tr], e[tr], a.l1_ratio, a.n_alphas)
            for alpha, coef in zip(m.alphas_, m.coef_.T):
                nz = int((coef != 0).sum())
                vc = harrell_c(Z[va] @ coef, t[va], e[va])
                grid.append({"fold": k, "feature_set": fs, "alpha": float(alpha), "nonzero": nz, "val_c": vc})
                if nz and (best is None or vc > best["val_c"]):
                    best = {"fold": k, "feature_set": fs, "alpha": float(alpha), "nonzero": nz, "val_c": vc,
                            "train_c": harrell_c(Z[tr] @ coef, t[tr], e[tr]), "eta": Z[te] @ coef}
        assert best is not None, f"fold {k}: every penalty gave an all-zero model"
        oof[te] = best.pop("eta")
        choice.append({**best, "n_train": int(tr.sum()), "events_train": int(e[tr].sum()),
                       "n_test": int(te.sum()), "events_test": int(e[te].sum())})
        print(f"fold {k}: {best['feature_set']}, alpha {best['alpha']:.3g}, {best['nonzero']} non-zero, "
              f"train C {best['train_c']:.4f}, val C {best['val_c']:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    assert np.isfinite(oof).all()

    out = Path(a.runs_dir) / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "fold_seed": SPLIT_SEED}, indent=2))
    pd.DataFrame(grid).to_csv(out / "cv_grid.csv", index=False)
    pd.DataFrame(choice).to_csv(out / "cv_choice.csv", index=False)
    cohort[["pid", "time", "event"]].assign(fold=fold, eta=oof).to_csv(out / "oof.csv", index=False)
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
