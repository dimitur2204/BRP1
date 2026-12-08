#!/usr/bin/env python3
"""S13 -- positive controls for frozen encoders: what do they see at T0, without cancer labels?

For each embedding file and feature set, a logistic probe (S12's: standardised, CV-chosen L2)
is fitted on the train split and scored on the val split, for T0 radiologist findings in the
public IDC-780 `ctab` table (study_yr 0; one row per abnormality, sct_ab_desc = code):
  nodule      51  non-calcified nodule >= 4 mm (also by largest-nodule size and attenuation)
  adenopathy  56  hilar / mediastinal adenopathy
  consolid    58  consolidation
  emphysema   59  emphysema
  cardiovasc  60  significant cardiovascular abnormality
  fibrosis    61  reticular / reticulonodular opacities, honeycombing, fibrosis, scar
A finding with < 30 val positives is skipped. Output per finding: val AUC with a bootstrap
95% CI, and the paired delta-AUC of every encoder against the first one (same bootstrap
resamples). Test-split patients are never read.

Encoders are given as name=path[:feature_set] (feature set default patch_lung; also cls,
patch, last4, or a "+"-joined list such as cls+patch_lung). The npz must hold `pid`.

Usage:
    env/.venv/bin/python -m lungcancer.anomaly.s13_controls \\
        --features dinov3_1mm=data/embeddings/dinov3_fullct_3win_1mm.npz \\
                   dinov3_lung2p5=data/embeddings/dinov3_fullct_lung_2p5mm.npz \\
                   meddinov3_1mm=data/embeddings/meddinov3_fullct_ct_1mm.npz \\
        --run-name s13_controls_meddinov3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lungcancer.nlst import COHORT_CSV, RUNS_DIR
from lungcancer.anomaly.s12_features import CTAB_CSV, auc, boot_auc, logistic, nodule_table

FINDINGS = {"nodule": 51, "adenopathy": 56, "consolid": 58, "emphysema": 59, "cardiovasc": 60, "fibrosis": 61}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", required=True, help="name=path[:feature_set]")
    ap.add_argument("--run-name", default="s13_controls")
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--min-val-pos", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=1000)
    return ap.parse_args()


def load_encoder(spec: str, pids: pd.Index) -> tuple[str, np.ndarray]:
    name, rest = spec.split("=", 1)
    path, fs = (rest.rsplit(":", 1) if ":" in Path(rest).name else (rest, "patch_lung"))
    z = np.load(path)
    order = pd.Series(np.arange(len(z["pid"])), index=z["pid"].astype(str))
    missing = pids.difference(order.index)
    if len(missing):
        raise SystemExit(f"{name}: {len(missing)} cohort patients missing from {path}")
    X = np.concatenate([z[k] for k in fs.split("+")], axis=1)[order.loc[pids].to_numpy()]
    if not np.isfinite(X).all():
        raise SystemExit(f"{name}: non-finite features")
    return name, X


def main() -> None:
    a = parse_args()
    cohort = pd.read_csv(a.cohort, dtype={"pid": str})
    cohort = cohort[cohort["split"].isin(["train", "val"])].set_index("pid")      # never test
    tr, va = (cohort["split"] == "train").to_numpy(), (cohort["split"] == "val").to_numpy()
    ct = pd.read_csv(CTAB_CSV, dtype={"pid": str})
    ct = ct[(ct["study_yr"] == 0) & ct["pid"].isin(cohort.index)]
    labels = {f: cohort.index.isin(ct.loc[ct["sct_ab_desc"] == c, "pid"]).astype(int) for f, c in FINDINGS.items()}
    encoders = dict(load_encoder(s, cohort.index) for s in a.features)
    ref = next(iter(encoders))
    nod = nodule_table(cohort.index)
    rows, sub = [], []
    for f, y in labels.items():
        if y[va].sum() < a.min_val_pos:
            print(f"{f}: {y[va].sum()} val positives < {a.min_val_pos}, skipped")
            continue
        scores = {e: logistic(X[tr], y[tr], X[va]) for e, X in encoders.items()}
        yv = y[va]
        bt = boot_auc(yv, scores, a.n_boot)
        for e, s in scores.items():
            d = bt[e] - bt[ref]
            rows.append({"finding": f, "code": FINDINGS[f], "val_pos": int(yv.sum()), "val_prev": yv.mean(),
                         "encoder": e, "auc": auc(yv, s), "lo": np.nanpercentile(bt[e], 2.5),
                         "hi": np.nanpercentile(bt[e], 97.5), f"d_vs_{ref}": auc(yv, s) - auc(yv, scores[ref]),
                         "d_lo": np.nanpercentile(d, 2.5), "d_hi": np.nanpercentile(d, 97.5)})
        print(f"{f}: done", flush=True)
        if f == "nodule":                                   # positives of one kind vs all val negatives
            lv, neg = nod[va], yv == 0
            for nm, sel in [("4-5 mm", (lv["dia"] >= 4) & (lv["dia"] < 6)), ("6-7 mm", (lv["dia"] >= 6) & (lv["dia"] < 8)),
                            ("8-14 mm", (lv["dia"] >= 8) & (lv["dia"] < 15)), (">= 15 mm", lv["dia"] >= 15),
                            ("solid", lv["att"] == 1), ("ground glass", lv["att"] == 2)]:
                keep = neg | sel.to_numpy()
                sub.append({"subgroup": nm, "n_pos": int(sel.sum()),
                            **{e: auc(yv[keep], s[keep]) for e, s in scores.items()}})
    out = Path(RUNS_DIR) / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    res, sub = pd.DataFrame(rows), pd.DataFrame(sub)
    res.to_csv(out / "auc.csv", index=False)
    sub.to_csv(out / "auc_nodule_subgroups.csv", index=False)
    (out / "config.txt").write_text(str(vars(a)) + "\n")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nval AUC of train-fitted probes (bootstrap 95% CI; delta vs " + ref + "):\n"
              + res.round(3).to_string(index=False))
        print("\nT0 nodule, by largest nodule (that kind vs all val negatives):\n" + sub.round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
