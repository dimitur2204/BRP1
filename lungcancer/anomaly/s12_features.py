#!/usr/bin/env python3
"""S12 -- patient anomaly features from the S11 token distances, and the nodule positive control.

Features (per patient; d1 = S11 nearest-reference cosine distance of a token):
  all_top1        mean d1 of the patient's top 1 % tokens (>= 5 tokens)  [AnomalyDINO's score]
  all_max, all_p99, all_dk_top1 (same top 1 % on the k-nearest distance dk)
  all_nabove_log  log(1 + number of tokens above their cell's reference 99th percentile)
  all_fracabove   that number / tokens
  {LUL..RLL}_top1, _max, _nabove_log   the same per lobe (rim tokens take the nearest lobe)
  {edge,inner}_top1, _nabove_log       next to the lung surface (<= 10 mm) / deeper
Written with the same tokens' mean-pooled `patch_lung` (S10) so S7/S9 can use the feature sets
`anomaly`, `patch_lung` and `patch_lung_anomaly` from one file. Also stored: the lobe and z/r/c of
the patient's most anomalous token, and the lobe with the highest per-lobe maximum.

--positive-control (no cancer labels; val split only): does anomaly pooling find what radiologists
reported at T0 (ctab code 51, non-calcified nodule >= 4 mm)?
  - AUC of each single score (no training) and of logistic probes fitted on train: anomaly
    features, patch_lung (the mean of the same tokens), both; bootstrap CIs, paired delta-AUC
  - AUC by largest-nodule diameter and attenuation (solid / ground glass / mixed)
  - localisation: is the lobe with the highest anomaly a reported nodule lobe? vs the chance
    of hitting it by lobe size
Writes runs/s12_positive_control/{auc.csv, auc_subgroups.csv, localisation.csv}.

Usage:
    env/.venv/bin/python -m lungcancer.anomaly.s12_features                      # -> <tokens stem>.anomaly_features.npz
    env/.venv/bin/python -m lungcancer.anomaly.s12_features --positive-control
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lungcancer.nlst import COHORT_CSV, DATA, PRSN_CSV, RUNS_DIR
from lungcancer.store import save_npz

EMB_DIR = DATA / "embeddings"
CTAB_CSV = PRSN_CSV.parent / "nlst_780_ctab_idc_20210527.csv"
LOBES = ("LUL", "LLL", "RUL", "RML", "RLL")                 # S10 lobe codes 1..5
EPI_TO_LOBE = {1: 3, 2: 4, 3: 5, 4: 1, 5: 1, 6: 2}          # ctab sct_epi_loc -> S10 lobe (lingula -> LUL)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default=str(EMB_DIR / "dinov3_tokens_lung_1mm.npz"), help="S10 metadata file")
    ap.add_argument("--anomaly", help="S11 file (default: <tokens stem>.anomaly.npz)")
    ap.add_argument("--out", help="default: <tokens stem>.anomaly_features.npz")
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--positive-control", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--report-dir", default=str(RUNS_DIR / "s12_positive_control"))
    return ap.parse_args()


def top_mean(x: np.ndarray, frac: float = 0.01, min_n: int = 5) -> float:
    if len(x) == 0:
        return np.nan
    k = min(len(x), max(min_n, int(np.ceil(frac * len(x)))))
    return float(np.partition(x, len(x) - k)[len(x) - k:].mean())


def build(a) -> None:
    tok = Path(a.tokens)
    stem = tok.with_suffix("")
    anom = Path(a.anomaly) if a.anomaly else stem.with_suffix(".anomaly.npz")
    out = Path(a.out) if a.out else stem.with_suffix(".anomaly_features.npz")
    if out.exists():
        raise SystemExit(f"{out} exists; outputs are write-once -- choose a new --out")
    m, s = np.load(tok), np.load(anom)
    n_pat = len(s["pid"])
    assert (s["pid"] == m["pid"][:n_pat]).all()
    off = m["offsets"][: n_pat + 1]
    d1, dk = s["d1"].astype(np.float32), s["dk"].astype(np.float32)
    lobe, zone, cell, thr = s["lobe_filled"], s["zone"], s["cell"], s["thr99"]
    above = d1 > thr[cell]
    z, r, c = m["z"][: off[-1]], m["r"][: off[-1]], m["c"][: off[-1]]
    names = ["all_top1", "all_max", "all_p99", "all_dk_top1", "all_nabove_log", "all_fracabove"]
    names += [f"{L}_{f}" for L in LOBES for f in ("top1", "max", "nabove_log")]
    names += [f"{e}_{f}" for e in ("edge", "inner") for f in ("top1", "nabove_log")]
    F = np.full((n_pat, len(names)), np.nan, np.float32)
    hot = np.zeros((n_pat, 4), np.int16)                     # lobe, z, r, c of the top token
    hot_lobe_max = np.zeros(n_pat, np.int8)                  # lobe with the highest per-lobe max
    for p in range(n_pat):
        i0, i1 = off[p], off[p + 1]
        x, xk, ab, lb, edge = d1[i0:i1], dk[i0:i1], above[i0:i1], lobe[i0:i1], zone[i0:i1] % 2 == 0
        row = [top_mean(x), x.max(), np.percentile(x, 99), top_mean(xk), np.log1p(ab.sum()), ab.mean()]
        lobe_max = []
        for L in range(1, 6):
            sel = lb == L
            row += [top_mean(x[sel]), x[sel].max() if sel.any() else np.nan, np.log1p(ab[sel].sum())]
            lobe_max.append(x[sel].max() if sel.any() else -np.inf)
        for sel in (edge, ~edge):
            row += [top_mean(x[sel]), np.log1p(ab[sel].sum())]
        F[p] = row
        j = int(np.argmax(x))
        hot[p] = (lb[j], z[i0 + j], r[i0 + j], c[i0 + j])
        hot_lobe_max[p] = int(np.argmax(lobe_max)) + 1
    # a lobe can be missing (resection, failed segmentation): fill with the patient's overall value
    for k, nm in enumerate(names):
        miss = np.isnan(F[:, k])
        if miss.any():
            base = {"top1": 0, "max": 1, "nabove_log": 4}[nm.split("_", 1)[1]]
            F[miss, k] = F[miss, base]
            print(f"{nm}: {int(miss.sum())} patients without tokens there, filled with the overall value")
    save_npz(out, pid=s["pid"], row=m["row"][:n_pat], anomaly=F, anomaly_names=np.array(names),
             patch_lung=m["patch_lung"][:n_pat], hot_token=hot, hot_lobe_max=hot_lobe_max,
             notes=f"S12 anomaly features ({len(names)}) + S10 patch_lung for {n_pat} patients")
    print(f"wrote {out}: {n_pat} patients x {len(names)} anomaly features")


# ── positive control: T0 nodules (no cancer labels) ──────────────────────────

def nodule_table(pids: pd.Index) -> pd.DataFrame:
    ct = pd.read_csv(CTAB_CSV, dtype={"pid": str})
    ct = ct[(ct["study_yr"] == 0) & (ct["sct_ab_desc"] == 51) & ct["pid"].isin(pids)].copy()
    ct["lobe"] = ct["sct_epi_loc"].map(EPI_TO_LOBE)
    big = ct.sort_values("sct_long_dia", ascending=False).groupby("pid").first()
    lobes = ct.dropna(subset=["lobe"]).groupby("pid")["lobe"].apply(lambda v: set(int(x) for x in v))
    out = pd.DataFrame(index=pids)
    out["nodule"] = out.index.isin(big.index)
    out["dia"] = big["sct_long_dia"].reindex(pids)
    out["att"] = big["sct_pre_att"].reindex(pids)
    out["lobes"] = lobes.reindex(pids)
    return out


def auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def boot_auc(y, scores: dict, n_boot: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    b = {k: [] for k in scores}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        for k, s in scores.items():
            b[k].append(auc(y[i], s[i]))
    return {k: np.array(v) for k, v in b.items()}


def logistic(Xtr, ytr, Xva):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=5, scoring="roc_auc", max_iter=2000, n_jobs=-1))
    model.fit(Xtr, ytr)
    return model.decision_function(Xva)


def positive_control(a) -> None:
    stem = Path(a.tokens).with_suffix("")
    f = np.load(Path(a.out) if a.out else stem.with_suffix(".anomaly_features.npz"))
    names = list(f["anomaly_names"])
    cohort = pd.read_csv(a.cohort, dtype={"pid": str}).set_index("pid").loc[f["pid"]]
    lab = nodule_table(cohort.index)
    y = lab["nodule"].to_numpy(int)
    tr, va = (cohort["split"] == "train").to_numpy(), (cohort["split"] == "val").to_numpy()
    A, P = f["anomaly"], f["patch_lung"]
    print(f"T0 nodule >= 4 mm: train {y[tr].mean():.3f} of {tr.sum()}, val {y[va].mean():.3f} of {va.sum()}")

    scores = {f"unsup:{k}": A[va, names.index(k)] for k in ("all_top1", "all_max", "all_p99", "all_nabove_log",
                                                             "all_dk_top1")}
    scores["probe:anomaly"] = logistic(A[tr], y[tr], A[va])
    scores["probe:patch_lung"] = logistic(P[tr], y[tr], P[va])
    scores["probe:patch_lung+anomaly"] = logistic(np.c_[P[tr], A[tr]], y[tr], np.c_[P[va], A[va]])
    yv = y[va]
    bt = boot_auc(yv, scores, a.n_boot)
    rows = [{"score": k, "auc": auc(yv, s), "lo": np.nanpercentile(bt[k], 2.5), "hi": np.nanpercentile(bt[k], 97.5)}
            for k, s in scores.items()]
    for k in ("probe:anomaly", "probe:patch_lung+anomaly", "unsup:all_top1"):
        d = bt[k] - bt["probe:patch_lung"]
        rows.append({"score": f"delta {k} - probe:patch_lung", "auc": auc(yv, scores[k]) - auc(yv, scores["probe:patch_lung"]),
                     "lo": np.nanpercentile(d, 2.5), "hi": np.nanpercentile(d, 97.5),
                     "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
    res = pd.DataFrame(rows)

    sub = []                                                  # positives of one kind vs all negatives
    lv, neg = lab[va], yv == 0
    for nm, sel in [("4-5 mm", (lv["dia"] >= 4) & (lv["dia"] < 6)), ("6-7 mm", (lv["dia"] >= 6) & (lv["dia"] < 8)),
                    ("8-14 mm", (lv["dia"] >= 8) & (lv["dia"] < 15)), (">= 15 mm", lv["dia"] >= 15),
                    ("solid", lv["att"] == 1), ("ground glass", lv["att"] == 2), ("mixed", lv["att"] == 3)]:
        keep = neg | sel.to_numpy()
        sub.append({"subgroup": nm, "n_pos": int(sel.sum()),
                    **{k: auc(yv[keep], scores[k][keep]) for k in ("unsup:all_top1", "probe:anomaly", "probe:patch_lung")}})
    sub = pd.DataFrame(sub)

    # localisation among val patients with a reported nodule lobe
    anom = Path(a.anomaly) if a.anomaly else stem.with_suffix(".anomaly.npz")
    tok_shares = lobe_shares(anom, Path(a.tokens), np.flatnonzero(va))
    loc = []
    for j, p in enumerate(np.flatnonzero(va)):
        lobes = lab["lobes"].iloc[p]
        if not isinstance(lobes, set) or not lobes:
            continue
        loc.append({"pid": f["pid"][p], "hit_lobe_max": int(f["hot_lobe_max"][p]) in lobes,
                    "hit_top_token": int(f["hot_token"][p, 0]) in lobes,
                    "chance": float(sum(tok_shares[j, L - 1] for L in lobes)), "n_lobes": len(lobes)})
    loc = pd.DataFrame(loc)

    out = Path(a.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "auc.csv", index=False)
    sub.to_csv(out / "auc_subgroups.csv", index=False)
    loc.to_csv(out / "localisation.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nval AUC, T0 nodule >= 4 mm (bootstrap 95% CI):\n" + res.round(4).to_string(index=False))
        print("\nby largest nodule (positives of that kind vs all val negatives):\n" + sub.round(4).to_string(index=False))
    if len(loc):
        print(f"\nlocalisation, {len(loc)} val patients with a reported lobe: lobe with the highest anomaly is a "
              f"reported lobe {loc['hit_lobe_max'].mean():.3f}; lobe of the top token {loc['hit_top_token'].mean():.3f}; "
              f"chance by lobe size {loc['chance'].mean():.3f}")
    print(f"wrote {out}")


def lobe_shares(anomaly: Path, tokens: Path, rows: np.ndarray) -> np.ndarray:
    """Share of each patient's tokens per lobe (filled lobes), for the localisation chance level."""
    s = np.load(anomaly)
    off = np.load(tokens)["offsets"]
    lb = s["lobe_filled"]
    return np.stack([np.bincount(lb[off[p]:off[p + 1]], minlength=6)[1:6] / (off[p + 1] - off[p]) for p in rows])


def main() -> None:
    a = parse_args()
    if a.positive_control:
        positive_control(a)
    else:
        build(a)


if __name__ == "__main__":
    main()
