#!/usr/bin/env python3
"""M2 -- compare every model on the shared held-out test split (2,452 patients, 155 cancers).

Reads only the M1 snapshot (`results/comparison/inputs/`) and `data/cohort.csv` (covariates). Every
score in it was already evaluated on test by its own branch; M2 recomputes all of them
with one protocol and one shared bootstrap, so the numbers are comparable. No model,
feature set, epoch or threshold is chosen here: cut points and thresholds come from val.

Scores (higher = higher risk):
  - the registry scores (`registry.MODELS`), plus
  - age            age at T0, as is
  - clin5          Cox(age, sex, smoking, lung volume, mean lung HU) fitted on val
  - clin5_train    the same Cox fitted on train (reference for the full-score models)
  - clin5+{key}    Cox(clin5 covariates + eta per val-SD) fitted on val (S5 "added value")

Metrics (definitions and how to read them: docs/model_comparison.md §3):
  Harrell C (+ after 1 y), Uno C (tau 5 y), cumulative/dynamic AUC at 1/2/3/5 y, all with
  a 1,000x patient bootstrap shared by every score (so paired differences keep their
  correlation); added value over clin5 (delta C, delta AUC); pairwise delta C; HR per SD
  and per tertile, unadjusted and adjusted for the clin5 covariates; KM by tertile
  (cut points from val), adjusted (standardised) and stratified KM; share of 5-year
  cancers in the top 10/20 % (thresholds from val); train/val/test C; Spearman
  correlations; training curves, probe paths, DINO pretraining curves.

The concordance statistics use an exact vectorised re-implementation of sksurv's
estimators (bootstrap = integer patient weights); `--check` verifies it against
sksurv and the branches' own S5 outputs (results/comparison/results/check_*.csv).

Usage:
    env/.venv/bin/python -m lungcancer.compare.m2_compare [--n-boot 1000] [--n-boot-curves 200]
-> results/comparison/results/*.csv, results/comparison/results/tables.md, results/comparison/figs/*.png
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lungcancer.compare import registry as R
from lungcancer.nlst import COHORT_CSV, PROJECT

IN = PROJECT / "results" / "comparison" / "inputs"
RES = PROJECT / "results" / "comparison" / "results"
FIGS = PROJECT / "results" / "comparison" / "figs"

YEAR = 365.25
HORIZONS = (1, 2, 3, 5)
TAU_UNO = 5 * YEAR
TOL = 1e-8                      # sksurv tied_tol
CLIN5 = ["age", "male", "cigsmok", "lung_ml", "lung_mean_hu"]
TERTILES = ["low", "mid", "high"]
SEX = {"F": "female", "M": "male"}
SMOKING = {0: "former smoker", 1: "current smoker"}

# ── palette (dataviz reference palette, light mode) ─────────────────────────
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TERT = ["#86b6ef", "#2a78d6", "#104281"]          # ordinal blue ramp 250 / 450 / 650
REF = MUTED                                        # reference (non-image) marks


# ═════════════════════════════════════════════════════════════════════════════
# Concordance engine
# ═════════════════════════════════════════════════════════════════════════════
class Pairs:
    """Comparable pairs for one concordance-type statistic.

    rows: indices of the 'case' patients (the earlier event); cmp[r, j]: patient j is a
    valid comparison for case r; a[r]: case weight. With integer patient weights W (B, n)
    -- a bootstrap resample is W = how often each patient was drawn -- the statistic is

        sum_r W_r a_r sum_j W_j cmp[r,j] s(r,j)  /  sum_r W_r a_r sum_j W_j cmp[r,j]

    with s = 1 if est_r > est_j, 1/2 if |est_r - est_j| <= 1e-8, else 0. This equals
    sksurv's estimator on the resampled (duplicated) data, because copies of one patient
    are never comparable with each other (same time; an event is only comparable with a
    censored patient at the same time).
    """

    def __init__(self, rows: np.ndarray, cmp: np.ndarray, a: np.ndarray):
        keep = cmp.any(axis=1) & (a > 0)
        self.rows, self.cmp, self.a = rows[keep], cmp[keep].astype(float), a[keep]
        self._den = {}

    def stat(self, est: np.ndarray, W: np.ndarray, wkey: str) -> np.ndarray:
        er = est[self.rows]
        diff = er[:, None] - est[None, :]
        s = (diff > TOL) + 0.5 * (np.abs(diff) <= TOL)
        wa = W[:, self.rows] * self.a
        num = (wa * (W @ (self.cmp * s).T)).sum(axis=1)
        if wkey not in self._den:
            self._den[wkey] = (wa * (W @ self.cmp.T)).sum(axis=1)
        den = self._den[wkey]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)


def harrell_pairs(t: np.ndarray, e: np.ndarray, mask: np.ndarray | None = None,
                  a: np.ndarray | None = None) -> Pairs:
    """Harrell (a = 1) or Uno (a = ipcw^2 for events before tau) pairs; `mask` restricts the
    patients (e.g. still event-free and in follow-up at 1 year)."""
    n = len(t)
    m = np.ones(n, bool) if mask is None else mask
    rows = np.flatnonzero((e == 1) & m)
    tr = t[rows][:, None]
    cmp = ((t[None, :] > tr) | ((t[None, :] == tr) & (e[None, :] == 0))) & m[None, :]
    return Pairs(rows, cmp, np.ones(len(rows)) if a is None else a[rows])


def auc_pairs(t: np.ndarray, e: np.ndarray, ipcw: np.ndarray, horizon: float) -> Pairs:
    """Cumulative/dynamic AUC at `horizon` (sksurv): cases = events with t <= horizon,
    weighted by 1/G(t); controls = everyone with t > horizon."""
    rows = np.flatnonzero((e == 1) & (t <= horizon))
    cmp = np.broadcast_to(t[None, :] > horizon, (len(rows), len(t)))
    return Pairs(rows, cmp, ipcw[rows])


def boot_weights(n: int, n_boot: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    return np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float)


def ci(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


def fmt_p(p: float) -> str:
    """Bootstrap p-values resolve to 1/n_boot; print 0 as '<0.001'."""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def p_two_sided(d: np.ndarray) -> float:
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


# ═════════════════════════════════════════════════════════════════════════════
# Data
# ═════════════════════════════════════════════════════════════════════════════
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = pd.read_csv(IN / "predictions.csv.gz", dtype={"pid": str})
    cohort = pd.read_csv(COHORT_CSV, dtype={"pid": str})
    cov = cohort[["pid", "age", "sex", "cigsmok", "lung_ml", "lung_mean_hu"]].copy()
    cov["male"] = (cov["sex"] == "M").astype(float)
    df = pred.merge(cov, on="pid", how="left", validate="one_to_one")
    assert df[CLIN5].notna().all().all()
    models = pd.read_csv(IN / "models.csv").set_index("key")
    return df, models


def cox_fit(X: pd.DataFrame, d: pd.DataFrame):
    from lifelines import CoxPHFitter
    return CoxPHFitter().fit(X.assign(time=d["time"].to_numpy(), event=d["event"].to_numpy()),
                             "time", "event")


def add_clinical_scores(df: pd.DataFrame, image_keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """age, clin5 and clin5+{key} (Cox fitted on val, as S5's added-value analysis)."""
    from scipy.stats import chi2
    val = df[df.split == "val"]
    df = df.copy()
    df["age_score"] = df["age"].astype(float)
    c5 = cox_fit(val[CLIN5], val)
    df["clin5"] = c5.predict_log_partial_hazard(df[CLIN5]).to_numpy()
    tr = df[df.split == "train"]
    df["clin5_train"] = cox_fit(tr[CLIN5], tr).predict_log_partial_hazard(df[CLIN5]).to_numpy()
    fits = []
    for k in image_keys:
        m, sd = val[k].mean(), val[k].std()
        z = lambda d: pd.concat([d[CLIN5], ((d[k] - m) / sd).rename("eta_per_sd")], axis=1)
        f = cox_fit(z(val), val)
        df[f"clin5+{k}"] = f.predict_log_partial_hazard(z(df)).to_numpy()
        s = f.summary.loc["eta_per_sd"]
        lr = 2 * (f.log_likelihood_ - c5.log_likelihood_)
        fits.append({"key": k, "hr_eta_per_sd_val_fit": s["exp(coef)"],
                     "hr_lo": s["exp(coef) lower 95%"], "hr_hi": s["exp(coef) upper 95%"],
                     "lr_test_p_val": float(chi2.sf(lr, 1)),
                     **{f"hr_{c}_with_eta": f.summary.loc[c, "exp(coef)"] for c in CLIN5},
                     **{f"hr_{c}_clin5_only": c5.summary.loc[c, "exp(coef)"] for c in CLIN5}})
    return df, pd.DataFrame(fits)


# ═════════════════════════════════════════════════════════════════════════════
# Metrics
# ═════════════════════════════════════════════════════════════════════════════
class TestSet:
    def __init__(self, df: pd.DataFrame, n_boot: int):
        from sksurv.nonparametric import CensoringDistributionEstimator
        from sksurv.util import Surv
        self.d = df[df.split == "test"].reset_index(drop=True)
        tr = df[df.split == "train"]
        self.t = self.d["time"].to_numpy(float)
        self.e = self.d["event"].to_numpy(int)
        cens = CensoringDistributionEstimator().fit(
            Surv.from_arrays(tr["event"].astype(bool).to_numpy(), tr["time"].to_numpy(float)))
        self.ipcw = cens.predict_ipcw(Surv.from_arrays(self.e.astype(bool), self.t))
        self.late = self.t > 365
        self.pairs = {
            "c": harrell_pairs(self.t, self.e),
            "c_after_1y": harrell_pairs(self.t, self.e, mask=self.late),
            "uno_c_5y": harrell_pairs(self.t, self.e,
                                      a=np.where(self.t < TAU_UNO, self.ipcw ** 2, 0.0)),
            **{f"auc_{y}y": auc_pairs(self.t, self.e, self.ipcw, y * YEAR) for y in HORIZONS},
        }
        self.W = {"point": np.ones((1, len(self.d))), "boot": boot_weights(len(self.d), n_boot)}
        self._cache: dict = {}

    def stats(self, est: np.ndarray, key: str) -> dict:
        """{metric: (point, boot array)} for one score; cached per score key."""
        if key not in self._cache:
            self._cache[key] = {m: (float(p.stat(est, self.W["point"], "point")[0]),
                                    p.stat(est, self.W["boot"], "boot"))
                                for m, p in self.pairs.items()}
        return self._cache[key]


def harrell_point(est: np.ndarray, t: np.ndarray, e: np.ndarray, mask=None) -> float:
    return float(harrell_pairs(t, e, mask=mask).stat(est, np.ones((1, len(t))), "p")[0])


def km_tertile_table(d: pd.DataFrame, score: np.ndarray, cuts: np.ndarray, key: str) -> list[dict]:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test
    grp = np.digitize(score, cuts)
    p = multivariate_logrank_test(d["time"], grp, d["event"]).p_value
    rows = []
    for g, name in enumerate(TERTILES):
        m = grp == g
        km = KaplanMeierFitter().fit(d.loc[m, "time"] / YEAR, d.loc[m, "event"])
        rows.append({"key": key, "tertile": name, "n": int(m.sum()),
                     "events": int(d.loc[m, "event"].sum()),
                     "cum_incidence_1y": 1 - float(km.predict(1.0)),
                     "cum_incidence_5y": 1 - float(km.predict(5.0)),
                     "logrank_p": p})
    return rows


def hazard_ratios(d: pd.DataFrame, score: np.ndarray, m: float, sd: float, cuts: np.ndarray,
                  key: str, adjust: bool) -> list[dict]:
    z = pd.DataFrame({"per_sd": (score - m) / sd}, index=d.index)
    grp = np.digitize(score, cuts)
    tert = pd.DataFrame({"mid_vs_low": (grp == 1).astype(float),
                         "high_vs_low": (grp == 2).astype(float)}, index=d.index)
    rows = []
    for expo in (z, tert):
        for label in ("unadjusted", "adjusted_clin5"):
            if label == "adjusted_clin5" and not adjust:
                continue
            X = expo if label == "unadjusted" else pd.concat([expo, d[CLIN5]], axis=1)
            s = cox_fit(X, d).summary
            for term in expo.columns:
                rows.append({"key": key, "model": label, "term": term,
                             "hr": s.loc[term, "exp(coef)"], "hr_lo": s.loc[term, "exp(coef) lower 95%"],
                             "hr_hi": s.loc[term, "exp(coef) upper 95%"], "p": s.loc[term, "p"]})
    return rows


# ═════════════════════════════════════════════════════════════════════════════
# Figures
# ═════════════════════════════════════════════════════════════════════════════
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlesize": 9.5, "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "lines.linewidth": 2,
        "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 150,
        "savefig.bbox": "tight"})
    return plt


def forest(ax, labels, est, lo, hi, color, ref_rows=(), hollow=None, hollow_label=None,
           est_label=None):
    y = np.arange(len(labels))[::-1]
    for yi, e, l, h, lab in zip(y, est, lo, hi, labels):
        c = REF if lab in ref_rows else color
        ax.plot([l, h], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(e, yi, "o", ms=6, color=c, mec=SURFACE, mew=1.5, zorder=3)
    if hollow is not None:
        ax.plot(hollow, y, "o", ms=6, mfc="none", mec=INK2, mew=1.2, zorder=4, label=hollow_label)
        ax.plot([], [], "o", ms=6, color=color, label=est_label)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    return y


def save(fig, name: str):
    fig.savefig(FIGS / name)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  wrote results/comparison/figs/{name}")


# ═════════════════════════════════════════════════════════════════════════════
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-curves", type=int, default=200,
                    help="bootstrap resamples for the adjusted-KM bands")
    ap.add_argument("--no-check", action="store_true", help="skip the sksurv / S5 checks")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=FutureWarning)
    t0 = time.time()

    df, models = load()
    image_keys = [k for k in models.index if k not in ("age", "clin3", "clin5", "clin5_train")]
    # *_total = clinical part + image part: refitting with clinical-5 absorbs the clinical
    # part, so their added value equals the image part's -> not repeated
    image_keys = [k for k in image_keys if not k.endswith("_total")]
    df, val_fits = add_clinical_scores(df, image_keys)
    col = {k: k for k in models.index}
    col["age"] = "age_score"
    label = models["label"].to_dict()
    group = models["group"].to_dict()
    tested = [k for k in models.index if bool(models.loc[k, "tested"])]
    for k in image_keys:
        col[f"clin5+{k}"] = f"clin5+{k}"
        label[f"clin5+{k}"] = f"Clinical-5 + {label[k]}"
    val = df[df.split == "val"]
    T = TestSet(df, a.n_boot)
    d = T.d
    print(f"test: {len(d)} patients, {int(T.e.sum())} events; {a.n_boot} bootstrap resamples "
          f"({time.time() - t0:.0f} s)")

    # ── 1. per-score metrics (test) ──────────────────────────────────────────
    rows = []
    for k in tested:
        s = T.stats(d[col[k]].to_numpy(float), k)
        r = {"key": k, "label": label[k], "group": group[k]}
        for mname, (pt, bt) in s.items():
            r[mname] = pt
            r[f"{mname}_lo"], r[f"{mname}_hi"] = ci(bt)
        rows.append(r)
    metrics = pd.DataFrame(rows)

    # train / val / test C (point estimates; val was used for selection -> optimistic)
    gen = []
    for k in tested:
        rr = {"key": k, "label": label[k], "group": group[k]}
        for split in ("train", "val", "test"):
            sd_ = df[df.split == split]
            est = sd_[col[k]].to_numpy(float)
            t, e = sd_["time"].to_numpy(float), sd_["event"].to_numpy(int)
            rr[f"c_{split}"] = harrell_point(est, t, e)
            rr[f"c_after_1y_{split}"] = harrell_point(est, t, e, mask=t > 365)
        rr["fitted_on"] = {"clin5": "val", "age": "-", "clin5_train": "train"}.get(
            k, "train (selected on val)")
        gen.append(rr)
    gen = pd.DataFrame(gen)
    metrics = metrics.merge(gen[["key", "c_train", "c_val", "c_after_1y_val"]], on="key")

    # ── 2. added value over clinical-5 (test) ────────────────────────────────
    base = T.stats(d["clin5"].to_numpy(float), "clin5")
    av = []
    for k in image_keys:
        s = T.stats(d[f"clin5+{k}"].to_numpy(float), f"clin5+{k}")
        r = {"key": k, "label": label[k], "group": group[k],
             "c_clin5": base["c"][0], "c_clin5_plus": s["c"][0]}
        dc = s["c"][1] - base["c"][1]
        r["delta_c"] = s["c"][0] - base["c"][0]
        r["delta_c_lo"], r["delta_c_hi"] = ci(dc)
        r["p_one_sided"] = float(np.nanmean(dc <= 0))   # S5's p_boot_le0
        r["p_two_sided"] = p_two_sided(dc)
        dl = s["c_after_1y"][1] - base["c_after_1y"][1]
        r["delta_c_after_1y"] = s["c_after_1y"][0] - base["c_after_1y"][0]
        r["delta_c_after_1y_lo"], r["delta_c_after_1y_hi"] = ci(dl)
        for y in HORIZONS:
            m_ = f"auc_{y}y"
            r[f"delta_{m_}"] = s[m_][0] - base[m_][0]
            r[f"delta_{m_}_lo"], r[f"delta_{m_}_hi"] = ci(s[m_][1] - base[m_][1])
        av.append(r)
    av = pd.DataFrame(av).merge(val_fits, on="key")

    # ── 3. pairwise delta C (test, shared bootstrap) ─────────────────────────
    def pairwise(keys: list[str], name: str) -> pd.DataFrame:
        out = []
        for i in keys:
            for j in keys:
                if i == j:
                    continue
                si = T.stats(d[col[i]].to_numpy(float), i)["c"]
                sj = T.stats(d[col[j]].to_numpy(float), j)["c"]
                dd = si[1] - sj[1]
                lo, hi = ci(dd)
                out.append({"set": name, "a": i, "b": j, "c_a": si[0], "c_b": sj[0],
                            "delta_c": si[0] - sj[0], "lo": lo, "hi": hi,
                            "p_two_sided": p_two_sided(dd)})
        return pd.DataFrame(out)

    alone_keys = ["age", "clin3", "clin5", "clin5_train", "cnn_baseline", "cnn_cosine", "cnn_sybil",
                  "probe_3dino", "probe_dinov3", "probe_dinov3_s1", "vit_dino_ft", "vit_scratch"]
    plus_keys = ["clin5"] + [f"clin5+{k}" for k in
                             ["cnn_cosine", "cnn_sybil", "probe_3dino", "probe_dinov3",
                              "vit_dino_ft", "cnn_offset", "cnn_joint_s0", "cnn_joint_s1",
                              "cnn_joint_s2", "cnn_joint_ens3"]]
    full_keys = ["clin5_train", "clin3", "cnn_offset_total", "cnn_joint_s0_total",
                 "cnn_joint_s1_total", "cnn_joint_s2_total", "probe_3dino_clin", "probe_dinov3_clin"]
    pw = pd.concat([pairwise(alone_keys, "score_alone"), pairwise(plus_keys, "clin5_plus_score"),
                    pairwise(full_keys, "full_score")])

    # ── 4. tertiles, KM, hazard ratios, risk capture (test; cuts from val) ───
    tert_rows, hr_rows, cap_rows = [], [], []
    case5 = (T.e == 1) & (T.t <= 5 * YEAR)
    for k in tested + [f"clin5+{k}" for k in image_keys]:
        sc = d[col[k]].to_numpy(float)
        v = val[col[k]].to_numpy(float)
        cuts = np.quantile(v, [1 / 3, 2 / 3])
        tert_rows += km_tertile_table(d, sc, cuts, k)
        if not k.startswith("clin5+"):
            # clin3 / age are linear in the clinical-5 covariates -> no adjusted fit
            hr_rows += hazard_ratios(d, sc, v.mean(), v.std(ddof=1), cuts, k,
                                     adjust=k not in ("age", "clin3", "clin5", "clin5_train"))
        for top in (0.10, 0.20):
            thr = np.quantile(v, 1 - top)
            flag = sc > thr
            W = T.W["boot"]
            share_b = (W[:, flag & case5].sum(1)) / W[:, case5].sum(1)
            lo, hi = ci(share_b)
            cap_rows.append({"key": k, "top_fraction": top, "flagged_share_of_test": flag.mean(),
                             "cancers_5y_total": int(case5.sum()),
                             "cancers_5y_captured": int((flag & case5).sum()),
                             "share_captured": (flag & case5).sum() / case5.sum(),
                             "lo": lo, "hi": hi})
    tert = pd.DataFrame(tert_rows)
    hrs = pd.DataFrame(hr_rows)
    cap = pd.DataFrame(cap_rows)

    # ── 5. correlations (val; no outcome involved) ───────────────────────────
    corr_keys = ["clin3", "cnn_cosine", "cnn_sybil", "probe_3dino", "probe_dinov3", "vit_dino_ft",
                 "vit_scratch", "cnn_offset", "cnn_joint_s0", "cnn_joint_s1", "cnn_joint_s2",
                 "cnn_joint_ens3"]
    cv = val[[col[k] for k in corr_keys] + CLIN5].copy()
    cv.columns = corr_keys + CLIN5
    corr = cv.corr(method="spearman")

    # ── write tables ─────────────────────────────────────────────────────────
    metrics.to_csv(RES / "metrics_test.csv", index=False)
    gen.to_csv(RES / "c_train_val_test.csv", index=False)
    av.to_csv(RES / "added_value_over_clin5.csv", index=False)
    pw.to_csv(RES / "pairwise_delta_c.csv", index=False)
    tert.to_csv(RES / "km_tertiles.csv", index=False)
    hrs.to_csv(RES / "hazard_ratios.csv", index=False)
    cap.to_csv(RES / "risk_capture.csv", index=False)
    corr.to_csv(RES / "spearman_val.csv")
    print(f"metrics done ({time.time() - t0:.0f} s)")

    if not a.no_check:
        checks(df, T, metrics, av, col)
    figures(df, T, metrics, av, pw, tert, cap, corr, gen, label, group, col, image_keys,
            a.n_boot_curves)
    tables_md(metrics, av, gen, tert, hrs, cap, pw, label)
    print(f"done in {time.time() - t0:.0f} s")


# ═════════════════════════════════════════════════════════════════════════════
def checks(df, T: TestSet, metrics, av, col) -> None:
    """(1) engine == sksurv on point estimates and on one bootstrap resample;
    (2) M2 reproduces the branches' own S5 numbers."""
    from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw,
                                cumulative_dynamic_auc)
    from sksurv.util import Surv
    d = T.d
    tr = df[df.split == "train"]
    s_tr = Surv.from_arrays(tr["event"].astype(bool).to_numpy(), tr["time"].to_numpy(float))
    rows = []
    rng = np.random.default_rng(123)
    idx = rng.integers(0, len(d), len(d))
    w = np.bincount(idx, minlength=len(d)).astype(float)[None, :]
    for k in ["cnn_cosine", "probe_dinov3", "cnn_joint_ens3", "clin3"]:
        est = d[col[k]].to_numpy(float)
        for name, (ii, ww) in {"point": (np.arange(len(d)), np.ones((1, len(d)))),
                               "resample": (idx, w)}.items():
            t, e, x = T.t[ii], T.e[ii], est[ii]
            s_te = Surv.from_arrays(e.astype(bool), t)
            ref = {"c": concordance_index_censored(e.astype(bool), t, x)[0],
                   "c_after_1y": concordance_index_censored(e[t > 365].astype(bool), t[t > 365],
                                                            x[t > 365])[0],
                   "uno_c_5y": concordance_index_ipcw(s_tr, s_te, x, tau=TAU_UNO)[0]}
            for y in HORIZONS:
                ref[f"auc_{y}y"] = cumulative_dynamic_auc(s_tr, s_te, x, [y * YEAR])[0][0]
            for m, p in T.pairs.items():
                ours = float(p.stat(est, ww, f"check_{name}")[0])
                rows.append({"key": k, "sample": name, "metric": m, "m2": ours, "sksurv": ref[m],
                             "abs_diff": abs(ours - ref[m])})
            for p in T.pairs.values():
                p._den.pop(f"check_{name}", None)
    eng = pd.DataFrame(rows)
    eng.to_csv(RES / "check_engine_vs_sksurv.csv", index=False)
    print(f"check: engine vs sksurv, max |diff| {eng.abs_diff.max():.2e} over {len(eng)} values")

    rep = []
    for f in sorted((IN / "s5_reported").glob("*__metrics.csv")):
        k = f.name.split("__")[0]
        s5 = pd.read_csv(f).set_index("split").loc["test"]
        mrow = metrics.set_index("key").loc[k]
        for m, s5m in [("c", "c_index"), ("c_after_1y", "c_after_1y"), ("auc_1y", "auc_1y"),
                       ("auc_2y", "auc_2y"), ("auc_3y", "auc_3y"), ("auc_5y", "auc_5y")]:
            rep.append({"key": k, "source": f.name, "metric": m, "m2": mrow[m], "s5": s5[s5m],
                        "abs_diff": abs(mrow[m] - s5[s5m])})
    for f in sorted((IN / "s5_reported").glob("*__added_value.csv")):
        k = f.name.split("__")[0]
        s5 = pd.read_csv(f).set_index("model")
        r = av.set_index("key").loc[k]
        for m, s5v in [("c_clin5", s5.loc["clinical", "c_index"]),
                       ("c_clin5_plus", s5.loc["clinical+eta", "c_index"]),
                       ("delta_c", s5[s5.index.str.startswith("delta")]["c_index"].iloc[0])]:
            rep.append({"key": k, "source": f.name, "metric": m, "m2": r[m], "s5": s5v,
                        "abs_diff": abs(r[m] - s5v)})
    rep = pd.DataFrame(rep)
    rep.to_csv(RES / "check_s5_reproduction.csv", index=False)
    print(f"check: S5 reproduction, max |diff| {rep.abs_diff.max():.2e} over {len(rep)} values "
          f"({rep.key.nunique()} runs)")


# ═════════════════════════════════════════════════════════════════════════════
def figures(df, T, metrics, av, pw, tert, cap, corr, gen, label, group, col, image_keys,
            n_boot_curves) -> None:
    plt = style()
    d = T.d
    val = df[df.split == "val"]
    group_order = list(R.GROUPS)
    m = metrics.copy()
    m["g"] = m["group"].map(group_order.index)
    m = m.sort_values(["g"], kind="stable")
    ref_labels = [label[k] for k in ("age", "clin3", "clin5", "clin5_train")]

    # F1 ── C-index forest ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    y = forest(ax, m["label"].tolist(), m["c"], m["c_lo"], m["c_hi"], SLOT[0],
               ref_rows=ref_labels, hollow=m["c_val"].to_numpy(), hollow_label="val C (selection split)",
               est_label="test C, 95% CI")
    c_clin5 = m.set_index("key").loc["clin5_train", "c"]
    ax.axvline(0.5, color=AXIS, lw=0.8)
    ax.axvline(c_clin5, color=REF, lw=0.8)
    ax.text(c_clin5, y.min() - 0.75, " clinical-5 fitted on train", color=INK2, fontsize=7.5,
            va="top")
    for yi, (_, r) in zip(y, m.iterrows()):
        ax.text(0.81, yi, f"{r.c:.3f} [{r.c_lo:.3f}, {r.c_hi:.3f}]", va="center", fontsize=7.5,
                color=INK2)
    _group_bands(ax, m, y)
    ax.set_xlim(0.48, 0.80)
    ax.set_xlabel("Harrell's C-index (0.5 = chance)")
    ax.set_title("Discrimination of each score on the shared test split "
                 "(2,452 patients, 155 cancers)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    save(fig, "f01_c_index_forest.png")

    # F2 ── added value over clinical-5 ─────────────────────────────────────
    a2 = av.copy()
    a2["g"] = a2["group"].map(group_order.index)
    a2 = a2.sort_values("g", kind="stable")
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    y = forest(ax, a2["label"].tolist(), a2["delta_c"], a2["delta_c_lo"], a2["delta_c_hi"],
               SLOT[0], hollow=a2["delta_c_after_1y"].to_numpy(),
               hollow_label="ΔC among patients cancer-free at 1 y", est_label="ΔC, 95% CI")
    ax.axvline(0, color=INK2, lw=0.8)
    for yi, (_, r) in zip(y, a2.iterrows()):
        star = " *" if r.delta_c_lo > 0 else ""
        ax.text(0.105, yi, f"{r.delta_c:+.3f} [{r.delta_c_lo:+.3f}, {r.delta_c_hi:+.3f}]"
                f"  P(ΔC≤0)={fmt_p(r.p_one_sided)}{star}", va="center", fontsize=7.5, color=INK2)
    _group_bands(ax, a2, y)
    ax.set_xlim(-0.05, 0.10)
    ax.set_xlabel(f"ΔC = C(clinical-5 + score) − C(clinical-5);  clinical-5 test C = "
                  f"{av.c_clin5.iloc[0]:.3f}")
    ax.set_title("Added value over clinical-5 (both Cox models fitted on val, scored on test)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    save(fig, "f02_added_value_forest.png")

    # F2b ── full scores (clinical part fitted on train) vs clinical alone (train-fit) ─
    fb = pw[(pw.set == "full_score") & (pw.b.isin(["clin5_train", "clin3"])) &
            (~pw.a.isin(["clin5_train", "clin3"]))]
    fb = fb[((fb.b == "clin3") & fb.a.str.startswith("probe_")) |
            ((fb.b == "clin5_train") & fb.a.str.startswith("cnn_"))]
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    labs = [f"{label[r.a]}  −  {label[r.b]}" for r in fb.itertuples()]
    y = forest(ax, labs, fb["delta_c"], fb["lo"], fb["hi"], SLOT[0])
    ax.axvline(0, color=INK2, lw=0.8)
    for yi, r in zip(y, fb.itertuples()):
        ax.text(0.105, yi, f"{r.c_a:.3f} − {r.c_b:.3f} = {r.delta_c:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
                f"  p={fmt_p(r.p_two_sided)}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(-0.03, 0.10)
    ax.set_xlabel("ΔC = C(full score) − C(clinical model fitted on train, same covariates)")
    ax.set_title("End-to-end image + clinical scores against their own clinical part (test)")
    save(fig, "f02b_full_scores_vs_clinical.png")

    # F3 ── time-dependent AUC: score alone vs clinical-5 vs clinical-5 + score ─
    keys = [k for k in R.HEADLINE if k != "clin5"]
    mm = metrics.set_index("key")
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharey=True)
    xs = np.array(HORIZONS)
    for ax, k in zip(axes.flat, keys):
        plus = T.stats(d[f"clin5+{k}"].to_numpy(float), f"clin5+{k}")
        series = [("clinical-5", mm.loc["clin5"], REF),
                  ("score alone", mm.loc[k], SLOT[0]),
                  ("clinical-5 + score", {**{f"auc_{y}y": plus[f"auc_{y}y"][0] for y in HORIZONS},
                                         **{f"auc_{y}y_lo": ci(plus[f"auc_{y}y"][1])[0] for y in HORIZONS},
                                         **{f"auc_{y}y_hi": ci(plus[f"auc_{y}y"][1])[1] for y in HORIZONS}},
                   SLOT[1])]
        for name, r, c in series:
            yv = np.array([r[f"auc_{y}y"] for y in HORIZONS])
            ax.plot(xs, yv, "-o", color=c, ms=4, label=name)
            if name != "clinical-5":
                ax.fill_between(xs, [r[f"auc_{y}y_lo"] for y in HORIZONS],
                                [r[f"auc_{y}y_hi"] for y in HORIZONS], color=c, alpha=0.12, lw=0)
        ax.set_title(_wrap(label[k], 34), fontsize=8.5)
        ax.set_xticks(xs)
        ax.set_ylim(0.5, 0.85)
    axes.flat[-1].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("time-dependent AUC (test)")
    for ax in axes[1, :]:
        ax.set_xlabel("horizon (years after T0)")
    axes.flat[0].legend(loc="upper right")
    _finish(fig, "Cumulative/dynamic AUC by horizon: cancers diagnosed by year t vs patients "
                 "cancer-free at t (bands: 95% bootstrap CI)")
    save(fig, "f03_time_dependent_auc.png")

    # F4 ── detection vs future risk ─────────────────────────────────────────
    sub = m[~m.key.isin(["age"])]
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    y = np.arange(len(sub))[::-1]
    for yi, (_, r) in zip(y, sub.iterrows()):
        ax.plot([r.auc_1y, r.c_after_1y], [yi, yi], color=GRID, lw=2.5, zorder=1)
    ax.plot(sub["auc_1y"], y, "o", ms=6, color=SLOT[1], mec=SURFACE, mew=1.2,
            label="AUC at 1 year (cancers already present at T0)", zorder=3)
    ax.plot(sub["c_after_1y"], y, "o", ms=6, color=SLOT[0], mec=SURFACE, mew=1.2,
            label="C among patients cancer-free at 1 year (future cancers)", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    _group_bands(ax, sub, y)
    ax.axvline(0.5, color=AXIS, lw=0.8)
    ax.set_xlim(0.48, 0.80)
    ax.set_xlabel("test discrimination")
    ax.set_title("Early detection vs future risk: where does each score's signal come from?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    save(fig, "f04_detection_vs_future.png")

    # F5 ── KM by tertile, every tested score ────────────────────────────────
    from lifelines import KaplanMeierFitter
    keys = m["key"].tolist()
    nc = 5
    nr = int(np.ceil(len(keys) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(15, 3.0 * nr), sharex=True, sharey=True)
    tt = tert.set_index(["key", "tertile"])
    for ax, k in zip(axes.flat, keys):
        sc = d[col[k]].to_numpy(float)
        cuts = np.quantile(val[col[k]], [1 / 3, 2 / 3])
        grp = np.digitize(sc, cuts)
        for g, name in enumerate(TERTILES):
            mk = grp == g
            KaplanMeierFitter().fit(d.loc[mk, "time"] / YEAR, d.loc[mk, "event"]) \
                .plot_survival_function(ax=ax, ci_show=True, color=TERT[g], ci_alpha=0.12,
                                        label=f"{name} ({int(d.loc[mk, 'event'].sum())} ev)", lw=1.6)
        p = tt.loc[(k, "low"), "logrank_p"]
        ax.set_title(f"{_wrap(label[k], 30)}\nlog-rank p = {p:.1e}", fontsize=8)
        ax.legend(fontsize=6.5, loc="lower left", handlelength=1.2)
        ax.set_xlabel("")
        ax.set_ylim(0.82, 1.0)
        ax.set_xlim(0, 7.5)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("cancer-free probability")
    for ax in axes[-1, :]:
        ax.set_xlabel("years since T0 scan")
    _finish(fig, "Kaplan–Meier by risk tertile, test split (tertile cut points from val; "
                 "low → high = light → dark)")
    save(fig, "f05_km_tertiles_all.png")

    # F6 ── adjusted KM (standardised for clinical-5) ────────────────────────
    keys = [k for k in R.HEADLINE if k != "clin5"]
    fig, axes = plt.subplots(len(keys), 2, figsize=(10, 2.7 * len(keys)), sharex=True, sharey=True)
    t_grid = np.linspace(0, 7 * YEAR, 120)
    rng = np.random.default_rng(1)
    for i, k in enumerate(keys):
        sc = d[col[k]].to_numpy(float)
        cuts = np.quantile(val[col[k]], [1 / 3, 2 / 3])
        grp = np.digitize(sc, cuts)
        a1, a2_ = axes[i]
        for g, name in enumerate(TERTILES):
            mk = grp == g
            KaplanMeierFitter().fit(d.loc[mk, "time"] / YEAR, d.loc[mk, "event"]) \
                .plot_survival_function(ax=a1, ci_show=True, color=TERT[g], ci_alpha=0.12,
                                        label=name, lw=1.6)
        est = _adjusted_curves(d, grp, t_grid)
        boot = []
        for _ in range(n_boot_curves):
            ii = rng.integers(0, len(d), len(d))
            try:
                boot.append(_adjusted_curves(d.iloc[ii].reset_index(drop=True), grp[ii], t_grid))
            except Exception:
                pass
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for g, name in enumerate(TERTILES):
            a2_.plot(t_grid / YEAR, est[g], color=TERT[g], lw=1.6, label=name)
            a2_.fill_between(t_grid / YEAR, lo[g], hi[g], color=TERT[g], alpha=0.12, lw=0)
        a1.set_title(f"{label[k]} — unadjusted KM", fontsize=8.5)
        a2_.set_title(f"adjusted for age, sex, smoking, lung volume, density "
                      f"({len(boot)}× bootstrap bands)", fontsize=8)
        a1.set_ylabel("cancer-free prob.")
        a1.set_ylim(0.82, 1.0)
        for ax in (a1, a2_):
            ax.legend(fontsize=7, loc="lower left")
            ax.set_xlim(0, 7.5)
            ax.set_xlabel("")
    for ax in axes[-1]:
        ax.set_xlabel("years since T0 scan")
    _finish(fig, "Do the risk tertiles still separate after adjusting for the clinical-5 "
                 "covariates? (test split; Cox model standardised to the test population)")
    save(fig, "f06_km_adjusted_headline.png")

    # F7 ── stratified KM (sex x smoking) ────────────────────────────────────
    fig, axes = plt.subplots(len(keys), 4, figsize=(15, 2.6 * len(keys)), sharex=True, sharey=True)
    strata = [(s, c) for s in SEX for c in SMOKING]
    for i, k in enumerate(keys):
        sc = d[col[k]].to_numpy(float)
        cuts = np.quantile(val[col[k]], [1 / 3, 2 / 3])
        grp = np.digitize(sc, cuts)
        for j, (sx, smk) in enumerate(strata):
            ax = axes[i, j]
            ms = ((d["sex"] == sx) & (d["cigsmok"] == smk)).to_numpy()
            for g, name in enumerate(TERTILES):
                mk = ms & (grp == g)
                if mk.sum():
                    KaplanMeierFitter().fit(d.loc[mk, "time"] / YEAR, d.loc[mk, "event"]) \
                        .plot_survival_function(ax=ax, ci_show=False, color=TERT[g], lw=1.5,
                                                label=f"{name} ({int(d.loc[mk, 'event'].sum())})")
            from lifelines.statistics import multivariate_logrank_test
            p = multivariate_logrank_test(d.loc[ms, "time"], grp[ms], d.loc[ms, "event"]).p_value
            ttl = f"{SEX[sx]}, {SMOKING[smk]} (n={ms.sum()}, {int(d.loc[ms, 'event'].sum())} ev)"
            ax.set_title((f"{label[k]}\n" if j == 0 else "\n") + f"{ttl}; p={p:.1e}", fontsize=7.5)
            ax.legend(fontsize=6.5, loc="lower left", handlelength=1.0)
            ax.set_xlabel("")
            ax.set_ylim(0.75, 1.0)
            ax.set_xlim(0, 7.5)
        axes[i, 0].set_ylabel("cancer-free prob.")
    for ax in axes[-1]:
        ax.set_xlabel("years since T0 scan")
    _finish(fig, "Kaplan–Meier by risk tertile within sex × smoking strata (test; cut points "
                 "from val; event counts in brackets)")
    save(fig, "f07_km_stratified_headline.png")

    # F8 ── pairwise delta C heatmaps ────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.4))
    for ax, (name, ttl) in zip(axes, [("score_alone", "score alone"),
                                      ("clin5_plus_score", "clinical-5 + score")]):
        p = pw[pw.set == name]
        ks = list(dict.fromkeys(p["a"]))
        M = np.full((len(ks), len(ks)), np.nan)
        P = np.full_like(M, np.nan)
        for _, r in p.iterrows():
            if ks.index(r.a) > ks.index(r.b):          # lower triangle: each pair once
                M[ks.index(r.a), ks.index(r.b)] = r.delta_c
                P[ks.index(r.a), ks.index(r.b)] = r.p_two_sided
        lim = np.nanmax(np.abs(M))
        im = ax.imshow(M, cmap=_diverging(), vmin=-lim, vmax=lim)
        for i in range(len(ks)):
            for j in range(len(ks)):
                if i > j:
                    star = "*" if P[i, j] < 0.05 else ""
                    ax.text(j, i, f"{M[i, j]:+.3f}{star}", ha="center", va="center", fontsize=6.5,
                            color="#ffffff" if abs(M[i, j]) > 0.6 * lim else INK)
        short = [_short(label, k) for k in ks]
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(short, rotation=50, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(ks)))
        ax.set_yticklabels(short, fontsize=7.5)
        ax.grid(False)
        ax.set_title(f"{ttl}: ΔC = C(row) − C(column), test; * two-sided bootstrap p < 0.05")
        fig.colorbar(im, ax=ax, shrink=0.7, label="ΔC")
    fig.tight_layout()
    save(fig, "f08_pairwise_delta_c.png")

    # F9 ── Spearman correlations (val) ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9.5, 8))
    ks = list(corr.index)
    im = ax.imshow(corr.to_numpy(), cmap=_diverging(), vmin=-1, vmax=1)
    for i in range(len(ks)):
        for j in range(len(ks)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if abs(v) > 0.6 else INK)
    names = [_short(label, k) if k in label else k for k in ks]
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(names, rotation=50, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels(names, fontsize=7.5)
    ax.grid(False)
    ax.set_title("Spearman correlation between scores and with the clinical-5 variables (val split)")
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
    save(fig, "f09_score_correlations.png")

    # F10 ── training curves ─────────────────────────────────────────────────
    H = {p.stem: pd.read_csv(p) for p in (IN / "histories").glob("*.csv")}
    cols = [("Supervised CNN", ["cnn_baseline", "cnn_cosine", "cnn_sybil"]),
            ("CNN + clinical in the loss", ["cnn_offset", "cnn_joint_s0", "cnn_joint_s1",
                                           "cnn_joint_s2"]),
            ("ViT fine-tune", ["vit_dino_ft", "vit_scratch"]),
            ("Recipe screen (val only): 80 epochs overfit", ["cnn_cosine", "trial_epb4_s0",
                                                    "trial_epb4_s1", "trial_epb4_s2"])]
    rows_ = [("val_c", "val C (total score)"), ("train_c", "train C (2,000 train patients)"),
             ("val_gap", "val loss − null loss (lower = better)")]
    fig, axes = plt.subplots(3, 4, figsize=(16, 9.5), sharex="col")
    for j, (ttl, ks) in enumerate(cols):
        for i, (metric, ylab) in enumerate(rows_):
            ax = axes[i, j]
            for c_i, k in enumerate(ks):
                h = H[k]
                yv = h["val_loss"] - h["val_loss_null"] if metric == "val_gap" else h[metric]
                lab = label.get(k, k.replace("trial_epb4_s", "4 events/batch + EMA, seed "))
                lab = lab.replace(" (image part)", "")
                ax.plot(h["epoch"], yv, color=SLOT[c_i], lw=1.4, label=_wrap(lab, 38))
                if metric == "val_c":
                    cfg = _cfg(k)
                    sel = cfg.get("select", "val_c")
                    e_sel = h["epoch"].iloc[-1] if sel == "last" else h.loc[h["val_c"].idxmax(), "epoch"]
                    v_sel = h.loc[h["epoch"] == e_sel, "val_c"].iloc[0]
                    ax.plot(e_sel, v_sel, "o", ms=7, color=SLOT[c_i], mec=SURFACE, mew=1.5, zorder=4)
            if i == 0:
                ax.set_title(ttl)
                ax.legend(fontsize=6.8, loc="lower right")
            ax.set_ylabel(ylab if j == 0 else "")
            if metric in ("val_c", "train_c"):
                ax.set_ylim(0.4, 1.0 if j == 3 and metric == "train_c" else 0.8)
        axes[-1, j].set_xlabel("epoch")
    _finish(fig, "Training curves (val = 2,451 patients, 155 cancers; dot = epoch whose weights "
                 "were kept)")
    save(fig, "f10_training_curves.png")

    # F11 ── elastic-net probe paths ─────────────────────────────────────────
    panels = [("3DINO-ViT (3D, medical SSL)", "probe_3dino_"),
              ("DINOv3 2D, slices ×2", "probe_dinov3_"),
              ("DINOv3 2D, native size", "probe_dinov3s1_")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    chosen = {"probe_3dino_cls_patch", "probe_dinov3_patch", "probe_dinov3s1_cls",
              "probe_clinical", "probe_3dino_cls_patch_clin", "probe_dinov3_patch_clin"}
    for ax, (ttl, pre) in zip(axes, panels):
        runs = sorted(p.stem for p in (IN / "probe_paths").glob(f"{pre}*.csv")
                      if not p.stem.endswith("_clin"))
        for c_i, r in enumerate(runs):
            g = pd.read_csv(IN / "probe_paths" / f"{r}.csv")
            g = g[g.nonzero > 0]
            fs = r[len(pre):]
            ax.plot(g["alpha"], g["val_c"], color=SLOT[c_i], lw=1.5,
                    label=fs + (" (chosen on val)" if r in chosen else ""))
            j = json.loads((IN / "probe_paths" / f"{r}.json").read_text())
            ax.plot(j["alpha"], j["val_c"], "o", ms=6, color=SLOT[c_i], mec=SURFACE, mew=1.2)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(ttl)
        ax.legend(fontsize=7, loc="lower left")
        ax.set_xlabel("penalty α (log; weaker →)")
    ax = axes[3]
    for c_i, r in enumerate(["probe_clinical", "probe_3dino_cls_patch_clin", "probe_dinov3_patch_clin"]):
        g = pd.read_csv(IN / "probe_paths" / f"{r}.csv")
        g = g[g.nonzero > 0]
        j = json.loads((IN / "probe_paths" / f"{r}.json").read_text())
        ax.plot(g["alpha"], g["val_c"], color=[REF, SLOT[0], SLOT[1]][c_i], lw=1.5,
                label={"probe_clinical": "clinical-3 only", "probe_3dino_cls_patch_clin": "3DINO + clinical-3",
                       "probe_dinov3_patch_clin": "DINOv3 + clinical-3"}[r])
        ax.plot(j["alpha"], j["val_c"], "o", ms=6, color=[REF, SLOT[0], SLOT[1]][c_i], mec=SURFACE)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_title("with clinical-3 covariates")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_xlabel("penalty α (log; weaker →)")
    axes[0].set_ylabel("val C")
    _finish(fig, "Elastic-net Cox probes on frozen features: val C along the penalty path "
                 "(dot = chosen penalty; models are fitted on train)")
    save(fig, "f11_probe_paths.png")

    # F12 ── in-house DINO pretraining ───────────────────────────────────────
    runs = ["trial_2h__small", "trial_2h__big", "small_150ep__default", "small_150ep__stable"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for c_i, r in enumerate(runs):
        h = pd.read_csv(IN / "dino_pretrain" / f"{r}.csv")
        h = h.dropna(subset=["train_total_loss"])
        axes[0].plot(h["step"], h["train_total_loss"],
                     color=SLOT[c_i], lw=1.4, label=r.replace("__", "/"))
        e = pd.read_csv(IN / "dino_pretrain" / f"{r}.csv").dropna(
            subset=["collapse_monitor/teacher_entropy_normalized"])
        axes[1].plot(e["step"], e["collapse_monitor/teacher_entropy_normalized"],
                     color=SLOT[c_i], lw=1.4, label=r.replace("__", "/"))
    axes[0].set_title("pretraining loss per epoch (DINO + iBOT + KoLeo)")
    axes[0].set_xlabel("optimizer step")
    axes[0].legend(fontsize=7)
    axes[1].set_title("teacher entropy, normalised (→ 0 = collapse)")
    axes[1].set_xlabel("optimizer step")
    pv = pd.read_csv(IN / "dino_probe_val.csv")
    for c_i, r in enumerate(["trial_2h/small", "trial_2h/big", None, "small_150ep/stable"]):
        if r is None:
            continue
        g = pv[pv.pretrain_run == r].copy()
        g["ep"] = g["epoch"].fillna(-1)
        g = g.sort_values("ep")
        rnd = g[g.ckpt == "random"]["val_c"].iloc[0]
        g = g[g.ckpt != "random"]
        axes[2].plot(g["ep"] + 1, g["val_c"], "-o", ms=4, color=SLOT[c_i], lw=1.4, label=r)
        axes[2].axhline(rnd, color=SLOT[c_i], lw=0.8, alpha=0.6)
    axes[2].axhline(R_COSINE_VAL, color=REF, lw=1)
    axes[2].text(41, R_COSINE_VAL, "cosine CNN", color=INK2, fontsize=7, va="bottom", ha="right")
    axes[2].set_title("linear probe val C per checkpoint (thin line = random weights)")
    axes[2].set_xlabel("pretraining epoch")
    axes[2].set_ylabel("val C (val only, never tested)")
    axes[2].legend(fontsize=7, loc="lower right")
    _finish(fig, "In-house DINOv2-3D-Med pretraining on NLST lungs (ssl-dino): the epoch-39 "
                 "'stable' teacher initialises the fine-tuned ViT")
    save(fig, "f12_dino_pretraining.png")

    # F13 ── generalisation train -> val -> test ─────────────────────────────
    g2 = gen.copy()
    g2["g"] = g2["group"].map(group_order.index)
    g2 = g2[~g2.key.isin(["age", "clin5"])].sort_values("g", kind="stable")
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    y = np.arange(len(g2))[::-1]
    for yi, (_, r) in zip(y, g2.iterrows()):
        ax.plot([min(r.c_train, r.c_val, r.c_test), max(r.c_train, r.c_val, r.c_test)], [yi, yi],
                color=GRID, lw=2.5, zorder=1)
    for c_i, (s, lab) in enumerate([("c_train", "train"), ("c_val", "val (selection)"),
                                    ("c_test", "test")]):
        ax.plot(g2[s], y, "o", ms=6, color=SLOT[c_i], mec=SURFACE, mew=1.2, label=lab, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(g2["label"])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    _group_bands(ax, g2, y)
    ax.set_xlabel("Harrell's C")
    ax.set_title("Train → val → test C: overfitting and the val-to-test drop")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3)
    save(fig, "f13_generalisation.png")

    # F14 ── risk capture ────────────────────────────────────────────────────
    cp = cap[cap.key.isin(metrics.key)].copy()
    cp["label"] = cp["key"].map(label)
    cp["g"] = cp["key"].map(group).map(group_order.index)
    cp = cp.sort_values("g", kind="stable")
    c20 = cp[cp.top_fraction == 0.2].reset_index(drop=True)
    c10 = cp[cp.top_fraction == 0.1].set_index("key")
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    y = forest(ax, c20["label"].tolist(), c20["share_captured"], c20["lo"], c20["hi"], SLOT[0],
               ref_rows=ref_labels, hollow=c10.loc[c20.key, "share_captured"].to_numpy(),
               hollow_label="top 10 %", est_label="top 20 %, 95% CI")
    ax.axvline(0.2, color=AXIS, lw=0.8)
    ax.axvline(0.1, color=AXIS, lw=0.8)
    _group_bands(ax, c20.assign(group=c20.key.map(group)), y)
    ax.set_xlabel(f"share of the {int(c20.cancers_5y_total.iloc[0])} test cancers diagnosed within "
                  f"5 years that fall in the top-risk group (chance = 0.10 / 0.20)")
    ax.set_title("Risk concentration: thresholds = 80th / 90th percentile of the score on val")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    save(fig, "f14_risk_capture.png")

    earlier_cohort_figure(plt)


R_COSINE_VAL = 0.6884   # cosine CNN val C (runs/cosine/eval/metrics.csv), reference line in F12


def _finish(fig, title: str) -> None:
    """Figure title on its own band above the panels."""
    h = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.42 / h))


def _cfg(key: str) -> dict:
    p = IN / "configs" / f"{key}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _wrap(s: str, n: int) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(s, n))


def _short(label: dict, k: str) -> str:
    s = label[k].replace("Clinical-5 + ", "clin5 + ").replace(" (image part)", " img")
    s = s.replace("CNN + clinical joint, ", "joint ").replace("CNN + clinical offset", "offset")
    return s if len(s) < 36 else s[:34] + "…"


def _diverging():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bluegrayred", ["#104281", "#86b6ef", "#f0efec",
                                                             "#ee8a89", "#b52f2f"])


GROUP_SHORT = {"reference": "reference", "cnn": "supervised CNN",
               "ssl_frozen": "frozen foundation model", "ssl_finetune": "SSL ViT, fine-tuned",
               "clin_cnn": "CNN + clinical in the loss: image part",
               "combined": "image + clinical in one score"}


def _group_bands(ax, frame, y):
    """Light separators between row groups + the group name above each group."""
    import matplotlib.transforms as mt
    gs = frame["group"].tolist()
    tr = mt.blended_transform_factory(ax.transAxes, ax.transData)
    for i in range(len(gs)):
        if i > 0 and gs[i] != gs[i - 1]:
            ax.axhline((y[i] + y[i - 1]) / 2, color=GRID, lw=0.8)
        if i == 0 or gs[i] != gs[i - 1]:
            ax.text(0.004, y[i] + 0.38, GROUP_SHORT.get(gs[i], gs[i]), transform=tr,
                    fontsize=6.8, color=MUTED, style="italic", va="center")


def _adjusted_curves(d: pd.DataFrame, grp: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    """Direct-standardised survival per tertile from Cox(tertile + clinical-5): mean predicted
    survival if every test patient were in that tertile. Shape (3, len(t_grid))."""
    from lifelines import CoxPHFitter
    X = pd.DataFrame({"mid_vs_low": (grp == 1).astype(float),
                      "high_vs_low": (grp == 2).astype(float)}, index=d.index)
    X = pd.concat([X, d[CLIN5]], axis=1)
    cph = CoxPHFitter().fit(X.assign(time=d["time"], event=d["event"]), "time", "event")
    out = []
    for g in range(3):
        Xg = X.copy()
        Xg["mid_vs_low"], Xg["high_vs_low"] = float(g == 1), float(g == 2)
        out.append(cph.predict_survival_function(Xg, times=t_grid).mean(axis=1).to_numpy())
    return np.array(out)


def earlier_cohort_figure(plt) -> None:
    """Quoted test C of the enriched-cohort branches (mentor split, other patients)."""
    E = IN / "earlier_cohort"
    rows = []
    c4 = pd.read_csv(E / "lungs_sternum_c4_test_metrics.csv", keep_default_na=False,
                     na_values=[""])  # group "null" is a run name, not a missing value
    for org, grp, lab in [("lungs", "new_main", "Lungs 3D CNN (5 seeds)"),
                          ("sternum", "new_main", "Sternum 3D CNN (negative control)"),
                          ("lungs", "null", "Lungs CNN, shuffled labels (null)")]:
        r = c4[(c4.organ == org) & (c4.group == grp)].iloc[0]
        rows.append(("cnn3d-lungs-sternum", lab, r.harrell_c, r.c_lo, r.c_hi))
    ref = pd.read_csv(E / "lungs_sternum_c4_reference_models.csv")
    r = ref[(ref.organ == "lungs") & (ref.model == "clinical + CNN")].iloc[0]
    rows.append(("cnn3d-lungs-sternum", "Clinical + lungs CNN", r.harrell_c, r.c_lo, r.c_hi))
    r = ref[(ref.organ == "lungs") & (ref.model.str.startswith("clinical only"))].iloc[0]
    rows.append(("cnn3d-lungs-sternum", "Clinical (age, sex, smoking)", r.harrell_c, r.c_lo, r.c_hi))
    hr = pd.read_csv(E / "heart_radiomics_r5_test_metrics.csv")
    for mdl, lab in [("clinical", "Clinical (age, sex, smoking)"),
                     ("coxen_heart", "Heart radiomics, elastic-net Cox"),
                     ("coxen_all", "Heart radiomics + clinical"),
                     ("clinical_calcium", "Clinical + heart calcium"),
                     ("deepsurv_all", "DeepSurv: heart + clinical")]:
        r = hr[hr.model == mdl].iloc[0]
        rows.append(("heart-radiomics", lab, r.harrell_c, r.harrell_lo, r.harrell_hi))
    e2 = pd.read_csv(E / "thymus_heart_e2_test_cindex.csv")
    for mdl, lab in [("clinical", "Clinical (age, sex, smoking)"),
                     ("clinical+emph", "Clinical + radiologist emphysema"),
                     ("clinical+emph+calcium", "Clinical + emphysema + calcium"),
                     ("clinical+emph+TH+calcium", "… + thymic health")]:
        r = e2[e2.model == mdl].iloc[0]
        rows.append(("thymus-heart-aging (E2)", lab, r.c, r.c_lo, r.c_hi))
    f = pd.DataFrame(rows, columns=["branch", "label", "c", "lo", "hi"])
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    labels = [f"{r.label}" for r in f.itertuples()]
    refs = [l for l in labels if l.startswith("Clinical (")]
    y = forest(ax, labels, f["c"], f["lo"], f["hi"], SLOT[0], ref_rows=refs)
    br = f["branch"].tolist()
    for i in range(1, len(br)):
        if br[i] != br[i - 1]:
            ax.axhline((y[i] + y[i - 1]) / 2, color=GRID, lw=0.8)
    for b in dict.fromkeys(br):
        yi = y[br.index(b)]
        ax.text(0.452, yi + 0.42, b, fontsize=7.5, color=INK2, style="italic")
    ax.axvline(0.5, color=AXIS, lw=0.8)
    ax.set_xlim(0.45, 0.76)
    ax.set_xlabel("Harrell's C on that branch's own test split (quoted, not recomputed)")
    ax.set_title("Earlier enriched-cohort work (6.3k case-cohort, mentor split; test ≈ 2,000 "
                 "patients, 149–157 cancers). Not comparable 1:1 with the main figures.", fontsize=8.5)
    f.to_csv(RES / "earlier_cohort_quoted.csv", index=False)
    save(fig, "f15_earlier_cohort.png")


# ═════════════════════════════════════════════════════════════════════════════
def tables_md(metrics, av, gen, tert, hrs, cap, pw, label) -> None:
    """Formatted markdown tables (pasted into docs/model_comparison.md)."""
    def f(x, nd=3):
        return "" if pd.isna(x) else f"{x:.{nd}f}"

    def fci(r, k, nd=3, sign=False):
        fmt = (lambda v: f"{v:+.{nd}f}") if sign else (lambda v: f"{v:.{nd}f}")
        return f"{fmt(r[k])} [{fmt(r[k + '_lo'])}, {fmt(r[k + '_hi'])}]"

    out = ["# M2 tables (generated by lungcancer/compare/m2_compare.py — do not edit by hand)\n"]
    out.append("## Discrimination on test (score alone)\n")
    out.append("| Score | Group | test C [95% CI] | C after 1 y | Uno C (5 y) | AUC 1 y | AUC 2 y | "
               "AUC 3 y | AUC 5 y | val C | train C |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in metrics.iterrows():
        out.append(f"| {r.label} | {r.group} | {fci(r, 'c')} | {fci(r, 'c_after_1y')} | "
                   f"{f(r.uno_c_5y)} | {f(r.auc_1y)} | {f(r.auc_2y)} | {f(r.auc_3y)} | "
                   f"{f(r.auc_5y)} | {f(r.c_val)} | {f(r.c_train)} |")
    out.append("\n## Added value over clinical-5 (test)\n")
    out.append("| Image score | C clin5 + score | ΔC [95% CI] | p (one-sided) | p (two-sided) | "
               "ΔC after 1 y [95% CI] | ΔAUC 1 / 2 / 3 / 5 y | HR/SD in val fit | LR p (val) |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in av.iterrows():
        dauc = " / ".join(f"{r[f'delta_auc_{y}y']:+.3f}" for y in HORIZONS)
        out.append(f"| {r.label} | {f(r.c_clin5_plus)} | {fci(r, 'delta_c', sign=True)} | "
                   f"{f(r.p_one_sided)} | {f(r.p_two_sided)} | "
                   f"{fci(r, 'delta_c_after_1y', sign=True)} | {dauc} | "
                   f"{r.hr_eta_per_sd_val_fit:.2f} [{r.hr_lo:.2f}, {r.hr_hi:.2f}] | "
                   f"{r.lr_test_p_val:.1e} |")
    out.append(f"\nclinical-5 alone: test C {av.c_clin5.iloc[0]:.3f}\n")
    out.append("## Hazard ratios on test (per val-SD of the score; high vs low tertile)\n")
    out.append("| Score | HR/SD unadjusted | HR/SD adjusted clin5 | high vs low unadjusted | "
               "high vs low adjusted clin5 |")
    out.append("|---|---|---|---|---|")
    h = hrs.set_index(["key", "model", "term"])
    for k in metrics.key:
        def g(model, term):
            try:
                r = h.loc[(k, model, term)]
                return f"{r.hr:.2f} [{r.hr_lo:.2f}, {r.hr_hi:.2f}]"
            except KeyError:
                return "—"
        out.append(f"| {label[k]} | {g('unadjusted', 'per_sd')} | {g('adjusted_clin5', 'per_sd')} | "
                   f"{g('unadjusted', 'high_vs_low')} | {g('adjusted_clin5', 'high_vs_low')} |")
    out.append("\n## Risk tertiles on test (cut points from val)\n")
    out.append("| Score | events low / mid / high | 5-y cumulative incidence low / mid / high | "
               "high ÷ low (5 y) | log-rank p |")
    out.append("|---|---|---|---|---|")
    for k in list(metrics.key) + [f"clin5+{k}" for k in av.key]:
        t = tert[tert.key == k].set_index("tertile")
        if t.empty:
            continue
        ev = " / ".join(str(int(t.loc[x, "events"])) for x in TERTILES)
        ci5 = " / ".join(f"{100 * t.loc[x, 'cum_incidence_5y']:.1f}%" for x in TERTILES)
        ratio = t.loc["high", "cum_incidence_5y"] / t.loc["low", "cum_incidence_5y"]
        lab = label.get(k, k)
        out.append(f"| {lab} | {ev} | {ci5} | {ratio:.1f}× | {t.loc['low', 'logrank_p']:.1e} |")
    out.append("\n## Risk capture on test (thresholds from val)\n")
    out.append("| Score | top 10 %: share of 5-y cancers | top 20 %: share of 5-y cancers [95% CI] | "
               "share of test flagged (top 20 %) |")
    out.append("|---|---|---|---|")
    c = cap.set_index(["key", "top_fraction"])
    for k in list(metrics.key) + [f"clin5+{k}" for k in av.key]:
        if (k, 0.2) not in c.index:
            continue
        r10, r20 = c.loc[(k, 0.1)], c.loc[(k, 0.2)]
        out.append(f"| {label.get(k, k)} | {100 * r10.share_captured:.0f}% | "
                   f"{100 * r20.share_captured:.0f}% [{100 * r20.lo:.0f}, {100 * r20.hi:.0f}] | "
                   f"{100 * r20.flagged_share_of_test:.0f}% |")
    out.append("\n## Selected pairwise ΔC on test (shared bootstrap)\n")
    out.append("| Set | A | B | ΔC = C(A) − C(B) [95% CI] | p (two-sided) |")
    out.append("|---|---|---|---|---|")
    ref = R.REFERENCE_CNN
    sel = pw[((pw.set == "score_alone") & (pw.b.isin([ref, "clin5_train"])) & (pw.a != pw.b)) |
             ((pw.set == "clin5_plus_score") & (pw.b.isin([f"clin5+{ref}"]))) |
             ((pw.set == "full_score") & (pw.b.isin(["clin5_train", "clin3"])))]
    sel = sel[~sel.a.isin(["age", "clin3", "clin5", "clin5_train"]) |
              (sel.set == "clin5_plus_score")]
    for _, r in sel.iterrows():
        out.append(f"| {r.set} | {label.get(r.a, r.a)} | {label.get(r.b, r.b)} | "
                   f"{r.delta_c:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {r.p_two_sided:.3f} |")
    (RES / "tables.md").write_text("\n".join(out) + "\n")
    print("  wrote results/comparison/results/tables.md")


if __name__ == "__main__":
    main()
