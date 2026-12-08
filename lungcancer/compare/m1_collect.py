#!/usr/bin/env python3
"""M1 -- collect every model's outputs into one versioned snapshot (`results/comparison/inputs/`).

The runs live in two gitignored folders owned by two people
(`student_pipeline/runs`, `plamen_pipeline/runs`). M1 copies the small files the
comparison needs into this branch so that M2 is reproducible from git alone:

  predictions.csv.gz   pid, split, time, event + one column per score in
                       `registry.MODELS` (eta, 6 significant digits). Every source
                       pred.csv is checked to have exactly cohort.csv's pids, split,
                       time and event.
  models.csv           the registry (label, group, branch, owner, description).
  manifest.csv         per copied file: source path, md5, rows.
  branches.csv         tip commit of every branch consulted.
  histories/{key}.csv  per-epoch training history of every neural run (incl. val-only runs).
  configs/{key}.json   run config of every score.
  probe_paths/{run}.csv  elastic-net penalty path (train/val C per penalty) of every probe.
  dino_pretrain/{run}.csv  in-house DINO pretraining losses/collapse monitors (subset of columns).
  dino_probe_val.csv   val C of the linear probe on each in-house DINO checkpoint (val only).
  s5_reported/{key}__{file}  the branch's own S5 outputs, to check M2 reproduces them.
  earlier_cohort/*.csv  committed results of the enriched-cohort branches (other split;
                       numbers are quoted, never recomputed).

Usage:
    env/.venv/bin/python -m lungcancer.compare.m1_collect
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from lungcancer.compare import registry as R
from lungcancer.nlst import COHORT_CSV, PROJECT

OUT = PROJECT / "results" / "comparison" / "inputs"

BRANCHES = ["cnn3d-lungs-cox", "ssl-foundation-probe", "ssl-dinov3-slices", "cnn3d-sybil-grid",
            "origin/ssl-dino", "origin/cnn-clinical-cox", "cnn3d-lungs-sternum", "heart-radiomics",
            "thymus-heart-aging", "cnn-organ-sweep", "main", "autoresearch-hidden-signals"]

# (branch, path in branch) -> file name under earlier_cohort/
EARLIER = {
    ("cnn3d-lungs-sternum", "data/c4_test_metrics.csv"): "lungs_sternum_c4_test_metrics.csv",
    ("cnn3d-lungs-sternum", "data/c4_reference_models.csv"): "lungs_sternum_c4_reference_models.csv",
    ("cnn3d-lungs-sternum", "data/c4_delta_c.csv"): "lungs_sternum_c4_delta_c.csv",
    ("heart-radiomics", "data/r5_test_metrics.csv"): "heart_radiomics_r5_test_metrics.csv",
    ("thymus-heart-aging", "experiments/E1_thymus_heart_joint/results/a4_test_cindex.csv"):
        "thymus_heart_e1_test_cindex.csv",
    ("thymus-heart-aging", "experiments/E2_radiologist_reads/results/b3_test_cindex.csv"):
        "thymus_heart_e2_test_cindex.csv",
    ("thymus-heart-aging", "experiments/E6_fullarm_joint/results/g4_test_cindex.csv"):
        "thymus_heart_e6_test_cindex.csv",
    ("thymus-heart-aging", "experiments/E6_fullarm_joint/results/final_model_test_eval.csv"):
        "thymus_heart_e6_final_model_test_eval.csv",
}

DINO_COLS = ["epoch", "step", "global_step", "train_total_loss", "train_dino_loss",
             "train_ibot_loss", "train_koleo_loss", "collapse_monitor/teacher_entropy_normalized",
             "collapse_monitor/effective_rank", "gram_offdiag_mean"]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT, check=True, capture_output=True,
                          text=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    for sub in ("histories", "configs", "probe_paths", "dino_pretrain", "s5_reported",
                "earlier_cohort"):
        (out / sub).mkdir(parents=True)
    manifest = []

    def record(src: Path, dst: Path, rows=None) -> None:
        manifest.append({"file": str(dst.relative_to(out)), "source": str(src),
                         "md5_source": md5(src), "rows": rows})

    # ── predictions ──────────────────────────────────────────────────────────
    cohort = pd.read_csv(COHORT_CSV, dtype={"pid": str})
    base = cohort[["pid", "split", "time", "event"]].copy()
    preds = base.copy()
    for m in R.MODELS:
        if m["run"] is None:
            continue
        src = Path(m["run"]) / "pred.csv"
        p = pd.read_csv(src, dtype={"pid": str})
        chk = base.merge(p[["pid", "split", "time", "event"]], on="pid", how="outer",
                         suffixes=("", "_p"), indicator=True)
        assert (chk["_merge"] == "both").all(), f"{m['key']}: pid sets differ from cohort.csv"
        for c in ("split", "time", "event"):
            assert (chk[c] == chk[f"{c}_p"]).all(), f"{m['key']}: {c} differs from cohort.csv"
        assert p[m["col"]].notna().all(), f"{m['key']}: missing {m['col']}"
        preds = preds.merge(p[["pid", m["col"]]].rename(columns={m["col"]: m["key"]}), on="pid")
        record(src, out / "predictions.csv.gz", len(p))
        cfg = Path(m["run"]) / "config.json"
        if cfg.exists():
            shutil.copy(cfg, out / "configs" / f"{m['key']}.json")
            record(cfg, out / "configs" / f"{m['key']}.json")
        for sub in ("eval", "eval_added"):
            for f in ("metrics.csv", "added_value.csv", "compare.csv"):
                s = Path(m["run"]) / sub / f
                if s.exists() and not m["col"].startswith("eta_total"):
                    d = out / "s5_reported" / f"{m['key']}__{sub}__{f}"
                    shutil.copy(s, d)
                    record(s, d)
    assert len(preds) == len(cohort)
    preds.to_csv(out / "predictions.csv.gz", index=False, float_format="%.6g")
    R.model_table().to_csv(out / "models.csv", index=False)

    # ── training histories ───────────────────────────────────────────────────
    for key, run in R.HISTORIES.items():
        src = run / "history.csv"
        dst = out / "histories" / f"{key}.csv"
        shutil.copy(src, dst)
        record(src, dst, len(pd.read_csv(src)))
        if (run / "config.json").exists() and not (out / "configs" / f"{key}.json").exists():
            shutil.copy(run / "config.json", out / "configs" / f"{key}.json")
            record(run / "config.json", out / "configs" / f"{key}.json")

    # ── probe penalty paths ──────────────────────────────────────────────────
    for name in R.PROBES:
        src = R.STUDENT_RUNS / name / "probe_grid.csv"
        dst = out / "probe_paths" / f"{name}.csv"
        shutil.copy(src, dst)
        record(src, dst, len(pd.read_csv(src)))
        cfg = json.loads((R.STUDENT_RUNS / name / "config.json").read_text())
        (out / "probe_paths" / f"{name}.json").write_text(json.dumps(
            {k: cfg[k] for k in ("feature_set", "clinical", "n_features", "alpha", "nonzero",
                                 "val_c", "train_c") if k in cfg}, indent=1))

    # ── in-house DINO: pretraining curves + val-only probes ──────────────────
    for name, run in R.DINO_PRETRAIN.items():
        src = run / "metrics.csv"
        df = pd.read_csv(src, low_memory=False)
        df = df[[c for c in DINO_COLS if c in df.columns]]
        dst = out / "dino_pretrain" / f"{name.replace('/', '__')}.csv"
        df.to_csv(dst, index=False, float_format="%.6g")
        record(src, dst, len(df))
    rows = []
    for cfg_path in sorted(R.DINO_PROBES.glob("*/*/*/config.json")):
        c = json.loads(cfg_path.read_text())
        rows.append({"pretrain_run": "/".join(cfg_path.parts[-4:-2]), "ckpt": c["ckpt"],
                     "epoch": c.get("epoch"), "features": c.get("use"),
                     "alpha": c.get("alpha"), "nonzero": c.get("nonzero"),
                     "train_c": c.get("train_c"), "val_c": c.get("val_c")})
        record(cfg_path, out / "dino_probe_val.csv")
    pd.DataFrame(rows).to_csv(out / "dino_probe_val.csv", index=False)

    # ── earlier (enriched) cohort: committed results, quoted as-is ───────────
    for (branch, path), name in EARLIER.items():
        (out / "earlier_cohort" / name).write_text(git("show", f"{branch}:{path}"))
        manifest.append({"file": f"earlier_cohort/{name}", "source": f"git {branch}:{path}",
                         "md5_source": None, "rows": None})

    # ── provenance ───────────────────────────────────────────────────────────
    tips = []
    for b in BRANCHES:
        sha = git("rev-parse", "--short", b).strip()
        subj = git("log", "-1", "--format=%ad %s", "--date=short", b).strip()
        tips.append({"branch": b, "commit": sha, "last_commit": subj})
    pd.DataFrame(tips).to_csv(out / "branches.csv", index=False)
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)

    computed = [m["key"] for m in R.MODELS if m["run"] is None]
    print(f"predictions: {len(preds)} patients x {preds.shape[1] - 4} scores from runs "
          f"(+ {', '.join(computed)} computed in M2)")
    print(f"histories {len(R.HISTORIES)}, probe paths {len(R.PROBES)}, "
          f"DINO runs {len(R.DINO_PRETRAIN)}, DINO probes {len(rows)}, "
          f"earlier-cohort files {len(EARLIER)}")
    print(f"wrote {out}  ({sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
