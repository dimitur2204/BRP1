# How this branch was consolidated (2026-12-08)

`main` was rebuilt as one commit from the lung-cancer branches, without merging their histories.
A git merge would have published every file those branches ever committed, including per-participant
tables. Each original branch keeps its full history.

## Sources

Every branch of the project is contained in one of these seven, which were read:
`joint-long` (Plamen; contains `ssl-dino`, `cnn-clinical-cox`, `joint-s2-analysis`, `joint-multiround`,
`joint-late` and Plamen's `cnn3d-lungs-cox` work), `ssl-meddinov3-adapt` (contains `ssl-foundation-probe`,
`ssl-dinov3-fullct`, `ssl-dinov3-anomaly`, `ssl-meddinov3`), `ssl-anomaly-viz`, `ssl-dinov3-slices`,
`cnn3d-sybil-grid`, `model-comparison`, `report-figures`.

Files present on only one branch, or identical everywhere, were copied unchanged; only their imports
and paths were updated (see below). When one branch's version was a strict superset of the others,
it was taken: `s7_probe`, `s9_cv_probe` and `s9_cv_compare` from `ssl-meddinov3-adapt` (they add
`--clinical5` and the faster C-index to the `ssl-dinov3-slices` versions).

## Three-way merges

| file | merged | base |
|---|---|---|
| `nlst.py` | Plamen's SSL/rounds constants + the Sybil `INPUTS` grid table | `origin/cnn3d-lungs-cox` |
| `model.py` | `ClinicalCox` + `harrell_c_fast` + per-axis augmentation shift | `origin/cnn3d-lungs-cox` |
| `cohort/s2_preprocess.py` | screening-round argument (S7-SSL) + `--input` grid | `origin/cnn3d-lungs-cox` |
| `cnn/s4_train.py` | `--clinical`, `--train-scans`, `--landmark-days` + `--input`, parallel reads, prefetch, `--resume` | `origin/cnn3d-lungs-cox` |
| `evaluation/s5_evaluate.py` | added-value analysis, adjusted HRs, KM figures + `--compare` paired ΔC | `2c89c2f` |

`nlst.py` keeps `MASK_DILATE_VOX = 2` next to the Sybil branch's `MASK_DILATE_MM = 5.0`, because
several scripts import the former.

## Restructuring

- `src/*.py` became the package `lungcancer/` with one sub-package per part. All imports were rewritten
  (`from nlst import X` → `from lungcancer.nlst import X`), `Path(__file__).parents[1]` became `parents[2]`
  for the moved scripts, and scripts that put their own folder on `sys.path` no longer do. Plamen's
  two DINO entry points put `lungcancer/dino/` on `sys.path`, because the DINO config (and the
  `launch.json` of earlier runs) refer to `dino_data` / `dino_callbacks` by those names.
- Every Slurm script keeps its `#SBATCH` header and comments. Its body is now the same template:
  submit from the repo root, logs in `logs/`, run `python -m lungcancer.<part>.<script>`.
  Hard-coded checkout paths and the `cd src` convention are gone. Relative path arguments
  now resolve from the repo root (`data/...`, not `../data/...`).
- Figures go to `results/figs/` (was `figs/`), and the model comparison to `results/comparison/` (was `compare/`).
- `figures/fig_cv_ladder.py` (a one-off script) was rewritten for readability. It produces the same figure:
  the error-bar expression was simplified to `[gain - lo, hi - gain]` with `gain = -delta`, `CI = [-d_hi, -d_lo]`.
- Docs: `docs/pipeline.md` of each branch was split by line of work into `docs/design/0*.md`, keeping
  the original section numbers. The branches' PLAN/PROGRESS logs are in `docs/history/`.
- Not included: per-participant tables (`data/*.csv`, `predictions.csv.gz`, the S15 pilot table, the
  token-probe JSON), CT images other than the approved background figures, and earlier
  projects (heart radiomics, thymus-heart ageing, organ sweep, emphysema side study).

## Checks

| check | result |
|---|---|
| all 52 modules import (`dino_callbacks` in `env/.venv-dino`) | ok; in `env/.venv-dino` the config names `dino_data.LungViews` and `dino_callbacks.*` also resolve |
| `--help` of all 33 command-line scripts | ok |
| `tests/` (17 unit tests: C-index vs its definition, fast C = sksurv C, Cox loss vs Breslow, paired ΔC, encoding, dilation, augmentation, batches, lr schedule) | ok |
| S2, merged, on 3 real participants, 2.5 mm and Sybil grid | volumes byte-identical to the existing caches; QC values identical |
| S4 smoke (CPU, 68 real participants, 3 epochs): defaults | merged = `joint-long` S4 = `cnn3d-sybil-grid` S4: history, predictions and saved weights identical |
| S4 smoke: `--clinical ... --clinical-mode joint` | merged = `joint-long` S4: history, predictions (incl. `eta_clin`, `eta_total`) and weights identical |
| S4 smoke: `--input sybil` | merged = `cnn3d-sybil-grid` S4: history and saved weights identical (the original's run was killed for memory while scoring test, after saving its weights) |
| S4 smoke: `--ema 0.9 --events-per-batch 1 --select last` | merged = `joint-long` S4: history, predictions and weights identical |
| S4 smoke: stopped after 1 epoch (`--epochs-per-job 1`), then `--resume` | identical to the uninterrupted run (history, predictions, weights) |
| S5 on synthetic data vs `joint-long` S5 | all four output tables byte-identical |
| S5 on synthetic data vs `ssl-dinov3-slices` S5 (`--compare`) | `compare.csv` identical; C, C after 1 y and AUCs identical; bootstrap CI bounds of `metrics.csv` differ (see below) |

**S5 bootstrap CIs.** Plamen's S5 runs the added-value bootstrap before the metric bootstrap on
the same random stream. The merged S5 keeps that order, so if S5 is re-run on a run first
evaluated with the `ssl-dinov3-slices` S5, the `c_lo` / `c_hi` of `metrics.csv` change slightly
(about 0.005 with 100 resamples). Point estimates do not change. The report's numbers come from
`compare/m2_compare.py`, which recomputes all CIs itself.
