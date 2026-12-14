# Lung-cancer risk from the NLST baseline chest CT

Bachelor project code (Dimitar Nizamov, Plamen Michev). From the baseline low-dose CT of the
National Lung Screening Trial (NLST), we predict the time to a lung-cancer diagnosis and ask
whether the image adds anything to age, sex, smoking and lung size. Every model is trained and
tested on one cohort (16,345 participants, 1,034 cancers) with one fixed train/val/test split.

This branch puts all the code from the project's research branches into one package. The
branches it was built from are listed under [Provenance](#provenance).

## Approach

```
baseline CT ─► lung mask (TotalSegmentator lobes, +5 mm) ─► lung window [-1350, 150] HU
           ├─► 3D CNN trained with a Cox loss ............................ lungcancer/cnn
           │      (+ clinical covariates in the loss, every screening round, Sybil grid)
           └─► frozen self-supervised encoder (3DINO, DINOv3, MedDINOv3) ─► embedding
                  ─► elastic-net Cox probe (+ clinical variables) ...... lungcancer/foundation, probes
risk score ─► Harrell's C, time-dependent AUC, paired ΔC, KM tertiles ... lungcancer/evaluation, compare
```

## Main results

All results below are on the same 2,452 test patients (155 cancers), recomputed with one protocol
by `lungcancer/compare`. The full report is [`docs/model_comparison.md`](docs/model_comparison.md),
and the tables are in [`results/comparison/results/tables.md`](results/comparison/results/tables.md).

- **No image model beats the clinical variables on its own.** The best image-only scores
  (frozen DINOv3 0.670–0.671, CNN at Sybil's resolution 0.671) tie a Cox model of age, sex,
  smoking, lung volume and lung density (clinical-5, 0.670).
- **Images add a little on top of clinical-5:** +0.01 to +0.05 C. The CI excludes 0 only for the
  CNN that has the clinical covariates inside its Cox loss (3-seed ensemble +0.043 [+0.006, +0.084]).
- **5-fold cross-validation over the whole cohort** (more power than one test split): frozen
  image features + clinical-5 beat clinical-5 by +0.04 to +0.06 C
  ([figure](results/figs/cv_foundation_ladder.png), [`docs/design/05`](docs/design/05_frozen_foundation_probes.md)).
  Continued self-supervised training of MedDINOv3 on NLST added +0.003 (n.s.).
- **Anomaly pooling** of DINOv3 lung tokens failed its positive control (it did not find T0
  nodules), so it was never tested for cancer ([`docs/design/06`](docs/design/06_anomaly_pooling.md)).

## Repository layout

```
lungcancer/              the Python package (run every script with python -m from the repo root)
  nlst.py                paths, input definition (lung labels, grids, HU window, QC, split seed)
  model.py               LungCNN, ClinicalCox, cox_loss, harrell_c(_fast), augment
  store.py               write-once outputs with provenance sidecars
  cohort/                S1 candidates, S1b mask selection, S2 preprocessing, S3 cohort,
                         S7-SSL later-round cache, S14 every-round cohort
  cnn/                   S4 training (Cox loss; --clinical, --train-scans, --landmark-days, --input sybil),
                         S6 saliency
  evaluation/            S5: the only script that reads test predictions
  foundation/            S6 3DINO, S8 DINOv3 slices + full CT, MedDINOv3 conversion/probes, S16 SSL
  probes/                S7 elastic-net Cox probe, S9 cross-validated probes and paired comparisons
  dino/                  Plamen: 3D DINOv2 pretraining (S8), features (S9), probe (S10), fine-tune (S12)
  clinical/              Plamen: published thymic-health score (S11), T0 findings (S13)
  anomaly/               S10 token embedding, S11 anomaly scores, S12 features, S13 controls, S15 pilot
  compare/               M1 snapshot + M2 every-model comparison (registry.py lists the models)
  figures/               report figures (background chapter, CV ladder) and cohort table (Table 2)
slurm/                   sbatch scripts (GenomeDK), one per GPU/array stage
configs/dino/            config for the 3D DINO pretraining
tests/                   unit tests for C-index, Cox loss, paired ΔC, encoding, augmentation
docs/design/             design and rationale of each part (one file per line of work)
docs/history/            the PLAN/PROGRESS logs of each original branch
results/                 aggregate results only: comparison tables + figures, cohort attrition,
                         report figures (no per-participant data)
data/                    created by the pipeline; never committed (see data/README.md)
```

Stage numbers (S1, S4, …) are those used in the logs and design docs. Some numbers were used
on both lines of work (e.g. S8 is DINOv3 embedding in `foundation/` and DINO pretraining in `dino/`).
The folder tells them apart.

## Data and environment

- **Images:** NLST baseline CTs resampled to 1 × 1 × 2 mm (`derived/ct_1x1x2mm/`) and their
  TotalSegmentator masks (`derived/totalseg_fullres/`), both on the GenomeDK project share. Paths are in
  `lungcancer/nlst.py`.
- **Outcomes and covariates:** the public TCIA IDC-780 NLST clinical package (`prsn` table, CC BY 4.0),
  downloaded to `data/external/` (command in `docs/design/01_cohort_input_cnn.md`, section 6).
- **Python:** `env/.venv`, Python 3.9:
  `python3 -m venv env/.venv && env/.venv/bin/pip install -r requirements.txt`.
  The 3D DINO stages (`lungcancer/dino`) need their own Python 3.11 env, built by `bash slurm/setup_dino_env.sh`.
- **Model weights and third-party code** (3DINO, DINOv3, MedDINOv3, DINOv2-3D-Med) are not
  redistributable and go in `models/`, `external/`, `ext/` (gitignored). The design docs say where each one comes from.

## Running

```bash
# cohort and network input (CPU)
env/.venv/bin/python -m lungcancer.cohort.s1_candidates
sbatch slurm/submit_s2_preprocess.sh                       # array job; then:
env/.venv/bin/python -m lungcancer.cohort.s2_preprocess --merge && \
env/.venv/bin/python -m lungcancer.cohort.s2_preprocess --qc
env/.venv/bin/python -m lungcancer.cohort.s3_cohort        # -> data/cohort.csv (the source of truth)

# baseline CNN (GPU), then evaluation
sbatch slurm/submit_s4_train.sh --run-name cosine
env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run cosine

# frozen foundation model + Cox probe
sbatch slurm/submit_s8_embed.sh
env/.venv/bin/python -m lungcancer.probes.s7_probe --features data/embeddings/dinov3_slices.npz --feature-set patch

# tests (~1 min, CPU)
env/.venv/bin/python -m unittest discover -s tests -v
```

Every script documents its inputs, outputs and options in its docstring and `--help`.
Test-set discipline: only `lungcancer/evaluation/s5_evaluate.py` and the comparison (`compare/`)
read test predictions. Epochs, feature sets, penalties and cut points are chosen on val.

## Provenance

The code was consolidated on 2026-12-08 from these branches; each one's full history stays on its branch.

| folder | branch(es) | author |
|---|---|---|
| `cohort/` S1–S3, `cnn/`, `evaluation/` | `cnn3d-lungs-cox` → `cnn-clinical-cox`, `joint-*`; `cnn3d-sybil-grid` | Dimitar, Plamen |
| `cohort/` S1b, S7-SSL, S14; `dino/`; `clinical/` | `ssl-dino`, `cnn-clinical-cox`, `joint-s2-analysis`, `joint-multiround`, `joint-late`, `joint-long` | Plamen |
| `foundation/`, `probes/`, `store.py` | `ssl-foundation-probe`, `ssl-dinov3-slices`, `ssl-dinov3-fullct`, `ssl-meddinov3`, `ssl-meddinov3-adapt` | Dimitar |
| `anomaly/` | `ssl-dinov3-anomaly`, `ssl-anomaly-viz` | Dimitar |
| `compare/` | `model-comparison` | Dimitar |
| `figures/` | `report-figures`, `ssl-meddinov3-adapt` | Dimitar |

Files that several branches changed (`nlst.py`, `model.py`, S2, S4, S5) were merged three-way.
The checks that the merged versions behave like the originals are listed in
[`docs/consolidation.md`](docs/consolidation.md).
Earlier projects that are not part of this report (heart radiomics, thymus–heart ageing,
organ sweep, the emphysema side study) stay on their own branches.
