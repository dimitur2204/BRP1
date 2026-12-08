# Model comparison: every lung-cancer model on the shared NLST test split

Branch `model-comparison` (from `cnn3d-lungs-cox` 2c89c2f), 2026-11-02. Report with every
metric explained: `docs/model_comparison.md`. The lungs-CNN design (S1–S5) is still in
`docs/pipeline.md`; the history up to 2026-10-05 is in `PROGRESS.md` (bottom).

## Goal (user, 2026-11-02)

One branch that aggregates all models trained and tested for future lung-cancer prediction,
with Kaplan–Meier curves (stratified and adjusted), training curves and other comparison
metrics, each explained; Sybil's published results as a note. Excluded: the emphysema
research branch (`autoresearch-hidden-signals`) and branches that failed or hold nothing of
value. Plamen's branches: `ssl-dino`, `cnn-clinical-cox`, `cnn3d-lungs-cox`.

## Scope decisions (2026-11-02)

- **Main comparison = the six branches on `data/cohort.csv`** (same 16,345 patients and
  split; md5 checked in `plamen_pipeline` and every worktree): `cnn3d-lungs-cox`,
  `cnn3d-sybil-grid`, `ssl-foundation-probe`, `ssl-dinov3-slices`, `ssl-dino`,
  `cnn-clinical-cox`. 22 model scores + 4 clinical references (age; clinical-3; clinical-5 fitted on val = the S5 added-value reference, and on train = the fair bar for full scores) (`lungcancer/compare/registry.py`).
- **Only scores already evaluated on test by their branch** get test metrics. Val-only runs
  (losing feature sets, recipe screen, in-house DINO probes) appear in val/training figures only.
- **Enriched-cohort branches** (`cnn3d-lungs-sternum`, `heart-radiomics`,
  `thymus-heart-aging`) use the mentor's split on a 6.3k case-cohort; their committed
  test numbers are quoted in a separate section, never recomputed or ranked against the above.
- **Excluded:** `autoresearch-hidden-signals` (user), `cnn-organ-sweep` / `main` (400-patient
  pilot, 18 test cancers; superseded by `cnn3d-lungs-sternum`).
- Sybil (Mikhael et al., JCO 2023) is quoted from the paper; it was not run here (it was trained
  on NLST with a different split, so it has seen some of our test patients).

## Stages

- **M1 collect** ✅ `lungcancer/compare/m1_collect.py` → `results/comparison/inputs/` (1.7 MB): predictions of 22 scores for
  all 16,345 patients (pid/split/time/event checked against cohort.csv), 18 training histories,
  15 probe paths, 4 DINO pretraining logs + 15 val-only DINO probes, the branches' own S5
  outputs, earlier-cohort CSVs, md5 manifest, branch tips.
- **M2 compare** ✅ `lungcancer/compare/m2_compare.py` → `results/comparison/results/*.csv`, `tables.md`, `results/comparison/figs/f01–f15`.
  Exact vectorised concordance engine (= sksurv to 7e-16), 1,000× shared patient bootstrap;
  reproduces every branch's S5 point estimate (max |Δ| 6e-6, from storing eta at 6 digits).
- **Report** ✅ `docs/model_comparison.md`: summary, model catalogue, metric glossary, results (§4), Sybil note (§5), earlier-cohort quotes (§6), caveats, provenance. M2 runtime 9 min (the adjusted-KM bootstrap is most of it).

## Open items

- `cnn3d-sybil-grid` code (S2/S4 `--input sybil`) is uncommitted in
  `.claude/worktrees/cnn-sybil-grid`; `ssl-dinov3-slices` has uncommitted S9 CV-probe code (not
  run). The comparison uses only their run outputs.
- Possible next steps (not done, need sign-off): evaluate Sybil on the part of our test split
  that is in Sybil's own NLST test split; cross-validated estimates over the whole cohort for
  more events (S9 in `ssl-dinov3-slices`).
