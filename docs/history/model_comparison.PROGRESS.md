# PROGRESS: lungs 3D CNN on NLST (restart)

Running log. Plan/status: `PLAN.md`. Design: `docs/pipeline.md`.

## 2026-10-05: restart from scratch

**Deleted (user request).**
- Tracked: all `src/`, `data/pid_lists/` (enriched cohort + legacy subset),
  `data/legacy_400/`, every c2–c4 result CSV/JSON, `results/figs/`, and
  `docs/cnn3d_explained.md`.
- Gitignored: `data/cnn_cache/` (38 GB), `data/organ_crops/` (8 GB),
  `data/saliency/`, `runs/`, `models/*.pt`, `logs/*`.
- Kept: `env/`, `data/external/` (the public IDC-780 clinical package, which is
  the outcome source), `learn/` (user choice), and `experiments/` (untracked
  thymus-heart branch code, not part of this project).

**User decisions.** Lungs only via TotalSegmentator; Cox loss; new cohort and split.

**Facts found.**
- `prsn` has 53,452 participants. 26,254 have a baseline series in the IDC
  scan list, of which 25,861 have the resampled CT on disk.
- TotalSegmentator masks exist for 16,618 of those. Every cancer case has one,
  only ~63% of controls do. The event rate in the candidates is therefore
  6.3%, not ~4%.
- Our outcome rebuilt from `prsn` equals the scan list's time/event exactly
  (time from randomisation). We measure time from the T0 scan instead
  (`− scr_days0`, missing for 145 → 0). No event has time ≤ 0. 124 controls
  have no follow-up after T0 and are excluded.
- 27% of cancers are diagnosed within 1 year of T0.
- Lung extent in a 30-patient sample: max 353×286×308 mm, median
  292×204×264 mm. 3/30 masks touch the first/last slice, and 2 were truncated
  scans (158 mm, 48 mm).

**S1 run:** 16,543 candidates / 1,047 events (`data/candidates_attrition.csv`).

**Smoke tests (login node, CPU).**
- `cox_loss` equals a brute-force Breslow sum with ties (5 random trials,
  ≤ 1e-6). Minimising it gives β 0.670415 vs sksurv Breslow 0.670415.
- S2: 1.1–1.7 s/pid. The 40-pid chunked → merged array is identical to the
  direct run. The QC figure looks right: lungs centred, 5 mm dilated rim, 0
  outside. A large mask hole in event 217121 was checked on the native CT: it
  is hilar vessels, not a missed tumour.
- `augment`: an off-centre cube keeps its Z and its XY radius (33.0 → 33.0
  voxels) under a 15.5° rotation, so rotation is axial-only and unsheared.
  The identity transform reproduces the input (max diff 2e-5).
- S3 → S4 (`--smoke`, 2 epochs) → S5 run end to end. Re-running S4 gives
  identical predictions.
- Fixed during smoke testing: `harrell_c` returns NaN (not an exception) when
  there are no events or no comparable pairs; time-dependent AUC is NaN for
  horizons outside a split's follow-up.

**S2 array run (job 1681218):** all 40 tasks done with empty stderr; median 1.0 s/pid
(max 16 s). 16,515/16,543 ok. The 28 failures are all `ValueError: empty lung mask`
(TotalSegmentator found no lobes) and S3 excludes them. Chunks total 39.0 GB
apparent size; `du` shows ~0.4 GB because the filesystem compresses mostly-zero data.

**Next:** user: `s2_preprocess.py --merge` → `--qc` →
`s3_cohort.py` → `sbatch slurm/submit_s4_train.sh` → `s5_evaluate.py --run baseline`.

## 2026-11-02: branch `model-comparison`: every model on the shared test split

**Request (user).** One branch that aggregates all models trained and tested for future lung
cancer, excluding the emphysema research branch and failed/empty branches, with KM curves
(stratified and/or adjusted), training curves and other comparison metrics, each explained;
Sybil's results as a note; on a new clean worktree (`.claude/worktrees/model-comparison`,
from `cnn3d-lungs-cox` 2c89c2f).

**Survey.** `git fetch` brought Plamen's `origin/ssl-dino` (6a0e77a) and
`origin/cnn-clinical-cox` (f4f00b5). The `data/cohort.csv` md5 is identical in `student_pipeline`,
`plamen_pipeline` and every worktree, so six branches share patients and split:
`cnn3d-lungs-cox`, `cnn3d-sybil-grid`, `ssl-foundation-probe`, `ssl-dinov3-slices`, `ssl-dino`,
`cnn-clinical-cox`. Every `pred.csv` covers all 16,345 patients. Run outputs: `student_pipeline/runs/`
plus `plamen_pipeline/runs/{clinical_cox,finetune}`. Uncommitted: `cnn3d-sybil-grid`'s S2/S4
code (worktree `cnn-sybil-grid`), `ssl-dinov3-slices`' S9 CV code (not run). Enriched-cohort
branches (`cnn3d-lungs-sternum`, `heart-radiomics`, `thymus-heart-aging`) use the mentor's
split → quoted only. `cnn-organ-sweep`/`main` (400-patient pilot) and
`autoresearch-hidden-signals` excluded. No Sybil run exists on disk; its published numbers
were read from the JCO 2023 paper (Europe PMC full text).

**Built.** `lungcancer/compare/registry.py` (23 scores: key, branch, owner, run, description), `lungcancer/compare/m1_collect.py`
(snapshot → `results/comparison/inputs/`, 1.7 MB, md5 manifest, branch tips; checks pid/split/time/event
against cohort.csv), `lungcancer/compare/m2_compare.py` (metrics, 16 figures, `tables.md`), `docs/model_comparison.md`.
The concordance statistics (Harrell, C after 1 y, Uno τ = 5 y, cumulative/dynamic AUC) use an
exact vectorised version of sksurv's estimators with integer bootstrap weights, so 1,000 shared
resamples × 40 scores take seconds instead of ~1.5 h.

**Checks.** Engine vs sksurv on point estimates and a resample: max |Δ| 6.7e-16 (56 values). The
branches' own S5 outputs are reproduced: 102 values over 16 runs, max |Δ| 6e-6 (η stored at
6 significant digits in the snapshot).

**Found while building.** The S5 clinical reference (clinical-5 Cox fitted on **val**, 155
events) has test C 0.654. The same Cox fitted on **train** (724 events) has 0.670. That is exactly the
offset model's fixed clinical part (`eta_clin`). Added as reference `clin5_train`, because the
clinical-aware CNNs' full scores (test C 0.69–0.72) contain a train-fit clinical part and must
be compared with it, not with the val-fit 0.654. The full-score models' added value over clinical
is therefore their image part's ΔC, which is about the same under both protocols.

**Results (test, 2,452 / 155; full tables `docs/model_comparison.md` §4).**
- Image alone ≈ clinical. The best image-only scores (DINOv3 probes 0.670 / 0.671, Sybil-grid CNN
  0.671) tie clinical-5 fitted on train (0.670). Working image models: 0.647–0.671, no pair
  significantly different (p ≥ 0.11).
- Added value over clinical-5 (val-fit protocol): +0.004 to +0.049. CI > 0 only for joint seed 2
  (+0.049 [+0.013, +0.090]) and the 3-seed ensemble (+0.043 [+0.006, +0.084]). Against
  "clinical-5 + `cosine`" none is significant (joint s2 +0.028, p 0.11).
- End-to-end full scores 0.692–0.721; vs train-fit clinical-5: joint s0 +0.034 [+0.006, +0.064],
  s2 +0.051 [+0.021, +0.083], s1 +0.024, offset +0.022 (CIs touch 0).
- The Sybil-grid gain is early detection (AUC 1 y 0.762 vs 0.631; C after 1 y 0.641 vs 0.653).
- KM: all working scores p < 0.001; adjusted HR/SD for image scores 1.33–1.55 (CIs > 1).
  Top-20% capture of 5-y cancers: clinical 37–39%, image alone 31–39%, full scores 42–47%.
- Val → test: image models −0.036 to −0.082; clinical +0.03–0.045 (val is a split where age is weak).
- Controls: random-init ViT 0.571 (score = lung volume, ρ 0.98); NLST-DINO init vs scratch +0.084
  [+0.018, +0.148].
- Sybil note from the paper: NLST AUC 1 y 0.92, C 6 y 0.75 (all rounds, box supervision); its
  nodule-free 6-y AUC 0.69 [0.63, 0.74] overlaps our 5-y AUCs 0.64–0.68.

**Next (user decision).** Possible: S9 cross-validated estimates (more events); a Sybil head-to-head
on the overlap of its NLST test split and ours (needs its split list and whole-chest DICOMs);
more joint seeds / ensembling as the default recipe.
