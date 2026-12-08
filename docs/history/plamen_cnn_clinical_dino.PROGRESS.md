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

**S3 (user ran):** 16,345 pts / 1,034 events. Lung z-extent < 200 mm removed 165 pts
(12 events). Volume and clipping removed 5 more. Splits: train 11,442/724, val
2,451/155, test 2,452/155, each with a 6.3% event rate.

**Run 1 `baseline` (job 1683009, L40S):** constant lr 3e-4, patience 12.
- Loading took 40 s. Each epoch took ~59 s, with ~45/357 batches skipped (no events).
- Early stop at epoch 17, best epoch 5 (val C 0.674). The best val loss came at
  epoch 14 (7.580 vs 7.718 for η = 0).
- **Underfitting:** train loss 3.407 → 3.36. Train C (eval mode) is 0.52–0.62,
  *below* val C. Val C jumps ±0.04 per epoch.
- Test (S5): C 0.614 [0.570, 0.660], C after 1 y 0.623, AUC 1/3/5 y 0.59/0.61/0.62.
  Age alone gets C 0.630 on test, so the CNN does not beat age yet.
- KM tertiles: 30/51/74 events, log-rank p 8e-5.
- Val 0.674 → test 0.614 is mostly the optimism of picking the max of 17 noisy val Cs.
- **What it learned:** η has Spearman ρ 0.65 with lung volume, −0.45 with mean
  lung HU and 0.13 with age (same on train and val). It is a "large,
  low-density lungs" score, not a nodule detector.

**Run 2 recipe (code, 2026-10-05):** `s4_train.py` gains `--schedule cosine` (new default: peak
lr 1e-3, linear warm-up over 3 epochs, cosine to 0, set per batch; skipped batches also
advance the schedule so it ends on time), default 80 epochs, `--patience 0` (= no early
stopping). Per-epoch `lr` is logged, and `curves.png` has a third panel for it. A finished
run directory is no longer overwritten without `--overwrite`. Checks: the schedule reaches
1e-3 at epoch 3, 5.3e-4 at epoch 40 and ~0 at the last step. A CPU smoke run (3 epochs)
works, and the overwrite guard works. The old recipe is
`--schedule constant --lr 3e-4 --epochs 60 --patience 12`.

**Run 2 `cosine` (job 1688465, user ran S4 + S5):**
- All 80 epochs ran, at ~59 s/epoch. Best val C was at epoch 57 (0.688). The
  final epochs were flat (val C 0.687).
- **No longer underfitting:** train loss fell 3.41 → 3.17. Train C (eval) rose
  to 0.71, above val C. Val loss reached 7.47 vs 7.718 for η = 0 (excess −0.25,
  vs −0.14 for baseline). Val η SD grew 0.14 → 0.73.
- Test: C 0.648 [0.604, 0.689] (baseline 0.614), C after 1 y 0.653,
  AUC 1/2/3/5 y 0.63/0.63/0.62/0.65. Age alone gets C 0.630.

**S5 adjustment for sex + smoking (2026-10-06, user request):** `s5_evaluate.py` gains
`--adjust` (default `sex,cigsmok`) and writes three outputs:
- `km_test_strata.png`: KM by η tertile in each sex × smoking panel;
- `km_test_adjusted.png`: unadjusted KM next to curves from a Cox model
  `tertile + covariates` on test, standardised to the test population, with
  200× bootstrap bands;
- `adjusted_hr.csv`: HR per val-SD of η and mid/high vs low tertile, unadjusted
  vs adjusted.

Test-split cells: F/former 503 pts/23 events, F/current 534/39, M/former
745/37, M/current 670/56.

Check: a synthetic score made of 0.8·male + 0.8·current smoker + noise, run in
scratch, gives HR/SD 1.13 → 0.91 adjusted, with smoking HR ≈ 1.9 in both
models. The figures render correctly. Runtime is ~1.5 min at 20/30 bootstraps;
the defaults (1,000 C bootstraps + 200 curve bootstraps) take longer.

**S5 adjusted run (user, 2026-10-06):** `runs/cosine/eval/adjusted_hr.csv`: HR/SD 1.64
[1.41, 1.91] unadjusted → 1.59 [1.37, 1.86] adjusted for sex + cigsmok. High vs low third
3.59 → 3.34. Within every sex × smoking stratum the high third had 2–6× the low third's
diagnosed share. Covariate rows (male 1.16, cigsmok 1.40) are not interpreted (Table 2
fallacy). Teaching course on this: `learn-adjustment/` (git-excluded).

**Gaps found 2026-10-06/16:**
- Age is not adjusted for. It is a confounder (val: ρ 0.23 with η; diagnosed 4.6% at
  55–59 vs 8.9% at 65–69).
- Time-dependent AUCs are point estimates only, with no CI. Only C has a bootstrap
  percentile CI (1,000 resamples of the test patients, no refit).
- Clinical vs clinical + CNN (added predictive value) has not been run.
- The s4 cosine schedule and s5 adjustment code are still uncommitted.

**Next:** user: `s5_evaluate.py --run cosine --adjust sex,cigsmok,age` → supervisor meeting.

## 2026-10-17: can the cosine recipe be improved before SSL?

**Cluster state.** Code on `/faststorage/project/aura_thymus/student_pipeline` was identical
(md5) to this copy; only `baseline` and `cosine` runs exist (run by dimitarnizamov); no jobs queued.
Access from Claude: ssh ControlMaster host `genomedk` in `~/.ssh/config` (user logs in once).

**Analysis of `cosine` history.**
- The low-lr tail is harmless and nearly useless: val C ≥ 0.68 from epoch ~45 (lr ≈ 4e-4);
  in the last 20 epochs (lr < 1e-4) val C stayed 0.681–0.687, train C 0.70–0.71. A floor would
  at most save GPU time. The decay to 0 makes the last epoch ≈ best (0.687 vs 0.688).
- Val C 95% CI is ±0.045 (0.645–0.732): one run cannot resolve config changes of ~0.01.
  Seed spread is unknown → seeds needed before any tuning claim.
- Batch composition: P(0 events | 32 pts, 6.3%) ≈ 12.5% (matches ~45/357 skipped), P(1) ≈ 27%:
  ~40% of slots give ≤ 1 case → noisy Cox gradient. Likeliest real gain.
- Train C 0.707 vs val 0.687: little overfitting; the score is mostly lung volume/density, so
  the ceiling is input/architecture (2.5 mm, no nodule scale), which SSL is meant to address.

**Code (`s4_train.py`).** New flags, all defaulting to the old behaviour: `--min-lr` (cosine
floor), `--ema D` (EMA of weights; eval/select/save use it; `val_c_raw` logged), `--select
{val_c,last}`, `--events-per-batch N` (N events + rest non-events per batch, cycles reshuffled;
events seen ~2×/epoch at N=4). New `gpu_gb` column (peak GPU memory). curves.png shows raw vs EMA
val C and the selected epoch.

**Checks (local scratch venv, CPU, synthetic 40-patient cache).** Default sampler gives the
identical batches to the old loop for the same seed (11,442 pts). `--events-per-batch 4`: 357
batches, all exactly 4 events/32 pts, 9,996 distinct controls/epoch, 1.96 draws per event. lr
with floor 0 ends at 3.27e-12 (= `cosine` history); floor 1e-5 ends at 1e-5. EMA lerp moves by the
expected amount. Smoke runs (default; `--ema --select last --events-per-batch --min-lr`) finish,
write history/model/pred; `select last` saves the final epoch; bad flag values are rejected;
overwrite guard still works.

**Experiment, revised (user decision: 12 GPU-h of 80-epoch runs was too much).** A 40-epoch
screen: `e40_ema_s0–2` (`--epochs 40 --ema 0.999 --select last`) vs `e40_epb4_s0–2` (same +
`--events-per-batch 4`). The only difference is events per batch; EMA vs raw comes from
`val_c_raw`. 6 jobs × ~50 min ≈ 5 GPU-h. Why 40 epochs is acceptable: in `cosine` val C was
already ~0.68 at epoch 45 with lr still 4e-4, so it was not limited by training length; config
ranking should hold, absolute C may be slightly lower. Rejected: training on a subset of train
(only 724 events; it changes the per-batch event count being tested). Then the winner gets the
full 80 epochs on the train split. Test is untouched until then. Adding val to training would
need S5 changes (val sets tertile cuts and the SD scale), so not now.

**GenomeDK GPUs (checked 2026-10-17, https://genome.au.dk/docs/computing-with-gpus/).**
`gpu` = `gpu-l40s` = gn-1002, 7 L40S, all 7 allocated (another user, 3-day jobs). `gpu-short` =
gn-1001, 8 L40S, idle, 2 h max. `gpu-h200`: 2 × 4 H200, busy. GPU jobs averaging < 75% GPU
utilisation after 2 h are cancelled (check with `jobinfo <jobid>`). The screen is submitted to
`gpu-short` with `-p gpu-short -t 01:30:00` on the sbatch command line.
Files copied to the cluster (old copies backed up locally first; only my edited lines differed).

**40-epoch screen results (jobs 4528879–84, user ran, `gpu-short`, `-t 01:30:00`).**
- Timeouts: all 6 loaded data at once, so each load took **1,763 s** (29 min, vs 423 s for
  `cosine` alone). `e40_ema_s0/s1` finished all outputs ~2 s before the limit (state TIMEOUT but
  complete). `e40_epb4_s0/s1` were killed at epoch 37/40 without a model.pt (history saved). epb4
  epochs are ~67 s vs ~60 s (no skipped batches = 12% more steps). Peak GPU memory 6.9 GB at batch
  32 → batch 64+ fits easily on an L40S.
- Compared at epoch 37 (the last epoch all have). In complete runs val C changes by ≤ 0.0024 from
  epoch 37 to 40, so epoch 37 is a fair proxy.

  | run | val C ep37 | raw weights | val loss − null | train C |
  |---|---|---|---|---|
  | e40_ema_s0 | 0.669 | 0.666 | −0.187 | 0.690 |
  | e40_ema_s1 | 0.673 | 0.672 | −0.187 | 0.608 |
  | e40_ema_s2 | 0.680 | 0.682 | −0.217 | 0.672 |
  | e40_epb4_s0 | 0.664 | 0.662 | −0.168 | 0.722 |
  | e40_epb4_s1 | 0.736 | 0.739 | −0.428 | 0.729 |
  | e40_epb4_s2 | 0.685 | 0.679 | −0.268 | 0.731 |

  ema: 0.674 ± 0.006; epb4: 0.695 ± 0.037 (median 0.685).
- Reading: (1) epb4 fits train consistently better (train C 0.73 vs 0.66, all 3 seeds), but its
  val C is mixed: one seed much better (0.736), one worse, one slightly better. Without s1 the means
  are equal. Leaning epb4, not proven. (2) EMA does nothing measurable at the end of a cosine
  schedule (EMA − raw within ±0.006): the lr is ~0 there, so the weights barely move anyway.
  (3) The last 10 epochs are flat (val C SD 0.001–0.007), so `--select last` is safe. (4) 40
  epochs cost ~0.013 val C vs the 80-epoch `cosine` (0.687, one seed). (5) Seed spread of the
  current recipe is small (SD 0.006), but epb4's is large (0.037).
- Fix for next submissions: `-t 02:00:00` (gpu-short max) and stagger starts with `--begin` so
  the 27 GB loads don't overlap.

**Final runs:** user submitted `epb4_s0–2` (80 epochs, epb4 + EMA + select last) on `gpu-short`,
staggered by 15 min.

**User question (2026-10-17): optimise AUC instead, because the cohort is enriched?** Answer given:
C and AUC are pairwise ranking measures, so random control subsampling doesn't change them in
expectation (only PPV/calibration/net benefit depend on prevalence). The real risk is
non-random selection of which controls have masks. Changing the loss doesn't address that, and
Cox is already a ranking loss; time-dependent AUC is already reported. → wrote S1b.

## 2026-10-17: S1b mask-selection check + S6 saliency (code, not run on real data yet)

**S1b `lungcancer/cohort/s1b_mask_selection.py`.** Population = S1 just before the mask step. Controls with
vs without a mask: SMD per covariate (clinical / scanner / admin), 5-fold CV AUC of predicting
the mask, IPW weights (clinical + scanner model, trimmed 1–99%) in `data/mask_ipw.csv`.
Facts found while writing it: IDC prsn has no pack-years/BMI. `scr_res0` 4–6 = positive screen
(dictionary). The scan list's old split: 60% of its train controls have masks vs 69% of
val/test → masks were generated in an order. Synthetic check (3,000 pts, mask built to depend
on age + one kernel): flagged exactly those (SMD 0.42, 0.44; tube current 0.10 by chance); admin
AUC 0.49; IPW mean age of kept controls 64.71 vs all controls 64.72 (unweighted 65.91).

**S6 `lungcancer/cnn/s6_saliency.py` + `submit_s6_saliency.sh`.** Occlusion (40 mm cube, 20 mm stride,
median-lung fill so the lung volume is unchanged) + Grad-CAM at features[4] (18×16×16). All
val events + as many random val controls; figures for top/bottom-η events and top-η controls.
Lobe test: TotalSegmentator lobes resampled with S2's transform (box centre from
lungs_index.csv); rim → nearest lobe; cancer lobe from prsn loc* (1,779/2,058 cancers have
exactly one lobe). Enrichment of the cancer lobe vs the same lobe in controls / other-lobe
events (fair reference, since cancers and possibly the model favour upper lobes), split by
dx ≤ 1 y / > 1 y. Refuses `--split test`. Smoke: synthetic CT + lobe masks → real s2
`preprocess` → cache → s6 on CPU: orientation checks 100% pass, η check 6e-8, all outputs and
figures OK. The real orientation check will also confirm the TotalSegmentator label numbering
(10 LUL, 11 LLL, 12 RUL, 13 RML, 14 RLL), which was taken from memory.

**S1b run (user, 2026-10-17 20:38).** Kept controls (with mask) vs dropped (without), all with a
year-0 CT on disk; 16,543 kept (= S1 candidates), 1,047 events, all with masks.
- Clinical and scanner variables are balanced: every |SMD| < 0.05 (age 61.30 vs 61.37, male
  59.5 vs 58.1%, current smoker 47.4 vs 47.3%, positive T0 screen 26.1 vs 26.2%, follow-up 6.44 vs
  6.41 y, manufacturer/kernel/slice thickness/kVp/mA/diagnostic quality all within 0.05).
- Only the administrative variables differ: old split (train 66.9 vs 75.1%, SMD −0.18) and pid
  (SMD −0.12). Predicting "has mask": CV AUC 0.504 clinical, 0.510 scanner, 0.509 both, 0.566 admin.
- IPW weights for controls are 0.95–1.09 (ESS 15,485 of 15,496), so a weighted evaluation would
  change nothing. Not needed.
- Conclusion: on everything measured, the kept controls behave like a random ~63% sample. The
  masks follow the processing order (old split, pid), not patient or scanner traits. So C and
  time-dependent AUC on this cohort should transfer to the full NLST CT-arm population with a
  baseline CT. Absolute risk (6.3% vs ~4% events) still isn't calibrated. Can't rule out selection
  on unmeasured traits (pack-years, emphysema, nodules are not in the IDC prsn table), but scanner
  and screen-result balance make it unlikely.

**Why val C > train C in e40_ema_s1 (user question, 2026-10-17).** The plotted train C uses a fixed
2,000-patient train subset (drawn by the seed). From pred.csv: e40_ema_s1 subset C 0.609 vs
full-train C 0.655 (random 2k subsets 0.656 ± 0.024; this one is ~2 SD low), val 0.672 (within
val's ±0.02). Normal-shuffle runs: full-train C ≈ val C (s0 0.666/0.667, s2 0.676/0.681,
cosine 0.696/0.688) → almost no overfitting. **epb4 does overfit:** e40_epb4_s2 full-train 0.730
vs val 0.683 (events seen ~2×/epoch → memorised). Also: e40_ema_s1 collapsed to C ≈ 0.52 at
epoch 13 and recovered (instability at high lr). Candidates: gradient clipping; full-train C at
the end of s4.

**epb4_s0 (job 4618510, 80 epochs, epb4 + EMA + last; 1:48 wall, completed).** Strong overfitting:
train C (eval, subset) 0.65 → 0.87, full-train C 0.859 vs val 0.660 (selected = last). Val C
flat ~0.665–0.670 from epoch 16. Val loss − null: best −0.20 at epoch 32, +0.025 at epoch 80
(worse than a constant score); val η SD 0.5 → 1.39 (overconfident). Each train event is seen
~2×/epoch, ~160× in 80 epochs → memorised. **Decision (recommended to user):** drop
`--events-per-batch`; keep the `cosine` recipe (val 0.688, full-train 0.696, test 0.648) as the
baseline. Run S6 saliency on `cosine`. Optionally `cosine_s1/s2` for the seed spread.

**epb4_s1/s2 (jobs 4618511/12, completed 1:37).** Overfitting confirmed in all three seeds:
full-train C / val C (last) 0.859/0.660, 0.972/0.696, 0.904/0.665 (cosine 0.696/0.688); val loss −
null at the end +0.03, +0.43, +0.10 (worse than a constant score). Mean val C 0.674 vs cosine
0.688. → `--events-per-batch` dropped; `cosine` stays the baseline.

**S6 saliency on `cosine` (job 4622037, 19.9 min for 313 val patients).** η check 3e-5. Lobe
orientation checks: left_is_left 1.0, upper_is_up 0.987 → TotalSegmentator labels 10–14 =
LUL/LLL/RUL/RML/RLL confirmed.
- **The model looks at the posterior lung bases in everyone.** Occlusion enrichment (share of
  positive saliency / volume share), median over 313 patients: RLL 2.34, LLL 1.55, RML 0.19,
  RUL 0.12, LUL 0.10. Mean maps of events and controls are nearly identical: peak at the
  posterior (dependent) bases / costophrenic recesses just above the diaphragm, right > left.
  Grad-CAM agrees. Per-patient figures: highest-η cancers (all upper-lobe cancers) light up the
  posterior bases, not the tumour lobe.
- **No cancer-lobe localisation:** 141 events with a lobe. Occlusion cancer-lobe enrichment
  median 0.148 vs same lobe in controls 0.124 (p 0.24) / other-lobe events 0.124 (p 0.47); top-lobe
  hit rate 0.24 vs chance 0.21. Grad-CAM 0.97 vs 0.89 (p 0.73), hit rate 0.13 vs 0.21. Diagnosed ≤ 1 y
  (n 33, likely visible at T0): 0.103 vs 0.124 (p 0.10, wrong direction). Nothing points at tumours.
- η vs per-lobe enrichment (Spearman): RLL +0.28, RML −0.41, RUL −0.33: higher-risk patients put
  even more weight on the right base.
- Reading: consistent with η ~ lung volume (ρ 0.65) / low density (−0.45). How far the lungs reach
  into the posterior costophrenic recesses (inspiration depth, hyperinflation) and how dense the
  dependent bases are fit a "large, hyperinflated lungs" score, a smoking/COPD-type risk marker,
  not a nodule detector. Caveat: occlusion measures sensitivity, not mechanism, and median fill
  also changes density in the denser dependent bases.
- Implication for SSL: SSL at the same 2.5 mm whole-lung input may only learn this global signal
  better. Before SSL: a reference Cox model (lung_ml + lung_mean_hu + age) to see what the CNN adds
  beyond lung size/density.

**S5 adjusted for sex, cigsmok, age, lung_ml, lung_mean_hu (user, 2026-10-17).** Test split.
η per val-SD: HR 1.64 [1.41, 1.91] unadjusted → **1.37 [1.15, 1.62], p 0.0004** adjusted (sex +
cigsmok alone: 1.59). log-HR 0.495 → 0.313: ~37% shared with the covariates, ~63% remains. High vs
low tertile 3.59 → 2.33 [1.43, 3.79]. Covariates (context only, Table 2 fallacy): age 1.074/y,
cigsmok 1.47, lung_ml 1.0002/mL (~1.22/L, p 0.04), lung_mean_hu 1.0045/HU (p 0.11). Reading: the CNN
carries risk information beyond lung size and mean density. With the S6 saliency (lung bases),
likely candidates are basal shape/diaphragm position/inspiration depth or the pattern of density;
not tumours. Limits: linear adjustment (nonlinear volume/density effects possible); mean HU is a
crude emphysema proxy (LAA-950 not computed); association, not added discrimination. The
clinical vs clinical + η C comparison is still not built. Files: `runs/cosine/eval/` = this
5-covariate version; `runs/cosine/eval_sex_cigsmok/` = the 2026-10-06 sex+cigsmok version (user copy).

**S5 added value over clinical variables (2026-10-17, `--added-only --out eval_added`, run on the
login node; `runs/cosine/eval_added/`).** New in `s5_evaluate.py`: Cox models fitted on val
(train would overweight η), scored on test; paired bootstrap (1,000×) of test patients for ΔC.
Clinical = age, sex, cigsmok, lung_ml, lung_mean_hu (no NaN in cohort.csv).

| test | C [95% CI] | C after 1 y | AUC 1/2/3/5 y |
|---|---|---|---|
| clinical | 0.654 [0.612, 0.696] | 0.651 | 0.663 / 0.646 / 0.674 / 0.669 |
| η alone | 0.648 [0.608, 0.688] | 0.653 | 0.631 / 0.625 / 0.621 / 0.645 |
| clinical + η | 0.675 [0.636, 0.713] | 0.679 | 0.662 / 0.649 / 0.661 / 0.680 |
| **Δ (clinical+η − clinical)** | **+0.021 [−0.017, +0.058]**, p_boot(Δ≤0) 0.135 | +0.028 | −0.001 / +0.003 / −0.014 / +0.011 |

On val (fit split): η per SD HR 1.82 [1.53, 2.17] in the combined model, LR test p < 1e-4 (optimistic:
val chose the epoch). Reading: η alone ≈ the 5-variable clinical model; adding η gives +0.02 C on test
(consistent with the adjusted HR 1.37), but with 155 test events the CI includes 0, so the
added discrimination is not established on test. A significant HR with a non-significant ΔC is
common (ΔC is an insensitive measure). Target for SSL: clinical + η clearly above 0.654 with a ΔC CI
that excludes 0. Power is limited by 155 test events (detectable ΔC ~0.04). Checks (synthetic, local):
η with information not in the clinical variables → ΔC +0.035 [0.020, 0.050]; η built from the clinical
variables only → ΔC −0.003 [−0.006, +0.001], p 0.93. Also new: `--out` (no overwrite of eval/),
`--added-only`, `--clinical`, `--fit-split`.

## 2026-10-18: self-supervised pretraining, branch `ssl-dino`

New branch `ssl-dino` from `cnn3d-lungs-cox` (cd6940c). Plan: PLAN.md "Next: self-supervised
pretraining".

**CT-FM rejected as the main model: it was pretrained on NLST.** Pai et al., arXiv 2501.09001,
Suppl. Table S5: `nlst` = 128,037 of ~148,000 pretraining scans ("a majority of the dataset is
comprised of the NLST cohort"). The IDC selection query (Suppl. S1) filters only on CT, slice
thickness 1–5 mm, > 50 slices, no localiser; no collection is excluded. So CT-FM has seen our test
scans (no labels, but not unseen images).

**DINOv2-3D-Med (pinned `77bde4d`, 2026-08-04), read in full.** No released weights; README:
"has not been extensively benchmarked"; eight `configs/experiments/` files deal with collapse
(lower lr, faster centring, smaller head), so collapse happened to the authors too. Defaults:
PRIMUS-M (EVA ViT, 864-dim, depth 16, 12 heads, patch 8³, RoPE + learned abs. position embedding),
96³ global / 24³ local views, 4 local views, 4 GPUs × batch 5 × accumulation 6, 150 epochs of
250 steps, fp16, W&B logging, 1 mm isotropic NIfTI via MONAI. The backbone takes any input size
(abs. position embedding resampled, RoPE built per D/H/W), so a crop-trained model can embed the
whole 144×128×128 lung. `configs/predict.yaml` is stale (refers to modules that no longer exist);
`scripts/eval/extract_features_radchestct.py` (CLS token from the student backbone, whole volume
resized to 160³) is the usable template for D4. Requires Python ≥ 3.11 → separate venv.

**Decided (user):** train DINOv2-3D-Med ourselves on the 2.5 mm S2 cache, no test patients in
pretraining. Why 2.5 mm: the ViT does not know the spacing, only consistency matters; at 2.5 mm
the whole lung fits one pass, so there is one embedding per patient and no crop pooling. Cost: 4–6
mm nodules are ~2 voxels, the same view as `cosine` (which S6 showed learns lung size/inflation).

**Cluster checks (2026-10-18).** No Python ≥ 3.11 or `uv` on GenomeDK (python3 3.9.25).
`{pid}_yr1/yr2` CT + TotalSegmentator folders exist (pid 100002). `gpu-h200`: 2 nodes × 4 H200,
AllowAccounts=ALL, max 7 days. No W&B account → CSV logging.

**D0 setup ✅ (2026-10-19).** `slurm/setup_dino_env.sh`: system python3 has no pip → uv 0.8.22
release binary (sha256-checked) into `~/.local/bin`; repo cloned at `77bde4d` into `ext/`
(gitignored); `uv sync --frozen` → `env/.venv-dino` (Python 3.11.13, torch 2.7.1+cu126, 4.9 GB;
uv Python 41 MB under `env/uv-python`). Repo unit tests: 24/25 pass; `test_project_import_failure_is_actionable`
fails because `scripts/run.py` does not wrap the import error the test expects (upstream test ahead
of code; cosmetic). CPU check: PRIMUS-M (864-dim, depth 16, patch 8³) = 146.4 M parameters; a 96³
crop → 1,729 tokens, the whole 144×128×128 S2 lung → 4,609 tokens, so the whole-lung embedding
works as planned. 146 M parameters for 14–35k scans is large → compare a smaller ViT in D2.
Note: the cluster tree is a shared group folder (owner dimitarnizamov), not a git checkout;
files are copied with scp.

**Later screening rounds (2026-10-19)**, cohort pids, CT / CT + seg.nii.gz: train yr1 10,410 / 8,687,
yr2 10,015 / 8,613; val yr1 2,230 / 1,819, yr2 2,156 / 1,840; test yr1 2,253 / 1,877, yr2 2,187 / 1,894.
Train + val pool: 13,893 → 34,852 scans with masks.

## 2026-10-19: D1 data + S8 launcher (code, CPU-checked)

**S7** (`lungcancer/cohort/s7_ssl_cache.py`): `s2_preprocess.preprocess(pid, rnd="yr0")` gained a round argument
(default unchanged; 100002/100004 yr0 re-run = bit-identical to the S2 cache). Smoke: 4 yr1/yr2
scans ok, 1.4–1.9 s/scan. `--list` on the cluster: 20,959 scans (train yr1 8,687, yr2 8,613; val
1,819 / 1,840). Merge applies the S3 image QC and writes `data/ssl_scans.csv` (yr0 rows from
cohort.csv), asserting no test pid.

**D1 views** (`lungcancer/dino/dino_data.py`). The repo's RandomResizedCrop3D crops side = scale × input side,
then resizes; its default (96³ input, global scale 0.5–1.0) would upsample to 1.25–2.5 mm. We crop
a random 128³ cube and use global 0.6–1.0 → 96³ (2.0–3.3 mm), local 0.15–0.30 → 24³ (2.0–4.0 mm).
Lung voxels are ~20% of the 144×128×128 grid (the mediastinum is 0), so views < 30% lung are
redrawn. QC on 64 yr0 scans: 195/384 views redrawn; final lung fraction median 0.42 (global) / 0.63
(local), none < 0.3; 1.22 s CPU per scan (6 views) → 12 data workers ≈ 10 scans/s. The figure looks
right (both lungs in global views, pleura/vessels in local views); Gaussian smoothing blurs some
views noticeably (repo default, kept).

**Repo quirks found by CPU runs of the full config** (tiny ViT, login node):
- `run.py` applies overrides after `parse()`, so `%`-macro copies ignore them: `hidden_size=192`
  left the backbone at 864-dim; `trainer#log_every_n_steps=4` left the callbacks at 50. S8 updates
  before parsing (verified: 1.4 M-parameter backbone, callbacks fire at step 4).
- `run.py` cannot resume → S8 resumes from `ckpt/last.ckpt` (verified) and refuses a relaunch whose
  config files/overrides differ from `launch.json` (verified).
- Warm-up is 10 epochs of the run (`configure_optimizers`), so `max_epochs` ≥ 11.
- Collapse callbacks only log to W&B → `lungcancer/dino/dino_callbacks.py` subclasses log to the CSVLogger
  (verified: effective_rank, teacher_entropy(_normalized), gram offdiag mean/std, Gram PNGs).
- 3D RoPE: `embed_dim / num_heads` must be divisible by 6 (864/12 = 72 ok; 384/6 not; 384/4 ok).
- LearningRateMonitor writes one column per parameter group (layer decay) → wide metrics.csv.

**D2 jobs to submit (user)**, both throwaway (2 h limit, yr0-only scans until the S7 merge; do not
resume them after the merge, the scan list is not part of launch.json):
    sbatch slurm/submit_s8_dino_pretrain.sh --run-name d2_m trainer#max_epochs=100
    sbatch slurm/submit_s8_dino_pretrain.sh --run-name d2_s trainer#max_epochs=100 \
        hidden_size=384 lightning_module#backbone#eva_depth=12 lightning_module#backbone#eva_numheads=4 \
        data_module#batch_size=8
Read: `grep throughput logs/s8_*.out` (sec_per_batch, data_wait_frac, gpu_peak_gb), `jobinfo`
(GPU utilisation), `runs/dino/d2_*/metrics.csv` (losses, effective rank, entropy, Gram).

## 2026-10-19: S7 run + D2 results

**S7** (job 5098861, 40 × 8–12 min) + merge: 20,938/20,959 yr1/yr2 scans ok (21 `empty lung
mask`). Image QC: 98 lung z < 200 mm, 56 lung < 1,500 mL, 15 clipped > 2%. `data/ssl_scans.csv`:
34,719 scans of 13,893 pids (train yr0/yr1/yr2 11,442 / 8,634 / 8,563; val 2,451 / 1,799 / 1,830).
`rounds_u8.npy` 49.4 GB apparent. Median 0.97 s/scan.

**D2** (jobs 5098862 `d2_m`, 5098863 `d2_s`; gpu-short L40S 46 GB; both started before the merge,
so yr0 only; both hit the 2 h limit at epoch 40 of 100 = 1,667 optimiser steps, as planned;
checkpoints at epochs 9/19/29/39 kept in `runs/dino/d2_*/ckpt/`).

| | d2_m PRIMUS-M | d2_s 384-dim, depth 12, 4 heads |
|---|---|---|
| parameters | 146.4 M | 22.4 M |
| batch × accumulation | 4 × 6 | 8 × 6 |
| s / batch | 0.57 | 0.63 |
| scans / h | ~25k | ~45k |
| data wait | 3% (GPU-bound) | 25% (CPU-bound) |
| GPU peak | 33.7 GB | 36.8 GB |

Collapse monitors (every 150 steps; each computed on ONE batch: 8 (m) / 16 (s) global CLS tokens):
- DINO-head output (`student_cls_token`) Gram off-diagonal 0.97–0.99 whenever measured on it:
  nearly the same output for every scan. The callback then falls back to the backbone CLS (off-diag
  0.1–0.5, std 0.2–0.4), so the logged Gram numbers alternate between the two.
- Effective rank (on the head output): d2_m 5.7 → 1.5–2.6 (max 8); d2_s 12.1 → 1.4–3.4 (max 16).
- Teacher entropy (normalised) 0.87 → 0.2 (m) / 0.15 (s) by step 1,500–1,650.
- Losses fall (total 21.6 → ~7–10) but noisily; with a peaked teacher a falling DINO loss is
  not evidence of learning.
Reading: signs of (partial) collapse of the DINO head; the backbone CLS is not constant. Plausible
cause: lungs at 2.5 mm, centred and masked, look much alike across patients, so cross-view
matching is easy to satisfy with little information. The authors' `configs/experiments/` collapse
recipes (lower lr, faster centring, smaller head, tighter clipping) exist for this. The monitors
are too noisy (8–16 samples) to settle it. Decisive test: features of the d2 checkpoints vs a
random-init backbone in a Cox probe (D4 + D5), before spending days on D3.

## 2026-10-19: D4 features + D5 probe (code)

**S9** (`lungcancer/dino/s9_dino_features.py`): checkpoints store the teacher as `model.teacher_backbone.*`
(294 tensors); the backbone is rebuilt from the run's `launch.json` and loaded strict. Whole yr0
volume (144×128×128 → 18×16×16 tokens), bf16, [CLS, mean patch] → 2 × embed_dim per patient, cohort
order, all splits (no labels). One pass over the data serves all requested checkpoints. CPU smoke
(d2_s, 8 patients): random-init features nearly identical across patients (mean pairwise
correlation 0.989), epoch-39 features much less so (0.675) -- the backbone is not constant.

**S10** (`lungcancer/dino/s10_dino_probe.py`): elastic-net Cox (sksurv Coxnet, l1_ratio 0.5, 50 alphas down to
1% of alpha_max) on train, penalty by val C, eta for all patients → `runs/probe_*/pred.csv`.
Synthetic check (val): plain Cox on age + lung_ml 0.611 (age alone 0.585, lung_ml 0.593); the
same 2 columns + 0.5 SD noise among 126 noise columns → probe 0.581 (2 non-zero); ridge Cox on all
128 columns 0.555; 128 noise columns → 0.511. The noise columns cost ~0.03 C at 724 train events,
so absolute probe C is conservative; comparisons (checkpoint vs random) are like for like.

**D4 jobs to submit (user)** -- d2_m split in two (146 M params, one forward per checkpoint):
    sbatch slurm/submit_s9_dino_features.sh --run d2_s --ckpts random "dino_epoch=009" "dino_epoch=019" "dino_epoch=029" "dino_epoch=039"
    sbatch slurm/submit_s9_dino_features.sh --run d2_m --ckpts random "dino_epoch=009" "dino_epoch=019"
    sbatch --begin=now+10minutes slurm/submit_s9_dino_features.sh --run d2_m --ckpts "dino_epoch=029" "dino_epoch=039"

## 2026-10-20: D4/D5 on the d2 checkpoints -- not yet better than random weights

**S9** jobs 5120546 (d2_s, 5 ckpts, 17 min), 5120547/8 (d2_m, 3 + 2 ckpts, 34 / 28 min): 16,345
patients each, no constant dims. Median per-feature SD: random 0.088 (s) / 0.089 (m) vs trained
0.19–0.22 (s) / 0.28–0.36 (m).

**S10 probes** (val C; val 2,451 pts / 155 events; penalty chosen on val, so all slightly optimistic,
equally for every row):

| features | random | ep 9 | ep 19 | ep 29 | ep 39 |
|---|---|---|---|---|---|
| d2_s (768 dims) | 0.636 (24 nz) | 0.640 (137) | 0.648 (15) | 0.648 (16) | 0.658 (8) |
| d2_m (1,728 dims) | 0.649 (30) | 0.636 (63) | 0.616 (14) | 0.633 (21) | 0.645 (95) |

Val references (Cox on train, same split): age 0.585, lung_ml 0.593, clinical 5 (age, sex,
cigsmok, lung_ml, lung_mean_hu) 0.636; `cosine` (supervised CNN) 0.688.

Paired bootstrap over val patients (1,000×): d2_s ep39 − random +0.022 [−0.008, +0.056];
d2_m ep39 − random −0.004 [−0.037, +0.028]; d2_s ep39 − cosine −0.030 [−0.067, +0.004].
Spearman of probe η with lung_ml / lung_mean_hu / age (val): s random +0.52 / −0.49 / +0.10;
s ep39 +0.48 / −0.38 / +0.07; m random +0.53 / −0.47 / +0.14; m ep39 +0.32 / −0.31 / +0.16;
cosine +0.18 / −0.17 / +0.23.

Reading: random-weight features already reach the clinical level because they encode lung
size/density (global statistics of the masked volume survive any random projection). After 40
short epochs (yr0 only), the small model trends upward but is not significantly above random; the
big model shows no gain, consistent with the D2 collapse monitors. Trained features lean less on
lung size (m: ρ 0.53 → 0.32) without being more predictive. Neither reaches cosine.
Proposed next (not started): small model, full 100 epochs on all 34,719 scans, default recipe vs
the repo's anti-collapse recipe (exp07: base_lr 0.002, center_momentum 0.9, gradient_clip_val 1.0,
projection_dim 16384), ~5 h each; same S9/S10 against random. If neither beats random, change the
input (finer-scale crops) rather than the recipe.

## 2026-10-20: run folders regrouped; small-model runs at the authors' length prepared

**Regrouped (user request; only plamenmichev's folders moved; `runs/baseline`, `runs/cosine` are
dimitarnizamov's and are referenced everywhere, so they stay):**
`runs/{e40_ema_s*, e40_epb4_s*, epb4_s*}` → `runs/cosine_improved_trial/`;
`runs/dino/d2_s`, `d2_m` → `runs/dino/trial_2h/small`, `big`; `data/features/d2_*` →
`data/features/trial_2h/{small,big}`; `runs/probe_d2_{s,m}_{ckpt}_both` →
`runs/dino_probe/trial_2h/{small,big}/{ckpt}_both`. The `run` field in the moved probe and feature
JSONs was rewritten (old name kept as `run_old`). `s10 --summary` reproduces the 2026-10-20 table.
S10's default output is now `runs/dino_probe/{run}/{ckpt}_{use}`. The d2 runs' launch.json still
says run_name d2_*, so they cannot be resumed (not needed).

**Order (user, 2026-10-20):** the authors' recipe first (small model), then the big model with the
winning recipe. `trial_2h/big` already was the authors' default recipe, but with 24 instead of 120
scans per optimiser step (1 vs 4 GPUs) and 40 short epochs (40k samples) instead of 750k. The two
runs below match the authors' batch and length on one GPU; `stable` adds their exp07 anti-collapse
settings. Dry-run (`--print-config`) confirms every override: max_epochs 150,
limit_train_batches 625, accumulation 15, batch 8, 20 workers, 384-dim / 12 layers / 4 heads,
default base_lr 0.004 / centre momentum 0.99 / clip 3.0 / projection 65,536 vs stable 0.002 / 0.9 /
1.0 / 16,384. lr = base_lr × √(120/1024). GPU nodes have 128 CPUs (gpu: 7 L40S, gpu-h200: 2 × 4
H200), so -c 24 / 20 workers per job (d2_s waited 25% on 12 workers). Commands: docs/pipeline.md §8.

## 2026-10-20: small_150ep after ~2.7 h (default) / ~3.6 h (stable) -- both unhealthy

Jobs 5203077 (`default`, at step 1,350 ≈ epoch 32) and 5203078 (`stable`, step 2,000 ≈ epoch 48),
both on gpu-h200 (H200), 22.4 M backbone, 34,719 scans. 41.7 optimiser steps per epoch.

**GPU utilisation 47% / 40%** (jobinfo): data-bound, data_wait_frac 0.33–0.59 with 20 workers
(the H200 is ~2× faster than the L40S the 25% wait was measured on). Below GenomeDK's 75% rule;
not cancelled yet. GPU peak 36.3 GB (default) / 17.3 GB (stable: 16k head).

Collapse monitors (each on one batch of 16 global CLS tokens; losses = median over 100 steps):
- `default` collapsed harder than the 2 h trial: effective rank of the head output 13.9 → 1.0–1.4
  (of 16), Gram off-diagonal 0.95–1.00, KoLeo loss turned positive and rising (−0.24 → +2.7:
  embeddings crowding together); DINO loss back up to 10–12.7 ≈ ln(65,536) = 11.09 (no
  information); iBOT stuck at 9–12.
- `stable`: a different failure. DINO loss constant at 9.69 = ln(16,384) from step ~250 on, and
  teacher entropy exactly 1.000 (uniform): the teacher gives every scan the same flat
  distribution, so the DINO (CLS) term carries no signal (over-centring: centre momentum 0.9).
  iBOT (masked patch prediction) keeps falling 9.6 → 2.8, KoLeo stable at −0.55, effective rank
  14.7/16, last backbone Gram (fallback) 0.02 ± 0.07: the patch-level objective is learning and the
  backbone CLS tokens differ between scans.
Checkpoints so far: default epochs 9/19/29, stable 9/19/29/39.

**`default` cancelled by the user (job 5203077, ~epoch 32). S9 on `stable` (job 5222074):**
checkpoints 9/19/29/39 + random. S10 val C: random 0.636; epochs 9 / 19 / 29 / 39 → 0.658 / 0.648 /
0.650 / 0.658 (84–151 non-zero; train C 0.67–0.70). Flat from epoch 9: no gain from further
training. Paired bootstrap (val, 1,000×): ep39 − random +0.022 [−0.011, +0.058] (same for ep9);
ep39 − trial_2h/small ep39 −0.000 [−0.034, +0.034]; ep39 − cosine −0.030 [−0.059, −0.001].
Spearman with lung_ml / lung_mean_hu / age / cosine η: random +0.52 / −0.49 / +0.10 / +0.54;
stable ep39 +0.25 / −0.19 / +0.16 / +0.74; trial small ep39 +0.48 / −0.38 / +0.07 / +0.54.
Reading: the stable features (driven by iBOT, the DINO term was inert) depend less on lung size
and agree more with the supervised CNN's risk score (ρ 0.74), but their linear probe is no
better than the 2 h trial's, not clearly above random weights, and significantly below cosine.
Longer training does not help (flat from epoch 9). The authors' recipe on this input does not
give a better linear probe.

## 2026-10-20: thymus hypothesis, step 0 (S11) written

User idea: test the "SSL learns anatomy" hypothesis on the thymus, following AIM-Harvard's
thymus_health_deeplearning_system. Their system is SwAV (ResNet-50, 50×50×75 mm patches at 1 mm
around the segmented thymic-bed centroid, HU [−1024, 3072]) + a classifier fine-tuned on expert
involution grades, not DINO and not label-free. Their segmenter (MONAI bundle, MONAI 1.1 / torch
1.12, 96³ patches) is public, the SSL weights are not. From E5 (thymus-heart-aging): published TH
HR 0.85/SD unadjusted, 0.91 [0.85, 0.97] age/sex/smoking-adjusted, all of it non-adenocarcinoma →
an expected lung-cancer ΔC of ~0.01, under our val/test ΔC CI half-width (~0.04). So the bar is
changed (PLAN).

**S11** (`lungcancer/clinical/s11_thymus_score.py`): the published score (`THYMUS_SCORE_CSV`, already on the
cluster at `discovery_pipeline/NLST_thymic_health_scores_published.csv`) joined to cohort.csv;
train + val only. Coverage, Spearman with clinical + η, val C / paired ΔC (Cox on train; η models
on val), HR/SD (train + val; val with η + LR test), adeno vs non-adeno, all-cause death (if prsn
has death_days / fup_days). Synthetic smoke test (scratch venv, real cohort + cosine pred, fake
score with a planted effect, 95% coverage): all tables produced, 3.5 s.

**S11 run (login node, ~1.5 min):** the public prsn has no death columns at all (only candx_days /
canc_free_days), so all-cause/CVD death cannot be tested without the CDAS release.
Coverage: 13,482/13,893 train + val (97%) have a score; the 411 without have fewer events (3.6% vs
6.4%), more women, smaller lungs.
Spearman with the score: male −0.27, age −0.19, lung_ml −0.15, cigsmok +0.06 (current smokers are
younger), lung_mean_hu +0.05, cosine η −0.12 (val).

| val (2,394 / 154 events) | C [95% CI] |
|---|---|
| age | 0.585 [0.540, 0.625] |
| clinical 5 | 0.637 [0.594, 0.679] |
| thymus alone | 0.548 [0.500, 0.593] |
| clinical + thymus | 0.641 → ΔC +0.004 [−0.006, +0.013] |
| η (cosine) | 0.689 [0.644, 0.733] |
| clinical + η (fit on val) | 0.703 |
| clinical + η + thymus | 0.703 → ΔC −0.000 [−0.003, +0.002], LR p 0.57 |

HR/SD (train + val, 864 events): unadjusted 0.843 [0.788, 0.902]; + age 0.910 [0.849, 0.975];
+ age/sex/smoking 0.893 [0.832, 0.958]; + clinical 5 0.878 [0.817, 0.943], p < 0.001. Val only:
+ clinical 0.877 [0.738, 1.042]; + clinical + η 0.951 [0.800, 1.130]. Cause-specific (age/sex/
smoking): adeno 0.950 [0.857, 1.053] (403 events), non-adeno 0.853 [0.772, 0.942] (449), as in E5.
Reading: the published thymus score is a real, independent, non-adenocarcinoma risk factor (HR/SD
~0.88), but it does not measurably raise C, and adds nothing to clinical + the lung CNN. The
pre-run estimates (C alone 0.53–0.56, ΔC +0.005–0.01) held. A thymus SSL model, at best equal to
this score, cannot improve lung-cancer discrimination here.

## 2026-10-26: D6 fine-tuning (S12) written

**Question.** Does the DINO pretraining help when the whole ViT is trained with the Cox loss
(S4-style), not just a linear probe on frozen features? Same ViT twice: from the `stable`
epoch-39 teacher vs from random weights; `cosine` as reference. Design: `docs/pipeline.md` §10.
User decisions: epoch 39, 30 epochs, scratch without layer decay.

**Facts found.**
- `stable` stopped after epoch 69 (checkpoints 9–69 + last; no job running).
- Teacher backbone parameters: `cls_token`, `down_projection` (= patch embedding), `vit.pos_embed`
  (1,729 × 384), 12 × `vit.blocks.N.*` (incl. `gamma_1/2` layer scale), `vit.norm`, plus the
  unused `up_projection` decoder (10 tensors); `mask_token`, `vit.rope.periods` are buffers.
- The repo's layer decay matches `patch_embed`, but Primus calls it `down_projection`, so in
  pretraining the patch embedding got the full lr (cosmetic for us; S12 has its own groups).
- `Eva.set_grad_checkpointing()` is broken (reentrant checkpoint rejects `rope=`); S12 patches
  each block with the non-reentrant checkpoint.
- `env/.venv-dino` has no scikit-survival → `harrell_c_np` in S12.
- Speed estimate from S9 (`stable`, 5 checkpoints × 16,345 patients in 953 s ≈ 86 forward/s on
  L40S): training ~25–30 patients/s → ~7–8 min/epoch, 30 epochs ≈ 4 h (L40S), ~2–2.5 h (H200).

**Checks (cluster login node, CPU).**
- Optimiser: 28 groups (12 blocks × wd/no-wd, embeddings, final norm, head); only
  `up_projection` untrained; peak lr head 1e-3, top block 7.5e-5, first block 3.2e-6. Scratch
  flags give 2 groups, all at 1e-3.
- A full-size CPU smoke test is impossible on the login node: killed at 16.7 GB RSS (whole-lung
  attention on CPU) even with checkpointing. `--smoke` therefore uses a central 64³ crop: 16-patient
  cohort, 2 epochs, 70 s, 3.2 GB; history, model.pt, pred.csv (all splits, S4 format), curves.png
  written; overwrite guard works; also ran with `--ckpt random`.
- `harrell_c_np` = sksurv `concordance_index_censored` to 8 decimals on 5 synthetic sets with tied
  times and scores (n 3,000), and on `cosine` val (0.68839 both).

**Next (user):** timing job (`gpu-short`, 2 epochs: GPU memory at batch 32, s/epoch; add
`--grad-checkpoint` if it runs out of memory), then `finetune/dino_ep39` and `finetune/scratch`
(30 epochs), then S5 on both. Commands: `docs/pipeline.md` §10.

**Timing job 6287322 (gpu-short L40S): out of GPU memory** in the first training forward pass at
batch 32 without checkpointing (39.6 GB allocated of 44.4 GB). Train + val load took 697 s (alone on
the node). → Gradient checkpointing is now the default (`--no-grad-checkpoint` to disable); with it
only each block's input is kept (~0.23 GB per block at batch 32), estimated < 10 GB. Rerun the
timing job.

## 2026-10-26: shared folder overwritten → own folder `plamen_pipeline`

At 11:48:48 the shared cluster folder `/faststorage/project/aura_thymus/student_pipeline` was
replaced by another user's pipeline (dimitarnizamov, by mistake, confirmed): different `src/`,
PLAN/PROGRESS/docs, `configs/` and `data/features/` removed. Survived: `data/cache/` (lungs_u8 +
rounds_u8 + indexes), `data/cohort.csv` (md5 = local), `data/external/`, `env/.venv{,-dino}`,
`ext/`, all `runs/` (incl. `runs/dino` checkpoints), `logs/`.

**New folder `/faststorage/project/aura_thymus/plamen_pipeline`** (owner plamenmichev):
code/configs/docs/figs/PLAN/PROGRESS/small CSVs copied from this local mirror (local code was
md5-identical to the cluster before the overwrite); symlinks to the large shared items:
`data/cache`, `data/external`, `env`, `ext`, `runs/{baseline,cosine,cosine_improved_trial,dino,
dino_probe,thymus_score}` → `student_pipeline/...`. New runs (`runs/finetune/`) and `logs/` are
real folders here. All submit scripts, `setup_dino_env.sh` and `configs/dino/nlst_2p5mm.yaml`
now point to `plamen_pipeline`. `s9_dino_features.build_backbone` reads the pretraining config
files under this project (`local_config`): `launch.json` stores absolute `student_pipeline/`
paths.

**Recovered:** `data/ssl_scans.csv` rebuilt from `rounds_index.csv` + cohort with S7's QC and
`ssl_cohort` (no 49 GB re-merge): 34,719 scans / 13,893 pids, every split × round count equal to
2026-10-19. **Not recovered (not needed now):** `data/features/` (S9 features of trial_2h and
`stable`); the probe results built from them are intact in `runs/dino_probe/`; S9 regenerates
them (17–34 min GPU per run) if a probe must be rerun.

S12 CPU smoke from the new folder ✅ (identical numbers to the first smoke, checkpointing on).
**Next (user):** the timing job again, from `plamen_pipeline`.

## 2026-10-26: D6 `finetune/dino_ep39` result (S12 + S5)

Job 6297655 (L40S): train + val load 2,804 s (BeeGFS contention; 535–710 s on other runs),
30 epochs × ~12.5 min, 8.16 GB GPU. Val C rises over epochs 1–11, then flat: 0.6905 last
(selected, `--select last`), best 0.6958 at epoch 19; val loss 7.464 (cosine 7.476, null 7.718);
train C 0.707 → no overfitting. Median pre-clip grad norm 12–16 with `clip 1.0` the whole run →
every step clipped (effective lr below the configured one).

S5 on test (155 events; Cox models fitted on val):

| | cosine (CNN) | **finetune/dino_ep39** |
|---|---|---|
| η alone | 0.648 [0.604, 0.689] | 0.654 [0.608, 0.696] |
| clinical | 0.654 | 0.654 |
| clinical + η | 0.675 | 0.681 [0.642, 0.721] |
| ΔC (clinical+η − clinical) | +0.021 [−0.017, +0.058], p 0.135 | +0.027 [−0.009, +0.063], p 0.083 |
| ΔC after 1 y | +0.028 | +0.036 |
| HR per SD, adjusted sex+cigsmok | — | 1.69 [1.44, 1.99]; high vs low tertile 3.44 |

Reading: the fine-tuned ViT ≈ the CNN (every number slightly better, none significantly; the
model difference itself was not tested). Fine-tuning > frozen probe (val 0.691 vs 0.658). With
η in the model, age's HR drops 1.060 → 1.029: η absorbs much of age. Flat AUC 1–5 y and
C after 1 y ≥ overall → a general lung-risk score, not a detector of visible cancers.

**Goal clarified (user, 2026-10-26):** the model should predict from general lung features and
must NOT become a nodule/cancer detector, so higher resolution / nodule crops are out. Success =
added value over clinical (ΔC CI > 0), especially after 1–2 y. Ideas raised, not built: clinical
covariates inside the training Cox model (image learns only the residual); all-cause death as an
auxiliary outcome (more events); longer DINO; censoring cancers diagnosed in year 1.

## 2026-10-27: D6 `finetune/scratch` (same ViT, random weights, no layer decay, lr 1e-3)

Job 6297656 done (7 h 17 min). It never learned: train C stayed ~0.52–0.53 (dino_ep39 rose to
0.71), val C peaked 0.615 at epoch 3, then 0.57–0.59 (last 0.583; dino_ep39 0.690). η sd ~0.03
(dino_ep39 0.75), so the score is nearly constant. Grad norm spiked to 100–200 in epochs 8–16 (lr
near its peak). Probably partly too high an lr for a ViT from scratch, but with 724 events a
random ViT is not expected to work anyway. Conclusion: the DINO weights are what make the ViT
usable (+0.11 val C); fine-tuning only matches the CNN.

S5 (test): η C 0.571 [0.524, 0.614], below age alone (0.630); C after 1 y 0.568; clinical + η
0.653 vs clinical 0.654 → ΔC −0.001 [−0.016, +0.013], p 0.548. With clinical in the model η
flips to HR 0.34 per SD while `lung_ml` grows (1.0002 → 1.0010 per ml): the scratch η is mostly
a lung-size proxy. Adjusted for sex and smoking only, HR 1.37 per SD, high vs low tertile 1.73. Results
table in `docs/pipeline.md` §10.

## 2026-10-27: clinical covariates in the training loss (branch `cnn-clinical-cox`)

**Why.** `cosine`'s η partly re-learns age and lung size/density (age HR 1.060 → 1.029 with η in
the model; S6: a lung size/inflation score). Goal (2026-10-26): general lung features with added
value over clinical. So the clinical covariates go into the training Cox model and the CNN is
rewarded only for the residual. Design: `docs/pipeline.md` §11.

**Built.** `s4_train.py --clinical age,sex,cigsmok,lung_ml,lung_mean_hu --clinical-mode
{offset,joint}`, `model.ClinicalCox` (η = η_img + zᵀβ, z standardised on train, β started at a
train-fit clinical Cox; offset = β fixed, joint = β trained, no weight decay, z @ β in fp32
outside autocast). Selection on val C of η_total; history adds `val_c_img`, `val_c_clin`,
`val_loss_clin`, `val_img_sd`. `pred.csv` `eta` = image part (S5 unchanged), plus `eta_clin`,
`eta_total`; `clinical.json`. S4 now stops if the cache is not 144×128×128 (guards against the
other pipeline's new 1.4 mm cache `lungs_1p4mm_u8.npy`; we use the 2.5 mm `lungs_u8.npy`,
untouched since 2026-10-05). Runs go to `runs/clinical_cox/{offset,joint}` in `plamen_pipeline`.

**Facts.** No missing age/sex/cigsmok/lung_ml/lung_mean_hu in `cohort.csv` (M 9,748 / F 6,597).

**CPU smoke (cluster login node, 48-patient cohort: 16 per split, 6 events each, full-size
volumes, 3 epochs, ~12 min per run).** plain, offset and joint (+ EMA 0.99) all ran end to end.
Offset: β_selected = β_start (to fp32 precision), `val_c_clin` / `val_loss_clin` constant across
epochs, `eta_total = eta + eta_clin` in `pred.csv`. Joint: `val_loss_clin` changes between epochs
(4.6562 → 4.6572), so β trains. Not checked (SSH session expired): `pred.csv` of a plain run vs
the `ssl-dino` S4 (code path without `--clinical` is unchanged by reading).

**Next (user):** copy the code to `plamen_pipeline`, then `clinical_cox/offset` and
`clinical_cox/joint` (§11), then S5 on both.

## 2026-10-28: `clinical_cox/offset` and `clinical_cox/joint` results (S4 + S5)

Jobs 6581674 (offset, 2 h 20 min incl. 784 s load) and 6581644 (joint, 1 h 44 min, 337 s load);
the first offset job 6581643 failed because the cluster still had the old `s4_train.py`
(the copy had not arrived). ~64 s/epoch on an L40S.

**Training.** Clinical-only Cox on train (per SD): age 0.469, male −0.231, cigsmok 0.217, lung_ml
0.364, lung_mean_hu 0.118; clinical-only val C 0.636. The image part stays near 0 for ~20 epochs
(val SD < 0.05), then grows to ~0.45. Val C (total) rises to the end: offset best 0.699 (ep 72),
joint 0.712 (ep 68). Image part alone, val C: offset 0.668, joint 0.682 (`cosine` 0.688). Train C
0.70–0.72 → no overfitting. Joint β moved little (age 0.469 → 0.420, lung_mean_hu 0.118 → 0.089).

**S5, test (155 events; Cox models fitted on val):**

| | cosine | dino_ep39 | **offset** | **joint** |
|---|---|---|---|---|
| η alone | 0.648 | 0.654 | 0.612 [0.570, 0.654] | 0.625 [0.582, 0.668] |
| clinical | 0.654 | 0.654 | 0.654 | 0.654 |
| clinical + η | 0.675 | 0.681 | 0.677 [0.638, 0.717] | **0.689** [0.651, 0.726] |
| ΔC | +0.021 [−0.017, +0.058], p 0.135 | +0.027 [−0.009, +0.063], p 0.083 | +0.023 [−0.012, +0.055], p 0.093 | **+0.035 [−0.002, +0.075], p 0.033** |
| ΔC after 1 y | +0.028 | +0.036 | +0.023 | +0.034 |
| ΔAUC 1/2/3/5 y | −0.014 to +0.011 | | +0.022/+0.016/+0.007/+0.009 | +0.037/+0.041/+0.019/+0.021 |
| HR/SD (val fit, + clinical) | | | 1.70 [1.50, 1.93] | 1.82 [1.58, 2.10] |
| HR/SD test, adj. sex + smoking | | 1.69 | 1.46 [1.28, 1.66] | 1.50 [1.30, 1.74] |

Spearman ρ of η (val) with age / male / cigsmok / lung_ml / lung_mean_hu: cosine 0.23 / −0.05 /
0.18 / 0.18 / −0.17; offset 0.19 / −0.14 / 0.03 / −0.10 / −0.06; joint 0.16 / −0.03 / 0.03 /
−0.10 / 0.05. As intended, η no longer tracks smoking, lung size or density; some age signal
remains (age HR in the val Cox still drops 1.060 → 1.03 with η).

**Reading.** Joint gives the largest added value so far (ΔC +0.035, AUC gains at every horizon,
bootstrap p 0.033), with the CI lower bound just below 0 (−0.002). Offset ≈ `cosine`. η alone is
weaker on test than on val (0.61–0.62 vs 0.67–0.68; `cosine` 0.648 vs 0.688): the image part is
a residual score, worth reading only together with clinical. Caveats: one seed per variant; the
best-val-C epoch was selected (as `cosine`); differences between models were not tested (paired
CIs overlap widely).

## 2026-10-28: joint seeds 1–2 + 3-seed ensemble

Jobs 6667200/1 (`clinical_cox/joint_s1`, `joint_s2`), 5 h 05 min each instead of ~1.7 h: they started
together on gn-1002 (load 1,587 s each) and epochs 1–24 took 7–18 min (normal ~64 s). Normal speed
from epoch 25, at the same time (18:15) that dimitarnizamov's `s4_train` (6659734, 160 GB RAM,
probably the 1.4 mm cache) on that node was cancelled → contention for host memory/IO on the node
(inferred from timing). GPU memory unchanged (6.87 GB).

Best epoch 74 in both. Val C total / image part: s1 0.697 / 0.658, s2 0.736 / 0.709 (s0 0.712 /
0.679). η's ρ with cigsmok / lung_ml / lung_mean_hu ≤ 0.11 in every seed, with age 0.16–0.19.
Val η correlation between seeds: s0–s1 0.88, s0–s2 0.69, s1–s2 0.71.

**S5 added value, test (155 events):**

| | η alone | clinical + η | ΔC [95% CI] | p_boot | ΔC after 1 y | ΔAUC 1/2/3/5 y |
|---|---|---|---|---|---|---|
| joint s0 | 0.625 | 0.689 | +0.035 [−0.002, +0.075] | 0.033 | +0.034 | +0.037/+0.041/+0.019/+0.021 |
| joint s1 | 0.602 | 0.679 | +0.026 [−0.012, +0.061] | 0.085 | +0.026 | +0.023/+0.027/+0.013/+0.016 |
| joint s2 | 0.667 | 0.703 | +0.049 [+0.013, +0.090] | 0.007 | +0.031 | +0.103/+0.050/+0.043/+0.047 |
| mean of seeds | | | +0.037 | | +0.030 | |
| **ensemble** (`joint_ens3`) | 0.646 | 0.697 | **+0.043 [+0.007, +0.084]** | 0.014 | +0.034 | +0.073/+0.052/+0.033/+0.034 |

Ensemble = mean of the three seeds' η, each z-scored on val; `runs/clinical_cox/joint_ens3/pred.csv`
(no model; S5 `--added-only`). Decided after seeing the seeds, but uses all of them (no seed
picked). Reading: across seeds, joint adds ~+0.03–0.05 C over clinical; the ensemble is the
first result with a ΔC CI above 0. Part of the gain is early (largest at 1 y), but ΔC among patients
event-free at 1 y is still +0.03 in every seed, so it is not only prevalent cancers.

## 2026-11-02: why is `joint_s2` better? (worktree `joint-s2-analysis`)

**Question (user).** `joint_s2` performs best (val C total 0.736 vs 0.712/0.697; test ΔC +0.049) without
overfitting. Why? Did it learn the nodules, and are they even visible at 2.5 mm?

**Clues already in the results.** (1) s2's extra gain is early: ΔAUC 1 y +0.103 (s0 +0.037, s1 +0.023),
but ΔC after 1 y +0.031 ≈ the other seeds (+0.034/+0.026). (2) s2's val η correlates only 0.69/0.71 with
s0/s1 (s0–s1 0.88): it learned something different. (3) η alone on test 0.667 vs 0.60–0.63. All three
fit "s2 also detects cancers already visible at T0".

**T0 read from public `ctab` (local, labels only, no predictions).**

| largest T0 nodule | train n / events / events ≤ 1 y | event rate | val n / events / ≤ 1 y |
|---|---|---|---|
| none | 8,286 / 302 / 19 | 3.6% | 1,769 / 68 / 4 |
| 4–6 mm | 1,594 / 79 / 11 | 5.0% | 334 / 21 / 3 |
| 6–10 mm | 934 / 104 / 23 | 11.1% | 222 / 23 / 4 |
| 10–20 mm | 464 / 147 / 82 | 31.7% | 81 / 21 / 9 |
| > 20 mm | 164 / 92 / 74 | 56.1% | 45 / 22 / 17 |

- 89% (val) / 91% (train) of cancers diagnosed ≤ 1 y had a T0 nodule ≥ 4 mm, median 18 / 15 mm (= 6–7
  voxels at 2.5 mm, so visible on our input). Events > 1 y: 45% had one (median 0).
- ~5% of patients (nodule ≥ 10 mm) hold 28% of val events and 70% of val events ≤ 1 y.
- Val C of T0 max nodule diameter alone **0.684** (≈ `cosine` 0.688); positive T0 screen 0.652.
  5-fold CV on val: clinical 0.63 → **clinical + T0 nodules 0.72**.
- Emphysema reported at T0 in 31%, fibrosis/scar in 20%.

**Reading so far.** Our "clinical" reference has no T0 read, yet in screening the read is always
there. A model that re-detects large nodules gets ΔC over clinical for free and would add nothing
over clinical + T0 read. Whether `joint_s2` does this is the open question → S13 + S6 below.

**Built.** `lungcancer/clinical/s13_t0_findings.py` (§12): T0 findings table, η by nodule size for events/controls,
strata C (no nodule / no ≤ 1 y event), CV ΔC over clinical and over clinical + T0 nodules, LR test.
Train/val only. `s6_saliency.py`: loads `ClinicalCox` checkpoints (image part), adds all val
patients with a T0 nodule ≥ 10 mm, `nodule_summary.csv` (nodule-lobe enrichment, events vs
controls), figures of the largest nodules.

**Checks (local scratch venv, real cohort + ctab, fake η).** S13: nodule score → C 0.48 without
nodule, AUC 0.97 for ≥ 10 mm in controls, ΔC over clinical + T0 −0.004 [−0.013, 0.006]; nodule-blind
score (age + lung_ml) → C 0.62 without nodule. S6: ClinicalCox checkpoint loads to exactly the image
CNN's output; `nodule_summary` on synthetic saliency with the nodule lobe raised gives hit rate 0.97
(occ) and chance 0.22 for the unraised method. Full S6 not run (needs the cache / GPU).

**Cluster.** The user's rsync did not arrive (run from the wrong directory), so S6 job 7122344
(`joint_s2`) ran the old S6 and failed at `load_state_dict` (keys `image.*`, `beta`). Claude copied both
files and ran S13 on the login node (36 min) before the pending job 7122345 (`joint`) started.
⬜ user: resubmit S6 for `joint_s2`.

**S13 results (`runs/t0_findings/`; val = 5-fold CV inside val; train = in-sample fit split).**

| run | val C all / no T0 nodule / no nodule & no ≤ 1 y event | AUC η: nodule ≥ 10 mm in controls | ρ η–emphysema | val CV ΔC over clinical + T0 [95% CI] | train ΔC |
|---|---|---|---|---|---|
| cosine | 0.688 / 0.701 / 0.709 | 0.573 | 0.275 | +0.047 [+0.020, +0.074] | +0.033 |
| joint s0 | 0.679 / 0.698 / 0.696 | 0.571 | 0.250 | +0.043 [+0.014, +0.073] | +0.028 |
| joint s1 | 0.658 / 0.677 / 0.678 | 0.565 | 0.249 | +0.039 [+0.015, +0.065] | +0.028 |
| **joint s2** | **0.709 / 0.717 / 0.718** | 0.617 | 0.283 | **+0.055 [+0.028, +0.084]** | +0.035 |
| offset | 0.668 / 0.672 / 0.668 | 0.550 | 0.230 | +0.040 [+0.016, +0.065] | +0.037 |

CV C on val: clinical 0.63 → clinical + T0 nodules 0.72–0.73 → + η 0.76–0.78. η's HR per SD adjusted
for clinical + T0 nodules 1.49–1.82, LR p < 1e-4 in every run.

Mean η (val SD units, 0 = nodule-free val controls), val:

| largest T0 nodule | n ctrl / ev | controls: cosine / s0 / s1 / **s2** | events: cosine / s0 / s1 / **s2** |
|---|---|---|---|
| none | 1,699 / 68 | 0 / 0 / 0 / 0 | 0.81 / 0.81 / 0.74 / 0.81 |
| 4–6 mm | 315 / 21 | −0.06 / −0.09 / −0.08 / −0.01 | 0.95 / 0.84 / 0.77 / 0.90 |
| 6–10 mm | 199 / 23 | 0.08 / 0.11 / 0.10 / 0.10 | 0.46 / 0.44 / 0.31 / 0.58 |
| 10–20 mm | 60 / 21 | 0.26 / 0.16 / 0.18 / 0.33 | 0.43 / 0.50 / 0.54 / 0.47 |
| > 20 mm | 23 / 22 | 0.14 / 0.52 / 0.35 / **0.86** | 0.92 / 1.08 / 0.93 / **2.06** |

**Reading. My nodule hypothesis was wrong for the bulk of the signal.** No run is a nodule
detector: events WITHOUT any T0 nodule score +0.7–0.8 SD (as high as events with nodules),
C is as high or higher in nodule-free patients, controls with benign 4–20 mm nodules score ~0, and η
barely tracks nodule size (ρ 0.02–0.11). Every run adds ΔC +0.04–0.055 over clinical + the T0 read on
val (CI > 0), +0.03–0.04 on train: the signal is general lung risk and it is NOT in the radiologist's
nodule read. η tracks reported emphysema (ρ 0.23–0.28), a general lung feature.
**s2's difference:** (1) it is better everywhere, incl. nodule-free patients (0.717 vs 0.67–0.70), and
(2) it alone reacts strongly to masses > 2 cm (events +2.06 SD vs ~1.0; benign > 2 cm controls +0.86,
n = 23). > 20 mm masses are 38% ≤ 1 y cancers, which fits its test ΔAUC 1 y +0.103. Caveats: val chose
the epoch (best val C), so val numbers are optimistic, most for s2 (val C 0.736); on train s2's ΔC over
clinical + T0 (+0.035) ≈ offset (+0.037). Test not touched.

**S6 on `clinical_cox/joint` (s0; job 7122345, 27.5 min, 423 val patients = 155 events + 155 controls +
all with a T0 nodule ≥ 10 mm).** η check 2.9e-5; orientation left 1.0 / up 0.988. `joint_s2` S6 was not yet
resubmitted (only the failed 7122344 exists).
- **Where it looks: no longer the posterior bases.** Median occlusion enrichment LUL 0.60, LLL 0.70, RUL 1.28,
  RML 0.63, RLL 1.08 (`cosine`: 0.10 / 1.55 / 0.12 / 0.19 / 2.34). Mean maps: mostly the lateral right lung
  (upper and lower), events ≈ controls. The clinical covariates moved the image away from lung size/bases.
- **Cancer lobe (prsn):** dx ≤ 1 y (n 33): enrichment 1.62 vs 1.02 same lobe in controls (p 0.004), top-lobe
  hit 0.58 vs chance 0.21. dx > 1 y (n 108): 0.97 vs 1.02 (p 0.50), hit 0.25. (`cosine`: no localisation
  at all.) Grad-CAM: no localisation (hit 0.17–0.22).
- **T0 nodule ≥ 10 mm lobe (ctab):** events (n 47) 1.40 vs 1.08 without a nodule (p 0.008), hit 0.40;
  **controls with benign nodules (n 116) 1.08, p 0.20, hit 0.22 = chance.**
- Figures (largest T0 masses, 37–76 mm): occlusion peaks on the mass in most events AND in the 76 mm benign
  mass of control 200508, but η of these patients is moderate (events −0.31 to 0.79, controls −1.72 to 0.43).
  **Mask caveat:** TotalSegmentator often cuts large solid masses out of the lung mask (102806, 204909: the
  tumour is a hole in the input), so the network sees a mask defect, not the tumour density.
- **Reading.** Combined with S13: the score is mostly a general lung signal (high C in nodule-free patients,
  benign nodules ignored), plus a local sensitivity to visible early cancers in their lobe (the 33 dx ≤ 1 y).
  That part is detection-like and is what the T0 read already covers; S13's ΔC over clinical + T0 read
  (+0.043 for s0) is the part beyond it.

**Mask holes (user request, 2026-11-02).** Native CT + TotalSegmentator seg of 102806 and 204909 copied to
`BRP1/hole_cases/` (not in the repo) with slice figures. 102806 (LLL 73 mm, posterior paravertebral):
slices z ≈ 52–76 of the 1×1×2 mm file; most of the mass is labelled 52 (= the label of the descending aorta
next to it) → cut out of the lung mask, only a rim stays lung (the round shapes at z 43–50 are the liver/
spleen domes, not tumour). 204909 (LUL 61 mm, hilar, spiculated): z ≈ 102–115, unlabelled (0) and outside the
lung contour, i.e. counted as mediastinum. → Large central/paravertebral solid tumours reach the network as
a hole/dent in the lung mask plus the 5 mm dilated rim, not as tumour tissue.

**S6 on `clinical_cox/joint_s2` (job 7168208, 22.8 min, 421 val patients).** η check 2e-5; orientation 1.0 / 0.986.
- Lobe pattern (occlusion median): LUL 0.93, LLL 0.58, RUL 1.36, RML 0.82, RLL 0.75 (s0: 0.60/0.70/1.28/0.63/1.08).
  Mean map: one region in the mid right lung (hilar level, lateral), events ≈ controls.
- Cancer lobe: dx ≤ 1 y 1.70 vs 1.02 (p 0.005), hit 0.55 (s0 0.58); dx > 1 y 0.91 (p 0.29), hit 0.26.
- T0 nodule ≥ 10 mm lobe: events 1.58 vs 0.89 (p 0.003), hit 0.49 (s0 0.40); controls 1.08 (p 0.10), hit 0.30
  (s0 0.22; chance 0.20).
- Raw η, masses ≥ 20 mm: events median −0.03 vs controls −0.76 (s0 −0.44 vs −0.61): s2 separates malignant
  from benign large masses more. Figures: the occlusion peak sits on the mass / mask hole in all 4 largest events
  and in benign controls too (200508, 76 mm, η 1.20).
- **Reading.** s2 ≈ s0 in mechanism: a general pattern (same region in events and controls, no localisation of
  cancers > 1 y), plus a somewhat stronger local response to visible cancers and large masses. This matches S13
  (s2 alone reacts to > 20 mm masses; it is also best in nodule-free patients). Part of s2's early (1 y) gain is
  therefore detection of visible masses, partly through mask holes; the general part is shared by all runs.

## 2026-11-02: joint CNN on every screening round (branch `joint-multiround`)

User: the joint model is the model from now on; try adding the T1/T2 scans. Decisions: keep cancers
diagnosed soon after a scan (no censoring), weigh patients the same, same segmented-lung input.

- Pushed `cnn3d-lungs-cox` (cd6940c) and `joint-s2-analysis` (new on origin); worktree
  `.claude/worktrees/joint-multiround` from `joint-s2-analysis`.
- Existing data: S7 (job 5098861) already holds yr1/yr2 of all train + val patients through the unchanged
  S2 preprocessing with each round's own TotalSegmentator mask: `data/ssl_scans.csv` 34,719 scans
  (train 11,442 / 8,634 / 8,563 yr0/yr1/yr2). No new preprocessing needed. prsn has `scr_days1/2`
  (missing for 4,640 / 5,996 of 53,452 participants overall, mostly not screened).
- `lungcancer/cohort/s14_rounds_cohort.py` (design: pipeline.md §13) and `s4_train.py --train-scans` / `--rounds-cache`.
  The default path is unchanged (same RNG use, so earlier runs reproduce).
- Synthetic test (local, numpy/pandas only; S4 helpers extracted without torch): times from each scan
  (event 35 d after a T1 scan kept; T2 after diagnosis dropped), missing scan date imputed + flagged,
  age at scan, per-scan lung_ml, volumes read from the right cache/row, yr0 positions match `tr`, one
  scan per patient per epoch with uniform frequencies (0.33/0.33/0.33 for 3 scans, 0.5/0.5 for 2).
  Not yet run with torch (no local torch) → CPU smoke on the cluster before the GPU runs.


**S14 run (2026-11-02, cluster worktree `student_pipeline/.claude/worktrees/joint-multiround`).** 20,826
QC-passing yr1/yr2 scans (1 scan date imputed); 100 dropped with time ≤ 0, only 2 of them events (patients
diagnosed before T1/T2 mostly have no later scan on disk; the 98 controls have canc_free_days before the scan).
`data/rounds_cohort.csv`: 34,619 scans of 13,893 patients.

| split / round | scans | events | median follow-up (y) | events ≤ 1 y after the scan |
|---|---|---|---|---|
| train yr0 / yr1 / yr2 | 11,442 / 8,600 / 8,516 | 724 / 419 / 329 | 6.60 / 5.63 / 4.63 | 209 / 86 / 105 |
| val yr0 / yr1 / yr2 | 2,451 / 1,792 / 1,818 | 155 / 92 / 70 | 6.60 / 5.63 / 4.63 | 37 / 24 / 23 |

Train patients with 1 / 2 / 3 scans: 1,185 / 3,398 / 6,859 (val 265 / 762 / 1,424). With one scan per patient
per epoch, an epoch still has 724 events; the gain is variety (another scan of the same lungs, later
time origin), not more events. Over 80 epochs a 3-scan patient is seen ~27 times per round.

**R3 first seed: `rounds/joint_s1` (job 7202878, 2026-11-02; s0/s2 = 7202876/9 held by cluster maintenance).**
Load 28,558 train scans 1,550 s; ~145 s/epoch (yr0-only joint ~64 s) → ~3.6 h. Best epoch 73 (val C).
β moved little from the start (age 0.47 → 0.37). Val η corr with `joint_s1` 0.76.

| val (yr0, 155 events) | C total | C image | image C, events ≤ 1 y removed | image C of the 37 events ≤ 1 y |
|---|---|---|---|---|
| joint s0 / s1 / s2 (yr0 only) | 0.712 / 0.697 / 0.736 | 0.679 / 0.658 / 0.709 | 0.661 / 0.647 / 0.692 | 0.732 / 0.690 / 0.759 |
| **rounds s1** | **0.729** | **0.699** | **0.685** | 0.740 |

S5 `--added-only`, test (155 events):

| | η alone | clinical + η | ΔC [95% CI] | p_boot | ΔC after 1 y | ΔAUC 1/2/3/5 y |
|---|---|---|---|---|---|---|
| joint s1 (yr0) | 0.602 | 0.679 | +0.026 [−0.012, +0.061] | 0.085 | +0.026 | +0.023/+0.027/+0.013/+0.016 |
| **rounds s1** | 0.639 | 0.681 | +0.027 [−0.013, +0.069] | 0.094 | +0.005 | +0.093/+0.048/+0.021/+0.018 |

Reading (one seed): on val the same seed gains +0.032 C, in early AND later cancers (image C without ≤ 1 y
events 0.647 → 0.685). On test ΔC is unchanged (+0.027 vs +0.026) and the gain moved to the first year
(ΔAUC 1 y +0.093, ΔC after 1 y +0.005). Val gain not confirmed on test yet; wait for s0/s2 and the ensemble.

## 2026-11-12: R3 all seeds + ensemble (T1/T2 in training)

Jobs 7202876 (`rounds/joint_s0`) and 7202879 (`rounds/joint_s2`) ran after the GenomeDK CDU maintenance, ~60 s/epoch
(s1 145 s/epoch: node contention, same data: 28,558 train scans, load 2,438 s). Best epochs 70 / 73 / 74.
`rounds/joint_ens3/pred.csv` = mean of the three seeds' η, each z-scored on val (as `clinical_cox/joint_ens3`).
Val η correlation between seeds: s0–s1 0.76, s0–s2 0.88, s1–s2 0.77 (yr0: 0.88 / 0.69 / 0.71).

| val (yr0, 155 events) | C total | C image | image C, events ≤ 1 y removed |
|---|---|---|---|
| yr0 joint s0 / s1 / s2 | 0.712 / 0.697 / 0.736 | 0.679 / 0.658 / 0.709 | 0.661 / 0.647 / 0.692 |
| yr0 ensemble | | 0.696 | 0.676 |
| **rounds s0 / s1 / s2** | 0.739 / 0.729 / 0.725 | 0.724 / 0.699 / 0.701 | 0.706 / 0.685 / 0.672 |
| **rounds ensemble** | | **0.719** | **0.697** |

S5 `--added-only`, test (155 events; clinical alone C 0.654):

| | η alone | clinical + η | ΔC [95% CI] | p_boot | ΔC after 1 y | ΔAUC 1/2/3/5 y |
|---|---|---|---|---|---|---|
| rounds s0 | 0.671 | 0.702 | +0.048 [+0.014, +0.086] | 0.005 | +0.028 | +0.110/+0.050/+0.039/+0.042 |
| rounds s1 | 0.639 | 0.681 | +0.027 [−0.013, +0.069] | 0.094 | +0.005 | +0.093/+0.048/+0.021/+0.018 |
| rounds s2 | 0.645 | 0.678 | +0.024 [−0.011, +0.064] | 0.097 | +0.010 | +0.066/+0.024/+0.015/+0.013 |
| mean of seeds | | | +0.033 | | +0.014 | |
| **rounds ensemble** | 0.664 | 0.692 | **+0.038 [−0.000, +0.080]** | 0.026 | +0.018 | +0.101/+0.047/+0.030/+0.029 |
| yr0 ensemble (`joint_ens3`) | 0.646 | 0.697 | +0.043 [+0.007, +0.084] | 0.014 | +0.034 | +0.073/+0.052/+0.033/+0.034 |

**Reading.** Adding the T1/T2 scans helps on val (ensemble image C +0.023, also without the ≤ 1 y events) but
not on test: ΔC of the ensemble +0.038 vs +0.043 (yr0), mean of seeds +0.033 vs +0.037; CIs overlap
completely. On test the image gain moves to the first year (ΔAUC 1 y +0.101 vs +0.073) and is smaller
later (ΔC after 1 y +0.018 vs +0.034). Seeds are more alike (η corr 0.76–0.88). The val gain is the
only positive sign; with one val set used for epoch selection, and test not confirming it, T1/T2 as done
here (one random scan per patient per epoch) is no clear improvement. Model differences not tested.

## 2026-11-12: landmark variant aimed at later cancers (branch `joint-late`)

User picked "a T1/T2 variant aimed at later cancers". `s4_train.py --landmark-days 365` (docs §14): only scans
with time > 365 train; selection on val patients with time > 365 (= S5 `c_after_1y`). Counts (cluster):
train 27,985 / 28,558 scans kept, events 1,072 / 1,472 (yr0 515, yr1 333, yr2 224); patients kept 11,169 — every
kept later-round scan's patient also keeps yr0, so the event patients are the same 515 with or without T1/T2.
T1/T2 add images 1–2 years closer to the same cancers, not new cancer patients. Val 2,401 patients, 118 events
(of 155). Control arm: same flag on yr0 only. CPU smoke ✅ on the login node (80-patient subset, both arms: scans/val filtered as expected, lr schedule completes, pred.csv all rows).

## 2026-11-13: landmark runs (L2) results

Jobs 8208545–49 done (~1.3–1.7 h). `late/rounds_s0` (8208544): allocated a GPU on gn-1002 but
`torch.cuda.is_available()` False → trained on CPU (~3,000 s/epoch), cancelled at the 12 h limit at epoch 13, no model.
Best epochs (val C on time > 365): yr0 s0/s1/s2 51/69/68, rounds s1/s2 71/50. `late/yr0_ens3/pred.csv` = mean of the
three seeds' image η, each z-scored on val (as `joint_ens3`).

Val (yr0, 155 events; from pred.csv, same definitions as 2026-11-12):

| val | image C | image C, events ≤ 1 y removed | C total | AUC of η, events ≤ 1 y vs controls |
|---|---|---|---|---|
| yr0 joint s0/s1/s2 | 0.679 / 0.658 / 0.709 | 0.661 / 0.647 / 0.692 | 0.712 / 0.697 / 0.736 | 0.74 / 0.70 / 0.77 |
| `joint_ens3` / `rounds/joint_ens3` | 0.696 / 0.719 | 0.676 / 0.697 | | 0.76 / 0.79 |
| late/yr0 s0/s1/s2 | 0.624 / 0.645 / 0.642 | 0.633 / 0.650 / 0.643 | 0.665 / 0.689 / 0.688 | 0.60 / 0.64 / 0.65 |
| late/yr0_ens3 | 0.675 | 0.680 | | 0.67 |
| late/rounds s1/s2 | 0.632 / 0.658 | 0.657 / 0.664 | 0.670 / 0.677 | 0.57 / 0.65 |

S5 `--added-only`, test (155 events; clinical C 0.654, after 1 y 0.651):

| | η alone | clinical + η | ΔC [95% CI] | p_boot | ΔC after 1 y | ΔAUC 1/2/3/5 y |
|---|---|---|---|---|---|---|
| late/yr0 s0 | 0.579 | 0.663 | +0.009 [−0.014, +0.033] | 0.228 | +0.018 | −0.018/−0.010/−0.009/+0.008 |
| late/yr0 s1 | 0.641 | 0.699 | +0.045 [+0.013, +0.081] | 0.002 | +0.042 | +0.055/+0.044/+0.027/+0.038 |
| late/yr0 s2 | 0.630 | 0.697 | +0.043 [+0.013, +0.074] | 0.003 | +0.041 | +0.050/+0.039/+0.033/+0.039 |
| **late/yr0_ens3** | 0.641 | 0.694 | **+0.041 [+0.006, +0.076]** | 0.012 | **+0.046** | +0.023/+0.029/+0.019/+0.035 |
| late/rounds s1 | 0.637 | 0.687 | +0.033 [+0.003, +0.062] | 0.015 | +0.038 | +0.016/+0.023/+0.012/+0.026 |
| late/rounds s2 | 0.582 | 0.648 | −0.006 [−0.036, +0.027] | 0.642 | +0.004 | −0.034/−0.025/−0.036/−0.017 |
| `joint_ens3` (ref) | 0.646 | 0.697 | +0.043 [+0.007, +0.084] | 0.014 | +0.034 | +0.073/+0.052/+0.033/+0.034 |
| `rounds/joint_ens3` (ref) | 0.664 | 0.692 | +0.038 [−0.000, +0.080] | 0.026 | +0.018 | +0.101/+0.047/+0.030/+0.029 |

**Reading.** The landmark loss removes the early signal as intended (val AUC of ≤ 1 y events 0.76–0.79 → 0.57–0.67;
test ΔAUC 1 y +0.023 vs +0.073/+0.101). On test the yr0 landmark ensemble has the highest ΔC after 1 y so far
(+0.046 vs +0.034) at the same overall ΔC (+0.041 vs +0.043), but val does not show it (image C without ≤ 1 y events
0.680 vs 0.676), seeds are unstable (s0 and rounds_s2 ≈ 0 on test), and ΔAUC 2/3/5 y is not above `joint_ens3`.
T1/T2 + landmark: 2 seeds, no sign of a gain. No paired model-difference test; the after-1-y difference vs
`joint_ens3` (+0.012) is well inside the CIs.

## 2026-11-16: L2 closed

`late/rounds_s0` resubmitted as job 8313987 (`-p gpu-l40s`; `--exclude gn-1002` is impossible, gn-1002 is the only
`gpu`/`gpu-l40s` node) failed the same way: gn-1002, `cuda False`, CPU, 12 h timeout at epoch 13. Only these two jobs
lost CUDA (all other November jobs on gn-1002 had it); both started at submit time, so likely one faulty GPU on
gn-1002. If a rerun is ever needed: `-p gpu-h200`. User: drop it and go on; `late/rounds` stays at 2 seeds.

Conclusion (user-facing summary): adding T1/T2 does not raise the added value over clinical overall (+0.038 vs
+0.043) and moves the gain to year-1 cancers; with the landmark, the two T1/T2 seeds show no gain. Training only on
cancers after the first year keeps the overall added value (+0.041) and cuts the year-1 detection signal (ΔAUC 1 y
+0.023 vs +0.073); the after-1-y gain (+0.046 vs +0.034) is within the CIs, not confirmed on val, and not
paired-tested. Proposed next (PLAN L3): S5 against clinical + T0 radiologist read + paired model-difference bootstrap.

## 2026-11-16: longer joint training (branch `joint-long`)

Look at the 80-epoch yr0 joint runs' history (`plamen_pipeline/runs/clinical_cox/joint{,_s1,_s2}`):

| run | val C ep 41 / 61 / 80 | val loss − null ep 41 / 61 / 80 | val image-η SD ep 16 / 41 / 80 | train C ep 80 |
|---|---|---|---|---|
| joint (s0) | 0.684 / 0.706 / 0.712 | −0.222 / −0.278 / −0.294 | 0.04 / 0.31 / 0.46 | 0.702 |
| joint_s1 | 0.662 / 0.689 / 0.697 | −0.167 / −0.235 / −0.255 | 0.08 / 0.23 / 0.43 | 0.673 |
| joint_s2 | 0.679 / 0.732 / 0.735 | −0.206 / −0.354 / −0.369 | 0.07 / 0.26 / 0.59 | 0.770 |

The image part is almost silent for the first ~20–35 epochs; val C and val loss improve until the end (best epochs 68/74/74), at an lr
already < 1e-4 from epoch 65. No overfitting (val loss never rises; train C ≈ val C for s0/s1, +0.035 for s2). So
the 80-epoch cosine cuts training short. Plan (§15): same recipe, 120 epochs, cosine floor 1e-4, 3 seeds.

Code: `s4_train.py` logs `train_loss_eval` and `train_loss_eval_null` (eval-mode Cox loss on the fixed 2,000-patient
train subset with whole-subset risk sets, + its η=0 value), plotted as "train subset (eval) − its η=0" next to
"val − val(η=0)" in `curves.png`; the batch train loss (~3.1–3.3, not comparable) moved to a grey twin axis.

CPU smoke ✅ (login node, 48-patient subset, `--smoke --clinical-mode joint`, no `--train-scans`/`--landmark-days`):
runs end to end, `train_loss_eval`/`_null` logged, `curves.png` shows train-subset vs val relative loss + batch loss on
the twin axis.

## 2026-11-16: J2/J3 results (120 epochs, lr floor 1e-4)

Jobs: s1 8614569 (L40S); s0 8614568 got the CUDA-less GPU on gn-1002 again (`cuda False`) → cancelled, rerun
as 8617702 on `gpu-h200`; s2 8617703 on `gpu-h200`. `long/e120_ens3/pred.csv` = mean of the three seeds' image η,
each z-scored on val (as `joint_ens3`). S5 `--added-only` on the login node (`logs/s5_long.log`).

Training (curves.png, new train-subset loss): s0 image part collapsed twice at high lr (ep ~35–45, ep 65) and never
recovered its peak; s1 kept improving to ep 100 (train/val relative loss close until ~110); s2 overfits from ~ep 90
(train C 0.80 → 0.87, train-subset relative loss −0.64 → −1.25, val flat −0.39 → −0.35).

| run | best ep | val C | test ΔC over clinical [95% CI] | p | ΔC after 1 y | ΔAUC 1 y / 2 y | η alone test C |
|---|---|---|---|---|---|---|---|
| e120_s0 | 65 | 0.686 | +0.038 [+0.006, +0.071] | 0.008 | +0.039 | +0.034 / +0.025 | 0.628 |
| e120_s1 | 100 | 0.740 | +0.046 [+0.012, +0.085] | 0.002 | +0.020 | +0.124 / +0.058 | 0.659 |
| e120_s2 | 97 | 0.732 | +0.015 [−0.022, +0.051] | 0.19 | −0.008 | +0.084 / +0.031 | 0.636 |
| **e120_ens3** | | | **+0.041 [+0.002, +0.083]** | 0.022 | +0.021 | +0.101 / +0.052 | 0.663 |
| joint (80 ep, s0) | 68 | 0.712 | +0.035 [−0.002, +0.075] | 0.033 | +0.034 | +0.037 / +0.041 | 0.625 |
| joint_s1 | 74 | 0.697 | +0.025 [−0.012, +0.061] | 0.085 | +0.026 | +0.023 / +0.027 | 0.602 |
| joint_s2 | 74 | 0.736 | +0.049 [+0.013, +0.090] | 0.007 | +0.031 | +0.103 / +0.050 | 0.667 |
| `joint_ens3` (ref) | | | +0.043 [+0.007, +0.084] | 0.014 | +0.034 | +0.073 / +0.052 | 0.646 |

**Reading.** Longer training does not raise the added value: ensemble ΔC +0.041 vs +0.043. Per seed it is a reshuffle
(s1 +0.021, s2 −0.034, s0 +0.003), and val C does not predict the test change (s2: val 0.732 but test ΔC +0.015). What
does change is *where* the gain is: ΔAUC 1 y +0.101 vs +0.073 and ΔC after 1 y +0.021 vs +0.034, i.e. the extra epochs
mostly fit the cancers already visible on T0 — the opposite of the general-lung-risk goal. The higher lr in the
middle (floor + longer cosine) also destabilised s0. The 80-epoch recipe stays the reference.
