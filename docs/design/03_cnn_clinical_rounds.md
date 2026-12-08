# CNN extensions: clinical covariates, every screening round, landmark and long training (Plamen)

> Section numbers below are those of `docs/pipeline.md` on branch `joint-long`, where this text was written;
> cross-references like "section 11" point there. Code paths are updated to this repository.

## 11. Clinical covariates in the training loss (`s4_train.py --clinical`, branch `cnn-clinical-cox`)

So far the CNN was trained on the image alone and the clinical variables were added only
afterwards (S5). Its η therefore also learns risk that age, sex, smoking, lung size and density
already explain (`cosine`: with η in the clinical model, age's HR falls 1.060 → 1.029; scratch
ViT: η ≈ a lung-size proxy). The goal is a score from general lung features that adds to
clinical (ΔC over clinical, PROGRESS 2026-10-26). Here the Cox loss sees the clinical covariates
during training, so the CNN is rewarded only for risk they do not explain:

η_total = η_img(x) + zᵀβ, Cox loss on η_total (`model.ClinicalCox`).

| choice | value | why |
|---|---|---|
| covariates | `--clinical age,sex,cigsmok,lung_ml,lung_mean_hu` (= S5's clinical model); sex → male 0/1; z-scored with train mean/SD | the same reference S5 measures ΔC against. `lung_ml` and `lung_mean_hu` are image-derived, so the CNN is pushed away from lung size/density, which `cosine`'s η largely tracked. No missing values in `cohort.csv` |
| β start | Cox fit of the covariates alone on the train split (lifelines) | the CNN starts from the clinical model and its first updates go to the residual |
| `--clinical-mode offset` (default) | β fixed | the cleanest "image learns only the residual": η_img is exactly what is added to a fixed clinical model |
| `--clinical-mode joint` | β trained with the CNN (same lr schedule, no weight decay) | the usual joint model (DeepSurv with covariates). β can trade off against η_img, e.g. lung size may move from β into the image |
| everything else | the `cosine` recipe (S4 defaults: 80 epochs, peak lr 1e-3, warm-up 3, cosine, batch 32, best val C) | a one-change comparison with `cosine` |
| selection, logged C | val C of η_total; `history.csv` also logs `val_c_img` (image part alone), `val_c_clin` / `val_loss_clin` (clinical part alone) and `val_img_sd` | η_total is what is trained. `val_c_img` may be *below* `cosine` by design: the image no longer gets credit for age or lung size |
| `pred.csv` | `eta` = η_img (image part), `eta_clin`, `eta_total`; `clinical.json`: columns, mean/SD, β start/selected, clinical-only val C/loss | S5 runs unchanged on `eta` = the image part, so its ΔC (clinical + η − clinical, refit on val) is exactly the question; "η alone" in S5 is the residual score and is expected to be weak |
| input | the 2.5 mm `data/cache/lungs_u8.npy` (S2; the "big cut" used by every run so far). S4 stops if the cache volumes are not 144×128×128, so the 1.4 mm cache (`lungs_1p4mm_u8.npy`, another pipeline) cannot be used by mistake | same input as `cosine` |

Without `--clinical`, S4 is unchanged (same model, `model.pt` keys and `pred.csv`). `s6_saliency.py`
reads `ClinicalCox` checkpoints (keys `image.*`, `beta`) as their image CNN, i.e. the saliency of η_img (§12).

```bash
sbatch slurm/submit_s4_train.sh --run-name clinical_cox/offset --clinical age,sex,cigsmok,lung_ml,lung_mean_hu
sbatch --begin=now+20minutes slurm/submit_s4_train.sh --run-name clinical_cox/joint \
  --clinical age,sex,cigsmok,lung_ml,lung_mean_hu --clinical-mode joint
env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run clinical_cox/offset     # and clinical_cox/joint
```

Success: test ΔC above `cosine`'s +0.021 [−0.017, +0.058], ideally with a CI > 0, and C after 1 y.

**Results (2026-10-28, test, 155 events; S5 Cox models fitted on val).** ΔC = clinical + η − clinical:

| run | val C total / image part | test η alone | test clinical + η | ΔC [95% CI], p_boot |
|---|---|---|---|---|
| `cosine` (reference) | 0.688 | 0.648 | 0.675 | +0.021 [−0.017, +0.058], 0.135 |
| `clinical_cox/offset` | 0.699 / 0.668 | 0.612 | 0.677 | +0.023 [−0.012, +0.055], 0.093 |
| `clinical_cox/joint` | 0.712 / 0.682 | 0.625 | 0.689 | +0.035 [−0.002, +0.075], 0.033 |

η's Spearman ρ with cigsmok / lung_ml / lung_mean_hu falls from 0.18 / 0.18 / −0.17 (`cosine`)
to ≤ 0.10 in absolute value; with age from 0.23 to 0.16–0.19.

Joint seeds (2026-10-28): ΔC s0 +0.035, s1 +0.026 [−0.012, +0.061], s2 +0.049 [+0.013, +0.090].
Ensemble of the three (mean of val-z-scored η, `runs/clinical_cox/joint_ens3`, S5 `--added-only`):
test clinical + η 0.697, **ΔC +0.043 [+0.007, +0.084]**, p_boot 0.014; ΔC after 1 y +0.034.

## 12. Did a run learn the T0 nodules? (`lungcancer/clinical/s13_t0_findings.py` + S6, branch `joint-s2-analysis`)

Why: `clinical_cox/joint_s2` is the best single run (test ΔC +0.049), and its extra gain is at
1 y (ΔAUC 1 y +0.103 vs +0.02–0.04 for s0/s1). The goal is general lung features, not
nodule detection (PROGRESS 2026-10-26), and nodules are visible at 2.5 mm: 89–91% of cancers
diagnosed within 1 y had a T0 nodule ≥ 4 mm, median longest diameter 15–18 mm (6–7 voxels).

Reference: the radiologist's T0 read in the public `ctab` table (study_yr 0, one row per
abnormality): nodule ≥ 4 mm (`sct_ab_desc` 51) with longest diameter and lobe of the epicentre,
margins, and other findings (emphysema 59, fibrosis 61, ...). Unlike prsn's cancer lobe, this
exists for **controls** too, and controls with large benign nodules are the key test: a nodule
detector scores them high, a general lung score does not.

| choice | value | why |
|---|---|---|
| splits | train and val only; S13 refuses test | test discipline (only S5 reads test) |
| η scale | val SD units, 0 = mean of val controls without a T0 nodule | comparable across runs |
| strata C | all; no T0 nodule; events ≤ 1 y removed; both | a detector loses its C in the nodule-free patients |
| added value | 5-fold CV Cox on the split: clinical, + T0 nodules (`any_nodule`, `log1p(max_dia)`), each + η; paired bootstrap of the pooled out-of-fold scores (no refit inside) | ΔC over **clinical + T0 read** is the fair bar in screening, where the read is always available |
| saliency | S6 adds every val patient with a T0 nodule ≥ `--nodule-min` (10 mm); nodule-lobe enrichment vs the same lobe in patients without a nodule, for events and controls; figures of the largest nodules | lobe level, because `sct_slice_num` refers to the radiologist's series, not necessarily ours |

Synthetic check (real cohort + ctab, fake η, val): a pure nodule score (`log1p(max_dia)` + noise)
gives C 0.48 in nodule-free patients, AUC 0.97 for nodules ≥ 10 mm in controls and ΔC −0.004 over
clinical + T0; a nodule-blind score (age + lung_ml + noise) keeps C 0.62 in nodule-free patients.
Real data (val): T0 max nodule diameter alone C 0.684; CV C clinical 0.63 → clinical + T0 0.72.

```bash
env/.venv/bin/python -m lungcancer.clinical.s13_t0_findings                    # login node, writes data/t0_findings.csv first
sbatch slurm/submit_s6_saliency.sh --run clinical_cox/joint_s2
sbatch --begin=now+20minutes slurm/submit_s6_saliency.sh --run clinical_cox/joint
```

## 13. Training on every screening round (`lungcancer/cohort/s14_rounds_cohort.py` + `s4_train.py --train-scans`, branch `joint-multiround`)

Why: from 2026-11-02 the joint model (§11) is the model to build on. It trains on one scan per
patient (yr0, 11,442 train patients, 724 events). NLST screened at T0, T1 and T2, and S7 already
preprocessed the yr1/yr2 scans of every train + val patient with the unchanged S2 input definition
(own TotalSegmentator lung mask, same 2.5 mm grid, window, encoding and S3 image QC). Question: do
~2.5× more labelled lung images improve the joint CNN?

| choice | value | why |
|---|---|---|
| scans | yr0 (`cohort.csv`) + yr1/yr2 from `data/ssl_scans.csv` (S7, QC passed); train + val patients only, test never (asserted) | the cache exists; test yr1/yr2 were never preprocessed, keeping test untouched |
| time origin | each scan: time = (candx_days or canc_free_days) − scr_days{r}; missing scr_days{r} → scr_days0 + 365 r (`days_imputed`) | the label must describe the future of the lungs in that image |
| event | the patient's lung cancer, for every round; cancers diagnosed soon after the scan are **kept** (user, 2026-11-02) | same event definition as yr0, where ≤ 1 y cancers are also kept |
| dropped | scans with time ≤ 0 (at/after diagnosis or end of follow-up) | a scan after the diagnosis is not a prediction |
| covariates | age at that scan (cohort age + (scr_days{r} − scr_days0)/365.25); `lung_ml`, `lung_mean_hu` of that scan's mask; sex, race, cigsmok baseline | the clinical part of η_total must describe the same scan as the image part |
| weighting | **one random scan per patient per epoch** (user, 2026-11-02: patients weigh the same) | every patient counts once per epoch whatever their number of scans; a patient is never twice in one Cox risk set; epochs, lr schedule and runtime equal the yr0 recipe, so the only change is the data |
| clinical standardisation, β start | yr0 train rows (as §11) | the same clinical reference as the yr0 runs |
| val, test, train C, `pred.csv` | yr0 only (`cohort.csv`) | S5 runs unchanged, and ΔC compares directly with `clinical_cox/joint{,_s1,_s2}` and `joint_ens3` |
| memory | all train scans in host RAM (~68 GB): `sbatch --mem 160g` | random per-epoch draws from BeeGFS would be slow |

Caveat: within a patient, the yr0, yr1 and yr2 images are highly correlated, and the yr1/yr2
labels are the yr0 label with a shorter time. The gain is therefore expected to be well below
"2.5× data"; it mainly adds augmentation-like variation (another scanner session, inflation, dose)
and more images close to the diagnosis.

```bash
env/.venv/bin/python -m lungcancer.cohort.s14_rounds_cohort                  # login node, seconds
sbatch --mem 160g slurm/submit_s4_train.sh --run-name rounds/joint_s0 --seed 0 \
    --clinical age,sex,cigsmok,lung_ml,lung_mean_hu --clinical-mode joint --train-scans data/rounds_cohort.csv
# s1, s2: same with --seed 1/2 and --begin=now+30minutes / +60minutes (staggered loads)
env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run rounds/joint_s0
```

## 14. Aiming at later cancers: landmark training (`s4_train.py --landmark-days`, branch `joint-late`)

Why: with every round in training (§13) val improved, but on test the added value moved to the first
year (ΔAUC 1 y +0.101) and shrank after it (ΔC after 1 y +0.018 vs +0.034 for the yr0-only ensemble).
Cancers diagnosed within a year of a scan are mostly already visible on it; the goal is general lung
risk (future cancer), so this variant trains and selects only on what happens **after 1 year**.

| choice | value | why |
|---|---|---|
| training scans | only scans with time > 365 d (event-free and in follow-up 1 y after that scan) | a Cox model on these = risk of cancer after 1 y, given none before (landmark at 1 y) |
| earlier scans of the same patient | kept | a cancer 0.5 y after yr2 drops the yr2 scan, but its yr0/yr1 scans stay events (2.5 / 1.5 y): the model learns from images taken before the cancer was visible |
| weighting | one random scan per patient per epoch among the kept scans (as §13); steps per epoch from the patients kept | lr schedule still completes |
| clinical β start, standardisation | Cox fit on the yr0 train rows with time > 365 | the same target as the image part |
| selection, val loss/C, train C | val (train-subset) patients with time > 365 | = S5's `c_after_1y`; selecting on all val would favour early-cancer detection again. `val_c_all` is logged |
| `pred.csv`, S5 | unchanged (every patient, all splits) | test ΔC, ΔC after 1 y and AUCs compare directly with §11/§13 |
| control | the same flag without `--train-scans` (yr0 only) | separates the effect of the landmark from that of the T1/T2 scans |

Expected cost: overall C (incl. the first year) may drop; the primary comparison is test ΔC after 1 y
and ΔAUC at 2/3/5 y. Note this undoes, for this variant only, the 2026-11-02 choice of keeping early
cancers (§13) — that choice still holds for `rounds/`.

```bash
sbatch --mem 160g slurm/submit_s4_train.sh --run-name late/rounds_s0 --seed 0 \
    --clinical age,sex,cigsmok,lung_ml,lung_mean_hu --clinical-mode joint \
    --train-scans data/rounds_cohort.csv --landmark-days 365
sbatch slurm/submit_s4_train.sh --run-name late/yr0_s0 --seed 0 \
    --clinical age,sex,cigsmok,lung_ml,lung_mean_hu --clinical-mode joint --landmark-days 365
```

Result (2026-11-13, PROGRESS): test ΔC over clinical `late/yr0_ens3` +0.041 [+0.006, +0.076] (`joint_ens3`
+0.043), ΔC after 1 y +0.046 (+0.034), ΔAUC 1 y +0.023 (+0.073): the year-1 signal goes, the overall added value
stays; the after-1-y gain is within the CIs. T1/T2 + landmark (2 seeds; seed 0 lost to a faulty GPU) no gain.

## 15. Longer training with an lr floor (`s4_train.py --epochs 120 --min-lr 1e-4`, branch `joint-long`)

Why (2026-11-16): in all three yr0 joint runs (`clinical_cox/joint{,_s1,_s2}`) the image part only starts
to learn after ~20–35 epochs (val image-η SD < 0.1 before, 0.4–0.6 at the end), and val C and val loss are
**still improving when the cosine reaches ~0** (s2: val C 0.720 → 0.735 over epochs 51–80, val loss still
falling; best epochs 68/74/74). From epoch 65 the lr is < 1e-4 and from 72 < 3e-5, so the last epochs barely move the weights. So the
recipe is cut short by its schedule, not converged. (The §5 note that a floor does not matter was measured
on `cosine`, the image-only model, whose end was flat.)

| choice | value | why |
|---|---|---|
| everything else | the `joint_s2` recipe (yr0, `--clinical-mode joint`, peak 1e-3, 3 warm-up epochs, batch 32, dropout 0.3, wd 1e-2, best val C) | one change at a time, so the comparison with `joint_ens3` is about length + schedule only |
| length | 120 epochs (1.5×) | the image part learns between ~epoch 20 and the end; 1.5× gives it ~60 more epochs at a useful lr. ~2.2 h + load, so partition `gpu` (12 h), not `gpu-short` |
| lr floor | cosine from 1e-3 down to `--min-lr 1e-4` (10% of peak) instead of 0 | the lr never falls below the level at which the joint runs still improved, so there is no dead tail; the cosine shape still lowers it gradually |
| seeds | 0, 1, 2 + their ensemble | single seeds of this recipe spread by ±0.02 in test ΔC; the reference is `joint_ens3` |
| convergence check | new history columns `train_loss_eval`, `train_loss_eval_null`: the Cox loss of the fixed 2,000-patient train subset in eval mode with whole-subset risk sets | the logged `train_loss` (batch-of-32 risk sets, augmented, dropout on) is on a different scale from val loss and cannot show a gap. `train_loss_eval − its η=0` vs `val_loss − its η=0` (same plot, left panel of `curves.png`) does: both should fall and flatten; a widening gap is overfitting |

```bash
CL="--clinical age,sex,cigsmok,lung_ml,lung_mean_hu --clinical-mode joint"
sbatch slurm/submit_s4_train.sh --run-name long/e120_s0 --seed 0 --epochs 120 --min-lr 1e-4 $CL
sbatch --begin=now+30minutes slurm/submit_s4_train.sh --run-name long/e120_s1 --seed 1 --epochs 120 --min-lr 1e-4 $CL
sbatch --begin=now+60minutes slurm/submit_s4_train.sh --run-name long/e120_s2 --seed 2 --epochs 120 --min-lr 1e-4 $CL
```

What to look at: (1) do val C / val loss flatten before epoch 120 (converged) or still rise (still
undertrained → longer or higher floor); (2) the train-subset vs val relative-loss gap; (3) S5 test ΔC over
clinical of each seed and of `long/e120_ens3` vs `joint_ens3` (+0.043 [+0.007, +0.084]), and ΔC after 1 y.

Result (2026-11-16, PROGRESS): no gain. Test ΔC over clinical `long/e120_ens3` +0.041 [+0.002, +0.083] vs `joint_ens3`
+0.043 [+0.007, +0.084]; seeds +0.038/+0.046/+0.015 (80 ep: +0.035/+0.025/+0.049). Not converged in the sense hoped
for: s2 overfits from epoch ~90 (train-subset loss keeps falling, val flat), s0's image part collapsed at high lr,
only s1 improved to epoch ~100. The extra epochs move the gain towards year-1 cancers (ΔAUC 1 y +0.101 vs +0.073,
ΔC after 1 y +0.021 vs +0.034). The 80-epoch, floor-0 recipe (§5, §11) stays the reference; the
`train_loss_eval` columns stay as the convergence check.
