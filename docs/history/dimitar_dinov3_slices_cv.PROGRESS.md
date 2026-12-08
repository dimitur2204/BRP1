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

## 2026-10-26: reading → next direction, D1 coded

**Read:** DrasCLR (anatomy-aware contrastive SSL, lung CT), 3DINO (3D DINOv2,
public ViT-L weights), MAE vs JEPA for 3D brain MRI (objective must match the
signal; frozen probes good for weak signals). Summary + plan:
`docs/directions.md`.

**Facts found.**
- 3DINO weights: `huggingface.co/AICONSlab/3DINO-ViT`, file
  `3dino_vit_weights.pth`, gated, CC BY-NC-ND 4.0. Inference = percentile
  scaling to [−1, 1]. `get_intermediate_layers(..., reshape=True)` gives
  patch maps. Position encoding is interpolated for non-cubic inputs, so
  144×128×128 → 9×8×8 tokens works without resizing. Repo pins torch 2.0 /
  Python 3.9 / xformers 0.0.18.
- 3DINO's pretraining set includes 500 random NLST patients (images only).

**Built (untested, no data/GPU on this machine):** `lungcancer/foundation/s6_embed_3dino.py`,
`slurm/submit_s6_embed.sh`, `lungcancer/probes/s7_probe.py` (linear Cox via `cox_loss` +
L2, L-BFGS, l2 by val C, writes the S4 run layout so S5 is unchanged).
`docs/pipeline.md` §8. `.gitignore`: `data/embeddings/`, `external/`,
`models/*.pth`.

**Next:** user: licence check → clone + weights → S6 smoke (`--limit 8`) →
full S6 → S7 for 4 feature sets + clinical → S5 on each.

## 2026-10-26 (cluster): S6/S7 smoke tests

- Branch `ssl-foundation-probe` checked out. The staged DINOv2-3D-Med work
  (s7_ssl_cache … s12, `data/features/`, `env/.venv-dino`, `data/cache/rounds_*`)
  is **not used** (user: don't reuse old caches). S6 reads only
  `data/cache/lungs_u8.npy` (S2 merge 2026-10-05). Checked: (16,543, 144, 128, 128) uint8,
  and all 16,345 cohort rows point to the right pid in `lungs_index.csv`.
- Env: `env/.venv` (torch 2.8.0+cu128) + `pip install omegaconf` (adds PyYAML,
  antlr4; nothing upgraded). fvcore/iopath are not needed; xformers is
  optional (falls back to plain attention).
- S6: `--device` flag added. Weights are now loaded with **strict** key matching
  (3DINO's loader is `strict=False` and would silently run on random weights).
  CPU smoke, 4 patients: loads strictly, ~5 s/patient on CPU, 3.1 GB RSS. Features finite;
  between-patient cosine of [CLS] 0.69–0.79 (not collapsed). Tokens
  (4, 576, 1024) float16. Masked input: 79 % of voxels at −1 (outside-lung air).
  Lung-token counts 93–133 of 576.
- S7: the first version (ridge, L-BFGS) **failed the synthetic check**: age
  hidden in 1,023 noise columns → val C 0.50 at every l2 up to 1e5 (age alone
  0.585), train C 0.81 on pure noise. Replaced by an elastic-net Cox path
  (sksurv): noise → val C 0.506; noise + age → 0.585 with 1 non-zero;
  clinical-only runs; 4,099 features fit in ~1 min.

## 2026-10-26: S6 run (masked input)

- Job 6295025 failed at start: `--save-tokens` opened its file before
  `data/embeddings/` existed (directory was only created at the end). Fixed
  (mkdir at start), re-smoked on CPU into a new directory.
- **Job 6295033** ✅ gpu-short, L40S, 8 min 50 s wall (inference 471 s, ~29 ms/patient).
  MaxRSS 33.6 GB against `--mem 32g` (memmap pages of the cache count), so the
  limit was raised to 48g.
- Verified `data/embeddings/3dino.npz`: pid and row order identical to `cohort.csv`
  (16,345). `cls` / `patch` / `last4` are finite, with 0 constant dims and all rows unique.
  Between-patient cosine median 0.75 / 0.94 / 0.78 (1st–99th pct 0.58–0.84 for
  cls). PCs for 90 % variance (2,000 pts): 246 / 132 / 265, so not collapsed.
  The first 4 patients match the CPU fp32 smoke at cosine ≥ 0.9998 (bf16 on GPU).
  `3dino.tokens.npy` (16345, 576, 1024) float16: 26 sampled patients, incl.
  first/last, all finite, none all-zero.

## 2026-10-26: S7 probes on masked 3DINO features (val only)

Elastic-net Cox (l1 0.5), penalty by val C. Val split 2,451 / 155 events.

| run | val C | non-zero / features |
|---|---|---|
| probe_3dino_cls | 0.7257 | 120 / 1024 |
| probe_3dino_patch | 0.7191 | 78 / 1024 |
| **probe_3dino_cls_patch** | **0.7291** | 143 / 2048 |
| probe_3dino_last4 | 0.7232 | 95 / 4096 |
| probe_clinical (age, sex, cigsmok) | 0.6206 | 2 / 3 |
| ref: `cosine` CNN | 0.688 | |

All four 3DINO sets beat the CNN on val by 0.03–0.04, and are within 0.01 of each other
(noise at 155 events). Val-chosen set = `cls_patch` (rule fixed before running). The val
numbers are optimistic (penalty chosen on val). ⬜ user: `probe_3dino_cls_patch_clin`, then
S5 on cls_patch / cls_patch_clin / clinical.

## 2026-10-26: S5 test results, frozen 3DINO (masked input)

All three runs completed (the NaN in the printout is `km_logrank_p` on the val row,
which S5 fills only for test, by design).

| run | val C | **test C [95% CI]** | test C after 1 y | test AUC 1/2/3/5 y |
|---|---|---|---|---|
| probe_3dino_cls_patch | 0.729 | **0.647 [0.609, 0.688]** | 0.653 | 0.63/0.60/0.63/0.64 |
| probe_3dino_cls_patch_clin | 0.735 | **0.675 [0.638, 0.713]** | 0.679 | 0.66/0.64/0.67/0.67 |
| probe_clinical | 0.621 | **0.653 [0.612, 0.693]** | 0.653 | 0.65/0.66/0.66/0.65 |
| ref `cosine` CNN | 0.688 | 0.648 [0.604, 0.689] | 0.653 | 0.63/0.63/0.62/0.65 |
| ref clinical + `cosine` η | | 0.675 | | |

- Frozen 3DINO alone = the supervised CNN on test (0.647 vs 0.648), and both are slightly
  below clinical alone (0.653). 3DINO + clinical = clinical + CNN (0.675).
- The val→test drop (0.729 → 0.647) is not mostly selection: the CNN dropped
  0.688 → 0.648, while clinical *rose* 0.621 → 0.653. So the val split is easier for
  image scores and harder for clinical ones (±0.04 CIs at 155 events each).
  Selecting among 4 feature sets × 50 penalties adds a little on top.
- Val Spearman: 3DINO η vs CNN η 0.66; vs age 0.25, lung volume 0.26,
  lung mean HU −0.19, slice thickness 0.04. The two image scores mostly carry the same
  signal (as in S6 saliency: lung size/inflation), not scanner artefacts.
- Not computed: paired ΔC (3DINO + clinical vs clinical) with a CI. This branch's S5
  has no paired comparison, and test predictions are only read by S5.

## 2026-10-26: DINOv3 comparison (branch `ssl-dinov3-slices`)

**Search: is there a 3D DINOv3?** Meta's DINOv3 is 2D only. Third-party 3D versions with
weights: FlexiCT-3D (DINOv3-initialised, 2D→3D inflated, 3D RoPE, Gram anchoring;
266k CTs incl. **132,985 NLST volumes**, so it has seen our test scans; CC BY-NC-ND)
and Dinov3D-Neuro (DINOv3 recipe from scratch, brain MRI only). TAP-CT is DINOv2-based.
**User decision:** no FlexiCT-3D for now; Meta's 2D DINOv3 on each slice, pooled,
same masked input, compared with 3DINO and the CNN. Adapting the 3DINO repo to DINOv3
was scoped (code ≈ nrdg/dinov3d; the cost is pretraining) and not chosen.

**Setup.** Worktree `.claude/worktrees/dinov3-slices` on new branch `ssl-dinov3-slices`
(from `dbacce7`). `env`, `runs`, `models`, `external`, `data/cache`, `data/embeddings`
are symlinks to the main checkout (so the results sit next to the 3DINO runs).
The symlinks are excluded in `.git/info/exclude` (plus `.claude/`).
`env/.venv` + `transformers==4.56.2` (new packages only, nothing upgraded). Meta's
`dinov3` repo fails on Python 3.9 (`float | None` at import).

**Built.** `lungcancer/foundation/s8_embed_dinov3.py`, `slurm/submit_s8_embed.sh` (runs the code of the
checkout it is submitted from, via `$SLURM_SUBMIT_DIR`), `docs/pipeline.md` §9.
- Found and avoided: `transformers` 4.56 `output_hidden_states` gives each layer's
  *input*, and its last entry is not the final layer (4-layer test: entry 4 ≠ any
  layer output). The layers are now run explicitly; this matches
  `model(...).last_hidden_state` exactly (max diff 0).
- Slice images checked (`s8_slices.png` in scratch): lung window, anterior up, patient
  right on image left. Patient 100002: 119/128 slices ≥ 1 % lung.
- CPU smoke, **random weights**, 2 patients, `--save-slices`, into a new directory ✅:
  119 / 96 slices used, all features finite, the saved per-slice [CLS] count = `n_slices`,
  and `cls` = mean of the saved slices. 1 core on the login node: ~6.5 min/patient.
  The real weights are not loaded yet (they await HF access); loading is strict, so the GPU job
  stops at start if they don't match.
- **Real weights** (`models/dinov3-vitl16-pretrain-lvd1689m/`: model.safetensors 1.21 GB,
  config.json, preprocessor_config.json): load **strictly** (no missing or unexpected keys).
  The preprocessor confirms rescale 1/255 + ImageNet mean/std (= S8). RoPE
  shift/jitter/rescale only apply in training mode (eval here). On 6 slices of patient 100002
  (CPU): the explicit forward equals `last_hidden_state`, features are finite, and between-slice
  [CLS] cosine is 0.52–0.92. On slice 64, lung patches resemble each other (cos 0.79)
  far more than the background (0.38): the frozen model separates lung tissue from fill.


## 2026-10-26: S8 run, S7 probes and S5 test results, frozen DINOv3 (masked input)

**S8 run** (job 6309549, gpu-short L40S, 1 h 26 min, 0.31 s/patient, peak RAM 45 GB of 48,
`--save-slices`) → `data/embeddings/dinov3_slices.npz` (402 MB) + `.slices.npy` (4.3 GB).
Verified: pid/row order = `cohort.csv`; 74–128 slices used per patient (median 106); all
finite, no constant dims, all rows unique; in 200 random patients the mean of the saved slices = `cls`
(max diff 9e-5). The features are much less spread than 3DINO's: median between-patient cosine 0.97
(cls) / 0.98 (patch) vs 0.75, and 90 % of variance in 37 / 26 PCs vs 132–265. That fits
a natural-image model on grey slices averaged over ~100 slices: a large shared "CT slice" part,
a small per-patient part. S7 standardises every column, so it is not a problem for the probe.

**S7** as CPU jobs (new `slurm/submit_s7_probe.sh`: short, 4 cores, 16 GB; ~1 min each).
Val C (non-zero coefficients): cls 0.735 (161), **patch 0.740** (107, chosen), cls_patch
0.739 (112), last4 0.735 (46). Every set beats its 3DINO counterpart (0.719–0.729);
the four are within 0.005 of each other. `probe_dinov3_patch_clin`: val 0.736.

**S5 test** (2,452 patients, 155 events):

| run | val C | test C [95% CI] | C after 1 y | AUC 1 y / 5 y |
|---|---|---|---|---|
| `probe_dinov3_patch` | 0.740 | **0.670** [0.630, 0.710] | 0.662 | 0.695 / 0.669 |
| `probe_3dino_cls_patch` | 0.729 | 0.647 [0.609, 0.688] | 0.653 | 0.629 / 0.643 |
| `cosine` (CNN) | 0.688 | 0.648 [0.604, 0.689] | 0.653 | 0.631 / 0.645 |
| `probe_clinical` | 0.621 | 0.653 [0.612, 0.693] | 0.653 | 0.654 / 0.654 |
| `probe_dinov3_patch_clin` | 0.736 | **0.687** [0.649, 0.726] | 0.675 | 0.724 / 0.689 |
| `probe_3dino_cls_patch_clin` | 0.735 | 0.675 [0.638, 0.713] | 0.679 | 0.664 / 0.672 |

Reading: the 2D natural-image DINOv3 is the best encoder so far on every test metric, alone
and with the clinical variables, about +0.02 C over 3DINO and the CNN. But each CI is about ±0.04,
so this is not shown to be a real difference; that needs a paired bootstrap ΔC on the same
test patients (an S5 extension, not yet built). As before, val → test drops for the image models
and not for clinical (split effect). One explanation to test: resolution. DINOv3 sees each slice
at 1.25 mm (288 patches × ~106 slices ≈ 30k tokens per patient), while 3DINO sees 576 tokens of
2.5 mm, so "which pretraining" is mixed up with "how fine the input is". `--scale 1` (2.5 mm,
72 patches per slice) would separate the two.

**Built next (same day).** `s5_evaluate.py --compare OTHER ...`: paired ΔC = C(run) − C(other)
on the same patients, CI and two-sided p from 1,000 bootstrap resamples shared by both runs →
`eval/compare.csv`. Synthetic check (scratch runs, not NLST): a run against itself gives ΔC 0, p 1;
signal vs noise gives ΔC 0.13–0.15 with the CI far from 0; a moderately weaker score gives ΔC 0.04–0.07.
Prepared the resolution control: S8 `--scale 1` (2.5 mm slices, 72 patches each) →
`data/embeddings/dinov3_slices_s1.npz`, then S7 on all four feature sets.

## 2026-10-27: S8 `--scale 1` run; submit-script path bug

S8 `--scale 1` (job 6339819, 21 min 47 s, 0.075 s/patient) ✅, verified: same order and
slices as scale 2 (74–128, median 106), finite, no constant dims, rows unique; median
between-patient cosine 0.963 (cls) / 0.972 (patch), 90 % variance in 47 / 36 PCs.
**Bug (mine):** `submit_s8_embed.sh` (and `submit_s6_embed.sh`) ran the script from `src/`,
so the relative `--out data/embeddings/dinov3_slices_s1.npz` landed in `src/data/embeddings/`
and the 4 dependent S7 jobs (6339820–3) failed with FileNotFoundError. File moved to
`data/embeddings/`; both submit scripts now run from the repo root, like `submit_s7_probe.sh`.
S7 on the scale-1 features (jobs 6491096–9, CPU) — val C (non-zero): **cls 0.731** (51, chosen),
patch 0.728 (36), cls_patch 0.730 (52), last4 0.730 (96). Scale 2 gave 0.735–0.740; 3DINO
0.719–0.729. At the same 2.5 mm resolution, DINOv3 ≈ 3DINO on val (cls_patch 0.730 vs 0.729):
most of DINOv3's val edge seems to come from the finer input. All differences are within noise; S5 next.

**S5 + paired ΔC** (jobs 6491206–8; 1,000 shared bootstrap resamples; test 2,452 patients, 155 events).
`probe_dinov3s1_cls` test C 0.671 [0.628, 0.714], C after 1 y 0.669, AUC 1 y / 5 y 0.679 / 0.672.

| run − other | test ΔC [95% CI] | p |
|---|---|---|
| DINOv3 s1 − DINOv3 s2 (`probe_dinov3s1_cls` − `probe_dinov3_patch`) | +0.002 [−0.020, 0.023] | 0.89 |
| DINOv3 s2 − 3DINO | +0.023 [−0.006, 0.053] | 0.12 |
| DINOv3 s1 − 3DINO | +0.024 [−0.006, 0.057] | 0.12 |
| DINOv3 s2 − CNN (`cosine`) | +0.022 [−0.010, 0.056] | 0.18 |
| DINOv3 s2 − clinical | +0.016 [−0.033, 0.070] | 0.50 |
| DINOv3 s2 + clin − 3DINO + clin | +0.012 [−0.015, 0.038] | 0.36 |
| DINOv3 s2 + clin − clinical | +0.034 [−0.005, 0.075] | 0.08 |

Reading: **no test difference is significant.** Resolution does not matter on test (s1 = s2;
the 0.01 val gap was noise), so the val hint that DINOv3's edge comes from the finer input is not
confirmed. DINOv3 leads 3DINO and the CNN by ~0.02 in every comparison (p 0.12–0.18) and,
with clinical, is closest to beating clinical alone (p 0.08). With 155 test events the paired
ΔC CI is ±0.03, too wide to resolve gaps of 0.02. On val every image model beats clinical
by 0.11–0.12 (p < 0.001), but clinical is unusually low on val (0.62 vs 0.65 on test).
