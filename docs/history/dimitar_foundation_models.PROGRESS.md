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

## 2026-11-02: S8-full, frozen DINOv3 on the full CT (branch `ssl-dinov3-fullct`)

**Request.** Same DINOv3 as S8, but on the full CT instead of the lung-masked cache, at high
resolution if the cost is acceptable. **User decisions:** axial ("horizontal") slices so it stays
comparable with S8; contrast as Claude recommended (3 windows as RGB); fixed box. Runs: the old
2.5 mm resolution and native 1 mm pixels / 2 mm slices. Claude may run CPU scripts itself; the user
submits the GPU jobs.

**Setup.** Worktree `.claude/worktrees/dinov3-fullct`, branch from `ssl-dinov3-slices` ea75eec.
`env`, `external`, `models`, `runs`, `data/cache`, `data/embeddings` are symlinks to
`/home/dimitarnizamov/aura_thymus/student_pipeline/` (as in the other worktrees).

**Cost estimate** (from S8's measured ~100k tokens/s on an L40S, the same at 72 and 288
tokens/slice): 2.5 mm ≈ 128 slices × 80 patches ≈ 10k tokens/patient; 1 mm ≈ 150 × 500 ≈ 75k
→ ~0.75 s/patient, ~3.4 GPU-h, so 6 shards on gpu-short (2 h limit, 1 node: 8 L40S, 64 cores).
The source CTs are 1 × 1 × 2 mm; the scanned field of view is ~290–410 mm across.

**Built.** `lungcancer/foundation/s8_embed_fullct.py` (design in `docs/pipeline.md` §10), `slurm/submit_s8_fullct.sh`
(array; 12 cores, 10 loader workers); S7 accepts `--feature-set patch_lung`.
- Body mask v1 (3D largest component + 2D fill) kept the curved table top where it touches the
  back and filled the air under the back (seen in the QC zoom of 126000 / 133073). v2: per-slice
  3 mm opening → largest component → grow back within threshold → fill holes; follows the skin.
  A vectorised 3D version was slower (4–5.7 s vs 2.8–3.8 s) and is not used.
- Loader cost on the overloaded login node (load avg 75 on 16 cores), per patient at 1 mm:
  read 0.8 s, crop 0.3, body mask 3.4, lung map 0.6 s; at 2.5 mm: read 0.5, resample 0.8,
  body 0.3 s. The crop path stays int16 (the float/int16 round trip cost 0.7 s); the resampled
  path stays float32 (exact S2 values).
- Found: the old S8 `.npz` stores `pid` as an object array (needs `allow_pickle`); S8-full saves
  it as a string array so the shard merge loads without pickle.

**Checks (CPU, login node).**
- S2 reproduced: 2.5 mm, 360 mm box, 5 random patients → mapped lung mask == cache > 0 and
  `encode_hu` of the new resampling == the cache, max |diff| 0.
- 1 mm crop: centre voxel == native voxel; dilated lung volume on the 1 mm grid within 3 ml of the
  cache's (5,199–8,023 ml); 0 lung voxels outside the body mask.
- Old features reproduced: the new model path fed §9's masked input (pids 100002, 114760) gives
  identical images (max diff 0), the same slices (119, 101), and cos(cls) 0.99998 / 0.99997,
  cos(patch_lung, old patch) 0.99998, cos(last4) 0.99999 against `dinov3_slices_s1.npz`
  (fp32 CPU vs bf16 GPU).
- QC figures `results/figs/s8_fullct_inputs_3win_1mm.png`, `results/figs/s8_fullct_inputs_lung_2.5mm.png`:
  anterior up, patient right on the left, liver on the image left; slice index 0 = inferior.
- CLI smoke (CPU, real weights, `--limit 4 --n-shards 2`, 2 workers, 2.5 mm `lung`): both shards +
  `--merge` OK; 117–125 slices/patient (vs 101–119 lung slices in S8); features finite, `pid` saved
  as `<U6`. ~105 s/patient of CPU model time (GPU: ~0.1 s). Full-CT vs masked S8 features of the
  same patients: cos(cls) 0.55–0.60, cos(patch_lung, old patch) 0.71–0.74, so the unmasked chest
  changes the representation a lot; cos(patch, patch_lung) 0.95–0.97 within the new run.

**GPU runs (user, 2026-11-02)**, gpu-short L40S, 12 cores / 10 loader workers. They ran the
then-uncommitted worktree code (the logs say `ea75eec`, the branch base).
- `lung` 2.5 mm (array 7137190, 2 shards): 823 / 885 s. `3win` 2.5 mm (7137192): 796 / 778 s.
  0.10 s/patient, limited by the loaders (~0.8–1.0 s per CT per worker); model 0.09 s/patient.
- `3win` 1 mm (7137200, 6 shards): shard 0 took 2,010 s; 0.74 s/patient, limited by the GPU
  (model 0.72 s; loader 1.7 s per CT per worker); 149–157 slices. That is ~3.4 GPU-h in total,
  as estimated.
- Merged (`--merge`) and verified, both 2.5 mm files: pid/row order = `cohort.csv`; 80–128 slices
  (median 122); ≥ 154 lung patches for every patient (no `patch_lung` fallback); all finite, no
  constant dims. Median between-patient cosine is 0.96–0.98 (lung) and 0.97–0.98 (3win); 90 %
  of variance is in 41–54 PCs (S8 masked: 0.963/0.972, 36–47 PCs). The 4 CPU-smoke patients match
  the GPU features at cos ≥ 0.99998. Shards deleted.
- **Data finding (upstream, not ours):** exactly one pair of rows is identical, 107725 (train)
  and 133764 (val). Different series UID, age, follow-up and smoking, both event 0, both GE
  LightSpeed Plus. Their `derived/ct_1x1x2mm/{pid}_yr0.nii.gz` files are byte-identical (md5
  9519b829…); the TotalSegmentator masks differ slightly, so the S2 cache rows (and the old S8
  features) differ only a little. One of the two CTs on disk is the wrong scan. Kept in the cohort
  (one train, one val, no event) so all branches share the same patients; to be reported to the
  data owner.

**S7 on the 2.5 mm full-CT features** (login node, CPU, 1–2 min each). Val C (non-zero coefficients):

| feature set | full CT `lung` 2.5 mm | full CT `3win` 2.5 mm | S8 masked 2.5 mm (`s1`) | S8 masked "1.25 mm" (`s2`) |
|---|---|---|---|---|
| cls | 0.722 (154) | 0.702 (190) | **0.731** | 0.735 |
| patch (body / lung in S8) | 0.706 (113) | 0.696 (141) | 0.728 | **0.740** |
| cls_patch | 0.721 (139) | 0.700 (195) | 0.730 | 0.739 |
| last4 | 0.719 (299) | 0.705 (194) | 0.730 | 0.735 |
| **patch_lung** | **0.733** (178) | **0.715** (138) | — | — |
| chosen + `--clinical` | 0.732 (185) | 0.714 (138) | — | 0.736 |

(clinical alone 0.621 on val.) Val-chosen: `probe_fct_lung25_patch_lung`, `probe_fct_3win25_patch_lung`.
Reading (val only, differences of 0.01–0.02 are within noise):
- The whole chest does not help on val. The best full-CT probe (0.733) equals the masked one at
  the same resolution (0.731).
- Pooling over the whole body (`patch`) is the worst set in both runs, and lung-only pooling
  (`patch_lung`) the best (+0.02–0.03). Whatever DINOv3 gets from outside the lungs, the probe
  cannot use it.
- `3win` is ~0.02 below grey `lung` on every set. The colour encoding seems to hurt a
  natural-image model more than the extra soft-tissue contrast helps.
- The clinical variables add nothing on val (as in S8: clinical is weak on val).

**1 mm run** (array 7137200): 6 shards 2,010–2,069 s each, 0.74 s/patient (model 0.71 s, GPU-bound).
Merged + verified: order = cohort; 100–160 slices (median 153); ≥ 1,460 lung patches (median
12,841); finite, no constant dims; between-patient cosine 0.982–0.988, 90 % variance in 27–43 PCs;
the same single duplicate pair (107725 / 133764). Shards deleted.
S7 val C (non-zero): cls 0.726 (382), patch 0.714 (425), cls_patch 0.722 (341), last4 0.723 (393),
**patch_lung 0.741** (168, chosen); + `--clinical` 0.738 (337). Chosen penalties are inside the grid
(index 34–47 of 49, val C falling at the end).

**All full-CT probes, val C** (masked S8 for reference: `s1` 2.5 mm best 0.731, `s2` best 0.740):

| run | cls | patch | cls_patch | last4 | patch_lung | chosen + clin |
|---|---|---|---|---|---|---|
| `lung` 2.5 mm | 0.722 | 0.706 | 0.721 | 0.719 | **0.733** | 0.732 |
| `3win` 2.5 mm | 0.702 | 0.696 | 0.700 | 0.705 | **0.715** | 0.714 |
| `3win` 1 mm | 0.726 | 0.714 | 0.722 | 0.723 | **0.741** | 0.738 |

Reading (val, ±0.01–0.02 is noise):
- At the same 2.5 mm, `3win` is ~0.02 below grey on every set.
- Real 1 mm resolution lifts `3win` by +0.02–0.03 on every set, to the best val C so far (0.741),
  level with masked `s2` (0.740).
- In every run, lung-only pooling beats whole-body pooling by 0.02–0.03. The val gains come from
  seeing the lungs better (resolution, context), not from tissue outside them.
- S5 on test for `probe_fct_{lung25,3win25,3win1}_patch_lung` (+ `_clin`) waits for the user's OK.

**S5 test + paired ΔC** (user OK; 6 CPU jobs 7224840–5 on `short`, 2–3 min each; test 2,452 patients,
155 events; 1,000 shared bootstrap resamples; p two-sided).

| run | val C | **test C [95% CI]** | C after 1 y | AUC 1 / 2 / 3 / 5 y |
|---|---|---|---|---|
| `probe_fct_lung25_patch_lung` | 0.733 | **0.697** [0.659, 0.735] | 0.691 | 0.714 / 0.670 / 0.691 / 0.702 |
| `probe_fct_3win25_patch_lung` | 0.715 | 0.683 [0.644, 0.720] | 0.679 | 0.692 / 0.657 / 0.674 / 0.683 |
| `probe_fct_3win1_patch_lung` (val-chosen run) | 0.741 | 0.680 [0.644, 0.718] | 0.677 | 0.689 / 0.658 / 0.671 / 0.678 |
| `probe_fct_lung25_patch_lung_clin` | 0.732 | **0.705** [0.667, 0.742] | 0.696 | 0.732 / 0.694 / 0.709 / 0.709 |
| `probe_fct_3win25_patch_lung_clin` | 0.714 | 0.695 [0.656, 0.730] | 0.688 | 0.717 / 0.683 / 0.698 / 0.697 |
| `probe_fct_3win1_patch_lung_clin` | 0.738 | 0.683 [0.644, 0.719] | 0.676 | 0.707 / 0.665 / 0.676 / 0.680 |
| ref: masked S8 `s2` / `s1`, 3DINO, CNN `cosine`, clinical-3 | | 0.670 / 0.672 / 0.647 / 0.648 / 0.654 | | |

| run − other (test) | ΔC [95% CI] | p | val ΔC |
|---|---|---|---|
| full `lung` 2.5 − masked `s1` (what the unmasked chest adds) | +0.025 [−0.003, +0.053] | 0.10 | +0.002 |
| full `lung` 2.5 − masked `s2` | +0.027 [−0.000, +0.056] | 0.05 | −0.008 |
| `3win` 2.5 − `lung` 2.5 (what 3 windows add) | −0.014 [−0.038, +0.011] | 0.25 | −0.018 |
| `3win` 1 mm − `3win` 2.5 (what 1 mm adds) | −0.003 [−0.030, +0.025] | 0.83 | +0.026 |
| `3win` 1 mm − masked `s2` | +0.010 [−0.017, +0.038] | 0.46 | +0.001 |
| `3win` 1 mm − 3DINO / − CNN | +0.033 / +0.032 (CIs to −0.001) | 0.06 / 0.06 | |
| `3win` 1 mm − clinical-3 | +0.026 [−0.024, +0.079] | 0.27 | +0.120 |
| full `lung` 2.5 − clinical-3 | +0.043 [−0.007, +0.097] | 0.09 | +0.112 |
| `lung` 2.5 + clin − clinical-3 | **+0.051 [+0.010, +0.094]** | **0.016** | +0.111 |
| `3win` 2.5 + clin − clinical-3 | +0.042 [+0.000, +0.080] | 0.046 | +0.094 |
| `3win` 1 mm + clin − clinical-3 | +0.030 [−0.019, +0.079] | 0.19 | +0.117 |
| `lung` 2.5 + clin − masked `s2` + clin | +0.017 [−0.006, +0.044] | 0.14 | −0.005 |

Reading:
- All three full-CT probes (0.680–0.697) score above every earlier image-only model on test (best
  so far 0.672), but no paired difference against an earlier model is significant.
- Val and test **disagree on the ranking**: val put `3win` 1 mm first (0.741), test puts it last
  of the three (0.680) and grey 2.5 mm first (0.697). The val-chosen result is therefore 0.680, not
  0.697. The 1 mm gain on val (+0.026) is gone on test (−0.003): resolution again does not
  transfer (as S8 `s1` vs `s2`, and the Sybil-grid CNN after 1 y).
- Consistent on val and test: `3win` is not better than grey at 2.5 mm (−0.018 / −0.014).
- Grey full CT 2.5 mm + clinical beats clinical-3 with a CI above 0 (+0.051, p 0.016), the first
  frozen probe to do so. But it is one of three runs picked after seeing test, so it is a hypothesis
  for the S9 cross-validated probes (1,034 events), not a result.

## 2026-11-02: housekeeping, shared store

**User decisions:** cluster only (no GitHub: `BRP1` is a public repo); delete the merged S2 chunk
folders; commit open work; keep all worktrees for now. CPU jobs run on the cluster (Slurm), not
on the login node.

- **Committed** open work: `ssl-dinov3-fullct` f2abcb0 (S8-full), `ssl-dinov3-slices` 692e478
  (S9 CV probes, code only, not run), `cnn3d-sybil-grid` b8439a9 (Sybil-grid CNN). Nothing pushed.
- **Deleted** `data/cache/chunks` (37 GB) and `chunks_1p4mm` (116 GB), after checking that both
  merged caches are complete: shapes (16,543 rows), index columns, and rows of chunks 017 and 039
  are identical to the merged rows. Kept: `lungs_u8.npy`, `lungs_1p4mm_u8.npy` (124 GB),
  `3dino.tokens.npy`, `dinov3_slices.slices.npy`; Plamen's `rounds_chunks` and `runs/dino` are his.
- **Store** (`docs/pipeline.md` §11): `data/embeddings`, `runs`, `models`, `external` renamed into
  `/faststorage/project/aura_thymus/student_store/` (same filesystem, instant) with symlinks left in
  the main checkout; my worktrees' symlinks now point at the store, with the `/faststorage` spelling
  (some used `/home/dimitarnizamov/aura_thymus`, the same directory, which other users cannot
  resolve). `/data/external` added to `.git/info/exclude`. `data/cache` and `data/external` stay in
  the main checkout for now: Plamen's `joint-multiround` S4 jobs (one running, two queued) read
  them through the old path, and a rename could break a file open mid-run.
- **`lungcancer/store.py`**: write-once `save_npz` (refuses an existing path, writes a temp file then
  renames it) and `register` (provenance sidecar `<file>.json`, file + sidecar read-only), `catalog`,
  `verify`. S8-full uses it: it refuses an existing `--out` before loading the model, and `--merge`
  checks the result, records the shards' provenance and deletes the shards. Smoke-tested on fake
  data: sidecar contents, modes 0444, refused overwrite, sha256 verify, CLI merge of 2 shards,
  early refusal of an existing `--out`.
- **Backfilled sidecars** (CPU job 7224848, 1 min 24 s) for the 8 existing embedding files from their
  job logs (producer marked `"backfilled"`; code commit = the one the job log printed, `+dirty` where
  the code was committed later, with `code_committed_in`). All 8 are now 0444; `store.py catalog`
  lists them (25.6 GB in total).

## 2026-11-02: S9 5-fold CV of every frozen probe (user: "run k folds to be sure")

S9 brought over from `ssl-dinov3-slices` (31a086b), plus `--clinical5` and `harrell_c_fast` (identical
to sksurv's C on 300 random cases incl. tied times/η and bootstrap duplicates). 20 CPU jobs
(7224850–69, 12 s – 6 min each) + `s9_cv_compare.py` (7224870, 9 min, 1,000 within-fold resamples).
All 16,345 patients, 1,034 events, 5 folds (60/20/20 per fold); per fold the feature set and penalty
are chosen on the val fold. `runs/cv_*/`, comparison `runs/cv_compare/{summary,pairs}.csv`.

| encoder (input) | alone | + clinical-3 | + clinical-5 |
|---|---|---|---|
| clinical only | — | 0.643 [0.626, 0.660] | 0.651 [0.633, 0.667] |
| 3DINO (masked lungs, 2.5 mm) | 0.682 | 0.698 | 0.698 |
| DINOv3 masked, 2.5 mm px (`s1`) | 0.688 | 0.702 | 0.702 |
| **DINOv3 masked, upsampled 1.25 mm px (`s2`)** | **0.702** [0.686, 0.717] | **0.710** | **0.710** |
| DINOv3 full CT, grey, 2.5 mm | 0.689 | 0.698 | 0.699 |
| DINOv3 full CT, 3 windows, 2.5 mm | 0.678 | 0.687 | 0.688 |
| DINOv3 full CT, 3 windows, 1 mm | 0.697 | 0.703 | 0.698 |

C = mean over the 5 test folds of the within-fold Harrell C (CI ±0.016). C after 1 y tracks C within 0.01.
For the three masked encoders, + clinical-5 is identical to + clinical-3 (η equal to 1e-15): the elastic
net never gives lung volume or mean lung HU a coefficient, because the masked-lung features already
carry them. On the full-CT features it sometimes does.

Paired ΔC (95% CI, two-sided p; same patients and resamples):

| question | ΔC | p | S5 test said |
|---|---|---|---|
| unmasked chest: full grey 2.5 − masked `s1` | +0.001 [−0.012, +0.013] | 0.87 | +0.025 (p 0.10) |
| 3 windows: `3win` 2.5 − grey 2.5 | −0.011 [−0.021, −0.001] | 0.03 | −0.014 (p 0.25) |
| resolution, full CT: `3win` 1 mm − `3win` 2.5 | **+0.019 [+0.009, +0.031]** | <0.001 | −0.003 (p 0.83) |
| resolution, masked: `s2` − `s1` | **+0.014 [+0.006, +0.024]** | <0.001 | +0.002 (p 0.89) |
| full `3win` 1 mm − masked `s2` | −0.005 [−0.016, +0.008] | 0.43 | +0.010 (p 0.46) |
| full grey 2.5 − masked `s2` | −0.013 [−0.026, −0.001] | 0.03 | +0.027 (p 0.05) |
| DINOv3 `s2` − 3DINO | **+0.020 [+0.008, +0.033]** | <0.001 | +0.023 (p 0.12) |
| DINOv3 `s1` − 3DINO (both 2.5 mm) | +0.005 [−0.007, +0.017]; after 1 y +0.019 [+0.005, +0.032] | 0.38; 0.01 | |
| image alone − clinical-5: `s2` / `3win` 1 mm / grey 2.5 / 3DINO | +0.051 / +0.046 / +0.038 / +0.031 (all CIs > 0) | <0.001 | n.s. |
| image + clin-5 − clinical-5 (added value), all 6 encoders | +0.037 … +0.059 (all CIs > 0; after 1 y +0.037 … +0.053) | <0.001 | |
| `s2` + clin-5 − `3win` 1 mm + clin-5 | +0.012 [+0.002, +0.022] | 0.03 | |

Reading (with ~6.7× the events of the test split):
- **Frozen image features clearly add to the clinical variables**: +0.04–0.06 C over clinical-5 for
  every encoder, also for cancers after year 1. The single test split could not show this.
- **Finer tokens help (+0.014–0.019)**, both for the masked input (upsampled 2.5 mm data!) and for the
  full CT at real 1 mm. Since upsampled 2.5 mm data does as well as real 1 mm (`s2` vs `3win` 1 mm,
  −0.005, n.s.), the gain is from smaller patches (20 / 16 mm instead of 40 mm), not from finer
  scanner detail. The "resolution does not matter" reading of S5 was an underpowered test.
- **The rest of the chest adds nothing** (+0.001 at equal resolution and window); **3 windows hurt
  slightly** (−0.011). The S5 hint that the unmasked chest helps (+0.025) was noise.
- **DINOv3 > 3DINO** (+0.020), mostly after year 1. **Best: DINOv3 on the masked lungs, upsampled
  (`s2`), 0.702 alone, 0.710 with clinical.**
- Caveats: CV re-uses the test patients (S5 stays the single held-out result); 20 runs and many pairs,
  p not adjusted (the main contrasts have p < 0.001); the CNNs are not in it (5 GPU retrains each).

## 2026-11-02: anomaly pooling, branch `ssl-dinov3-anomaly` (S10 built)

**Request.** Start the anomaly-pooling branch (agreed design: AnomalyDINO-style nearest-neighbour
distance of each lung token to a zone- and scanner-matched normal reference; full CT in, lung tokens
scored; positive control on T0 nodules first). Settings from the S9 CV: 1 mm, grey lung window.
Worktree `.claude/worktrees/dinov3-anomaly` (from `ssl-dinov3-fullct` 2e2e6a2), symlinked to the store.

**Facts found.**
- Every cohort patient has a TotalSegmentator `seg.nii.gz` on the CT's own grid (same shape and
  affine). Labels 10/11 lie at negative RAS x (patient left), 12–14 at positive x (right); 10 above 11,
  12 above 14; 13 is the smallest: TotalSegmentator v2 order (10 LUL, 11 LLL, 12 RUL, 13 RML, 14 RLL).
- `ctab` code 51 (non-calcified nodule ≥ 4 mm) at T0: 27.8 % of cohort patients (same in every split),
  58 % of future cancers vs 26 % of controls. 8,275 train patients have none (reference pool). Lobe of
  the epicentre is given for all but 34 (RUL 1,821, LUL 1,111, RLL 1,799, LLL 1,487, RML 995, lingula 316);
  attenuation: soft tissue 5,654, ground glass 1,157, mixed 326.
- Scanner groups (manufacturer × kernel): GE STANDARD 8,630, Siemens B30f 4,444, Philips C 1,321,
  Toshiba FC51 700, Siemens B50f 536, Toshiba FC10 267, GE BONE 184, Philips B 166, then ≤ 39.

**Built.** `lungcancer/anomaly/s10_embed_tokens.py` + `submit_s10_tokens.sh` (`docs/pipeline.md` §13): `--fit-pca`
(exact token covariance over all lung tokens of 256 train patients, eigh), the embed (per shard:
raw float16 PCA-128 tokens in a `.tokens.bin` + metadata `.npz`; lobe from the native seg crop, edge
distance from a 2.5 mm EDT of the S2 mask), and `--merge` (streams the shards into one memory-mappable
`.tokens.npy`, checks sizes and pid order, registers both files, deletes the shards). Single-shard runs
also write shard files, so they need `--merge --n-shards 1`.

**Smoke (CPU job 7224907, 17 min; real weights; 3-patient PCA, 4 patients in 2 shards, merge):**
- 128 PCs keep 90.3 % of the token variance in the 3-patient pilot (64: 84.9 %, 256: 94.6 %).
- Tokens kept per patient = S8-full `n_lung_patches` exactly (17,503 / 12,624 / 13,442 / 16,285).
- Re-run of 100002 with `--window 3win`: `patch_lung` vs the stored S8-full GPU feature, cos 0.99999.
- Lobes: left lobes at mean column 16–17, right lobes 6.5–7.6 (25 columns, 0 = patient right); upper
  lobes higher (z 101–110 vs 58–66); 0.6 % rim tokens without a lobe. `lung_pct` 50–100; `edge_mm`
  median 13 mm (5–95 %: 3–36). Projected token variances equal the PCA eigenvalues.
- Merge: offsets right, float16 finite, sidecars written, shards deleted; an existing `--out` is refused.
  ~105 s/patient on CPU (GPU estimate ~0.6 s/patient, ~30 min per shard of 2,725).

## 2026-11-03: S10 run, S11 + S12 built

**S10 GPU runs (user).** PCA job 7224923 (3 min 35 s): all 3,344,742 lung tokens of 256 random train
patients; variance kept by 32 / 64 / 128 / 256 PCs: 0.756 / 0.828 / 0.885 / 0.933. Array 7224924
(6 shards, 31.6–32.8 min each, 0.69 s/patient, GPU-bound: model 0.66 s, loader 2.5 s per CT per
worker). Merge as CPU job 7224969 (3 min 47 s, MaxRSS 24 GB): `dinov3_tokens_lung_1mm.tokens.npy`
(213,930,903 × 128 float16, 54.8 GB) + `.npz` (1.4 GB), both registered; shards deleted. Empty stderr.
**Verified** (CPU job 7224981): pid/row order = cohort; offsets consistent; tokens per patient
1,460–27,352 (median 12,841); 75–160 lung slices (median 137); lobe shares none/LUL/LLL/RUL/RML/RLL
0.006 / 0.239 / 0.228 / 0.203 / 0.082 / 0.242; 200k sampled tokens finite, their per-dimension variance
= the PCA eigenvalues; `patch_lung` vs S8-full 3win 1 mm cos 0.976–0.988 (only the window differs).
Token counts equal S8-full's `n_lung_patches` for 16,344 of 16,345 patients; 211953 has one more
(8,897 vs 8,896), because S8-full skipped slices with < 5 % body and S10 embeds every slice with a
lung token.

**S11 built** (`lungcancer/anomaly/s11_anomaly.py`, `submit_s11_anomaly.sh`; `docs/pipeline.md` §13).
- First smoke (CPU, 300 patients) failed its own check (d1 = 3): a cell whose only reference patient
  was the query patient had nothing left after masking the own tokens. Now a cell needs ≥ 20 reference
  patients, else it uses its zone over all scanner groups (never in the full cohort: the smallest
  scanner group has ~100 reference patients), and a query with < k valid neighbours stops the job.
- The bank was first gathered cell by cell with scattered memmap reads (up to 80 passes over 55 GB in
  the full run); now its rows are chosen from the metadata and read in one sequential pass.
- Smoke (CPU job 7224990, 300 patients, 3.9 M tokens, 5 min): `d1` = brute-force nearest neighbour over
  all reference tokens of the cell (300 random tokens, max |diff| 0.0001); median `d1` of reference
  patients (leave-own-out) 0.1002 vs others 0.0998, so no own-token leak; `d1` median 0.100, 99th pct 0.212.

**S12 built** (`lungcancer/anomaly/s12_features.py`): 25 features per patient + `patch_lung`; positive control on val
(T0 nodule ≥ 4 mm: AUCs with bootstrap CIs, by size/attenuation, lobe localisation). S7/S9 gain the
feature sets `anomaly` and `patch_lung_anomaly`. Smoke on the 300-patient S11 output runs end to end
(its numbers mean nothing: 60 val patients, 10 with nodules).

## 2026-11-03: S11 run, S12 positive control — anomaly pooling does not find T0 nodules

**S11** (GPU job 7224993, user; 19 min 57 s; MaxRSS 61 GB of 64 → submit script now asks 96 GB):
8,275 reference patients; all 80 cells had ≥ 20 reference patients (no fallback); bank 19.2 M tokens
(per cell 44k–300k). `d1` median 0.088, 99th pct 0.188. A second submission (7224994) was cancelled
before it started; the write-once output was not touched. **S12** features (CPU 7224995, 27 s; RML
missing in 4 patients, filled with the overall value) and positive control (CPU 7224996).

**Positive control (val, 2,451 patients, 27.9 % with a T0 nodule ≥ 4 mm; no cancer labels):**

| score | AUC [95% CI] |
|---|---|
| untrained: top 1 % mean (AnomalyDINO) / max / 99th pct / count above / top 1 % of `dk` | 0.512 / **0.538** / 0.507 / 0.522 / 0.513 (CIs ±0.027) |
| logistic probe on the 25 anomaly features | 0.526 [0.500, 0.551] |
| logistic probe on `patch_lung` (mean of the same tokens) | **0.623** [0.599, 0.647] |
| both | 0.623 (Δ vs `patch_lung` −0.000 [−0.005, +0.005]) |
| age alone | 0.548 |

By largest nodule (that size vs all negatives), top 1 % / anomaly probe / `patch_lung` probe:
4–5 mm 0.45 / 0.48 / 0.57; 6–7 mm 0.51 / 0.52 / 0.63; 8–14 mm 0.51 / 0.51 / 0.62; **≥ 15 mm (77)
0.71 / 0.73 / 0.75**; solid 0.53 / 0.53 / 0.64; ground glass 0.43 / 0.48 / 0.56.
Localisation (679 val patients with a reported lobe): the lobe with the highest anomaly is a reported
lobe in 0.364 (top token's lobe 0.362) vs 0.293 by lobe size.

**Diagnostic (CPU job, val):** the most unusual 1 % of tokens are not edge or artefact tokens: 35 % in
the edge zone (43 % of all tokens), 0.7 % / 2.3 % in the lowest / highest tenth of the lung (10 % each
if uniform), 99.6 % lung. The score does not follow noise or scanner (Spearman with mA −0.00, slice
thickness −0.04, kVp −0.02; group medians 0.185–0.211), and within the largest scanner group the nodule
AUC is still 0.47–0.51. It follows **lung inflation**: Spearman with lung volume −0.36, number of tokens
−0.37, mean lung HU +0.31. Smaller, denser lungs have the most "unusual" tokens.

**Reading.** Against the 16 mm DINOv3 tokens, a 4–14 mm nodule does not make its token unusual next
to the population's vessels and parenchyma (AUC ≈ 0.5); only nodules ≥ 15 mm, which fill a token, are
found (0.71). The patient-level anomaly score mostly measures how dense and compressed the lung is. The
mean-pooled `patch_lung` does better (0.62, flat 0.57–0.63 for 4–14 mm), and the anomaly features add
nothing to it. **By the rule fixed beforehand, the branch stops here**: no cancer evaluation of the
anomaly features. The token store (S10) stays for other uses.

## 2026-11-03: S10 for the T1/T2 screens (overnight store run)

**Request.** Something useful for the store overnight. Chosen: the same S10 lung tokens for the T1 and
T2 screens (longitudinal change was the largest lever in the 2026-11-02 brainstorm; anomaly pooling
against the patient's own earlier scan avoids the population variance that hid the nodules).

**Built.** `s10_embed_tokens.py --year 1|2`: patients = cohort patients with that round's CT and
segmentation; mask and centre rebuilt with S2's exact recipe (`s2_lung_mask`); T0 PCA basis via
`--pca`; per-patient QC (`lung_ml`, `lung_z_mm`, `clipped_frac`, `lung_mean_hu`) and `ok`; an empty
lung mask is recorded instead of stopping the job. `--year 0` is unchanged (S2 cache).

**Smoke (CPU job 7224999, 10 min).**
- T0, 5 random patients: `s2_lung_mask` = the S2 cache voxel for voxel; centre = `lungs_index`;
  `lung_ml` and mean HU = cohort.csv.
- Available: T1 12,383 patients (75.8 %; 620 of 1,034 cancers; train 8,687 / val 1,819 / test 1,877),
  T2 12,347 (482 cancers). CTs without a segmentation: ~2,500 per round (T1 CT 14,893, seg 12,383).
- T1, 4 patients in 2 shards + merge: ok; QC plausible (5.3–7.2 l, 238–300 mm, nothing clipped);
  tokens 12.6k–16.6k vs 12.6k–17.5k at T0; every patient's T1 `patch_lung` is closest to their own T0
  (cos 0.998–0.999 vs 0.98–0.99 to the others); lobes on the right sides.

## 2026-11-09: MedDINOv3 -- weights converted and checked, first look on NLST

**Request.** On a new worktree, look at MedDINOv3 (huggingface.co/ricklisz123/MedDINOv3-ViTB-16-CT-3M,
github.com/ricklisz/MedDINOv3): is it valid on NLST, what does it need, and what new could come from it?
Branch `ssl-meddinov3` from `ssl-dinov3-anomaly` 729e1ef (latest SSL code: S8-full, S9 CV, S10–S12,
store), worktree `.claude/worktrees/meddinov3`, symlinked to the shared store like the others.

**The model** (paper arXiv 2509.02379, README, demo notebook):
- DINOv3 ViT-B/16 continued on CT-3M: 3.87 M axial slices, 16 public segmentation sets
  (abdomen-heavy; chest via TotalSegmentator and MSD Lung; no NLST/LIDC/LUNA).
- Apache-2.0, not gated.
- Evaluated only as a segmentation backbone (nnU-Net + Primus decoder, 896 px); no frozen or
  classification results.
- Input: HU clamped to ±1000, z-scored (65.11 / 178.02), grey ×3.

**Built.**
- `lungcancer/foundation/convert_meddinov3.py`: Meta-format teacher state dict (`weights_only=True`) → transformers
  `DINOv3ViTModel` in `models/meddinov3-vitb16-ct3m/`, with `conversion.json` (rev 20d233b, sha256,
  config). `--check` runs the authors' own vendored dinov3 code (py3.9 via a scratch copy with
  `from __future__ import annotations`) against it:
  - max |Δ| 3.8e-6 with float32 RoPE (exact);
  - token cosine ≥ 0.9995 against their default bf16 RoPE.
- `lungcancer/foundation/s8_embed_fullct.py --window ct`: MedDINOv3's normalisation. Use with `--weights-dir`.
  CPU smoke tests: 2 patients at 2.5 mm (768-d features, finite, provenance written) and
  1 patient at 0.5 mm.
- `lungcancer/foundation/s8_embed_fullct.py --upsample 2`: 2× in-plane bilinear upsampling on the GPU after the 1 mm
  crop. Resampling to 0.5 mm on the CPU workers costs ~60 s/patient/worker for the full box (the
  run would be loader-bound); with `--upsample` the load stays at 1 mm cost. The sample positions
  are identical. Smoke test, 1 patient at 40 mm slice spacing, vs `--pixel-mm 0.5`: `patch_lung`
  cos 0.9992, `patch` 0.9988, `last4` 0.986, `cls` 0.957 (CLS reacts to body-mask edge
  differences).
- `lungcancer/foundation/meddinov3_look.py` → `results/figs/meddinov3_pca.png`: token PCA on 3 train patients.
- `lungcancer/foundation/meddinov3_token_probe.py` → `results/figs/meddinov3_token_probe.json`: leave-one-patient-out token
  readouts, 5 train patients × 6 slices.
- `lungcancer/anomaly/s13_controls.py`: V2 positive controls. T0 `ctab` findings, train-fitted probes, val AUC,
  paired ΔAUC. Not yet run. Val positives: nodule 684, emphysema 749, fibrosis/scar 504,
  cardiovascular 159, adenopathy 52, consolidation 26 (skipped, < 30).

**Found.**
- PCA's top 3 components of MedDINOv3 tokens look like smooth position gradients crossing organ
  borders, which looks worrying. The probes say otherwise:

  | tokens | anatomy bal. acc. | lung mean HU R² | > −500 HU share R² |
  |---|---|---|---|
  | position only | 0.358 | −0.03 | 0.01 |
  | DINOv3-L 1 mm, lung window | 0.777 | 0.831 | 0.871 |
  | MedDINOv3 1 mm | 0.869 | 0.912 | 0.896 |
  | MedDINOv3 0.5 mm | 0.922 | 0.864 | 0.802 |

  Caveats: the anatomy gap is partly DINOv3's lung window, which clips > 150 HU. The sample is
  small.
- Cost on the CPU per slice: MedDINOv3 1 mm 2.1 s vs DINOv3-L 1 mm 7.9 s; MedDINOv3 0.5 mm 10.7 s
  (~1.35× ViT-L 1 mm). On the GPU: ~0.25 s/patient at 1 mm and ~1.1 s/patient at 0.5 mm.

**Proposal** (`docs/directions.md`, "MedDINOv3 on NLST"):
- V1: frozen S8-full + S9 CV at 1 mm and 0.5 mm.
- V2: S13 positive controls.
- Then ideas I1 (8 mm tokens for nodules), I2 (attention-MIL risk maps → lobe localisation of
  future cancer), I3 (T0→T1 self-referenced change; can start on the stored DINOv3 T1/T2 tokens),
  I4 (organ panel), I5 (LoRA fine-tune, last).
- Waiting for the user's go-ahead on the GPU runs.

## 2026-11-10: V1 embeddings ran cleanly (MedDINOv3 full CT, 1 mm and 0.5 mm)

**Runs (user, code `ssl-meddinov3` db1809b, all exit 0, empty stderr).**
- 1 mm: array 7788802, 6 × 26–40 min, 0.41–0.52 s/patient. Loader-bound: load 3.9–4.9 s per
  worker, model 0.26 s.
- 0.5 mm (`--upsample 2`): array 7788804, 8 × 44–61 min, 1.27–1.34 s/patient. GPU-bound: model
  1.25–1.31 s, close to the 1.1 s estimate.
- Merges 7788803 / 7788805 → `data/embeddings/meddinov3_fullct_ct_{1mm,0p5mm}.npz`; shards deleted.

**Verified.**
- Files: `store.py verify` sha256 ok; provenance has a clean tree at db1809b and the current
  `cohort.csv` md5.
- Order and values: pid and row order equal `cohort.csv`; every feature is finite with no zero rows.
  The only duplicate `patch_lung` row is the known byte-identical CT pair 107725 / 133764.
- Counts:
  - `n_slices` is identical between the two runs and equals DINOv3 `fullct_3win_1mm` (100–160,
    median 153);
  - 1 mm `n_lung_patches` equals DINOv3 1 mm for every patient (same grid and lung mask);
  - 0.5 mm / 1 mm lung-patch ratio 3.98–4.13 (1st–99th pct).
  - No patient without lung patches.
- 1 mm vs 0.5 mm: per-patient `patch_lung` cosine 0.989–0.993.
- Reproduction: patient 102998 re-embedded on the CPU (float32) vs the GPU (bf16) value:
  `patch_lung` / `patch` cos 0.999997, `last4` 0.99997, `cls` 0.99988. The CPU vector's nearest
  stored patient is itself (2nd nearest 0.992).
- Sanity readouts (ridge on `patch_lung`, train → val; no outcome):

  | target | MedDINOv3 1 mm | MedDINOv3 0.5 mm | DINOv3-L 3win 1 mm |
  |---|---|---|---|
  | lung volume R² | 0.980 | 0.981 | 0.973 |
  | mean lung HU R² | 0.964 | 0.964 | 0.939 |
  | age R² | 0.587 | 0.591 | 0.537 |

  The features are not collapsed: the median |cos| between random patients after centring is
  0.23 / 0.24 / 0.21.

**Not yet run:** the S13 DINOv3 baseline job (it does not appear in sacct). Next: S9 CV on both files
and S13 controls, all CPU.

## 2026-11-16: continued SSL of MedDINOv3 on NLST (S16) -- built and smoke-tested

**Request.** "On a new worktree, test train the meddinov3 to see if we will see an improvement over the
untrained one. On a small subset of full CTs, that will not run for 5 days, something light." The user
chose label-free continued SSL over supervised Cox fine-tuning. SSL keeps the comparison like-for-like:
same S8-full embedding and S9 CV, no label leakage. Branch `ssl-meddinov3-adapt` from `ssl-meddinov3`
1d43c3d, worktree `.claude/worktrees/meddinov3-adapt`, symlinked to the shared store.

**Baseline to beat (S9 CV, 16,345 patients, 1,034 events):** frozen MedDINOv3 1 mm 0.701 (+ clinical-5
0.704); 0.5 mm 0.703 / 0.706; DINOv3-L masked s2 0.702 / 0.710.

**Built.**
- `lungcancer/foundation/s16_ssl_slices.py` + `submit_s16_slices.sh` (CPU): 1,000 train patients × 32 slices, one per lung
  band, S8-full volume, int16 HU (~8 GB), lung box and 16-px lung patches.
- `lungcancer/foundation/s16_ssl_train.py` + `submit_s16_ssl.sh` (GPU): DINO + iBOT + KoLeo, the recipe in `docs/pipeline.md`
  §15.
  - The checkpoint has no DINO/iBOT heads (checked: the `teacher` dict is the backbone only), so new
    heads train for 500 iterations with the backbone frozen.
  - All slices sit on the GPU and the crops are cut there.
  - Drift and collapse are monitored on 32 fixed full slices.
  - The EMA teacher is saved as an HF directory at 3,000 and 6,000 iterations.

**Checked (login node, CPU).**
- Slices: 3 patients in 10 s with 3 workers; index and lung boxes plausible.
- Training: a 4-iteration run (2 frozen) wrote both checkpoints and `training.json` (git, data
  sidecar sha256).
- Fix: KoLeo's in-place diagonal on the `cdist` output broke backward once the backbone was unfrozen.
- S8-full embeds one patient with the adapted weights (strict load ok).
- Crops (`results/figs/s16_crops.png`): lung-centred, ~1 mm, HU within [−1000, 1000], air padding.

**Estimate.** ~26 TFLOP/iteration at batch 64 → ~0.5 s/it on an L40S → ~1 h for 6,000 iterations
(the log prints s/it). Then the 1 mm embedding array: 6 × ~30 min, as the V1 run.

**Next (user):** S16a → S16b → S8-full 1 mm + merge → S9 (alone, + clinical-3, + clinical-5) →
`s9_cv_compare.py` against `cv_med_1mm*`. Optional: embed `-it3000` too (dose response).

## 2026-11-24: S16 result -- continued SSL gives no significant gain

`s9_cv_compare.py --runs cv_clinical5 cv_med_1mm cv_medssl_1mm cv_med_1mm_clin5 cv_medssl_1mm_clin5
--name cv_compare_medssl` (5-fold CV, 16,345 pts, 1,034 events, 1000 paired bootstraps):

| run | C | C after 1 y |
|---|---|---|
| frozen MedDINOv3 1 mm | 0.701 | 0.691 |
| + NLST SSL (6k its) | 0.704 | 0.702 |
| frozen + clinical-5 | 0.704 | 0.695 |
| SSL + clinical-5 | 0.708 | 0.706 |

SSL − frozen: +0.003 [−0.005, +0.012], p 0.42 (with clinical-5: +0.004 [−0.003, +0.013], p 0.25).
Not significant; the after-1-year C moves more (+0.011) but was not tested pairwise.
`lungcancer/figures/fig_cv_ladder.py` → `results/figs/cv_foundation_ladder.png`: ΔC over clinical-5 for every frozen model in CV.
