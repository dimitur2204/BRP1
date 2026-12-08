# Lungs 3D CNN on NLST: baseline from scratch

Branch `cnn3d-lungs-cox` (from `cnn3d-lungs-sternum` 7382553), 2026-10-05. All previous code, cohorts,
caches and results were deleted (they are in git history up to `7382553`).
Design and rationale: `docs/pipeline.md`.

## Goal

A working, simple 3D CNN that reads the lungs on the NLST baseline CT and
predicts time to lung cancer (Cox loss). It is a base to build on, so there is
no hyperparameter grid.

## Decisions (user, 2026-10-05)

- Input: lungs only, from TotalSegmentator masks. This limits the cohort to
  patients with masks (all cancers, ~63% of controls).
- Outcome: time-to-event, Cox partial likelihood.
- New cohort and a fresh random split. Nothing from the old pipeline is reused.
- `learn/` (teaching workspace, git-excluded) is kept.

## Stages

- **S1 candidates** ✅ `lungcancer/cohort/s1_candidates.py` → 16,543 pts / 1,047 events.
- **S2 preprocess** ✅ code, smoke-tested. ✅ array run (job 1681218): 16,515 ok, 28 empty lung masks.
  ⬜ **user: `s2_preprocess.py --merge`, then `--qc`.**
- **S3 cohort** ✅ code, smoke-tested. ⬜ run after the S2 merge.
- **S4 train** ✅ code, CPU smoke-tested. Cox loss verified. ⬜ **user:
  `sbatch slurm/submit_s4_train.sh`** after S3.
- **S5 evaluate** ✅ code, smoke-tested. ⬜ run after S4.

- **S6 embed** (D1, frozen 3DINO-ViT features) ✅ CPU smoke on the login node (2026-10-26).
  ✅ run (job 6295033, gpu-short L40S, 8 min 50 s, masked input, `--save-tokens`) →
  `data/embeddings/3dino.npz` + `3dino.tokens.npy` (19 GB), verified.
- **S7 probe** (elastic-net Cox on frozen features → S5) ✅ val (2026-10-26): cls 0.726, patch 0.719,
  **cls_patch 0.729** (chosen), last4 0.723; clinical 0.621; `cosine` CNN 0.688.
  ✅ S5 test: 3DINO 0.647 [0.609, 0.688] (= CNN 0.648), clinical 0.653,
  3DINO + clinical 0.675 [0.638, 0.713] (= clinical + CNN 0.675). Frozen general SSL
  matches the supervised CNN; neither clearly beats clinical. Val Spearman 3DINO η vs CNN η 0.66.
  ⬜ paired ΔC CI vs clinical (S5 extension). ⬜ user decision: next step (unmasked input / D2 / D4).

- **S8 DINOv3 slices** (branch `ssl-dinov3-slices`, worktree `.claude/worktrees/dinov3-slices`, 2026-10-26):
  frozen Meta DINOv3 ViT-L/16 (2D) on every axial slice of the same masked S2 volume,
  pooled per patient → S7 → S5. Compared with 3DINO and the CNN (`docs/pipeline.md` §9).
  ✅ code; CPU smoke; ✅ run (job 6309549, gpu-short L40S, 1 h 26 min, `--save-slices`) →
  `data/embeddings/dinov3_slices.npz` + `.slices.npy` (4.3 GB), verified.
  ✅ S7 val (CPU jobs, `submit_s7_probe.sh`): cls 0.735, **patch 0.740** (chosen), cls_patch 0.739,
  last4 0.735 (all above 3DINO). ✅ S5 test: DINOv3 0.670 [0.630, 0.710] vs 3DINO 0.647,
  CNN 0.648, clinical 0.653; DINOv3 + clinical 0.687 [0.649, 0.726] vs 3DINO + clinical 0.675.
  Best on every metric, but CIs overlap. ✅ paired ΔC (`s5_evaluate.py --compare`). ✅ resolution
  control (`--scale 1`): ✅ test 0.671 = scale 2 (ΔC +0.002, p 0.89). ✅ paired ΔC run: no test
  difference significant; DINOv3 − 3DINO +0.023 (p 0.12), DINOv3+clin − clinical +0.034 (p 0.08).
  ✅ user decision (2026-10-27): more power, cross-validated probes over the whole cohort (S9).
- **S9 CV probes** (`s9_cv_probe.py` + `s9_cv_compare.py`, `docs/pipeline.md` §12): 5-fold CV of the
  frozen-feature probe over all 16,345 patients (~1,034 events), feature set + penalty chosen
  on an inner val fold; paired ΔC from a within-fold bootstrap. ✅ code, synthetic check (branch
  `ssl-dinov3-slices`); brought to `ssl-dinov3-fullct` 2026-11-02 with `--clinical5` and the exact
  fast C (`harrell_c_fast`); smoke ✅ (clinical-3 0.643, clinical-5 0.651). ⬜ 20 runs (user asked,
  CPU jobs): clinical-3, clinical-5, and 3DINO, DINOv3 s2/s1, full-CT lung 2.5 / 3win 2.5 / 3win 1 mm,
  each alone, + clinical-3, + clinical-5; then `s9_cv_compare.py` over all 20. ✅ done (7224850–70):
  every encoder + clinical-5 beats clinical-5 by +0.04–0.06 (p < 0.001); finer patches +0.014–0.019
  (p < 0.001); unmasked chest +0.001 (n.s.); 3 windows −0.011; DINOv3 > 3DINO +0.020. Best: DINOv3
  masked `s2` 0.702 (0.710 + clinical). Details in PROGRESS.md (2026-11-02, S9).

- **S8-full DINOv3 on the full CT** (branch `ssl-dinov3-fullct` from `ssl-dinov3-slices` ea75eec,
  worktree `.claude/worktrees/dinov3-fullct`, 2026-11-02; design `docs/pipeline.md` §10).
  User decisions: same frozen DINOv3, **axial** slices (comparable with S8), whole chest
  (no lung mask; body mask removes the table), **fixed 400×320×320 mm box** centred on the lungs,
  3-window contrast (lung / soft tissue / bone as RGB). Runs: the old resolution (2.5 mm, both
  `lung` grey and `3win`) and native **1 mm pixels, 2 mm slices** (`3win`).
  ✅ code `lungcancer/foundation/s8_embed_fullct.py`, `slurm/submit_s8_fullct.sh` (array, shards, `--merge`);
  S7 `patch_lung` feature set. ✅ CPU checks: S2 cache reproduced exactly, old S8 features
  reproduced (cos ≥ 0.99997), QC figures, CLI smoke with shards + merge.
  ✅ GPU runs (user; arrays 7137190 `lung` 2.5 mm, 7137192 `3win` 2.5 mm, 7137200 `3win` 1 mm):
  2.5 mm ~14 min/shard (CPU-bound), 1 mm 0.74 s/patient (~34 min/shard, GPU-bound).
  ✅ 2.5 mm merged + verified; ✅ S7 val: best `patch_lung` in both (lung 0.733, 3win 0.715) vs S8
  masked 0.731; whole-chest pooling worst; 3win < grey. Found one byte-identical CT pair
  (107725 / 133764, upstream). ✅ 1 mm merged + verified; S7 val: `patch_lung` 0.741 (best so
  far; masked s2 0.740). ✅ S5 + paired ΔC (user OK, CPU jobs 7224840–5): test C lung 2.5 mm
  **0.697**, 3win 2.5 mm 0.683, 3win 1 mm 0.680 (val-chosen run); + clinical 0.705 / 0.695 / 0.683.
  Val and test rankings disagree; no paired ΔC vs earlier models significant; lung 2.5 mm + clin −
  clinical-3 +0.051 [+0.010, +0.094] (post hoc, needs S9 CV). ⬜ add to `model-comparison` registry.
  ⬜ S9 CV probes (branch `ssl-dinov3-slices`) on the full-CT features to settle the ranking.
- **Shared store** (2026-11-02, `lungcancer/store.py`, `docs/pipeline.md` §11): heavy gitignored dirs
  live in `/faststorage/project/aura_thymus/student_store`, reached by symlinks from every
  checkout; embeddings are write-once with a provenance sidecar (`<file>.json`) and read-only.

- **Anomaly pooling** (branch `ssl-dinov3-anomaly` from `ssl-dinov3-fullct` 2e2e6a2, worktree
  `.claude/worktrees/dinov3-anomaly`, 2026-11-02; design `docs/pipeline.md` §13). Question: does
  scoring each lung token against a normal reference, and keeping the most unusual ones, find
  what the mean of ~13k tokens washes out (nodules: mean-pooled DINOv3 found "nodule ≥ 4 mm at T0"
  with AUC only 0.599, autoresearch E1) and does it add to future cancer risk?
  Decisions (user + S9 CV): full CT in, lung tokens scored; axial native 1 mm px / 2 mm slices
  (smaller patches +0.019); grey lung window (3 windows −0.011); location- and scanner-matched
  reference; positive control on `ctab` nodules before any cancer label.
  - **S10 tokens** (`lungcancer/anomaly/s10_embed_tokens.py`, `submit_s10_tokens.sh`): token PCA on 256 train
    patients, then every ≥ 50 %-lung token as 128 PCA dims (float16) + z/row/col, TotalSegmentator
    lobe, lung %, distance to the lung edge; per patient also `patch_lung` (the mean-pooling
    baseline from the same tokens). ✅ code. ✅ CPU smoke (job 7224907: token counts = S8-full, 3win re-run cos 0.99999, lobes on the right sides). ✅ PCA (job 7224923: 3.34 M tokens of 256 train patients, 128 PCs keep 88.5 %), ✅ array (7224924, 6 × ~32 min, 0.69 s/patient), ✅ merge (7224969) + verify: 213,930,903 tokens, 54.8 GB.
  - **S11 anomaly scores** (`lungcancer/anomaly/s11_anomaly.py`, `submit_s11_anomaly.sh`) ✅ code; ✅ CPU smoke
    (300 patients: exact vs brute force, no own-token leak). Reference = 8,275 train patients without
    a T0 nodule ≥ 4 mm; cells = 10 zones (lobe × edge/inner) × 8 scanner groups; cosine distance to
    the nearest (d1) / 3 nearest (dk) reference tokens of other patients. ⬜ **user (GPU):** one job.
  - **S12 features + checks** (`lungcancer/anomaly/s12_features.py`) ✅ code; ✅ smoke. 25 features per patient
    (top 1 % / max / count above the reference 99th pct; overall, per lobe, edge/inner) + `patch_lung`.
    ✅ S11 run (user GPU 7224993, 20 min), ✅ S12 + positive control (CPU 7224995–6): **failed**.
    T0 nodule ≥ 4 mm on val: untrained anomaly scores AUC 0.51–0.54, anomaly probe 0.526 vs the
    mean-pooled `patch_lung` probe 0.623 (both together +0.000). Only nodules ≥ 15 mm are found (0.71).
    Lobe of the highest anomaly is a reported lobe in 0.364 vs 0.293 by chance. The score tracks lung
    inflation (Spearman with lung volume −0.36, mean lung HU +0.31), not scanner noise. **Stopped by the
    pre-set rule** (no cancer evaluation). ⬜ user decision: stop here, or one test of smaller tokens.

- **T1/T2 tokens** (2026-11-03, `s10_embed_tokens.py --year 1|2`, `docs/pipeline.md` §13): the S10 tokens
  of the later screens in the T0 PCA space (T1 12,383 patients / 620 cancers, T2 12,347 / 482). ✅ code,
  ✅ CPU smoke (T0 mask rebuilt = S2 cache exactly; own-T0 nearest for every T1 patient). ⬜ **user (GPU,
  overnight):** 2 arrays + dependent merges. Next uses: change features, landmark at T1, self-referenced
  anomaly (each T1 token vs the patient's own T0 tokens).

- **MedDINOv3** (branch `ssl-meddinov3` from `ssl-dinov3-anomaly` 729e1ef, worktree
  `.claude/worktrees/meddinov3`, 2026-11-09; design `docs/pipeline.md` §14, ideas
  `docs/directions.md` "MedDINOv3 on NLST"). Question: is a CT-pretrained DINOv3 (ViT-B/16, CT-3M,
  Apache-2.0) valid on NLST, and does it beat Meta's DINOv3-L (S9 CV 0.702 / 0.710 + clinical)?
  ✅ weights (HF rev 20d233b) → transformers, **exact** vs the authors' code (max |Δ| 4e-6).
  ✅ S8-full `--window ct` (MedDINOv3 normalisation) and `--upsample 2` (8 mm tokens; the GPU
  does the upsampling) + CPU smoke tests. ✅ first look: token PCA
  (`results/figs/meddinov3_pca.png`) and token probes vs a position baseline (`results/figs/meddinov3_token_probe.json`).
  ✅ `lungcancer/anomaly/s13_controls.py` (V2: T0 `ctab` findings, val AUC; not yet run).
  ✅ V1 embeddings (user; arrays 7788802 1 mm, 7788804 0.5 mm + merges): verified 2026-11-10 (hashes,
  order, counts = DINOv3 1 mm grid, CPU re-embed cos 0.999997). ⬜ **user:** S9 CV + S13 controls (CPU).
  ⬜ user decision: which ideas (I1–I5) next.

- **MedDINOv3 continued SSL** (branch `ssl-meddinov3-adapt` from `ssl-meddinov3` 1d43c3d, worktree
  `.claude/worktrees/meddinov3-adapt`, 2026-11-16; design `docs/pipeline.md` §15). Does a light
  in-domain SSL run (DINO + iBOT + KoLeo, ~1,000 train patients × 32 full-CT slices, ~6k
  iterations, ~1 GPU h, no labels) beat frozen MedDINOv3 (S9 CV 0.701 at 1 mm)? User chose SSL over
  supervised fine-tuning. ✅ code `s16_ssl_slices.py`, `s16_ssl_train.py` + submit scripts; ✅ CPU
  smoke (slices, 4-iteration training, S8-full loads the adapted weights); ✅ crop QC.
  ⬜ **user:** S16a (CPU) → S16b (GPU) → S8-full 1 mm array + merge → S9 ×3 → compare vs `cv_med_1mm*`.

## Next direction (2026-10-26, proposal: `docs/directions.md`)

Self-supervised 3D encoders on NLST: D1 frozen 3DINO probe (S6/S7, started),
D2 `ctab` positive-control probes, D3 in-domain SSL on NLST, D4 lobe-level
risk from patch tokens. D2–D4 wait on D1's result and user sign-off.

## Open items

- First GPU run: check the epoch time and GPU memory in `logs/s4_*.out`.
  The 12 h limit and 96 GB of RAM are estimates.
- Fill in the S4 baseline test metrics (needed as the D1 comparison).
- Verify on the cluster: `prsn` cancer-location/histology/stage columns and `ctab` codes + nodule fields (needed for D2/D4).
