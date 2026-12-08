# MedDINOv3 and continued SSL on NLST (S16)

> Section numbers below are those of `docs/pipeline.md` on branch `ssl-meddinov3-adapt`, where this text was written;
> cross-references like "section 11" point there. Code paths are updated to this repository.

## 14. MedDINOv3 (CT-pretrained DINOv3 ViT-B/16), branch `ssl-meddinov3`

**What.** MedDINOv3 (Li et al. 2025, arXiv 2509.02379; github.com/ricklisz/MedDINOv3;
huggingface.co/ricklisz123/MedDINOv3-ViTB-16-CT-3M, **Apache-2.0**, not gated) is Meta's DINOv3
ViT-B/16, further pretrained on CT-3M. Training:
- data: 3,868,833 axial slices from 16 public CT segmentation sets (BTCV, AMOS, TotalSegmentator,
  AbdomenAtlas, MSD incl. Lung, …; **no NLST/LIDC/LUNA**);
- stage 1: DINO + iBOT + KoLeo, 100k iterations, 0.45 mm pixels;
- stage 2: Gram anchoring;
- stage 3: high-resolution adaptation, 512–768 px global crops.
The paper evaluates segmentation fine-tuning only (nnU-Net + Primus decoder at 896 px), with no
frozen-feature or classification results. Why it is tested here and what could follow:
`docs/directions.md`, "MedDINOv3 on NLST".

**Weights** (`lungcancer/foundation/convert_meddinov3.py`):
- source: `model.pth`, HF revision `20d233b`, sha256 `492b2b96…66d2`, kept in
  `models/meddinov3-vitb16-ct3m-raw/`. It is a Meta-format teacher state dict, read with
  `torch.load(weights_only=True)`, so no pickled code runs.
- architecture: 12 layers, width 768, 4 register tokens, no q/k/v bias, LayerNorm eps 1e-6,
  RoPE base 100.
- conversion: renamed into a transformers `DINOv3ViTModel` (qkv split into q/k/v; `ls1/ls2` →
  layer scales; `fc1/fc2` → up/down projections) and saved to `models/meddinov3-vitb16-ct3m/`
  with `conversion.json` (source, revision, hash, config, preprocessing). S8/S10 load it with
  `--weights-dir`; no new environment is needed.
- **check** (`--check <authors' dinov3 package>`; their code is Python ≥ 3.10, so a scratch copy
  gets `from __future__ import annotations`): last-layer tokens from the authors' model and the
  converted one, on random HU images and on a real NLST slice:
  - authors' model with float32 RoPE: max |Δ| 3.8e-6, so the conversion is **exact**;
  - authors' default bf16 RoPE: token cosine ≥ 0.9995 (mean 0.99993). transformers computes RoPE
    in float32, and the gap is negligible.
  → `models/meddinov3-vitb16-ct3m/conversion_check.json`.

**Input** (authors' `inference/demo.ipynb`): HU clamped to [−1000, 1000], (HU − 65.108) / 178.017,
grey copied to 3 channels; no ImageNet statistics. S8-full takes this as `--window ct`
(`convert_meddinov3.ct_normalise`). Everything else in S8-full is unchanged:
- the 400 × 320 × 320 mm box, outside the body −1000 HU;
- axial radiological view;
- `cls` / `patch` / `patch_lung` / `last4` pooling (768-d, `last4` 3,072-d).
The lung is ~−850 HU ≈ −5.1 SD, but the mapping is linear: per HU the contrast is ~2× that of
the DINOv3 lung-window input, and nothing in [−1000, 1000] HU is clipped (emphysema at
< −950 HU is kept).

**Scale.** Pretraining used ~0.45 mm pixels; the CTs on disk are 1 × 1 × 2 mm.
- `--pixel-mm 1`: 400 × 320 px, 16 mm tokens, the same tokens as the DINOv3 1 mm runs.
- `--pixel-mm 1 --upsample 2` (or `--pixel-mm 0.5`): 800 × 640 px, 8 mm tokens. This is an
  interpolated 2× upsample: the model's own scale, but no new detail.
- CPU cost per slice (login node, loaded): ViT-B at 1 mm is ~3× faster than DINOv3 ViT-L at 1 mm;
  ViT-B at 0.5 mm costs about the same as ViT-L at 1 mm.

**First look** (CPU, train-split patients only; never val/test):
- `lungcancer/foundation/meddinov3_look.py` → `results/figs/meddinov3_pca.png`: 3-component token PCA per patient for
  DINOv3-L 1 mm, MedDINOv3 1 mm and MedDINOv3 0.5 mm. MedDINOv3's leading components are smooth,
  mostly left–right / anterior–posterior gradients that cross organ borders, e.g. the heart in
  pid 115681. At 0.5 mm the body wall, lungs and mediastinum separate better, but the maps stay
  blurred. DINOv3-L separates the mediastinum and spine more clearly. The probes below show this
  is a property of the top-3 PCs only.
- `lungcancer/foundation/meddinov3_token_probe.py` → `results/figs/meddinov3_token_probe.json`: leave-one-patient-out
  linear readouts per token. PCA shows only the largest variance, so this measures what a linear
  probe can get out of each token, against a position-only (row, column, slice height; cubic) baseline:
  - TotalSegmentator class (lung, heart, vessels, bone, airway/oesophagus, abdomen, other);
  - lung-token mean HU;
  - share of lung-token voxels > −500 HU (vessels, nodules).
  5 random train patients × 6 slices (10–90 % of the lung height), each patient held out once:

  | tokens | anatomy, balanced acc. (7 classes) | lung mean HU, R² | lung > −500 HU share, R² | CPU s/slice |
  |---|---|---|---|---|
  | position only (cubic in row, col, height) | 0.358 | −0.03 | 0.01 | – |
  | DINOv3-L 1 mm, lung window | 0.777 ± 0.037 | 0.831 ± 0.047 | 0.871 ± 0.026 | 7.9 |
  | **MedDINOv3-B 1 mm** | 0.869 ± 0.048 | **0.912 ± 0.021** | **0.896 ± 0.023** | 2.1 |
  | **MedDINOv3-B 0.5 mm** (8 mm tokens) | **0.922 ± 0.026** | 0.864 ± 0.041 | 0.802 ± 0.054 | 10.7 |

  (± = SD over the 5 held-out patients; 15,000 tokens per run at 16 mm, 60,000 at 8 mm.)
  Reading:
  - **The PCA impression was wrong.** Its smooth gradients are only the largest-variance
    directions. A linear readout gets more anatomy and more lung-density content out of
    MedDINOv3 tokens than out of DINOv3-L tokens, and position alone explains none of the
    content.
  - Caveat: the anatomy gap is partly the input. The DINOv3 lung window clips everything
    above 150 HU, so bone and soft tissue lose contrast; the 3-window input would be fairer.
    The two lung-content targets lie inside the lung window, so that comparison is fair.
  - At 0.5 mm the anatomy readout improves. The content R² falls, but its 8 mm targets are
    noisier than 16 mm averages, so the R² values are not comparable across token sizes.
  - Small sample (5 patients, 30 slices; a few hundred tokens in the rarer classes, 15
    airway tokens at 1 mm): a sanity check that the model is sensible on NLST, not a result.

```bash
# one-off, login node (~5 min each: importing torch from BeeGFS dominates)
env/.venv/bin/python -m lungcancer.foundation.convert_meddinov3                     # raw -> models/meddinov3-vitb16-ct3m
env/.venv/bin/python -m lungcancer.foundation.convert_meddinov3 --check <clone>/nnUNet/nnunetv2/training/nnUNetTrainer/dinov3/dinov3
env/.venv/bin/python -m lungcancer.foundation.meddinov3_look                        # results/figs/meddinov3_pca.png
env/.venv/bin/python -m lungcancer.foundation.meddinov3_token_probe                 # results/figs/meddinov3_token_probe.json
```
The raw weights come from
`https://huggingface.co/ricklisz123/MedDINOv3-ViTB-16-CT-3M/resolve/20d233b0ce1b1f93c46550787cf4b409a6f4a95e/model.pth`
→ `models/meddinov3-vitb16-ct3m-raw/model.pth`.

**V1 / V2 runs (proposed; GPU by the user).** Same S8-full code and `submit_s8_fullct.sh`; only the
weights, the normalisation and (for 0.5 mm) the pixel size change. Estimated cost (FLOPs relative to
the DINOv3-L 1 mm run, 0.71 s/patient model time on an L40S):
- 1 mm: ~0.3× (~0.25 s/patient);
- 0.5 mm: ~1.5× (~1.1 s/patient). It is run as `--pixel-mm 1 --upsample 2`: the workers load the
  cheap 1 mm crop, and the GPU upsamples each slice 2× in-plane (bilinear). The sample positions are
  identical to `--pixel-mm 0.5`. CPU-side resampling to 0.5 mm costs ~60 s/patient/worker for the
  full box, which would make the run loader-bound.
  - Smoke test, 1 patient at 40 mm slice spacing, `--upsample 2` vs `--pixel-mm 0.5`: `patch_lung`
    cos 0.9992, `patch` 0.9988, `last4` 0.986, `cls` 0.957 (the global token reacts to body-mask
    edges); lung patches 3,562 vs 3,561.

```bash
# V1 embeddings: 1 mm (16 mm tokens) and 0.5 mm (8 mm tokens), each an array + a dependent merge
for spec in 1:1mm:6 2:0p5mm:8; do
  up=$(echo $spec | cut -d: -f1); tag=$(echo $spec | cut -d: -f2); n=$(echo $spec | cut -d: -f3)
  out=data/embeddings/meddinov3_fullct_ct_$tag.npz
  jid=$(sbatch --parsable --array=0-$((n-1)) -J s8_med_$tag slurm/submit_s8_fullct.sh \
        --weights-dir models/meddinov3-vitb16-ct3m --window ct --pixel-mm 1 --upsample $up --slice-mm 2 --out $out)
  sbatch --dependency=afterok:$jid -A aura_thymus -p short -c 2 --mem 48g -t 01:00:00 -J s8_med_merge_$tag \
      -o /faststorage/project/aura_thymus/student_pipeline/logs/s8_%x_%j.out \
      --wrap "env/.venv/bin/python -m lungcancer.foundation.s8_embed_fullct --merge --n-shards $n --out $out"
done
```
Then S9 CV (`cls patch cls_patch last4 patch_lung`, alone / + clinical-3 / + clinical-5, as the
`cv_fct_*` runs), `s9_cv_compare.py` with the existing runs, and S13 controls against DINOv3
`fullct_3win_1mm` / `fullct_lung_2p5mm` `patch_lung`.

## 15. Continued SSL of MedDINOv3 on NLST (S16), branch `ssl-meddinov3-adapt`

**Question.** Frozen MedDINOv3 never saw NLST. Does a short in-domain self-supervised run make
its frozen features better for lung-cancer risk? Baseline: S9 CV C 0.701 at 1 mm (0.704 with
clinical-5); DINOv3-L masked s2 0.702. No outcome is used in training, so the adapted model is
judged exactly like the frozen one: S8-full 1 mm embeddings → S9 5-fold CV → paired ΔC
(`s9_cv_compare.py`) against `cv_med_1mm*`. The SSL images come from train-split patients only.
They are also in the S9 folds, which is fine because SSL never sees a label.

**Light by design:** ~1,000 patients × 32 slices, ~6,000 iterations, ~1 GPU hour. A positive
result would justify a larger run; a null one says in-domain SSL at this scale does not help.

**S16a slices** (`lungcancer/foundation/s16_ssl_slices.py`, CPU): 1,000 random train-split patients (seed 20261116).
- Volume: exactly the S8-full volume (400 × 320 × 320 mm box, native 1 × 1 × 2 mm, outside
  body −1000 HU, radiological view).
- Slices: one random axial slice in each of 32 equal bands of the lung's axial extent (≥ 2 %
  lung).
- Output: `runs/s16_slices_n1000/` holding `slices.npy` (int16 HU, ~8 GB, with a sidecar),
  `lung16.npy` (per-16-px lung patches), and `index.csv` (pid, z, lung box).
- Smoke: 3 patients in 10 s with 3 workers.

**S16b training** (`lungcancer/foundation/s16_ssl_train.py`, one GPU): DINO + iBOT + KoLeo, the objectives
MedDINOv3 was trained with (no Gram anchoring, no high-res stage).
- **Data on the GPU:** crops are cut there (affine_grid / grid_sample).
- **Views:** 2 global 224 px crops of 180–280 mm and 6 local 96 px crops of 64–128 mm, so pixels
  stay ~1 mm, the scale S8-full embeds at. Centres are uniform in the lung box. Augmentations: HU
  scale ±10 % / shift ±30 HU, blur, noise. No flips.
- **Heads:** the release has no DINO/iBOT heads, so new heads (16,384 prototypes) train for 500
  iterations with the backbone frozen before it is unfrozen.
- **Optimiser:** backbone LR 5e-5 (last block) with layer decay 0.8, warmup 500, cosine. Teacher
  EMA 0.996 → 1. Sinkhorn-Knopp targets, teacher temperature 0.04 → 0.07.
- **Monitor:** drift (cosine of the teacher's lung tokens to the original model's, on 32 fixed
  full slices) and collapse (spread of per-slice lung means; prototypes in use).
- **Outputs:** the EMA teacher as an HF directory `models/meddinov3-nlst-ssl-n1000` (and `-it3000`)
  with `training.json` and `history.csv`. S8-full loads it with `--weights-dir`.
- **Smoke (CPU, 3 patients, tiny crops):** 4 iterations, both checkpoints written, and S8-full
  embeds with the adapted weights (strict load).
- **Crop QC:** `results/figs/s16_crops.png`.

```bash
sbatch slurm/submit_s16_slices.sh --n-patients 1000 --out runs/s16_slices_n1000
sbatch slurm/submit_s16_ssl.sh --slices runs/s16_slices_n1000 --out models/meddinov3-nlst-ssl-n1000
# then S8-full 1 mm with --weights-dir models/meddinov3-nlst-ssl-n1000 --window ct, S9 x3, compare
```
