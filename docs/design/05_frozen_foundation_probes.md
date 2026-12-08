# Frozen foundation models + Cox probes: 3DINO, DINOv3 slices, DINOv3 full CT, CV (S6-S9)

> Section numbers below are those of `docs/pipeline.md` on branch `ssl-meddinov3-adapt`, where this text was written;
> cross-references like "section 11" point there. Code paths are updated to this repository.

## 8. Frozen foundation-model probe (S6 + S7)

Asks whether a general-purpose self-supervised 3D encoder, used **frozen**, carries
as much lung-cancer risk information as the CNN trained from scratch on our
~700 train events. Reasons and the wider plan: `docs/directions.md`.

**Encoder.** 3DINO-ViT (Xu et al., npj Digit. Med. 2025): a ViT-Large with patch size 16,
pretrained with a 3D DINOv2 objective (image-level [CLS] distillation + masked
patch prediction) on ~100k unlabeled CT/MRI volumes. That set includes CTs of
500 random NLST participants, so a few of our patients' images (never labels)
were seen in pretraining. Code: github.com/AICONSlab/3DINO. Weights:
huggingface.co/AICONSlab/3DINO-ViT (gated, **CC BY-NC-ND 4.0: non-commercial use
only, no redistribution**; hence `external/` and `models/*.pth` are
gitignored).

**Input (S6).** The S2 uint8 lung volume, unchanged in geometry (144×128×128 at
2.5 mm, giving 9×8×8 = 576 tokens; 3DINO interpolates its position encoding).
The weights are loaded with strict key matching (3DINO's own loader uses
`strict=False` and falls back to random weights if the file is missing). Outside-mask
voxels are set to the uint8 value of air (60) instead of 0. Then comes 3DINO's own
scaling: the per-volume 0.05/99.95 percentiles map to −1/1. This is a known deviation
from pretraining (masked lungs, 2.5 mm). An unmasked-chest input is the
obvious variant if the probe is weak.

**Features (S6).** These are from the last 4 layers, layer-normed: `cls` (last [CLS], 1024),
`patch` (mean of last-layer patch tokens over patches ≥ 50 % lung, 1024),
`last4` ([CLS] of the last 4 layers, 4096). With `--save-tokens`, all 576
last-layer tokens are also saved as float16 (~19 GB) for regional analyses.

**Probe (S7).** Linear Cox: η = x·w, with features standardised on train. The fit is an elastic-net
Cox path (sksurv `CoxnetSurvivalAnalysis`, l1_ratio 0.5, 50 penalties down to
1 % of alpha_max) on train. The penalty is picked by val Harrell C. Not ridge:
on synthetic data (age hidden among 1,023 noise columns) ridge never found the
signal at any l2 (val C 0.50), while the elastic net recovers it with 1 non-zero
coefficient (val C 0.585 = age alone). Pure noise gives val C 0.506. `--clinical` appends age,
sex and current smoking; `--feature-set none --clinical` is the clinical-only
reference. Output is the S4 run layout, so `s5_evaluate.py` evaluates it unchanged
(test is read only there).

```bash
git clone https://github.com/AICONSlab/3DINO external/3DINO
# accept the licence on huggingface.co/AICONSlab/3DINO-ViT, download
# 3dino_vit_weights.pth to models/
env/.venv/bin/pip install omegaconf                 # the only 3DINO import missing from env/.venv (xformers is optional)
env/.venv/bin/python -m lungcancer.foundation.s6_embed_3dino --limit 4 --batch-size 2 --device cpu --out <scratch>/s6.npz  # smoke
sbatch slurm/submit_s6_embed.sh                       # data/embeddings/3dino.npz
for fs in cls patch cls_patch last4; do
  env/.venv/bin/python -m lungcancer.probes.s7_probe --feature-set $fs --run-name probe_3dino_$fs
done
env/.venv/bin/python -m lungcancer.probes.s7_probe --feature-set none --clinical --run-name probe_clinical
env/.venv/bin/python -m lungcancer.probes.s7_probe --feature-set cls --clinical --run-name probe_3dino_cls_clin
for r in probe_3dino_cls probe_3dino_patch probe_3dino_cls_patch probe_3dino_last4 \
         probe_clinical probe_3dino_cls_clin; do env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run $r; done
```

Choosing among the 4 feature sets uses val C (printed by S7). Report the test
numbers of the val-chosen set, not the best test one.

## 9. Frozen 2D DINOv3, slice by slice (S8 → S7)

The same question as §8 with Meta's DINOv3 instead of 3DINO. DINOv3 is 2D only. Both
published 3D adaptations were set aside. FlexiCT-3D (DINOv3-initialised, CT) was
pretrained on ~133k NLST volumes, so it has seen our test scans. Dinov3D-Neuro is
brain MRI only. Instead, each axial slice goes through the 2D model and the outputs
are averaged over slices. Recent work reports that frozen 2D foundation models with
slice pooling match 3D models on 3D classification (arXiv 2512.12887).

**Encoder.** DINOv3 ViT-L/16 distilled, LVD-1689M (natural images only, so no NLST
exposure), 24 layers × 1024-d, 4 register tokens, RoPE. Weights:
huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m (gated, DINOv3 License).
They are loaded with `transformers` 4.56 (Meta's repo needs Python ≥ 3.10; `env/.venv` is
3.9), and every weight must match (strict).

**Input.** The same S2 volume and outside-mask fill as S6. Axial slices with ≥ 1 % lung
(~100–120 of 128) are used. Each is shown in radiological view (rows anterior →
posterior, columns patient right → left) and upsampled 2× in-plane to 256×288
(1.25 mm pixels, 16×18 = 288 patches of 20 mm). Grey is copied to 3 channels and
ImageNet mean/std normalised.

**Pooling.** `cls` = mean over slices of the last-layer [CLS]; `patch` = mean of
last-layer patch tokens over all ≥ 50 %-lung patches; `last4` = mean over slices of
the last 4 layers' [CLS], concatenated. These are the same keys as S6, so S7 runs unchanged.
The layers are run explicitly. In `transformers` 4.56, `output_hidden_states` records
each layer's *input*, and its last entry is not the final output (checked: taking
it would have used the wrong layers).

```bash
# accept the licence on huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m, then
# download config.json, model.safetensors, preprocessor_config.json to
# models/dinov3-vitl16-pretrain-lvd1689m/
env/.venv/bin/pip install "transformers==4.56.2"
env/.venv/bin/python -m lungcancer.foundation.s8_embed_dinov3 --limit 1 --device cpu --out <scratch>/s8.npz   # smoke
sbatch slurm/submit_s8_embed.sh            # from the checkout to run; data/embeddings/dinov3_slices.npz
for fs in cls patch cls_patch last4; do   # one CPU job each (submit_s7_probe.sh passes all args to S7)
  sbatch -J s7_dinov3_$fs slurm/submit_s7_probe.sh --features data/embeddings/dinov3_slices.npz \
      --feature-set $fs --run-name probe_dinov3_$fs
done
sbatch slurm/submit_s7_probe.sh --features data/embeddings/dinov3_slices.npz \
    --feature-set patch --clinical --run-name probe_dinov3_patch_clin
env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run probe_dinov3_patch \
    --compare probe_3dino_cls_patch cosine probe_clinical    # paired delta C; same for *_clin
# resolution control: 2.5 mm slices (8x9 = 72 patches each, as coarse as 3DINO's voxels)
sbatch slurm/submit_s8_embed.sh --scale 1 --out data/embeddings/dinov3_slices_s1.npz
```
`--scale 1` separates "which pretraining" from "how fine the input is": at the
default `--scale 2`, DINOv3 reads ~30k tokens of 1.25 mm per patient, while 3DINO reads
576 tokens of 2.5 mm voxels.
As in §8, the val-chosen feature set (`patch`, val C 0.740) + `--clinical` go to S5, and
are compared with `probe_3dino_cls_patch`, `cosine` and `probe_clinical` (results in
`PROGRESS.md`, 2026-10-26).


## 10. Frozen DINOv3 on the full CT (S8-full → S7), branch `ssl-dinov3-fullct`

§9 showed DINOv3 only the lungs: everything outside the dilated lung mask was set to air.
This section asks whether it does better when it sees the **whole chest**: heart and coronary
calcium, mediastinum, chest wall, muscle and fat, bone, and the upper abdomen. Same frozen
model, cohort, split, axial slices, radiological view and pooled-feature format as §9, so S7 and
S5 run unchanged (`lungcancer/foundation/s8_embed_fullct.py`).

**Source.** The original CT (`derived/ct_1x1x2mm`, int16 HU, 1 × 1 × 2 mm), not the S2 cache.
The scans' own field of view is ~290–410 mm across.

**Box.** A fixed physical box of 400 (L–R) × 320 (A–P) × 320 (S–I) mm centred on the lungs.
The centre is the S2 lung-bounding-box centre stored in `data/cache/lungs_index.csv`. The box is
the S2 box made 40 mm wider so the chest wall fits. Outside the scanned volume = −1024 HU.

**Grid.** Two resolutions:

| grid | how | slice image | patches / slice | slices in box |
|---|---|---|---|---|
| 1 × 1 mm pixels, 2 mm apart | whole-voxel crop of the native grid, **no interpolation** | 400 × 320 px | 25 × 20 = 500 | 160 |
| 2.5 mm | trilinear, exactly as S2 | 160 × 128 px | 10 × 8 = 80 | 128 |

The 2.5 mm grid is the resolution of the old `--scale 1` run (which matched `--scale 2` on test).
The old "1.25 mm" `--scale 2` was the 2.5 mm cache upsampled, so this is the first run on
DINOv3 at the scanner's real resolution.

**Body mask.** For each axial slice: take HU > −500 and open it by 3 mm, which cuts the curved
table top where it touches the back. Keep the largest connected region and grow it back by
3 mm, staying within the threshold, to restore the skin edge. Then fill holes so the lungs and
airways are inside. Everything outside the body is set to −1000 HU (air), which removes the
table, clothing and padding. A table left in could identify the scanner.
Slices with ≥ 5 % body are embedded (the neck and upper abdomen are included).

**Contrast** (`--window`):
- `lung`: the lung window [−1350, 150] HU, uint8-quantised exactly like the S2 cache, in grey on
  3 channels. This is §9's input minus the lung mask. Soft tissue is nearly flat in it (fat ≈ 212,
  muscle ≈ 235 of 255), and bone and calcium saturate.
- `3win`: R = lung window, G = soft-tissue window [−160, 240] (WL 40 / WW 400), B = bone window
  [−500, 1300] (WL 400 / WW 1800). Same cost. Fat, muscle, vessels, heart and calcium become
  visible to the model.
Then ImageNet mean/std, as in §9.

**Pooling** (last layer, layer-normed): `cls` = mean [CLS] over slices; `patch` = mean of patch
tokens over ≥ 50 %-body patches; `patch_lung` = mean over ≥ 50 %-lung patches (the S2 dilated
lung mask, mapped by nearest neighbour). This is §9's `patch` region, but the model saw the whole
slice. `last4` as in §9. `n_lung_patches` is stored too.

**Checks.**
- On the S2 grid (2.5 mm, 360 mm box), the new resampling and encoding reproduce the S2 cache
  bit for bit on 5 random patients, and the mapped lung mask equals the cache's mask.
- The 1 mm crop is the native voxels (spot-checked), and the lung volume on the 1 mm grid is
  within 0.05 % of the cache's.
- Fed §9's masked input, the new model path gives the same images (max diff 0), the same slices,
  and features with cosine 0.99997–0.99999 against the stored `--scale 1` GPU features
  (fp32 CPU vs bf16 GPU).
- QC figures are `results/figs/s8_fullct_inputs_*.png`.

**Runs.** The model reads ~70k tokens per patient at 1 mm vs ~10k at 2.5 mm. The CT reading,
cropping and body mask (~1–3 s per patient on a CPU) run in `--workers` processes beside the GPU.
The cohort is split over a Slurm array (gpu-short, 2 h limit), and `--merge` joins the shards.

```bash
# 1. the old resolution, both contrasts (CPU-bound, ~20-30 min per shard)
sbatch --array=0-1 slurm/submit_s8_fullct.sh --pixel-mm 2.5 --slice-mm 2.5 --window lung \
    --out data/embeddings/dinov3_fullct_lung_2p5mm.npz
sbatch --array=0-1 slurm/submit_s8_fullct.sh --pixel-mm 2.5 --slice-mm 2.5 --window 3win \
    --out data/embeddings/dinov3_fullct_3win_2p5mm.npz
# 2. native resolution, 3 windows (main run; ~40-60 min per shard)
sbatch --array=0-5 slurm/submit_s8_fullct.sh --pixel-mm 1 --slice-mm 2 --window 3win \
    --out data/embeddings/dinov3_fullct_3win_1mm.npz
# 3. merge (login node), then S7 per feature set, S5 on the val-chosen probe (+ --clinical)
env/.venv/bin/python -m lungcancer.foundation.s8_embed_fullct --merge --n-shards 6 --out data/embeddings/dinov3_fullct_3win_1mm.npz
env/.venv/bin/python -m lungcancer.probes.s7_probe --features data/embeddings/dinov3_fullct_3win_1mm.npz \
    --feature-set patch --run-name probe_fct_3win1_patch
env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run probe_fct_3win1_patch \
    --compare probe_dinov3s1_cls probe_dinov3_patch probe_clinical
```
The comparisons run in steps, each changing one thing:
- `lung` 2.5 mm vs §9 `--scale 1`: what the unmasked chest adds.
- `3win` 2.5 mm vs `lung` 2.5 mm: what the extra contrast adds.
- `3win` 1 mm vs `3win` 2.5 mm: what the real resolution adds.
- `patch_lung` vs `patch` within one run: whether the gain is in the lungs or around them.


## 12. Cross-validated probes over the whole cohort (S9)

S5's test split has 155 events, so a paired ΔC has a 95% CI of about ±0.03, too wide to
resolve the ~0.02 gaps between frozen encoders. The encoders never saw an NLST label,
and a probe fits in about a minute, so the probe can be cross-validated over all
16,345 patients (~1,034 events) instead. The trained CNN cannot (one S4 run per fold
would be needed), so it stays in the S5 comparison only.

- **Folds** (`s9_cv_probe.py`): 5 folds stratified by event, seeded with `SPLIT_SEED`
  from `cohort.csv` alone, so every run has the same folds. The S3 split is ignored.
- **Per fold**: test = fold k, val = fold k+1, train = the other 3 (60/20/20, as S7).
  Standardisation, the elastic-net path and the choice of feature set *and* penalty
  (best val C) use only train and val; the chosen model predicts the test fold.
  Every patient gets one out-of-fold η.
- **Comparison** (`s9_cv_compare.py`): Harrell C within each test fold, averaged over the
  5 folds (each fold has its own model, so η is only compared within a fold), also
  for patients event-free at 1 year. Paired ΔC for every pair of runs, with a CI and
  two-sided p from 1,000 resamples of patients within folds, shared by all runs.

- **References**: clinical-3 (`--clinical`: age, sex, current smoking, as S7) and clinical-5
  (`--clinical5`: + lung volume and mean lung HU, the bar of the `model-comparison` branch). Each
  encoder runs alone, + clinical-3 and + clinical-5, in one elastic net.
- **Speed**: the bootstrap needs ~200k C-indices, so S9 uses `model.harrell_c_fast`, a vectorised
  version of `harrell_c` with sksurv's exact pair rules (identical on 300 random cases with tied
  times, tied η and bootstrap duplicates, max difference 0; ~5× faster at fold size).

This is a different design from S4/S5: every patient is a test patient once, and there is
no untouched hold-out left. It is used only to compare frozen encoders; the S5 numbers stay
the reported single-split results. The one byte-identical CT pair (107725 / 133764, §10) may
fall into different folds; both are controls, so the effect is negligible.

```bash
# from the ssl-dinov3-fullct checkout; feature sets per encoder as in S7, chosen per fold on val
sbatch -J s9_cv_clinical slurm/submit_s9_cv.sh --feature-sets none --clinical --run-name cv_clinical
sbatch -J s9_cv_clinical5 slurm/submit_s9_cv.sh --feature-sets none --clinical5 --run-name cv_clinical5
for spec in 3dino:3dino.npz dinov3:dinov3_slices.npz dinov3s1:dinov3_slices_s1.npz; do
  n=${spec%%:*}; f=data/embeddings/${spec#*:}
  sbatch -J s9_cv_$n slurm/submit_s9_cv.sh --features $f --run-name cv_$n
  sbatch -J s9_cv_${n}_clin slurm/submit_s9_cv.sh --features $f --clinical --run-name cv_${n}_clin
  sbatch -J s9_cv_${n}_clin5 slurm/submit_s9_cv.sh --features $f --clinical5 --run-name cv_${n}_clin5
done
for n in lung_2p5mm 3win_2p5mm 3win_1mm; do      # full CT: also offer patch_lung
  f=data/embeddings/dinov3_fullct_$n.npz; fs="cls patch cls_patch last4 patch_lung"
  sbatch -J s9_cv_fct_$n slurm/submit_s9_cv.sh --features $f --feature-sets $fs --run-name cv_fct_$n
  sbatch -J s9_cv_fct_${n}_clin slurm/submit_s9_cv.sh --features $f --feature-sets $fs --clinical --run-name cv_fct_${n}_clin
  sbatch -J s9_cv_fct_${n}_clin5 slurm/submit_s9_cv.sh --features $f --feature-sets $fs --clinical5 --run-name cv_fct_${n}_clin5
done
# all 20 runs -> runs/cv_compare/summary.csv, pairs.csv (CPU job, ~10-20 min)
runs="cv_clinical cv_clinical5"
for n in 3dino dinov3 dinov3s1 fct_lung_2p5mm fct_3win_2p5mm fct_3win_1mm; do runs="$runs cv_$n cv_${n}_clin cv_${n}_clin5"; done
sbatch -A aura_thymus -p short -c 4 --mem 16g -t 02:00:00 -J s9_cv_compare \
    -o /faststorage/project/aura_thymus/student_pipeline/logs/s9_%x_%j.out \
    --wrap "env/.venv/bin/python -m lungcancer.probes.s9_cv_compare --runs $runs"
```
