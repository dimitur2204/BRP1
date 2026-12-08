# Anomaly pooling of DINOv3 lung tokens (S10-S13, S15)

> Section numbers below are those of `docs/pipeline.md` on branch `ssl-meddinov3-adapt / ssl-anomaly-viz`, where this text was written;
> cross-references like "section 11" point there. Code paths are updated to this repository.

## 13. Anomaly pooling of DINOv3 lung tokens (S10 → S11 → S12), branch `ssl-dinov3-anomaly`

**Why.** Every probe so far averages a patient's lung tokens into one vector. At 1 mm a patient
has ~13k lung tokens of 16 × 16 mm, so a 6 mm nodule is part of one or two tokens and carries
~1/13,000 of the mean. What survives the mean is diffuse lung state (emphysema, size, age):
mean-pooled DINOv3 found "nodule ≥ 4 mm at T0" with AUC only 0.599 (autoresearch E1).
Anomaly pooling scores each token by how unusual it is and keeps the most unusual ones.

**Prior work.** AnomalyDINO (Damm et al., WACV 2025) uses frozen DINOv2 patch tokens, a memory bank
of normal patches, nearest-neighbour distance per patch, and the mean of the top 1 % as the image
score, with no training. PatchCore (CVPR 2022) is the same with a CNN backbone. Both were built for
industrial photographs. The changes for CT: the reference is matched by **anatomical zone** (a
round dot is a vessel near the hilum and suspicious in the periphery) and by **scanner group**
(DINOv3 features identify the manufacturer with AUC 0.989, autoresearch E7, so tokens from a rare
scanner would all look unusual), and a patient is never compared with their own tokens.

### S10: lung tokens (`lungcancer/anomaly/s10_embed_tokens.py`)

Input exactly as §10: full CT, fixed 400 × 320 × 320 mm box, body mask, axial slices, radiological
view, frozen DINOv3 ViT-L/16. Settings from the S9 CV (§12): native 1 mm pixels / 2 mm slices
(smaller patches +0.019) and the grey lung window (3 windows −0.011). The full CT goes in so the
model sees each nodule in context and no mask edge creates false anomalies; only lung tokens are
kept, because cancer starts in the lung and the normal variation outside it (body size, heart,
arms) would dominate the most unusual tokens.

- **Kept tokens:** every token with ≥ 50 % dilated S2 lung mask (median ~13k per patient; only the
  slices that have one are embedded). The same tokens as §10's `patch_lung`.
- **Compression:** 1024 → 128 dims by PCA, fitted (`--fit-pca`) on all lung tokens of 256 random
  train-split patients (exact covariance, no subsample). Stored float16: ~16k × 13k × 128 × 2 B ≈ 54 GB.
- **Per token:** slice `z` (0 = inferior), patch row `r` (anterior → posterior) and column `c`
  (patient right → left); `lobe`, the majority TotalSegmentator lobe among the token's pixels on
  the native grid (no resampling; 0 = none, i.e. the dilated rim, 1 LUL, 2 LLL, 3 RUL, 4 RML,
  5 RLL); `lung_pct`; `edge_mm`, the mean 3D distance to the edge of the dilated lung mask.
  Checked: every cohort patient has a segmentation on the CT's own grid (same affine), and
  labels 10/11 lie on the patient's left, 12–14 on the right (TotalSegmentator v2 order).
- **Per patient:** `patch_lung` (mean of the full 1024-d tokens: the mean-pooling baseline from the
  very same tokens), `cls_lung`, `n_tok`, `n_slices`.
- **Files** (write-once, provenance sidecars, §11): `dinov3_tokens_lung_1mm.pca.npz`,
  `dinov3_tokens_lung_1mm.npz` (metadata, `offsets`: patient i's tokens are rows
  `offsets[i]:offsets[i+1]`), `dinov3_tokens_lung_1mm.tokens.npy` (float16, memory-mappable).

```bash
# from the ssl-dinov3-anomaly checkout
sbatch slurm/submit_s10_tokens.sh --fit-pca --out data/embeddings/dinov3_tokens_lung_1mm.npz
sbatch --array=0-5 slurm/submit_s10_tokens.sh --out data/embeddings/dinov3_tokens_lung_1mm.npz
sbatch -A aura_thymus -p short -c 4 --mem 16g -t 02:00:00 -J s10_merge \
    -o /faststorage/project/aura_thymus/student_pipeline/logs/s10_%x_%j.out \
    --wrap "env/.venv/bin/python -m lungcancer.anomaly.s10_embed_tokens --merge --n-shards 6 --out data/embeddings/dinov3_tokens_lung_1mm.npz"
```

### S10 for the T1 and T2 screens (`--year 1|2`)

The same tokens for the later screening rounds, so all three rounds live in one token space (the T0
PCA basis, `--pca`). The lung mask and box centre are rebuilt from that round's own segmentation
with S2's exact recipe (`s2_lung_mask`: lobes resampled to 2.5 mm, ≥ 0.5, dilated 5 mm, centred on
the lung bounding box); on T0 scans this reproduces the S2 cache voxel for voxel, its centre and its
QC values (5 random patients). Per patient the QC values `lung_ml`, `lung_z_mm`, `clipped_frac`,
`lung_mean_hu` are stored (S3's thresholds can be applied later), and `ok = False` marks an empty
lung mask. Patients: cohort patients with that round's CT **and** segmentation (T1 12,383 incl. 620 of
the 1,034 cancers; T2 12,347 incl. 482; ~2,500 CTs per round have no TotalSegmentator output yet).
Uses: change between rounds (pooled or per lobe, no registration), landmark analyses at T1,
every scan as a training sample, and anomaly pooling against the patient's **own** earlier scan.

```bash
for y in 1 2; do
  a=$(sbatch --parsable --array=0-5 slurm/submit_s10_tokens.sh --year $y \
        --pca data/embeddings/dinov3_tokens_lung_1mm.pca.npz --out data/embeddings/dinov3_tokens_lung_1mm_yr$y.npz)
  sbatch -A aura_thymus -p short -c 4 --mem 48g -t 02:00:00 -J s10_merge_yr$y --dependency=afterok:$a \
      -o /faststorage/project/aura_thymus/student_pipeline/logs/s10_%x_%j.out \
      --wrap "env/.venv/bin/python -m lungcancer.anomaly.s10_embed_tokens --merge --n-shards 6 --year $y --out data/embeddings/dinov3_tokens_lung_1mm_yr$y.npz"
done
```

### S11: anomaly scores (`lungcancer/anomaly/s11_anomaly.py`, 1 GPU)

- **Reference (memory bank):** tokens of train-split patients whose T0 read has no non-calcified
  nodule ≥ 4 mm (`ctab` code 51): 8,275 patients. Radiology reads only, no cancer outcome; val
  and test patients are never in it.
- **Cells:** a token is compared only with reference tokens of its cell = zone × scanner group.
  - Zone (10): lobe (rim tokens without a lobe take the lobe of the patient's nearest lobed token)
    × edge (`edge_mm` ≤ 10, next to the lung surface incl. the hilum) / inner.
  - Scanner group (8): manufacturer × kernel family. Soft: GE STANDARD; Siemens B ≤ 40 and plain
    "B"; Philips A/B; Toshiba FC01–FC20. The rest of each manufacturer is sharp. The smallest groups
    (GE sharp, Philips soft) have ~100 reference patients.
  - A cell with < 20 reference patients uses its zone over all scanner groups (only happens in small
    test runs). Cells with > 300k reference tokens are randomly subsampled to 300k.
- **Distance:** 1 − cosine similarity of L2-normalised PCA tokens; exact search (fp16 matrix products
  on the GPU); the patient's own tokens are masked out. `d1` = nearest token (AnomalyDINO), `dk` =
  mean of the 3 nearest. Per cell, `thr99` = the 99th percentile of `d1` over reference tokens.
- **Checks** (CPU job, first 300 patients): `d1` equals a brute-force nearest-neighbour search over
  all reference tokens of the cell for 300 random tokens (max difference 0.0001); reference patients
  (scored leave-own-out) and the others have the same median `d1` (0.100), so no own-token leak.
- **Output:** `dinov3_tokens_lung_1mm.anomaly.npz`: per token `d1`, `dk`, `zone`, `cell`,
  `lobe_filled`; per patient scanner `group`, `ref`; per cell `bank_size`, `bank_fallback`, `thr99`.

```bash
sbatch slurm/submit_s11_anomaly.sh          # from the ssl-dinov3-anomaly checkout
```

### S12: patient features and the nodule positive control (`lungcancer/anomaly/s12_features.py`, CPU)

- **25 features** per patient: overall mean of the top 1 % `d1` (AnomalyDINO's image score), max,
  99th percentile, top 1 % of `dk`, log(1 + tokens above their cell's `thr99`), their share; per lobe
  top 1 % / max / log count; edge and inner top 1 % / log count. Written with the same tokens'
  `patch_lung` and the lobe/position of the hottest token → `dinov3_tokens_lung_1mm.anomaly_features.npz`.
  S7/S9 feature sets: `anomaly`, `patch_lung`, `patch_lung_anomaly`.
- **Positive control** (`--positive-control`, val split, no cancer labels): T0 nodule ≥ 4 mm.
  - AUC of the untrained scores, and of logistic probes fitted on train (anomaly, `patch_lung`, both),
    with bootstrap CIs and paired ΔAUC against `patch_lung`.
  - AUC by largest-nodule diameter and attenuation.
  - Localisation: the lobe with the highest anomaly vs the reported lobes, against the chance of
    hitting them by lobe size. → `runs/s12_positive_control/`.
- **Cancer** (only if the positive control works): S9 5-fold CV of `anomaly`, `patch_lung`,
  `patch_lung_anomaly`, alone and + clinical-5, compared with the existing `cv_*` runs (same folds);
  C after 1 year as well as C. S5 on the test split only with the user's OK.

```bash
for mode in "" "--positive-control"; do
  sbatch -A aura_thymus -p short -c 8 --mem 48g -t 02:00:00 -J s12_features \
      -o /faststorage/project/aura_thymus/student_pipeline/logs/s12_%x_%j.out \
      --dependency=singleton --wrap "env/.venv/bin/python -m lungcancer.anomaly.s12_features $mode"
done
```

## 15. Anomaly pooling on the whole CT: pilot (S15), branch `ssl-anomaly-viz`

**Why.** `lungcancer/anomaly/viz_anomaly.py` showed that S11 never scored the inside of a 7 cm tumour (102806):
TotalSegmentator leaves tumours out of the lobes, so their tokens are < 50 % lung and dropped; only the
tumour's edge lit up. Before re-embedding the cohort, a pilot asks whether lesions light up once the
mask stops dropping them.

**Design** (`lungcancer/anomaly/s15_pilot_full.py`, one GPU job). Same encoder and input as S10 (DINOv3 ViT-L/16, lung
window, 1 mm, 16 mm patches). Every body token of 494 patients (`data/pilot_s15.csv`, `--select`) is
embedded once (PCA 256 dims fitted on 48 reference patients' body tokens) and flagged:
- `lung`: >= 50 % in the dilated lung mask (S10's set, the baseline);
- `hull`: >= 50 % inside the per-side convex hull of the lung on each slice, minus every voxel
  TotalSegmentator labels as another structure (heart, vessels, spine, liver...): the lung's outline with
  unlabelled tissue such as tumours filled in. Caveat: in 102806 part of the tumour is labelled aorta;
- `body`: every token (the whole CT).
Bank = S11 reference patients (no T0 nodule >= 4 mm): 300 GE soft, 150 Toshiba sharp. Queries: GE soft val,
10 each with a largest nodule >= 15 mm / single 8-14 mm / single 4-7 mm, 10 healthy (screen negative, no
significant abnormality, no T0 finding, no cancer); plus 102806 and 3 healthy Toshiba-sharp val. A token is
compared only within its cell = scanner group x position (16 z bands over the lung's extent, 4 row and 6
column bands over its in-plane extent); d1 = 1 - cosine to the nearest reference token of another patient.
Reference patients are scored leave-own-out, giving thr99 per group and version.

```bash
env/.venv/bin/python -m lungcancer.anomaly.s15_pilot_full --select     # login node
sbatch slurm/submit_s15_pilot.sh                           # from the ssl-anomaly-viz worktree
```
