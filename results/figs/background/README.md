# Background-chapter figures

Made by `lungcancer/figures/fig_background.py` (`env/.venv/bin/python -m lungcancer.figures.fig_background`, CPU, ~2 min).
Each figure is here as `.png` (300 dpi) and `.pdf`, sized for one 16 cm column with 8 pt text.
The images are committed (user decision 2026-12-07; NLST CT is public on TCIA). They show one
participant's CT and individual follow-up, so regenerate rather than hand-edit them.

## Common provenance

- CT participant: pid **213085** (train split, control: event = 0), cache row 14858.
  SIEMENS Sensation 16, B30f kernel, 1 mm reconstructed slices; lung volume 5.51 L.
  Chosen as a typical lung: train control, not clipped, lungs fully scanned, lung volume
  5–6 L and mean lung HU −850 to −825 (near the train median), kernel B30f/STANDARD,
  ≤ 2 mm slices; picked by eye from 6 random candidates. Not 107725 / 133764 (duplicate scans).
- CT: `derived/ct_1x1x2mm/213085_yr0.nii.gz`, voxel size **1 × 1 × 2 mm** (L-R × A-P × S-I),
  324 × 324 × 141 voxels, RAS-reoriented with nibabel.
- Mask: `derived/totalseg_fullres/213085_yr0/seg.nii.gz` (TotalSegmentator `total`; lobe labels
  10 left upper, 11 left lower, 12 right upper, 13 right middle, 14 right lower).
- Axial slice used in figures 2, 4, 5, 6: native index **z = 68** (0-based, RAS, inferior → superior),
  the slice closest to the lung bounding-box centre in which all five lobes are visible (≥ 300 px each).
- Orientation: radiological convention (patient's right on the image's left; anterior at the top).
  Checked in code: on the axial slice, the three right-lobe labels (12–14) lie in image columns
  left of the two left-lobe labels (10, 11).
- Lung window everywhere: [-1350, 150] HU (W 1500 / L -600),
  from `lungcancer/nlst.py` (`HU_LO`, `HU_HI`).
- Random seed for figures 5 and 7: `20261207` (numpy `default_rng`).
- Colours: Okabe–Ito palette. No pid appears in any figure.

## Figures

### 1. `ct_views` — the CT as a 3D volume

Suggested caption: *A low-dose chest CT is a 3D volume. (a) Axial, (b) coronal and (c) sagittal
slices through the lungs of one participant, lung window. Voxel size 1 × 1 × 2 mm; scale bar 2 cm.
Dashed lines show where the other planes cut each slice.*

Provenance: axial z = 68, coronal y = 148 (lung centroid),
sagittal x = 231 (centroid of the right lung, so the three right lobes show).
Coronal/sagittal are shown with 2:1 pixel aspect (2 mm slices). Window [−1350, 150] HU.
Frame colours match the dashed cut lines (orange = axial, blue = coronal, yellow = sagittal).

### 2. `ct_windows` — display windows

Suggested caption: *The same axial slice shown with three display windows: (a) the full HU range
of the scan, (b) a soft-tissue window (W 400 / L 40) and (c) the lung window used as model input
(W 1500 / L −600, i.e. [−1350, 150] HU). Lung texture is visible only in (c).*

Provenance: z = 68; (a) [-1024, 3071] HU = min/max of this scan;
(b) [−160, 240]; (c) [−1350, 150].

### 3. `hu_histogram` — HU distribution

Suggested caption: *Histogram of the HU values of the whole scan (grey) and of the lung voxels
(blue, TotalSegmentator lobes), log scale. Air is at −1000 HU, water at 0; the shaded bands are the
lung window and the approximate bone range; −950 HU is the usual emphysema threshold.*

Provenance: all 14,801,616 voxels of the scan, 2,756,711 lung voxels (undilated lobe mask); bins [-1400, 2000] HU, 10 HU wide.
Scan range -1024 to 3071 HU (0 voxels below −1400; the
spike at −1024 HU is the padding outside the reconstruction circle).
Bone band 300–1900 HU is a textbook approximation, not measured here.

### 4. `lung_mask` — lobe segmentation and model input

Suggested caption: *Lung segmentation and model input. (a) Axial slice in the lung window
([−1350, 150] HU). (b) The same slice with the TotalSegmentator lobe segmentation overlaid (right
lung: upper, middle, lower lobe; left lung: upper, lower lobe). The blue outline is the lung mask
dilated by 5 mm, the region the models see. (c) What the model actually receives at this position:
the CT resampled to 2.5 mm voxels and set to 0 (black) outside the dilated mask.*

Provenance: z = 68, the same slice in (a) and (b), cropped to the body; window [−1350, 150] HU.
Orientation labels and the 2 cm scale bar are on (a) only; all three panels have the same scale
and the same radiological orientation (rows anterior → posterior, columns patient right → left).
(b): lobe overlay alpha 0.45, thin white outline of the undilated lobes. The blue outline is the real S2 model input mask
(`data/cache/lungs_u8.npy` > 0: lobes resampled to 2.5 mm, ≥ 0.5, binary dilation 2 voxels = 5 mm
with the 6-connected element), mapped back to the native slice by nearest neighbour (as in S8-full).
(c): `data/cache/lungs_u8.npy` row 14858 (this participant's `row` in `data/cohort.csv`),
cache z-index 60 of 0–127: the 2.5 mm slice whose centre is nearest to native slice
z = 68 (index = round((z − offset_z) / 1.25), offset = lung-bbox centre − (grid − 1) / 2 × step, as in
S2), 0.75 mm from it. Shown as stored: uint8 0–255 on a linear grey scale, 0 (outside the
mask, and outside the 360 × 320 mm box) black, 1–255 = [−1350, 150] HU. Upscaled ×10 by nearest
neighbour (np.kron), no smoothing, and placed by its physical extent on the same 1 mm display grid
as (a)/(b). Check: sampling (c) at every display pixel gives (b)'s mask on 99.63% of pixels;
the script asserts the rest are pixels exactly on a 2.5 mm voxel edge (rounding ties).
At 16 cm each panel is 5.2 cm wide (a 324 mm wide field), so one 2.5 mm voxel prints
at about 0.4 mm: visible as steps along the mask edge rather than as a grid.

### 5. `ssl_views` — self-supervised views

Suggested caption: *Self-supervised learning (DINO): one image is turned into several randomly
augmented views — two large "global" crops and smaller "local" crops — and the network is trained
to produce the same representation for all views of the same image, without any labels.*

Provenance: lung-window slice z = 68 (cropped to the body). Seed 20261207. Global crops: area
32–100 % of the slice, resized to 224 px; local: 5–32 %, 96 px (shown at their relative pixel size);
aspect 3/4–4/3; rotation ±10°; brightness ±0.12, contrast ×0.75–1.25 (on the [0, 1] lung-window scale). Drawn crops (row, col, h, w):
  global: [2, 8, 293, 301], rotation -4.7°, brightness -0.01, contrast 0.95
  global: [55, 77, 241, 242], rotation -7.2°, brightness 0.05, contrast 0.91
  local: [103, 150, 131, 144], rotation 2.2°, brightness 0.11, contrast 0.89
  local: [125, 39, 78, 64], rotation 1.1°, brightness -0.08, contrast 0.91
Note: DINO's own recipe has no rotation (it uses flips, colour jitter, blur, solarisation);
rotation was added here as requested, to illustrate the idea.

### 6. `vit_patches` — how a ViT sees a slice

Suggested caption: *A vision transformer cuts each slice into 16 × 16-pixel patches. (a) Full-CT input
at 1 mm per pixel: each patch covers 16 × 16 mm. (b) Lung-masked input upsampled to 1.25 mm per
pixel: each patch covers 20 × 20 mm. Shaded patches are ≥ 50 % lung; their tokens are averaged into
the patch_lung feature.*

Provenance (a): S8-full grid (`s8_embed_fullct.py`, branch `ssl-dinov3-fullct`), `--pixel-mm 1
--slice-mm 2`: 400 × 320 mm box centred on the lung bounding box, native crop, outside body −1000 HU,
lung window; 25 x 20 patches, 144 ≥ 50 % lung
(S2 dilated mask, nearest neighbour, within the body).
(b): S8 masked lungs at `--scale 2` (`s8_embed_dinov3.py`, branch `ssl-dinov3-slices`; the "s2" run):
the S2 cache slice (2.5 mm, 144 × 128 px) bilinearly upsampled ×2 to 288 × 256 px, outside mask = uint8
air (60); 18 x 16 patches, 93 ≥ 50 % lung.
Cache slice 60, 0.75 mm from the native slice.
Both panels are drawn on the same mm scale (2 cm bars). The scale-1 run ("s1") would be 2.5 mm px,
40 mm patches, 9 × 8 grid.

### 7. `censoring` — follow-up and censoring

Suggested caption: *Follow-up of 15 randomly chosen participants. Each line runs from the baseline CT
(T0) to lung-cancer diagnosis (×) or to the end of follow-up without cancer (○, censored). For
censored participants we only know that no cancer was diagnosed before that time.*

Provenance: `data/cohort.csv` (all splits), seed 20261207: 4 events + 11 censored drawn at random,
sorted by time. Times (years): [7.49, 7.24, 7.13, 6.9, 6.65, 6.61, 6.51, 6.49, 6.49, 6.34, 6.2, 5.95, 2.14, 2.07, 2.07].
Three of the four sampled cancers fall at ~2 y; NLST's third screen (T2) was at ~2 y, so
screen-detected cancers cluster there. No sampled cancer falls in year 1 (27 % of all cancers do).

### 8. `km_cohort` — cumulative incidence

Suggested caption: *Cumulative incidence of lung cancer after the baseline CT in the study cohort
(n = 16,345, 1,034 cancers), estimated as 1 − Kaplan–Meier with 95 % CI;
numbers at risk below. 282 of the cancers (27%)
are diagnosed within the first year (dashed line), many of them likely already present at T0.*

Provenance: `data/cohort.csv`, all splits; lifelines KaplanMeierFitter, time = days / 365.25,
Greenwood (log-log) 95 % CI. Incidence at 1 y 1.73%; at the last event time
(8.17 y) 6.75%; at 7 y 6.69%. At risk by year: {0: 16345, 1: 15970, 2: 15648, 3: 15283, 4: 14960, 5: 14618, 6: 13223, 7: 3145}.
The x-axis stops at 7.5 y (longest follow-up 8.17 y; < 2 % of the cohort is at risk after 7.5 y).
Death from other causes is treated as censoring, so 1 − KM slightly overestimates the cumulative
incidence (no competing-risk adjustment).

### 9. `pipeline` — our approach (schematic)

Suggested caption: *Overview of the approach. The lung-windowed, lung-masked CT is passed through a
frozen, self-supervised image encoder; the resulting embedding (optionally with clinical variables)
feeds an elastic-net Cox model, whose risk score is evaluated with Harrell's C-index.*

No data. The preprocessing box covers both input settings: lung-masked (S2/S8) and whole chest
(S8-full). The clinical box lists the clinical-5 set: age, sex, smoking, lung volume, lung density.
The encoders were trained self-supervised (no cancer labels); their weights stay fixed while the
Cox probe is fitted.
Checked at 16 cm: 1901 × 692 px at 300 dpi (16.1 cm with the 0.02 in save padding, so 99 % scale in a
16 cm column), 8 pt text, no labels overlap or leave their boxes.
