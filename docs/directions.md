# Next direction: self-supervised 3D encoders on NLST

Written 2026-10-26 after reading three papers. Status: D1 is coded (S6/S7,
`docs/pipeline.md` §8); D2–D4 are proposals.

## What the papers contribute

| paper | what it does | what we take from it |
|---|---|---|
| **DrasCLR** (Yu et al., MedIA 2024) | Contrastive SSL on 3D lung CT patches (COPDGene, 9k scans). Patches are anchored to atlas landmarks by registration. Hard negatives are *the same anatomical location in other patients*. Convolutions are conditioned on location (Loc-CondConv). Frozen features + linear readout predict spirometry, emphysema grades and survival (Cox + confounders, C 0.76 vs 0.74 hand-crafted). | (1) A **frozen encoder + linear Cox readout** is a legitimate, cheap evaluation protocol. (2) **Anatomical location matters**: the same texture means different things in different lung regions. Their ablation drops 6–16 points when location is randomised. (3) They needed ANTs registration (2 days). We already have TotalSegmentator **lobes** as a free anatomical coordinate system. |
| **3DINO** (Xu et al., npj Digit. Med. 2025) | DINOv2 adapted to 3D: [CLS] self-distillation + masked patch-token prediction, ViT-L/16, ~100k CT/MRI/PET volumes (incl. 500 NLST patients). Frozen linear probes beat other pretrained 3D models, and gains are largest with little labelled data. | **Public weights** (Hugging Face, CC BY-NC-ND), so a SOTA general encoder can be tested on our split *without any training*. Patch tokens give a spatial feature map. |
| **MAE vs JEPA for 3D brain MRI** (Ergün et al., arXiv 2606.13315) | Controlled comparison of SSL objectives for disease *classification* (not segmentation). MAE + a high-pass spectral loss wins when the signal is high-frequency (tumour grade); variance–covariance regularisation helps multi-factor signals. Frozen probes match or beat fine-tuning on subtle, weak-signal tasks. | (1) **The pretraining objective must match the signal's structure.** Lung-cancer risk mixes high-frequency (nodules) and diffuse (emphysema, fibrosis) signal. (2) For weak signals, **try frozen before fine-tuning**. (3) Few-shot advantage over a supervised 3D ResNet, which is our situation (~700 train events). |

## Constraints from our data

- Labels: the public IDC-780 package has lung-cancer time/event, age, sex,
  race, smoking status and screening results, plus `ctab` radiologist reads
  per screen (code 60 "significant cardiovascular abnormality" confirmed on
  the heart branch). It has **no mortality, cause of death, pack-years or
  comorbidities** (needs CDAS, `docs/future_data_request_cdas.md` on the heart
  branches). **To verify on the cluster:** whether `prsn` has cancer
  location (lobe), histology and stage. Also which other `ctab` codes and
  nodule fields (lobe, diameter, attenuation) exist.
- Images: 25,861 baseline CTs on disk; 16,345 are in the cohort with lung
  masks. ~9.5k controls have no TotalSegmentator mask. They are unlabelled
  data for SSL and need no mask for pretraining.
- Our from-scratch CNN is at roughly C ≈ 0.69 (old pipeline, 5-seed
  ensemble). Fill in the new S4 baseline numbers here.

## Proposed line of work

**Question: how much of the future lung-cancer risk visible on a baseline CT
can a self-supervised encoder capture without labels, and *where in the lung*
does that risk sit?**

**D1. Frozen 3DINO probe (started).** Feed the S2 volumes through frozen
3DINO-ViT and fit a linear Cox probe (S6, S7). Compare test C, C after 1 year and
time-dependent AUC against the S4 CNN and a clinical-only Cox on the same split,
all through `s5_evaluate.py`. This is one GPU job plus minutes of CPU. Each later step
reuses this embed → probe harness.

**D2. What does the encoder see? (positive controls).** Use the same frozen
features to fit linear probes for T0 `ctab` findings: emphysema, cardiovascular
abnormality, nodule ≥ 4 mm present, and fibrosis if coded. This is the DrasCLR readout idea.
If the probe finds emphysema but not cancer risk, the encoder is fine and the
task is hard. If it finds neither, the input (masked, 2.5 mm) is the problem.

**D3. In-domain SSL on NLST.** Continue 3DINO pretraining, or train MAE with
the spectral loss, on the ~22k baseline CTs of **train-split and
unmasked/out-of-cohort patients only** (no val/test images). Then probe again with
the identical D1 protocol. This tests the MRI paper's point that the objective
should match the signal, here in lung CT, where nobody has compared objectives
for cancer *risk*.

**D4. Lobe-level risk (the novel part).** Pool patch tokens (`--save-tokens`)
per TotalSegmentator lobe. DrasCLR's location conditioning works here
without registration. Ask whether the lobe where cancer is later diagnosed
is distinguishable from the patient's other lobes at T0, and whether this still
holds in lobes **without** a T0 nodule ≥ 4 mm. A yes would mean that diffuse tissue
change predicts where the tumour will arise. Clinically, that could support
lobe-targeted follow-up. Needs: lobe labels in the S2 cache, and the
`prsn` location fields + `ctab` nodule lobes verified.

## Risks and open points

- **Licence:** 3DINO weights are CC BY-NC-ND 4.0, so non-commercial
  research only (industry-funded research is excluded) and no redistribution.
  Confirm the project qualifies before downloading.
- **Domain mismatch:** 3DINO saw unmasked, variable-spacing volumes. Our
  input is masked lungs at 2.5 mm. If D1 is weak, rerun S6 on unmasked chest
  crops before concluding.
- **Image overlap:** 500 random NLST patients' images (not labels) were in
  3DINO pretraining. This is negligible for label leakage, but it should be stated.
- **Selection:** with ~155 val events, the l2 choice and the feature-set
  choice are noisy. Report test results only for the val-chosen setting.

---

# MedDINOv3 on NLST (branch `ssl-meddinov3`, 2026-11-09)

Status: proposal. The weights are converted and checked, and a CPU first look is done
(`docs/pipeline.md` §14). Nothing below has run on the cohort yet.

## Why this model is worth a look

MedDINOv3 (Li et al. 2025, arXiv 2509.02379, Apache-2.0) is Meta's DINOv3 ViT-B/16 with
further pretraining on **3.87 M axial CT slices** (CT-3M, 16 public segmentation datasets).
Our best frozen encoder so far is Meta's DINOv3 ViT-L/16 on natural images (S9 CV C 0.702
alone, 0.710 + clinical). So the question is whether a CT-specific DINOv3 does better.
Three properties make MedDINOv3 different from what we have tried:

1. **CT-native input.** It reads HU directly (clamp ±1000 HU, one z-score), not a
   display window with ImageNet statistics.
2. **High-resolution adaptation.** It was pretrained at 0.45 mm pixels with 512–896 px
   slices, so 8 mm tokens (0.5 mm pixels) are within its training regime. On the
   anomaly branch, 16 mm DINOv3 tokens could not see 4–14 mm nodules (AUC ≈ 0.5).
3. **ViT-B.** It is ~3.5× cheaper per token than ViT-L, so 4× more tokens per slice cost
   about the same GPU time as our ViT-L 1 mm runs.

What it is *not*:
- Its pretraining data are abdomen-heavy. Chest coverage comes from TotalSegmentator
  and MSD Lung, and it saw no NLST, LIDC or LUNA, so a frozen evaluation on NLST is clean.
- The paper reports only segmentation fine-tuning (AMOS, BTCV, KiTS, LiTS). There are no
  frozen-feature, classification or risk results to lean on, so "valid on NLST" has to
  be shown here.

## Step V: validity (must come first)

- **V1. Frozen benchmark, same protocol as every other encoder.** S8-full with
  `--window ct --weights-dir models/meddinov3-vitb16-ct3m`, at 1 mm (16 mm tokens, the
  same token size as DINOv3 1 mm) and at 0.5 mm (8 mm tokens). Then S9 5-fold CV, alone /
  + clinical-3 / + clinical-5, and the paired ΔC against the existing `cv_*` runs. The
  folds are the same, so no new test-split reading is needed.
- **V2. Positive controls without cancer labels** (val split only). Logistic probes on
  `patch_lung` for T0 `ctab` findings:
  - nodule ≥ 4 mm (DINOv3 bar: 0.623 for S10 `patch_lung`, 0.599 for autoresearch E1);
  - nodule-size strata, where the 4–14 mm group is the one DINOv3 misses;
  - emphysema;
  - cardiovascular abnormality.
  This shows *what* the model sees, independently of the weak cancer signal.
- **Rule:** MedDINOv3 is "valid and better" only if it beats DINOv3 on V1 (paired ΔC CI
  > 0) or clearly on V2 nodules (4–14 mm AUC ≥ 0.60 against DINOv3's ~0.57–0.63).
  Otherwise it is a cheaper equal at best, and only ideas I1/I3 still make sense.

## Ideas: what could be new and useful

- **I1. Small-token nodule signal** (the open question from the anomaly branch). That
  branch stopped because 16 mm tokens dilute nodules. The decision left open was "test
  smaller tokens"; MedDINOv3 at 0.5 mm is the natural model for it. Re-run the S12 nodule
  control (and, if it passes, anomaly pooling) on 8 mm tokens. Cheap if V1 at 0.5 mm runs
  with `--save`-style token output (S10 with `--weights-dir`/`--window ct`).
- **I2. Learned attention pooling → where the risk sits** (makes old D4 concrete). Replace
  the mean of ~13k–50k lung tokens with a gated-attention MIL head trained with the Cox
  loss on frozen tokens (PCA-reduced, as S10). The attention map is a per-patient risk
  heatmap. Test it, without any localisation labels in training, against:
  - `ctab` nodule lobes (T0);
  - the lobe of the later cancer (`sct_epi_loc` on the anomaly branch).
  Within-patient lobe ranking avoids the between-patient variance that sank the anomaly
  scores. New: weakly supervised localisation of *future* cancer from a frozen CT
  foundation model. Useful: a visible reason for a risk score, and lobe-targeted
  follow-up.
- **I3. Change between screens, the patient as their own reference.** The T1/T2 DINOv3
  tokens are already in the store (S10 `--year 1|2`, 41 GB each). Per lobe × zone, measure
  how T1 tokens moved from the same patient's T0 tokens. Use nearest-neighbour distance,
  so no registration is needed. Then evaluate as a landmark Cox model from T1 (cancers
  after T1). This is what radiologists do (Lung-RADS growth/new nodule) and what
  population anomaly could not do. It can start on the existing DINOv3 tokens with no
  GPU; MedDINOv3 8 mm tokens would be the second round.
- **I4. Whole-chest organ panel.** MedDINOv3 was pretrained on TotalSegmentator-style
  anatomy, so pool its tokens per TotalSegmentator organ (heart, aorta, vertebrae, chest
  wall muscle, fat, liver dome). Questions:
  - Which organs carry lung-cancer risk beyond the lungs? The sternum is the negative
    control from the old branch.
  - Do organ embeddings give an "organ age" gap (age regression residual)?
  This also connects to the heart / thymus-ageing work.
- **I5. Parameter-efficient fine-tuning** (LoRA on the last blocks + an attention-MIL
  Cox head). Only if V1 shows frozen MedDINOv3 is at least level with DINOv3. It costs the
  most GPU and overfits most easily with ~700 train events.

Recommended order: V1 + V2 (one GPU array per resolution, then CPU jobs), then I2 and I3
in parallel (I3 can start now on the DINOv3 T1/T2 tokens), then I1 only if 0.5 mm passes
V2.

## Risks

- **Scale.** Our CTs on disk are 1 × 1 × 2 mm (`derived/ct_1x1x2mm`), so 0.5 mm pixels
  are an interpolated 2× upsample (trilinear in S8-full). That matches the model's scale but adds no detail. Native
  ~0.6–0.7 mm slices would need the original DICOMs.
- **Position-dominated tokens?** No: the leading PCA components look positional, but linear token probes (`docs/pipeline.md`
  §14) read more anatomy and lung density from MedDINOv3 tokens than from DINOv3-L tokens.
- **Noise in model selection.** Same as before: S9 CV for comparisons; S5 on the test
  split only with the user's OK.
