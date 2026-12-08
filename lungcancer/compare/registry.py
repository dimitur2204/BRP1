"""Which models the comparison covers, where their outputs live, and how to label them.

One row per *score*. A score is one number per patient (higher = higher lung-cancer
risk; a Cox log-hazard "eta"). Every score here was produced for all 16,345 patients of
`data/cohort.csv` (same pids, same train/val/test split), so all of them can be compared
on the same 2,452 test patients (155 cancers).

`tested` = the score was already evaluated on the test split by its own branch (S5).
Only tested scores get test metrics in this comparison. Untested runs (feature sets or
recipes that lost on val, in-house DINO probes) appear only in the val/training-curve
figures, so building this comparison does not open the test split for any new model.

Owners follow the user's note (2026-11-02): Plamen's branches are `cnn3d-lungs-cox`,
`ssl-dino`, `cnn-clinical-cox`; the others are Dimitar's.
"""
from __future__ import annotations

from pathlib import Path

STUDENT_RUNS = Path("/faststorage/project/aura_thymus/student_pipeline/runs")
PLAMEN_RUNS = Path("/faststorage/project/aura_thymus/plamen_pipeline/runs")

# Groups, in display order.
GROUPS = {
    "reference": "Reference (no image model)",
    "cnn": "Supervised 3D CNN (image only)",
    "ssl_frozen": "Frozen foundation-model features + linear Cox probe (image only)",
    "ssl_finetune": "Self-supervised ViT, fine-tuned (image only)",
    "clin_cnn": "CNN trained with clinical covariates in the loss (image part only)",
    "combined": "Image + clinical in one score",
}

# key, label, group, branch, owner, source run dir (None = computed in m2), column in
# pred.csv, tested on test before this comparison, one-line description.
MODELS = [
    # ── references ───────────────────────────────────────────────────────────
    dict(key="age", label="Age alone", group="reference", branch="cnn3d-lungs-cox",
         owner="Plamen", run=None, col=None, tested=True,
         desc="Age at T0 used directly as the risk score (no fitting)."),
    dict(key="clin3", label="Clinical-3 (age, sex, smoking)", group="reference",
         branch="ssl-foundation-probe", owner="Dimitar", run=STUDENT_RUNS / "probe_clinical",
         col="eta", tested=True,
         desc="Elastic-net Cox on age, sex, current/former smoking; fitted on train, "
              "penalty chosen on val (S7 probe with no image features)."),
    dict(key="clin5", label="Clinical-5 (+ lung volume, density), val fit", group="reference",
         branch="cnn3d-lungs-cox", owner="Plamen", run=None, col=None, tested=True,
         desc="Cox on age, sex, smoking, lung volume (mL) and mean lung HU, fitted on val "
              "(the S5 'clinical' reference that every added-value number is measured against)."),
    dict(key="clin5_train", label="Clinical-5, fitted on train", group="reference",
         branch="model-comparison", owner="Dimitar", run=None, col=None, tested=True,
         desc="The same five covariates in a Cox model fitted on train (724 cancers), as the "
              "clinical part of the cnn-clinical-cox models (offset's fixed part is exactly this "
              "fit; its test predictions already exist as `eta_clin`). The fair reference for "
              "the full-score models, whose clinical part was also fitted on train. No tuning."),
    # ── supervised CNNs ──────────────────────────────────────────────────────
    dict(key="cnn_baseline", label="CNN 2.5 mm, constant lr", group="cnn",
         branch="cnn3d-lungs-cox", owner="Plamen", run=STUDENT_RUNS / "baseline", col="eta",
         tested=True,
         desc="First 3D CNN run: constant lr 3e-4, early stopping (best epoch 5). Underfits."),
    dict(key="cnn_cosine", label="CNN 2.5 mm, cosine lr", group="cnn",
         branch="cnn3d-lungs-cox", owner="Plamen", run=STUDENT_RUNS / "cosine", col="eta",
         tested=True,
         desc="The reference CNN: same net, peak lr 1e-3, 3-epoch warm-up, cosine decay, "
              "80 epochs, best val-C epoch (57)."),
    dict(key="cnn_sybil", label="CNN 1.4 mm (Sybil grid)", group="cnn",
         branch="cnn3d-sybil-grid", owner="Dimitar", run=STUDENT_RUNS / "sybil_cosine",
         col="eta", tested=True,
         desc="`cosine` recipe unchanged on Sybil's in-plane resolution "
              "(1.40625 x 1.40625 x 2.5 mm, 256x228x128 grid)."),
    # ── frozen foundation models ─────────────────────────────────────────────
    dict(key="probe_3dino", label="3DINO-ViT frozen + probe", group="ssl_frozen",
         branch="ssl-foundation-probe", owner="Dimitar",
         run=STUDENT_RUNS / "probe_3dino_cls_patch", col="eta", tested=True,
         desc="Frozen 3DINO-ViT (3D medical SSL, public weights) on the same masked 2.5 mm "
              "volume; CLS + mean patch token -> elastic-net Cox (feature set chosen on val)."),
    dict(key="probe_dinov3", label="DINOv3 2D frozen + probe", group="ssl_frozen",
         branch="ssl-dinov3-slices", owner="Dimitar",
         run=STUDENT_RUNS / "probe_dinov3_patch", col="eta", tested=True,
         desc="Frozen Meta DINOv3 ViT-L/16 (natural images) on every axial slice, slices "
              "upscaled x2, pooled per patient; mean patch token -> elastic-net Cox."),
    dict(key="probe_dinov3_s1", label="DINOv3 2D frozen, no upscaling", group="ssl_frozen",
         branch="ssl-dinov3-slices", owner="Dimitar",
         run=STUDENT_RUNS / "probe_dinov3s1_cls", col="eta", tested=True,
         desc="Resolution control for DINOv3: slices at native size (scale 1); "
              "CLS token chosen on val."),
    # ── self-supervised ViT, fine-tuned ──────────────────────────────────────
    dict(key="vit_dino_ft", label="ViT, NLST-DINO init, fine-tuned", group="ssl_finetune",
         branch="ssl-dino", owner="Plamen", run=PLAMEN_RUNS / "finetune" / "dino_ep39",
         col="eta", tested=True,
         desc="22M-parameter 3D ViT pretrained with DINOv2-3D-Med on NLST train+val lungs "
              "(no labels, no test patients), epoch-39 teacher, then fine-tuned with the Cox "
              "loss for 30 epochs (last epoch)."),
    dict(key="vit_scratch", label="ViT, random init (control)", group="ssl_finetune",
         branch="ssl-dino", owner="Plamen", run=PLAMEN_RUNS / "finetune" / "scratch",
         col="eta", tested=True,
         desc="Same ViT and recipe from random weights: shows what the DINO pretraining adds."),
    # ── CNN trained with clinical covariates in the loss ─────────────────────
    dict(key="cnn_offset", label="CNN + clinical offset (image part)", group="clin_cnn",
         branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "offset", col="eta", tested=True,
         desc="`cosine` CNN trained inside a Cox model whose clinical-5 part is fixed "
              "(offset): the image learns only the residual risk."),
    dict(key="cnn_joint_s0", label="CNN + clinical joint, seed 0 (image part)",
         group="clin_cnn", branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "joint", col="eta", tested=True,
         desc="As offset, but the clinical coefficients train together with the CNN."),
    dict(key="cnn_joint_s1", label="CNN + clinical joint, seed 1 (image part)",
         group="clin_cnn", branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "joint_s1", col="eta", tested=True,
         desc="Joint recipe, seed 1."),
    dict(key="cnn_joint_s2", label="CNN + clinical joint, seed 2 (image part)",
         group="clin_cnn", branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "joint_s2", col="eta", tested=True,
         desc="Joint recipe, seed 2."),
    dict(key="cnn_joint_ens3", label="CNN + clinical joint, 3-seed ensemble (image part)",
         group="clin_cnn", branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "joint_ens3", col="eta", tested=True,
         desc="Mean of the three seeds' image scores, each z-scored on val. Built after "
              "the seeds were seen (no seed picked)."),
    # ── image + clinical in one score ────────────────────────────────────────
    dict(key="probe_3dino_clin", label="3DINO + clinical-3 probe", group="combined",
         branch="ssl-foundation-probe", owner="Dimitar",
         run=STUDENT_RUNS / "probe_3dino_cls_patch_clin", col="eta", tested=True,
         desc="One elastic-net Cox on 3DINO features + age, sex, smoking."),
    dict(key="probe_dinov3_clin", label="DINOv3 + clinical-3 probe", group="combined",
         branch="ssl-dinov3-slices", owner="Dimitar",
         run=STUDENT_RUNS / "probe_dinov3_patch_clin", col="eta", tested=True,
         desc="One elastic-net Cox on DINOv3 features + age, sex, smoking."),
    dict(key="cnn_offset_total", label="CNN + clinical offset (full score)", group="combined",
         branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "offset", col="eta_total", tested=True,
         desc="The offset model's own output: fixed clinical-5 part + image part."),
    dict(key="cnn_joint_s0_total", label="CNN + clinical joint s0 (full score)",
         group="combined", branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "joint", col="eta_total", tested=True,
         desc="The joint model's own output: learned clinical-5 part + image part."),
    dict(key="cnn_joint_s1_total", label="CNN + clinical joint s1 (full score)",
         group="combined", branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "joint_s1", col="eta_total", tested=True,
         desc="Joint seed 1, full score."),
    dict(key="cnn_joint_s2_total", label="CNN + clinical joint s2 (full score)",
         group="combined", branch="cnn-clinical-cox", owner="Plamen",
         run=PLAMEN_RUNS / "clinical_cox" / "joint_s2", col="eta_total", tested=True,
         desc="Joint seed 2, full score."),
]

# Scores read on their own vs added to clinical-5. Image parts of the clinical-aware CNNs
# are residual scores by design; they are meant to be read together with clinical.
HEADLINE = ["clin5", "cnn_cosine", "cnn_sybil", "probe_3dino", "probe_dinov3",
            "vit_dino_ft", "cnn_joint_s0", "cnn_joint_ens3"]
REFERENCE_CNN = "cnn_cosine"

# Neural runs with a per-epoch history.csv (training curves). Val-only runs included.
HISTORIES = {
    "cnn_baseline": STUDENT_RUNS / "baseline",
    "cnn_cosine": STUDENT_RUNS / "cosine",
    "cnn_sybil": STUDENT_RUNS / "sybil_cosine",
    "cnn_offset": PLAMEN_RUNS / "clinical_cox" / "offset",
    "cnn_joint_s0": PLAMEN_RUNS / "clinical_cox" / "joint",
    "cnn_joint_s1": PLAMEN_RUNS / "clinical_cox" / "joint_s1",
    "cnn_joint_s2": PLAMEN_RUNS / "clinical_cox" / "joint_s2",
    "vit_dino_ft": PLAMEN_RUNS / "finetune" / "dino_ep39",
    "vit_scratch": PLAMEN_RUNS / "finetune" / "scratch",
    # val-only recipe screen (cnn3d-lungs-cox, 2026-10-17): never evaluated on test
    **{f"trial_{n}": STUDENT_RUNS / "cosine_improved_trial" / n for n in (
        "e40_ema_s0", "e40_ema_s1", "e40_ema_s2", "e40_epb4_s0", "e40_epb4_s1", "e40_epb4_s2",
        "epb4_s0", "epb4_s1", "epb4_s2")},
}

# Elastic-net probes: penalty path (val C per penalty). Includes feature sets that lost on val.
PROBES = sorted(p.name for p in STUDENT_RUNS.glob("probe_*") if (p / "probe_grid.csv").exists())

# In-house DINO pretraining runs (ssl-dino): loss curves + val-only probes per checkpoint.
DINO_PRETRAIN = {
    "trial_2h/small": STUDENT_RUNS / "dino" / "trial_2h" / "small",
    "trial_2h/big": STUDENT_RUNS / "dino" / "trial_2h" / "big",
    "small_150ep/default": STUDENT_RUNS / "dino" / "small_150ep" / "default",
    "small_150ep/stable": STUDENT_RUNS / "dino" / "small_150ep" / "stable",
}
DINO_PROBES = STUDENT_RUNS / "dino_probe"


def model_table():
    import pandas as pd
    return pd.DataFrame([{k: (str(v) if isinstance(v, Path) else v) for k, v in m.items()}
                         for m in MODELS])
