# Self-supervised 3D DINOv2 pretraining, thymus score and fine-tuning (Plamen)

> Section numbers below are those of `docs/pipeline.md` on branch `joint-long`, where this text was written;
> cross-references like "section 11" point there. Code paths are updated to this repository.

## 8. Self-supervised pretraining (DINOv2, branch `ssl-dino`)

Goal: learn lung features **without labels**, then predict time to cancer from
them (linear Cox probe, D5) and compare with `cosine` through the unchanged S5.
Plan and status: `PLAN.md` (D0–D6).

| choice | value | why |
|---|---|---|
| method / code | DINOv2 (DINO + iBOT + KoLeo losses) from [AIM-Harvard/DINOv2-3D-Med](https://github.com/AIM-Harvard/DINOv2-3D-Med) at `77bde4d`, cloned into `ext/` | 3D port with collapse monitors. No released weights, so we pretrain ourselves. Not CT-FM: 128,037 of its ~148k pretraining scans are NLST, so it has seen our test scans (arXiv 2501.09001, Suppl. S5) |
| environment | `env/.venv-dino` (Python 3.11, the repo's `uv.lock`, + pandas) | the repo needs ≥ 3.11; `env/.venv` (3.9) stays for S1–S6 |
| pretraining scans | yr0 + yr1 + yr2 of **train + val** patients that pass the S3 image QC (`data/ssl_scans.csv`, ~34.8k) | no labels are used, so later screening rounds are fair game and give ~2.5× the scans. Test patients are excluded (asserted in S7 and `dino_data.py`), so test scans stay unseen. Consequence: DINO sees more images than the CNN did (without labels); a yr0-only DINO run separates the two effects if needed |
| input | the S2 encoding and grid (2.5 mm, 144×128×128, uint8, 0 outside the lung) for every round | same view as `cosine`, so the comparison isolates self-supervised vs supervised learning. The ViT does not know the spacing; only consistency between pretraining and feature extraction matters |
| views | random 128³ cube; 2 global views (side 0.6–1.0 × 128 → 96³, 2.0–3.3 mm) and 4 local views (0.15–0.30 × 128 → 24³, 2.0–4.0 mm); repo augmentations (affine ±10°, shear 0.1, histogram shift, Gaussian smoothing) | effective voxel size stays near the 2.5 mm used for extraction. Lung fills only ~20% of the grid, so a view with < 30% lung voxels is redrawn (≤ 10 tries) |
| backbone | PRIMUS-M (EVA ViT, 864-dim, depth 16, patch 8³, RoPE + learned position embedding; 146 M parameters) | repo default; it accepts any input size, so the whole 144×128×128 lung (4,608 tokens) is one forward pass at extraction (D4): one embedding per patient, no crop pooling. A smaller ViT is compared in D2 |
| training | repo recipe (`train.yaml`: base lr 0.004 × √(batch/1024), layer decay 0.9, wd 0.04→0.2, 10 warm-up epochs, teacher EMA 0.992→1); 1 GPU, bf16 | the schedules depend on `max_epochs` × steps per epoch, so a run must keep them fixed when it resumes (S8 checks) |
| logging | Lightning CSVLogger, `runs/dino/{name}/metrics.csv`; the repo's collapse monitors (Gram matrix, teacher entropy, effective rank) re-routed from W&B by `lungcancer/dino/dino_callbacks.py`; throughput (s/batch, share waiting for data, GPU memory) | no W&B account |

| features (S9) | teacher backbone, whole yr0 volume 144×128×128 at 2.5 mm, no augmentation → [CLS, mean of the 4,608 patch tokens] | the teacher (EMA) is the usual DINO feature extractor; the whole lung in one pass gives one vector per patient. `random` (same backbone, random weights) is the control |
| probe (S10) | z-score on train → elastic-net Cox (l1_ratio 0.5, 50 penalties) on train → penalty by val Harrell C → η for all patients in `pred.csv` | answers "is cancer risk in the frozen features?" with the backbone untouched. Same split, time and event as S4, and the S4 output format, so S5 evaluates it unchanged; S10 itself never computes a test metric. Conservative: on synthetic data, 126 noise columns cost ~0.03 C (PROGRESS 2026-10-19) |

Repo quirks found while wiring it up (2026-10-19):

- `scripts/run.py` applies command-line overrides **after** `parse()`, so values
  copied with `%` macros (`embed_dim: "%hidden_size"`, the callbacks'
  `log_every_n_steps`) ignore overrides. S8 updates before parsing.
- `scripts/run.py` cannot resume (`trainer.fit` without `ckpt_path`). S8 resumes
  from `ckpt/last.ckpt` and refuses if the launch arguments changed.
- Warm-up is fixed at 10 epochs of the run's own length, so a run needs
  `max_epochs` ≥ 11.
- The collapse callbacks only write to a WandbLogger (silently nothing otherwise).
- 1 of 25 repo unit tests fails (a test expects an error wrapper `run.py` lacks;
  cosmetic). `configs/predict.yaml` refers to modules that no longer exist.

Small-model comparison at the authors' run length (2026-10-20). The authors trained on 4 GPUs
with 5 scans × 6 accumulation each = 120 scans per optimiser step and 150 epochs of 250 steps per
GPU (750k samples). On one GPU: batch 8 × accumulation 15 = 120, epoch = 625 batches = 5,000
scans, 150 epochs. `stable` adds the authors' anti-collapse experiment (exp07: base lr 0.002,
centre momentum 0.9, gradient clip 1.0, projection 16,384). The winner's recipe then goes to the
big model.

```bash
COMMON="trainer#max_epochs=150 trainer#limit_train_batches=625 trainer#accumulate_grad_batches=15 \
  hidden_size=384 lightning_module#backbone#eva_depth=12 lightning_module#backbone#eva_numheads=4 \
  data_module#batch_size=8 data_module#num_workers=20"
sbatch -p gpu,gpu-h200 -t 1-00:00:00 -c 24 slurm/submit_s8_dino_pretrain.sh \
  --run-name small_150ep/default $COMMON
sbatch -p gpu,gpu-h200 -t 1-00:00:00 -c 24 slurm/submit_s8_dino_pretrain.sh \
  --run-name small_150ep/stable $COMMON lightning_module#base_lr=0.002 \
  lightning_module#center_momentum=0.9 lightning_module#gradient_clip_val=1.0 \
  lightning_module#projection_dim=16384
```

```bash
bash slurm/setup_dino_env.sh                                        # D0, login node
env/.venv/bin/python -m lungcancer.cohort.s7_ssl_cache --list                   # login node
sbatch slurm/submit_s7_ssl_cache.sh                                 # 40 CPU tasks
env/.venv/bin/python -m lungcancer.cohort.s7_ssl_cache --merge
env/.venv-dino/bin/python -m lungcancer.dino.dino_data --qc                   # results/figs/d1_views.png
sbatch slurm/submit_s8_dino_pretrain.sh --run-name trial_2h/big trainer#max_epochs=100   # D2 (2 h, cut by the limit)
```

## 9. Thymus step 0: the published thymic-health score (`lungcancer/clinical/s11_thymus_score.py`)

Before building a thymus SSL model we measure how much a thymus model can tell us here.
The AIM-Harvard thymic-health score (Bernatz et al. 2026, *Nature*; per-participant CSV on
Zenodo 10.5281/zenodo.18306999, path `THYMUS_SCORE_CSV` in `lungcancer/nlst.py`) is a 0–100
percentile per NLST participant (higher = less fatty thymus) from their full system
(thymic-bed segmenter → SwAV ResNet-50 → classifier fine-tuned on expert involution grades).
It is roughly the ceiling for a thymus model, and later the label-free target for "did our
SSL learn thymus anatomy".

- **Test patients are never read.** Cohort and reference predictions are cut to train + val
  on load. Complete cases only (score present).
- **Discrimination:** Cox models fitted on train, Harrell C on val, 1,000× patient bootstrap,
  paired ΔC for clinical → clinical + thymus and clinical + η → clinical + η + thymus
  (clinical = S5's 5 variables, η = `runs/cosine`). Models containing η are fitted on val,
  because η was trained on the train patients (as S5 `--fit-split val`); both sides of that ΔC
  are fitted the same way.
- **HR per SD** (train SD): train + val for unadjusted / + age / + age, sex, smoking /
  + clinical; val only for + clinical + η, with a likelihood-ratio test of adding the score.
- **Histology:** cause-specific Cox (other cancers censored), adenocarcinoma vs the rest
  (prsn `de_type`, ICD-O-3 codes as in the thymus-heart-aging E3/E5 analyses).
- **All-cause death:** if prsn has `death_days` / `fup_days`, time from T0 as for the outcome.

```bash
env/.venv/bin/python -m lungcancer.clinical.s11_thymus_score      # login node, ~1 min → runs/thymus_score/
```

## 10. Fine-tuning the DINO ViT with the Cox loss (`lungcancer/dino/s12_dino_finetune.py`, D6)

The S10 probe asks whether cancer risk can be read **linearly from frozen** DINO features (val C
0.658, below `cosine` 0.688). Fine-tuning asks the other question: does starting from the DINO
weights help when **every** weight learns from the cancer labels, as the CNN did in S4? Only 724
train events is little for a 22 M-parameter ViT from scratch (ViTs lack the CNN's locality
prior), so pretrained weights can help even when the linear probe is weak. The test is the same
ViT trained twice with the same script: from the DINO weights vs from random weights.

| choice | value | why |
|---|---|---|
| runs | `finetune/dino_ep39`: teacher of `small_150ep/stable` epoch 39; `finetune/scratch`: same backbone with random weights (seed 0, = S9's `random`) | epoch 39 is the checkpoint already probed (S10 was flat from epoch 9). The teacher, as in S9 |
| network | backbone rebuilt from the pretraining `launch.json` (S9's `load_model`, strict load); DINO/iBOT heads, student and the unused `up_projection` decoder are not trained | architecture and weights always match pretraining; drop-path / attention dropout 0.2 / 0.2 as pretrained |
| input / augment | whole 144×128×128 S2 volume (18×16×16 tokens, position embedding resampled from 12³), S4's `augment` | same view as `cosine`, S9 and S10 |
| head | [CLS, mean patch token] (768) → dropout 0.3 → Linear(768 → 1), zero-initialised, no bias | the S10 probe's features, so probe vs fine-tune is like for like. η = 0 at the start, so the first updates do not push a random head's noise into the pretrained blocks. A constant shift of η does not change the Cox loss |
| loss / batch | S4's `cox_loss` over 32 patients per batch; batches without events skipped (as S4) | the risk set must be in one forward pass, so no gradient accumulation. Block activations are recomputed in the backward pass (gradient checkpointing, default on; `--no-grad-checkpoint` to disable): without it batch 32 ran out of memory on an L40S (> 44 GB, job 6287322) |
| learning rates | head peak 1e-3 (as S4); backbone peak 1e-4 × layer decay 0.75: block *i* of 12 (0-based) × 0.75^(12−*i*), cls/position/patch embedding × 0.75^13 (3e-6 for the first block), final norm × 1. 3 warm-up epochs, cosine to 0, per batch | standard fine-tuning: the top blocks adapt, the early (local anatomy) filters barely move. **Scratch:** `--layer-decay 1.0 --lr-backbone 1e-3` (everything at 1e-3): layer decay only exists to protect pretrained weights and would freeze random early blocks |
| optimiser | AdamW, weight decay 0.05 (0 for biases, norms, layer-scale gammas, cls/position embedding), gradient-norm clip 1.0 | usual ViT fine-tuning settings; both runs identical |
| length / selection | 30 epochs, last epoch kept | ~12.5 min per epoch on an L40S (measured; ~7 h per run plus up to ~45 min cache load), so 80 epochs (S4) would be ~17 h. Pretrained fine-tunes usually settle within 20–30 epochs. A scratch curve still rising at epoch 30 is noted as a limit of the comparison |
| outputs | S4 format (`config.json`, `history.csv` + `lr_backbone`, `grad_norm`, `model.pt`, `pred.csv` for all splits, `curves.png`) | S5 evaluates it unchanged; test rows are only read by S5 |
| C index | `harrell_c_np` in S12 | `env/.venv-dino` has no scikit-survival; identical to sksurv on synthetic data with tied times/scores and on `cosine` val (0.68839) |

Repo bug: `Eva.set_grad_checkpointing()` calls the reentrant `torch.utils.checkpoint` with
`rope=` as a keyword, which it rejects; S12 wraps each block's forward with the non-reentrant
version instead (parameter names unchanged). `--smoke` crops each volume to a central 64³
because whole-lung attention on CPU exceeds the login node's ~16 GB; the full-size memory and
speed check is a short GPU job.

```bash
sbatch -p gpu-short -t 00:45:00 slurm/submit_s12_dino_finetune.sh --run-name finetune/timing \
  --ckpt "dino_epoch=039" --epochs 2                                   # memory + s/epoch
sbatch slurm/submit_s12_dino_finetune.sh --run-name finetune/dino_ep39 --ckpt "dino_epoch=039"
sbatch --begin=now+15minutes slurm/submit_s12_dino_finetune.sh --run-name finetune/scratch \
  --ckpt random --layer-decay 1.0 --lr-backbone 1e-3
env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run finetune/dino_ep39       # and finetune/scratch
```

**Results (2026-10-27).** S5, 155 events in each of val and test; ΔC = clinical + η − clinical
(clinical = age, sex, cigsmok, lung_ml, lung_mean_hu; Cox models fitted on val, bootstrap on test).

| | `cosine` CNN | `finetune/dino_ep39` | `finetune/scratch` |
|---|---|---|---|
| val C (last epoch) | 0.688 | 0.690 | 0.583 |
| test C (η alone) | 0.648 | 0.654 | 0.571 |
| test C after 1 y | 0.653 | 0.664 | 0.568 |
| test ΔC over clinical (0.654) | +0.021, p 0.135 | +0.027 [−0.009, +0.063], p 0.083 | −0.001, p 0.548 |
| test HR per SD η, adjusted for sex + smoking | — | 1.69 | 1.37 |

- **The DINO initialisation is what makes the ViT work.** From random weights the same recipe
  never fitted the training set (train C 0.53, η SD 0.03 against 0.75; gradient spikes up to
  ~200 at the peak lr). Its weak signal is lung size: with clinical in the model its η flips sign
  (HR 0.34) next to `lung_ml`. A lower lr might help a little, but 724 events are too few for a
  ViT without pretraining.
- **Fine-tuned DINO ≈ the CNN**, slightly ahead on every test number, nothing significant. Its
  AUC is flat from 1 to 5 years and C after 1 y ≥ overall, so it behaves like a general
  lung-risk score, not a detector of visible cancers. Much of η overlaps with age: age's HR per
  year falls from 1.059 to 1.029 when η is added (fitted on val).
