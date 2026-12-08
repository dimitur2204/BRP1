#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu-l40s
#SBATCH --gpus      1
#SBATCH -c          8
#SBATCH --mem       256g
#SBATCH --time      12:00:00
#SBATCH --job-name  s4_train
#SBATCH --output    logs/s4_%x_%j.out
#SBATCH --error     logs/s4_%x_%j.err

# S4 -- train one lungs 3D CNN run. All arguments are passed to s4_train.py:
#   sbatch slurm/submit_s4_train.sh --run-name cosine                # current defaults, seed 0
#   sbatch slurm/submit_s4_train.sh --run-name cosine_s1 --seed 1
#   sbatch slurm/submit_s4_train.sh --run-name sybil_cosine --input sybil  # 1.4 x 1.4 x 2.5 mm grid
#   sbatch slurm/submit_s4_train.sh --run-name clinical_cox/offset --clinical age,sex,cigsmok,lung_ml,lung_mean_hu
#   (clinical covariates in the Cox loss, docs/design/03_cnn_clinical_rounds.md; add --clinical-mode joint)
#   sbatch slurm/submit_s4_train.sh --run-name rounds/joint_s0 --clinical age,sex,cigsmok,lung_ml,lung_mean_hu \
#       --clinical-mode joint --train-scans data/rounds_cohort.csv
#   (every screening round: ~68 GB of volumes in RAM)
# Then: env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run cosine
# A finished run directory is never overwritten (new --run-name or --overwrite).
# Every epoch writes runs/{name}/checkpoint.pt: after a timeout or node failure, resubmit the
# same command + --resume. --epochs-per-job N stops after N epochs (e.g. to fit gpu-short).
# Runs under 2 h (e.g. --epochs 40, ~50 min) can go to the gpu-short partition (8 L40S,
# 2 h max, usually free); sbatch options go before the script name:
#   sbatch -p gpu-short -t 02:00:00 slurm/submit_s4_train.sh --run-name cosine_improved_trial/e40_ema_s0 --epochs 40 ...
# The ~27 GB load takes ~7 min alone but ~29 min when 6 jobs load at once: stagger several jobs
# with --begin=now+10minutes, +20minutes, ...
# GenomeDK cancels GPU jobs averaging < 75% GPU utilisation after 2 h (check: jobinfo <jobid>).
# Train + val volumes are held in host RAM: ~33 GB at 2.5 mm, ~104 GB with --input sybil or
# --train-scans, plus the mapped cache pages read while loading, hence --mem 256g.

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.cnn.s4_train "$@"
