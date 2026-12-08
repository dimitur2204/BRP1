#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu-short
#SBATCH --gpus      1
#SBATCH -c          4
#SBATCH --mem       32g
#SBATCH --time      02:00:00
#SBATCH --job-name  s9_feat
#SBATCH --output    logs/s9_%x_%j.out
#SBATCH --error     logs/s9_%x_%j.err

# S9 -- DINOv2 features for all cohort patients. All arguments go to s9_dino_features.py:
#   sbatch slurm/submit_s9_dino_features.sh --run trial_2h/small --ckpts random "dino_epoch=009" ...
# One pass over the 16,345 yr0 volumes (~38 GB read) serves all listed checkpoints; each
# extra checkpoint adds one forward pass per patient. Finished checkpoints are skipped on
# resubmission. Progress lines show the speed; split checkpoints over jobs if 2 h is short.
# Then (login node): env/.venv/bin/python -m lungcancer.dino.s10_dino_probe --run <run> --ckpt <ckpt>

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
export WANDB_MODE=disabled
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
"$ROOT/env/.venv-dino/bin/python" -m lungcancer.dino.s9_dino_features "$@"
