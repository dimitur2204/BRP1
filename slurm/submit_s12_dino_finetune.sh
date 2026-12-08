#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu
#SBATCH --gpus      1
#SBATCH -c          8
#SBATCH --mem       96g
#SBATCH --time      08:00:00
#SBATCH --job-name  s12_ft
#SBATCH --output    logs/s12_%x_%j.out
#SBATCH --error     logs/s12_%x_%j.err

# S12 -- fine-tune the DINO ViT with a Cox loss (or the same ViT from scratch). All arguments
# are passed to s12_dino_finetune.py:
#   sbatch slurm/submit_s12_dino_finetune.sh --run-name finetune/dino_ep39 \
#       --dino-run small_150ep/stable --ckpt "dino_epoch=039"
#   sbatch --begin=now+15minutes slurm/submit_s12_dino_finetune.sh --run-name finetune/scratch \
#       --dino-run small_150ep/stable --ckpt random --layer-decay 1.0 --lr-backbone 1e-3
# Then: env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run finetune/dino_ep39 (and finetune/scratch)
# 30 epochs x ~7-8 min (L40S) ~ 4 h; on an H200 (-p gpu-h200 before the script name) ~2-2.5 h.
# A timing check fits gpu-short: sbatch -p gpu-short -t 00:45:00 ... --epochs 2 --run-name finetune/timing
# Stagger jobs (--begin) so the ~27 GB train loads don't overlap.
# GenomeDK cancels GPU jobs averaging < 75% GPU utilisation after 2 h (check: jobinfo <jobid>).

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
export WANDB_MODE=disabled
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
"$ROOT/env/.venv-dino/bin/python" -m lungcancer.dino.s12_dino_finetune "$@"
