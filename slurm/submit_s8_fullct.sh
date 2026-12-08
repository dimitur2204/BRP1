#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu-short
#SBATCH --gpus      1
#SBATCH -c          12
#SBATCH --mem       64g
#SBATCH --time      02:00:00
#SBATCH --job-name  s8_fullct
#SBATCH --output    logs/s8_%x_%A_%a.out
#SBATCH --error     logs/s8_%x_%A_%a.err

# S8-full -- frozen 2D DINOv3 ViT-L/16 on every axial slice of the full CT, pooled per
# patient (inference only). Run as a Slurm array: each task embeds one shard of the cohort
# (shard = SLURM_ARRAY_TASK_ID of SLURM_ARRAY_TASK_COUNT); then merge on the login node.
# 10 CPU workers read and crop the CTs (~1-3 s each) while the GPU runs the model.
# Submit from the checkout whose code should run (the ssl-dinov3-fullct worktree):
#   sbatch --array=0-5 slurm/submit_s8_fullct.sh --pixel-mm 1 --slice-mm 2 --window 3win \
#       --out data/embeddings/dinov3_fullct_3win_1mm.npz
#   env/.venv/bin/python -m lungcancer.foundation.s8_embed_fullct --merge --n-shards 6 \
#       --out data/embeddings/dinov3_fullct_3win_1mm.npz
# The log prints s/patient and the load / model split every 250 patients.

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
export OMP_NUM_THREADS=1       # loader workers are processes; keep each single-threaded
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.foundation.s8_embed_fullct "$@"
