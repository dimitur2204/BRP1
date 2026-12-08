#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu-short
#SBATCH --gpus      1
#SBATCH -c          8
#SBATCH --mem       48g
#SBATCH --time      02:00:00
#SBATCH --job-name  s8_embed
#SBATCH --output    logs/s8_%x_%j.out
#SBATCH --error     logs/s8_%x_%j.err

# S8 -- frozen 2D DINOv3 ViT-L/16 on every axial slice, pooled per patient (inference only).
# Submit from the checkout whose code should run (e.g. the ssl-dinov3-slices worktree):
#   sbatch slurm/submit_s8_embed.sh                     # -> data/embeddings/dinov3_slices.npz
#   sbatch slurm/submit_s8_embed.sh --save-slices       # + ~4.3 GB of per-slice [CLS] tokens
# Expected ~45-60 min on an L40S (~100 slices x 288 patches per patient); the
# log prints s/patient every 500 patients.
# Then, on the login node: s7_probe.py --features data/embeddings/dinov3_slices.npz ...

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.foundation.s8_embed_dinov3 "$@"
