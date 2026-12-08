#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu-short
#SBATCH --gpus      1
#SBATCH -c          12
#SBATCH --mem       64g
#SBATCH --time      02:00:00
#SBATCH --job-name  s10_tokens
#SBATCH --output    logs/s10_%x_%A_%a.out
#SBATCH --error     logs/s10_%x_%A_%a.err

# S10 -- frozen DINOv3 lung tokens of the full CT (1 mm, lung window), PCA-compressed, kept per
# token for anomaly pooling (docs/pipeline.md section 13). Inference only, 1 GPU. Two steps:
#   1. token PCA on 256 train patients (one job, ~10 min):
#        sbatch slurm/submit_s10_tokens.sh --fit-pca --out data/embeddings/dinov3_tokens_lung_1mm.npz
#   2. the cohort as a Slurm array (each task embeds one shard, ~30-40 min):
#        sbatch --array=0-5 slurm/submit_s10_tokens.sh --out data/embeddings/dinov3_tokens_lung_1mm.npz
#   then merge the shards (CPU job; command in docs/pipeline.md section 13).
# 10 CPU workers read the CT + TotalSegmentator lobes and build the masks while the GPU runs.
# Submit from the checkout whose code should run (the ssl-dinov3-anomaly worktree).

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
export OMP_NUM_THREADS=1       # loader workers are processes; keep each single-threaded
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.anomaly.s10_embed_tokens "$@"
