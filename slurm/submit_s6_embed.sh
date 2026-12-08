#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu-short
#SBATCH --gpus      1
#SBATCH -c          8
#SBATCH --mem       48g
#SBATCH --time      02:00:00
#SBATCH --job-name  s6_embed
#SBATCH --output    logs/s6_%x_%j.out
#SBATCH --error     logs/s6_%x_%j.err

# S6 -- frozen 3DINO-ViT features for the whole cohort (inference only).
# Arguments are passed to s6_embed_3dino.py:
#   sbatch slurm/submit_s6_embed.sh                     # -> data/embeddings/3dino.npz
#   sbatch slurm/submit_s6_embed.sh --save-tokens       # + ~19 GB of patch tokens
# Then, on the login node:
#   env/.venv/bin/python -m lungcancer.probes.s7_probe --feature-set cls --run-name probe_3dino_cls
#   env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run probe_3dino_cls
# 2 h on gpu-short: expected ~15-40 min (one pass over the 39 GB cache, like S9); check the
# s/patient printed in the log.

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.foundation.s6_embed_3dino "$@"
