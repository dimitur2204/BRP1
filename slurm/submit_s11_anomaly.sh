#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu-short
#SBATCH --gpus      1
#SBATCH -c          8
#SBATCH --mem       96g
#SBATCH --time      02:00:00
#SBATCH --job-name  s11_anomaly
#SBATCH --output    logs/s11_%x_%j.out
#SBATCH --error     logs/s11_%x_%j.err

# S11 -- anomaly distance of every S10 lung token to a zone- and scanner-matched reference of
# normal tokens (docs/pipeline.md section 13). 1 GPU (exact nearest-neighbour search in fp16).
# Submit from the ssl-dinov3-anomaly checkout:
#   sbatch slurm/submit_s11_anomaly.sh
# -> data/embeddings/dinov3_tokens_lung_1mm.anomaly.npz

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.anomaly.s11_anomaly "$@"
