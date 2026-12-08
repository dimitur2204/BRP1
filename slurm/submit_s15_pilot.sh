#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu-short
#SBATCH --gpus      1
#SBATCH -c          12
#SBATCH --mem       128g
#SBATCH --time      02:00:00
#SBATCH --job-name  s15_pilot
#SBATCH --output    logs/s15_%x_%j.out
#SBATCH --error     logs/s15_%x_%j.err

# S15 -- anomaly-pooling pilot on the whole CT (docs/pipeline.md section 15): 494 patients
# (data/pilot_s15.csv), every body token embedded once (DINOv3 ViT-L/16, lung window, 1 mm),
# scored in three versions (lung mask / lung hull / whole body). ~30-45 min on one GPU.
#   sbatch slurm/submit_s15_pilot.sh            (from the ssl-anomaly-viz worktree)
# Output: runs/s15_pilot/ (refuses to overwrite).

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
export OMP_NUM_THREADS=1       # loader workers are processes; keep each single-threaded
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.anomaly.s15_pilot_full "$@"
