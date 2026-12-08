#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition short
#SBATCH -c          16
#SBATCH --mem       48g
#SBATCH --time      01:00:00
#SBATCH --job-name  s16_slices
#SBATCH --output    logs/s16_%x_%j.out
#SBATCH --error     logs/s16_%x_%j.err

# S16a -- full-CT training slices of a random train-split sample (CPU only).
# All arguments go to s16_ssl_slices.py. Submit from the repo root, e.g.:
#   sbatch slurm/submit_s16_slices.sh --n-patients 1000 --out runs/s16_slices_n1000

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
export OMP_NUM_THREADS=1       # loader workers are processes; keep each single-threaded
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.foundation.s16_ssl_slices "$@"
