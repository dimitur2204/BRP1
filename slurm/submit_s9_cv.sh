#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition short
#SBATCH -c          4
#SBATCH --mem       24g
#SBATCH --time      04:00:00
#SBATCH --job-name  s9_cv
#SBATCH --output    logs/s9_%x_%j.out
#SBATCH --error     logs/s9_%x_%j.err

# S9 -- cross-validated linear Cox probe over the whole cohort (CPU only).
# All arguments go to s9_cv_probe.py. Submit from the checkout whose code should run, e.g.:
#   sbatch -J s9_cv_3dino slurm/submit_s9_cv.sh --features data/embeddings/3dino.npz --run-name cv_3dino
# Then compare the runs: s9_cv_compare.py --runs cv_clinical cv_3dino ...

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.probes.s9_cv_probe "$@"
