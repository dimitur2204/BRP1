#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition short
#SBATCH -c          4
#SBATCH --mem       16g
#SBATCH --time      02:00:00
#SBATCH --job-name  s7_probe
#SBATCH --output    logs/s7_%x_%j.out
#SBATCH --error     logs/s7_%x_%j.err

# S7 -- linear Cox probe on frozen features (CPU only). All arguments go to s7_probe.py.
# Submit from the checkout whose code should run, one job per probe, e.g.:
#   sbatch slurm/submit_s7_probe.sh --features data/embeddings/dinov3_slices.npz \
#       --feature-set cls --run-name probe_dinov3_cls
# Then: s5_evaluate.py --run <run-name> on the val-chosen probe.

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.probes.s7_probe "$@"
