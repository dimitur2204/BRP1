#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition short
#SBATCH -c          2
#SBATCH --mem       32g
#SBATCH --time      04:00:00
#SBATCH --job-name  s2_merge
#SBATCH --output    logs/s2_merge_%j.out
#SBATCH --error     logs/s2_merge_%j.err

# S2 merge + QC on a compute node instead of the login node (the sybil merge writes ~124 GB).
# Arguments are passed to both steps. Submit from the checkout whose code should run, after
# the array has finished, or chained to it:
#   jid=$(sbatch --parsable slurm/submit_s2_preprocess.sh --input sybil)
#   sbatch --dependency=afterok:$jid slurm/submit_s2_merge.sh --input sybil
# The merge streams one chunk (~3 GB) at a time; --mem 32g leaves room for memmap page cache.
# Output: data/cache/lungs_1p4mm_u8.npy + lungs_1p4mm_index.csv, results/figs/s2_inputs_sybil.png;
# the QC summary is in the .out log.

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.cohort.s2_preprocess --merge "$@"
python -m lungcancer.cohort.s2_preprocess --qc "$@"
