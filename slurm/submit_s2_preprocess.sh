#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition short
#SBATCH -c          2
#SBATCH --mem       12g
#SBATCH --time      03:00:00
#SBATCH --array     0-39
#SBATCH --job-name  s2_preprocess
#SBATCH --output    logs/s2_%A_%a.out
#SBATCH --error     logs/s2_%A_%a.err

# S2 -- lung volumes for the s1 candidates (CPU only). 40 tasks x ~415 pids
# x ~1.5 s/pid ~= 10-20 min each (2.5 mm grid; the ~3x larger --input sybil grid
# takes longer and needs ~3 GB per chunk, hence 12g / 3 h). Finished chunks are
# skipped, so failed tasks can be resubmitted with --array=<ids>. Arguments are
# passed to s2_preprocess.py:
#   sbatch slurm/submit_s2_preprocess.sh                     # data/cache/chunks/
#   sbatch slurm/submit_s2_preprocess.sh --input sybil       # data/cache/chunks_1p4mm/
# Afterwards, on the login node (same --input):
#   env/.venv/bin/python -m lungcancer.cohort.s2_preprocess --merge
#   env/.venv/bin/python -m lungcancer.cohort.s2_preprocess --qc
#   env/.venv/bin/python -m lungcancer.cohort.s3_cohort                  # 2p5mm only; sybil reuses cohort.csv

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.cohort.s2_preprocess --task-id "$SLURM_ARRAY_TASK_ID" --n-tasks "$SLURM_ARRAY_TASK_COUNT" "$@"
