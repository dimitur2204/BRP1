#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition short
#SBATCH -c          2
#SBATCH --mem       8g
#SBATCH --time      01:30:00
#SBATCH --array     0-39
#SBATCH --job-name  s7_ssl_cache
#SBATCH --output    logs/s7_%A_%a.out
#SBATCH --error     logs/s7_%A_%a.err

# S7 -- yr1/yr2 lung volumes of train + val patients for SSL pretraining (CPU only),
# same input definition as S2. 40 tasks x ~520 scans x ~1-1.5 s ~= 10-15 min each.
# Finished chunks are skipped, so failed tasks can be resubmitted with --array=<ids>.
# Before:  env/.venv/bin/python -m lungcancer.cohort.s7_ssl_cache --list
# After:   env/.venv/bin/python -m lungcancer.cohort.s7_ssl_cache --merge

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.cohort.s7_ssl_cache --task-id "$SLURM_ARRAY_TASK_ID" --n-tasks "$SLURM_ARRAY_TASK_COUNT" "$@"
