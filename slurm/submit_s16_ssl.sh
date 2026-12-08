#!/bin/bash
#SBATCH --account   aura_thymus
#SBATCH --partition gpu
#SBATCH --gpus      1
#SBATCH -c          4
#SBATCH --mem       64g
#SBATCH --time      06:00:00
#SBATCH --job-name  s16_ssl
#SBATCH --output    logs/s16_%x_%j.out
#SBATCH --error     logs/s16_%x_%j.err

# S16b -- continued SSL (DINO + iBOT + KoLeo) of MedDINOv3 on the S16a slices (one GPU).
# All slices sit on the GPU (~8 GB for 1,000 patients x 32); crops are cut there, so 4 CPUs do.
# All arguments go to s16_ssl_train.py. Submit from the repo root, e.g.:
#   sbatch slurm/submit_s16_ssl.sh --slices runs/s16_slices_n1000 --out models/meddinov3-nlst-ssl-n1000
# The log prints losses, collapse checks and s/it every --log-every iterations.

set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
[ -f "$ROOT/lungcancer/nlst.py" ] || { echo "submit from the repo root, not $ROOT" >&2; exit 1; }
source "$ROOT/env/.venv/bin/activate"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "code: $ROOT ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)); args: $*"
cd "$ROOT"                     # relative paths in arguments resolve from the repo root
python -m lungcancer.foundation.s16_ssl_train "$@"
