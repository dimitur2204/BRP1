`main` is the consolidated code of the lung-cancer project (2026-12-08). Read `README.md`
(layout, provenance) and the relevant `docs/design/*.md` before changing a stage, and keep that
design doc in sync with the code. `docs/history/` holds the original branches' PLAN/PROGRESS logs;
they are an archive, so don't edit them.

- Do not run sbatch scripts or anything on Slurm. Write the scripts and tell the user what to run.
- Run every script as a module from the repo root: `env/.venv/bin/python -m lungcancer.<part>.<script>`.
  `env/.venv` is Python 3.9 (`requirements.txt`). The 3D DINO stages (`lungcancer/dino`) use
  `env/.venv-dino` (`slurm/setup_dino_env.sh`). Importing torch from BeeGFS takes ~1 min on the login node.
- Never enumerate/`ls`/`find` the `derived/totalseg_fullres/` or `derived/ct_1x1x2mm/` trees
  (tens of thousands of entries). Only look up specific `{pid}_yr0` paths by name.
- Clinical CSVs under `meta/nlst_780/` are owner-only (`mer`). Don't work around this. The outcome
  source is the public TCIA IDC-780 `prsn` table in `data/external/`.
- `lungcancer/nlst.py` defines all paths and the input (lung labels, grids, HU window, uint8 encoding,
  QC thresholds, split seed). `data/cohort.csv` (S3) is the single source of truth for training and
  evaluation.
- Test-set discipline: only `lungcancer/evaluation/s5_evaluate.py` and `lungcancer/compare/` read
  test predictions. Choose everything else on val.
- Never commit per-participant data (`data/`, predictions, CT images with pids): the repository is public.
- `data/`, `runs/`, `models/`, `external/`, `ext/`, `env/` are gitignored; on GenomeDK they are
  symlinks into `/faststorage/project/aura_thymus/student_store/` (write-once outputs: `lungcancer/store.py`).
- Run `env/.venv/bin/python -m unittest discover -s tests` after touching `model.py`, S4, S5 or the probes.
