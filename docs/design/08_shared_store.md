# Shared store for large outputs (`lungcancer/store.py`)

> Section numbers below are those of `docs/pipeline.md` on branch `ssl-meddinov3-adapt`, where this text was written;
> cross-references like "section 11" point there. Code paths are updated to this repository.

## 11. Shared store for large outputs (`lungcancer/store.py`)

Every branch works in its own git worktree, but the heavy gitignored outputs (caches,
embeddings, runs, weights) are one shared copy, so several branches can read the same
DINOv3 features at once without copying them.

**Where.** `/faststorage/project/aura_thymus/student_store/`, outside every checkout, so a
`git clean -x`, a branch switch or removing a worktree cannot delete it. The layout mirrors the
checkout, and each checkout reaches it through symlinks (excluded in `.git/info/exclude`):

| checkout path | target |
|---|---|
| `data/embeddings`, `runs`, `models`, `external` | `student_store/<same path>` |
| `data/cache`, `data/external` | still in the main checkout (`student_pipeline/data/...`); move them once no job reads them (below) |
| `env` | `student_pipeline/env` (a venv cannot move: its scripts contain absolute paths) |

The main checkout's own `data/embeddings`, `runs`, `models`, `external` are symlinks to the store
too, so every old absolute path still works (other people's code, `model-comparison` M1). New
worktrees link the same way: `ln -s /faststorage/project/aura_thymus/student_store/runs runs`, etc.

**Write-once embeddings.**
- `store.save_npz()` refuses a path that exists. It writes `<name>.tmp-<pid>` and renames it into place,
  so a reader never sees a half-written file. S8-full refuses an existing `--out` before loading the model.
- `store.register()` writes a provenance sidecar `<file>.json` and makes the file and the sidecar
  read-only. The sidecar records:
  - the producing command, git branch, commit and dirty flag;
  - the Slurm job, host and user;
  - the `cohort.csv` md5, the sha256, and every array's shape and dtype.
- To redo a file, write it under a new name. `--merge` checks the merged file, records the shards'
  provenance in it, then deletes the shards.
- The files made before the store existed got sidecars from their job logs (`"backfilled"` in `producer`).

```bash
env/.venv/bin/python -m lungcancer.store catalog          # every embedding: size, date, code, job, notes
env/.venv/bin/python -m lungcancer.store verify           # recompute sha256s against the sidecars
```

**Still to move** (`data/cache`, `data/external`): wait until no job reads them (check
`squeue -u dimitarnizamov,plamenmichev`), then rename each into the store and leave a symlink, as
was done for the others on 2026-11-02:
```bash
cd /faststorage/project/aura_thymus/student_pipeline
for rel in data/cache data/external; do
  mv "$rel" "/faststorage/project/aura_thymus/student_store/$rel" &&
  ln -s "/faststorage/project/aura_thymus/student_store/$rel" "$rel"
done
```
