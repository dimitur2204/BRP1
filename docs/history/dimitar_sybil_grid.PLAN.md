# Lungs 3D CNN on NLST: baseline from scratch

Branch `cnn3d-lungs-cox` (from `cnn3d-lungs-sternum` 7382553), 2026-10-05. All previous code, cohorts,
caches and results were deleted (they are in git history up to `7382553`).
Design and rationale: `docs/pipeline.md`.

## Goal

A working, simple 3D CNN that reads the lungs on the NLST baseline CT and
predicts time to lung cancer (Cox loss). It is a base to build on, so there is
no hyperparameter grid.

## Decisions (user, 2026-10-05)

- Input: lungs only, from TotalSegmentator masks. This limits the cohort to
  patients with masks (all cancers, ~63% of controls).
- Outcome: time-to-event, Cox partial likelihood.
- New cohort and a fresh random split. Nothing from the old pipeline is reused.
- `learn/` (teaching workspace, git-excluded) is kept.

## Stages

- **S1 candidates** ✅ `lungcancer/cohort/s1_candidates.py` → 16,543 pts / 1,047 events.
- **S2 preprocess** ✅ code, smoke-tested. ✅ array run (job 1681218): 16,515 ok, 28 empty lung masks.
  ⬜ **user: `s2_preprocess.py --merge`, then `--qc`.**
- **S3 cohort** ✅ code, smoke-tested. ⬜ run after the S2 merge.
- **S4 train** ✅ code, CPU smoke-tested. Cox loss verified. ⬜ **user:
  `sbatch slurm/submit_s4_train.sh`** after S3.
- **S5 evaluate** ✅ code, smoke-tested. ⬜ run after S4.

- **S6 embed** (D1, frozen 3DINO-ViT features) ✅ CPU smoke on the login node (2026-10-26).
  ✅ run (job 6295033, gpu-short L40S, 8 min 50 s, masked input, `--save-tokens`) →
  `data/embeddings/3dino.npz` + `3dino.tokens.npy` (19 GB), verified.
- **S7 probe** (elastic-net Cox on frozen features → S5) ✅ val (2026-10-26): cls 0.726, patch 0.719,
  **cls_patch 0.729** (chosen), last4 0.723; clinical 0.621; `cosine` CNN 0.688.
  ✅ S5 test: 3DINO 0.647 [0.609, 0.688] (= CNN 0.648), clinical 0.653,
  3DINO + clinical 0.675 [0.638, 0.713] (= clinical + CNN 0.675). Frozen general SSL
  matches the supervised CNN; neither clearly beats clinical. Val Spearman 3DINO η vs CNN η 0.66.
  ⬜ paired ΔC CI vs clinical (S5 extension). ⬜ user decision: next step (unmasked input / D2 / D4).

- **S8 DINOv3 slices** (branch `ssl-dinov3-slices`, worktree `.claude/worktrees/dinov3-slices`, 2026-10-26):
  frozen Meta DINOv3 ViT-L/16 (2D) on every axial slice of the same masked S2 volume,
  pooled per patient → S7 → S5. Compared with 3DINO and the CNN (`docs/pipeline.md` §9).
  ✅ code; CPU smoke; ✅ run (job 6309549, gpu-short L40S, 1 h 26 min, `--save-slices`) →
  `data/embeddings/dinov3_slices.npz` + `.slices.npy` (4.3 GB), verified.
  ✅ S7 val (CPU jobs, `submit_s7_probe.sh`): cls 0.735, **patch 0.740** (chosen), cls_patch 0.739,
  last4 0.735 (all above 3DINO). ✅ S5 test: DINOv3 0.670 [0.630, 0.710] vs 3DINO 0.647,
  CNN 0.648, clinical 0.653; DINOv3 + clinical 0.687 [0.649, 0.726] vs 3DINO + clinical 0.675.
  Best on every metric, but CIs overlap. ✅ paired ΔC (`s5_evaluate.py --compare`). ✅ resolution
  control (`--scale 1`): ✅ test 0.671 = scale 2 (ΔC +0.002, p 0.89). ✅ paired ΔC run: no test
  difference significant; DINOv3 − 3DINO +0.023 (p 0.12), DINOv3+clin − clinical +0.034 (p 0.08).
  ⬜ user decision: more power (cross-validated probes over the whole cohort) or next direction.

- **CNN at Sybil's resolution** (branch `cnn3d-sybil-grid`, worktree `.claude/worktrees/cnn-sybil-grid`,
  2026-10-27; `docs/pipeline.md` §10). Goal: better CNN numbers without nodule localisation. The
  `cosine` CNN (test C 0.648) is retrained unchanged on a finer grid. Sybil (from its code) uses
  1.40625 mm in-plane × 2.5 mm slices, so its slices are as thick as ours and only the in-plane
  resolution differs (ours: 2.5 mm). New input `--input sybil`: 1.40625 × 1.40625 × 2.5 mm, 256 × 228 × 128,
  same box, patients and split. The `cosine` trainer (only in `stash@{0}` = `910a1cc`) is restored.
  ✅ code; ✅ smoke (S2 2p5mm reproduces the cache bit for bit; sybil S2 4–6 s/pid; S4 CPU smoke;
  augment check). S4 runs 1–2 failed on speed (memory, then node contention) → threaded load, prefetch, checkpoint/--resume (smoke ✅). ✅ S2 (job 6500628), merge+qc, S4 `sybil_cosine` (3 jobs; val 0.726). ✅ S5 test: **0.671**
  [0.627, 0.715] vs `cosine` 0.648, ΔC +0.024 p 0.25 (n.s.); AUC 1 y 0.76 vs 0.63, C after 1 y 0.641 vs 0.653
  → gain is detection of cancers visible at T0, not future risk. ⬜ user decision: next step.

## Next direction (2026-10-26, proposal: `docs/directions.md`)

Self-supervised 3D encoders on NLST: D1 frozen 3DINO probe (S6/S7, started),
D2 `ctab` positive-control probes, D3 in-domain SSL on NLST, D4 lobe-level
risk from patch tokens. D2–D4 wait on D1's result and user sign-off.

## Open items

- First GPU run: check the epoch time and GPU memory in `logs/s4_*.out`.
  The 12 h limit and 96 GB of RAM are estimates.
- Fill in the S4 baseline test metrics (needed as the D1 comparison).
- Verify on the cluster: `prsn` cancer-location/histology/stage columns and `ctab` codes + nodule fields (needed for D2/D4).
