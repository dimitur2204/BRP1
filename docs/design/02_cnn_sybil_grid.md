# Sybil-resolution CNN (`--input sybil`)

> Section numbers below are those of `docs/pipeline.md` on branch `cnn3d-sybil-grid`, where this text was written;
> cross-references like "section 11" point there. Code paths are updated to this repository.

## 10. Sybil-resolution CNN (S2/S4 `--input sybil`)

Asks whether the same supervised CNN (`cosine` recipe, unchanged) scores better when it
sees the lungs at the resolution Sybil uses. Sybil is the NLST lung-cancer-risk 3D CNN
(Mikhael et al., JCO 2023). At 2.5 mm, nodules under ~5 mm are 1–2 voxels, and S6
saliency showed that `cosine` mostly reads lung size and inflation. Nodule localisation
(Sybil's annotation-guided attention) is deliberately **not** used: the input is still the
whole masked lung, with nothing beyond the CT and the lobe masks.

**What Sybil uses** (read from its code, github.com/reginabarzilaygroup/Sybil):

| | Sybil | ours, `2p5mm` | ours, `sybil` |
|---|---|---|---|
| in-plane voxel | 1.40625 mm (each 512 px slice resized to 256, then resampled to `VOXEL_SPACING` 0.703125 mm; net 2 × 0.703125) | 2.5 mm | **1.40625 mm** |
| slice spacing (z) | 2.5 mm (`VOXEL_SPACING[2]`) | 2.5 mm | 2.5 mm |
| volume | 256 × 256 × 200 (360 × 360 × 500 mm, crop/pad), whole chest | 144 × 128 × 128 (360 × 320 × 320 mm), lungs | **256 × 228 × 128** (360 × 320.6 × 320 mm), lungs |
| window | WL −600 / WW 1500 | the same ([−1350, 150] HU) | the same |
| series | thinnest series for train/dev; inference refuses > 5 mm slices | the series on disk, resampled from 1 × 1 × 2 mm | the same |

So Sybil's *slices* are just as thick as ours (2.5 mm). The difference is in-plane:
1.4 mm instead of 2.5 mm, so 3.2× the voxels. Our source CT is 1 × 1 × 2 mm, so
1.40625 mm in-plane is reached by downsampling, as in Sybil.

**What changes (one thing: the grid).**
- `nlst.INPUTS["sybil"]`: same physical box and centring as `2p5mm`, sampled at 1.40625 ×
  1.40625 × 2.5 mm → `data/cache/lungs_1p4mm_u8.npy` (16,543 × 7.47 MB ≈ 124 GB) +
  `lungs_1p4mm_index.csv`, in `candidates.csv` row order. `cohort.csv` (patients,
  split, outcome) is therefore reused unchanged. S4 checks that every cohort row points to the
  same pid with status ok in the new index. Same patients and split → paired ΔC vs `cosine`.
- The mask dilation is now defined in mm: 5 mm L1 (`nlst.dilation_element`). On the 2.5 mm grid
  this is the original 2 iterations of the cross element (S2 with `--input 2p5mm` reproduces
  the existing cache bit for bit, checked on 4 patients). On the new grid it is 3 voxels
  (4.2 mm) in-plane and 2 voxels (5 mm) in z.
- The augmentation shift is now ±15 mm on every axis (it was ±6 voxels at 2.5 mm, the same
  thing), so it is ±10.7 / 10.7 / 6 voxels on the new grid. Rotation (axial plane) and scale
  are in voxel units and stay unsheared, because X and Y have equal spacing (checked: a 15 mm
  ball keeps a 15.0–15.6 mm radius under 15° rotations).
- `LungCNN` is unchanged (3.5 M parameters; GAP makes it size-agnostic). The stride-2 stem now
  works on 1.4 mm voxels, and the final feature map is 8 × 8 × 4 instead of 5 × 4 × 4.
  Training recipe = `cosine` (80 epochs, cosine lr 1e-3, batch 32, seed 0).
- Cost: ~104 GB of train + val volumes in RAM (`--mem 256g`). GPU memory 21.6 GB (27 GB in epoch 1).
  ~220 s/epoch on a quiet node (`cosine`: 59 s), so ~5 h for 80 epochs.
- Engineering this needed (S4, also used by the 2.5 mm runs):
  - **Loading** uses positional reads in 16 threads (`read_rows`): 101–138 MB/s on BeeGFS,
    against 6 MB/s for memmap fancy indexing. Read pages are dropped from the page cache. In run 1,
    the mapped pages counted against the job's memory and pushed it to its 160g limit, which slowed
    epochs 7×.
  - **Batches are prefetched** by a background thread into pinned memory (`device_batches`), so the
    host-side gather and the copy to the GPU overlap compute. gn-1002 is shared with other GPU jobs,
    and run 2's epochs varied 480–1,760 s with the old synchronous loop.
  - **A checkpoint is written after every epoch** (`checkpoint.pt`: weights, optimiser, EMA, RNG states,
    history), and `--resume` continues a run that was stopped. A run split 1 + 1 + 1 epochs gives the
    same history and predictions as an uninterrupted one. `--epochs-per-job N` splits a run into
    pieces (e.g. for the 2 h `gpu-short` partition).

```bash
sbatch slurm/submit_s2_preprocess.sh --input sybil          # 40 CPU tasks -> data/cache/chunks_1p4mm/
sbatch slurm/submit_s2_merge.sh --input sybil              # merge (~124 GB) + qc on a compute node
sbatch slurm/submit_s4_train.sh --run-name sybil_cosine --input sybil
sbatch slurm/submit_s4_train.sh --run-name sybil_cosine --input sybil --resume   # if it timed out
env/.venv/bin/python -m lungcancer.evaluation.s5_evaluate --run sybil_cosine --compare cosine probe_clinical
```

Caveat for reading the result: with 155 test events, a paired ΔC has a CI of about ±0.03, and
one seed of `cosine` vs its seed spread (SD ~0.006 on val) is the reference. For DINOv3
(§9), 1.25 mm vs 2.5 mm made no test difference (ΔC +0.002), but that encoder was frozen.
A CNN trained end to end may use the extra detail differently.
