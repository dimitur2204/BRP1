#!/usr/bin/env python3
"""S4 -- train the lungs 3D CNN with a Cox loss (one run = one config, one seed).

Recipe (all defaults; every one is a CLI flag):
  data       data/cohort.csv train split; the uint8 cache rows are read into
             host RAM once (~27 GB; ~86 GB + 18 GB val with --input sybil),
             with --load-threads parallel reads, and sent to the GPU batch by
             batch; a background thread gathers the next batches (into pinned
             memory on GPU) while the GPU works
  input      --input 2p5mm (default: 2.5 mm isotropic, 144x128x128) or sybil
             (1.40625 x 1.40625 x 2.5 mm, 256x228x128, Sybil's resolution);
             same physical box, same patients and split (nlst.INPUTS)
  model      model.LungCNN (~3.5 M parameters), dropout 0.3
  loss       Cox partial likelihood over each batch of 32 shuffled patients
             (~6% events, so ~2 events per batch; the rare batch without
             events is skipped). --events-per-batch N instead builds every
             batch from N events + (32 - N) non-events (events are seen ~2x
             per epoch, no batch is skipped)
  optimiser  AdamW, weight decay 1e-2
  lr         --schedule cosine (default): linear warm-up from 0 to the peak lr
             1e-3 over the first 3 epochs, then cosine decay to --min-lr
             (default 0) at the last epoch, updated every batch.
             --schedule constant keeps lr fixed.
  length     80 epochs, run to the end (no early stopping, --patience 0), so
             the cosine schedule completes. --patience N re-enables early
             stopping after N epochs without val-C improvement.
  precision  bf16 autocast on GPU
  augment    rotation +-10 deg (axial plane), scale +-10%, shift +-15 mm
             (6 voxels on the 2.5 mm grid)
  EMA        --ema D (default 0 = off): keep an exponential moving average of
             the weights (ema = D*ema + (1-D)*w after every optimiser step);
             all evaluation, selection and saving then use the EMA weights
  selection  after every epoch: Harrell C on the whole val split; keep the
             best-val-C weights (--select val_c, default) or the final
             weights (--select last)
  clinical   --clinical age,sex,... (default off): the Cox loss uses
             eta = eta_img + z @ beta (model.ClinicalCox), z = the cohort.csv
             covariates standardised on train (sex -> male 0/1). beta starts
             at a clinical-only Cox fit on train; --clinical-mode offset
             (default) keeps it fixed, so the CNN learns only the risk the
             covariates do not explain; joint trains it with the CNN (no
             weight decay). Selection and val/train C then use the total eta
  rounds     --train-scans data/rounds_cohort.csv (S14; default off = yr0 only):
             train on the yr0/yr1/yr2 scans of the train patients, time measured
             from each scan. Each epoch draws ONE random scan per patient, so
             every patient weighs the same, a patient is never twice in a risk
             set, and epochs/schedule/runtime equal the yr0-only recipe. All
             train scans are held in host RAM (~68 GB: sbatch --mem 160g).
             Val, test, train C and pred.csv stay yr0 (cohort.csv); the clinical
             mean/SD and beta start are still fitted on the yr0 train rows
  landmark   --landmark-days L (default 0 = off): aim at cancers diagnosed more than
             L days after a scan. Training uses only the scans still event-free
             and in follow-up L days after the scan (time > L); a cancer within
             L days of a scan drops that scan, not the patient's earlier scans.
             The clinical beta start is fitted on the yr0 train rows with time > L.
             Val loss/C (and so selection) and train C use the val/train
             patients with time > L (= S5's c_after_1y for L = 365); history
             also logs val_c_all (all val patients). pred.csv is unchanged
No hyper-parameter search: this is the baseline to build on.
The first run (runs/baseline, 2026-10-05) used the old defaults:
  --schedule constant --lr 3e-4 --epochs 60 --patience 12

Outputs, runs/{run_name}/:
  config.json   the arguments + cohort sizes
  history.csv   per epoch: train loss, val loss (whole-split risk sets) and its
                eta=0 baseline, train loss + its eta=0 baseline and train C
                (eval mode, fixed 2,000-patient subset, whole-subset risk
                sets: comparable to val), val C (and val_c_raw, the non-EMA weights, with
                --ema), learning rate at the end of the epoch, peak GPU
                memory, seconds
  model.pt      the selected weights (EMA weights with --ema)
  checkpoint.pt everything needed to continue (weights, optimiser, RNG states,
                history), rewritten after every epoch and deleted when the run
                finishes. A run stopped by a time limit / node failure / --epochs-per-job
                continues with the same command + --resume (same result as uninterrupted)
  pred.csv      eta for EVERY cohort patient (all splits) from model.pt.
                Test rows are only read by s5_evaluate.py.
                With --clinical: eta = the image part only (what s5 tests
                for added value over clinical), plus eta_clin (z @ beta)
                and eta_total (their sum, the trained score)
  clinical.json with --clinical: covariates, train mean/SD, beta (start and
                selected), clinical-only val C and val loss
  curves.png    loss and C curves

Usage:
    sbatch slurm/submit_s4_train.sh --run-name cosine     # current defaults, seed 0
    sbatch slurm/submit_s4_train.sh --run-name cosine_s1 --seed 1
    sbatch slurm/submit_s4_train.sh --run-name ema_epb4 --ema 0.999 --select last --events-per-batch 4
    sbatch slurm/submit_s4_train.sh --run-name clinical_cox/offset --clinical age,sex,cigsmok,lung_ml,lung_mean_hu
    sbatch --mem 160g slurm/submit_s4_train.sh --run-name rounds/joint_s0 --clinical age,sex,cigsmok,lung_ml,lung_mean_hu \
        --clinical-mode joint --train-scans data/rounds_cohort.csv
    sbatch --mem 160g slurm/submit_s4_train.sh --run-name late/rounds_s0 --clinical age,sex,cigsmok,lung_ml,lung_mean_hu \
        --clinical-mode joint --train-scans data/rounds_cohort.csv --landmark-days 365
    sbatch slurm/submit_s4_train.sh --run-name sybil_cosine --input sybil
    sbatch slurm/submit_s4_train.sh --run-name sybil_cosine --input sybil --resume   # after a timeout
An existing run directory with a model.pt is never overwritten (pick a new
--run-name, or pass --overwrite).
    env/.venv/bin/python -m lungcancer.cnn.s4_train --smoke --device cpu \\
        --cohort <scratch>/cohort.csv --cache <scratch>/lungs_u8.npy --runs-dir <scratch>/runs
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import threading
import time
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lungcancer.model import ClinicalCox, LungCNN, augment, cox_loss, harrell_c, to_input
from lungcancer.nlst import COHORT_CSV, INPUTS, RUNS_DIR, SSL_CACHE_NPY
from lungcancer.evaluation.s5_evaluate import covariates

SHIFT_MM = 15.0  # augmentation shift range, +-; = the original +-6 voxels at 2.5 mm


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after N epochs without val-C improvement; 0 = run all epochs")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--min-lr", type=float, default=0.0, help="cosine ends here instead of 0")
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--events-per-batch", type=int, default=0,
                    help="build every batch from N events + (batch - N) non-events; 0 = plain shuffle")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="EMA decay of the weights (e.g. 0.999); evaluate/select/save the EMA. 0 = off")
    ap.add_argument("--select", choices=["val_c", "last"], default="val_c",
                    help="save the best-val-C epoch or the final epoch")
    ap.add_argument("--clinical", default="",
                    help="comma-separated cohort.csv covariates added to eta in the Cox loss; empty = off")
    ap.add_argument("--clinical-mode", choices=["offset", "joint"], default="offset",
                    help="offset: beta fixed at the train Cox fit; joint: beta trained with the CNN")
    ap.add_argument("--train-scans", default="",
                    help="S14 rounds_cohort.csv: train on every round, one random scan per patient per epoch")
    ap.add_argument("--rounds-cache", default=str(SSL_CACHE_NPY), help="yr1/yr2 volumes (S7)")
    ap.add_argument("--landmark-days", type=int, default=0,
                    help="train/select only on scans event-free and in follow-up this many days after the scan; 0 = off")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--n-train-eval", type=int, default=2000,
                    help="train patients scored in eval mode each epoch (train C)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--input", choices=sorted(INPUTS), default="2p5mm",
                    help="voxel grid (nlst.INPUTS); sets the default --cache")
    ap.add_argument("--cache", help="uint8 cache (default: the input's cache)")
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--overwrite", action="store_true", help="replace an existing finished run")
    ap.add_argument("--resume", action="store_true", help="continue from runs/{run_name}/checkpoint.pt")
    ap.add_argument("--epochs-per-job", type=int, default=0,
                    help="stop after this many epochs in this job, keeping the checkpoint (0 = no limit)")
    ap.add_argument("--load-threads", type=int, default=16,
                    help="parallel reads when loading the cache (I/O-bound; 16 > 8, 32 on BeeGFS)")
    ap.add_argument("--smoke", action="store_true", help="3 epochs, batch 4, for a CPU check")
    a = ap.parse_args()
    a.cache = a.cache or str(INPUTS[a.input]["cache"])
    if a.smoke:
        a.epochs, a.batch_size, a.n_train_eval, a.warmup_epochs = 3, 4, 16, 1.0
        a.events_per_batch = min(a.events_per_batch, 1)
    if not 0 <= a.events_per_batch < a.batch_size:
        ap.error("--events-per-batch must be in [0, batch size)")
    if not 0 <= a.ema < 1:
        ap.error("--ema must be in [0, 1)")
    a.clinical = [c for c in a.clinical.split(",") if c]
    return a


def clinical_design(tr: pd.DataFrame, others: list, cols: list) -> tuple:
    """Standardised covariates (float32 arrays, train mean/SD) for tr and each
    frame in `others`, and the clinical-only Cox coefficients fitted on tr."""
    from lifelines import CoxPHFitter
    X = covariates(tr, cols)
    mu, sd = X.mean(), X.std().replace(0, 1.0)
    z = [((covariates(d, cols) - mu) / sd).to_numpy(np.float32) for d in [tr, *others]]
    cph = CoxPHFitter().fit(pd.DataFrame(z[0], columns=X.columns)
                            .assign(time=tr["time"].to_numpy(), event=tr["event"].to_numpy()),
                            "time", "event")
    info = {"columns": list(X.columns), "mean": mu.tolist(), "sd": sd.tolist(),
            "beta_start": cph.params_[X.columns].tolist()}
    return z, info


def one_scan_per_patient(rng, patient: np.ndarray) -> np.ndarray:
    """Index of one uniformly drawn scan per patient (patient = integer code per scan)."""
    perm = rng.permutation(len(patient))
    _, first = np.unique(patient[perm], return_index=True)
    return perm[first]


def load_train_scans(path: str, tr: pd.DataFrame, cache, rounds_cache: str) -> tuple:
    """(scans frame, uint8 volumes, positions of tr's yr0 rows in it) for --train-scans."""
    trs = pd.read_csv(path, dtype={"pid": str}).query("split == 'train'")
    if set(trs["pid"]) != set(tr["pid"]):
        raise SystemExit(f"{path} train patients != cohort train patients -- rerun s14")
    trs = trs.sort_values(["cache", "row"]).reset_index(drop=True)  # sequential reads per cache
    x = np.empty((len(trs), *cache.shape[1:]), dtype=np.uint8)
    for name, src in (("yr0", cache), ("rounds", np.load(rounds_cache, mmap_mode="r"))):
        pos = np.flatnonzero(trs["cache"].to_numpy() == name)
        rows = trs["row"].to_numpy()[pos]
        for i in range(0, len(pos), 512):  # chunks: no second full copy in RAM
            x[pos[i:i + 512]] = src[rows[i:i + 512]]
    tr_pos = np.flatnonzero(trs["round"].to_numpy() == "yr0")  # sorted by row, as tr
    assert trs["pid"].to_numpy()[tr_pos].tolist() == tr["pid"].tolist()
    return trs, x, tr_pos


def lr_at(step: int, total: int, warmup: int, peak: float, schedule: str, floor: float = 0.0) -> float:
    """Learning rate for optimiser step `step` (0-based) of `total`."""
    if schedule == "constant":
        return peak
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def epoch_batches(rng, event: np.ndarray, bs: int, events_per_batch: int) -> list:
    """Index arrays of one epoch's len(event) // bs batches (last partial batch dropped).

    events_per_batch 0: a plain shuffle (the original recipe, same RNG use).
    events_per_batch k: k events + (bs - k) non-events per batch. Both groups
    are drawn from reshuffled cycles, so every non-event is used about once
    per epoch and every event about (n_batches * k / n_events) times.
    """
    n_batches = len(event) // bs
    if not events_per_batch:
        perm = rng.permutation(len(event))
        return [np.sort(perm[i:i + bs]) for i in range(0, n_batches * bs, bs)]
    k = events_per_batch

    def cycle(idx, n):  # n draws from idx, reshuffled each time it runs out
        return np.concatenate([rng.permutation(idx) for _ in range(-(-n // len(idx)))])[:n]

    ev = cycle(np.flatnonzero(event == 1), n_batches * k).reshape(n_batches, k)
    ct = cycle(np.flatnonzero(event == 0), n_batches * (bs - k)).reshape(n_batches, bs - k)
    return [np.sort(np.concatenate([e, c])) for e, c in zip(ev, ct)]


def read_rows(cache: np.memmap, rows: np.ndarray, threads: int, label: str) -> np.ndarray:
    """cache[rows] as an in-RAM array, read with positional reads in parallel threads
    (memmap fancy indexing reads one page at a time: ~6 MB/s on BeeGFS for the sybil
    cache). Read pages are dropped from the page cache, so only the copy counts
    against the job's memory (mapped pages pushed sybil_cosine run 1 to its 160g limit)."""
    out = np.empty((len(rows), *cache.shape[1:]), dtype=cache.dtype)
    n = out[0].nbytes
    fd = os.open(cache.filename, os.O_RDONLY)
    t0, done, lock = time.time(), [0], threading.Lock()

    def read(i: int) -> None:
        off, view, got = cache.offset + int(rows[i]) * n, memoryview(out[i]).cast("B"), 0
        while got < n:
            k = os.preadv(fd, [view[got:]], off + got)
            if k == 0:
                raise EOFError(f"{cache.filename}: row {rows[i]} is truncated")
            got += k
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
        with lock:
            done[0] += 1
            if done[0] % max(1, len(rows) // 10) == 0:
                el = time.time() - t0
                print(f"  {label}: {done[0]}/{len(rows)} rows, {done[0] * n / 1e6 / el:.0f} MB/s,"
                      f" {el:.0f}s", flush=True)

    try:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(read, range(len(rows))))
    finally:
        os.close(fd)
    return out


def device_batches(x_u8: np.ndarray, batches: list, device, depth: int = 3):
    """Yield x_u8[b] on `device` for each index array b, in order. A background thread
    gathers the next `depth` batches from host RAM (into pinned memory on CUDA, so the
    copy to the GPU is asynchronous) while the GPU works on the current one."""
    pin = device.type == "cuda"
    q: queue.Queue = queue.Queue(maxsize=depth)

    def work() -> None:
        try:
            for b in batches:
                t = torch.from_numpy(np.take(x_u8, b, axis=0))
                q.put(t.pin_memory() if pin else t)
        except BaseException as e:  # re-raised in the consumer
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    for _ in batches:
        t = q.get()
        if isinstance(t, BaseException):
            raise t
        yield t.to(device, non_blocking=pin)


@torch.no_grad()
def predict(model, x_u8: np.ndarray, device, amp, idx=None, batch: int = 32) -> np.ndarray:
    """eta for x_u8[idx] (all rows if idx is None), in eval mode, without copying x_u8."""
    model.eval()
    idx = np.arange(len(x_u8)) if idx is None else idx
    out = []
    for xb in device_batches(x_u8, [idx[i:i + batch] for i in range(0, len(idx), batch)], device):
        with amp():
            out.append(model(to_input(xb)).float().cpu())
    return torch.cat(out).numpy()


def val_cox(eta: np.ndarray, t: np.ndarray, e: np.ndarray) -> float:
    return float(cox_loss(torch.from_numpy(eta), torch.from_numpy(t), torch.from_numpy(e)))


def plot_curves(hist: pd.DataFrame, path, title: str, selected: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4))
    tw = a1.twinx()  # the batch loss sits ~3 units higher: own axis
    tw.plot(hist.epoch, hist.train_loss, color="lightgrey", lw=0.8, label="train (batch risk sets, aug)")
    tw.set_ylabel("train batch loss", color="grey"); tw.legend(fontsize=8, loc="upper right")
    a1.plot(hist.epoch, hist.val_loss - hist.val_loss_null, label="val - val(eta=0)")
    if "train_loss_eval" in hist:  # same whole-set risk sets as val, eval mode: comparable to val
        a1.plot(hist.epoch, hist.train_loss_eval - hist.train_loss_eval_null,
                label="train subset (eval) - its eta=0")
    if "val_loss_clin" in hist:
        a1.plot(hist.epoch, hist.val_loss_clin - hist.val_loss_null, ls="--", label="val, clinical part only")
    a1.axhline(0, color="grey", lw=0.8)
    a1.set_xlabel("epoch"); a1.set_ylabel("Cox loss per event"); a1.legend(fontsize=8, loc="lower left")
    a1.set_title("loss (val shown relative to a constant score)", fontsize=9)
    a2.plot(hist.epoch, hist.train_c, label="train C (eval mode, subset)")
    a2.plot(hist.epoch, hist.val_c, label="val C (EMA)" if "val_c_raw" in hist else "val C")
    if "val_c_raw" in hist:
        a2.plot(hist.epoch, hist.val_c_raw, lw=0.8, alpha=0.6, label="val C (raw weights)")
    if "val_c_img" in hist:
        a2.plot(hist.epoch, hist.val_c_img, label="val C, image part only")
        a2.plot(hist.epoch, hist.val_c_clin, ls="--", label="val C, clinical part only")
    a2.axvline(selected, color="grey", ls="--", lw=0.8, label=f"selected: ep {selected}")
    a2.axhline(0.5, color="grey", lw=0.8)
    a2.set_xlabel("epoch"); a2.set_ylabel("Harrell C"); a2.legend(fontsize=8)
    if "lr" in hist:
        a3.plot(hist.epoch, hist.lr)
    a3.set_xlabel("epoch"); a3.set_ylabel("learning rate (end of epoch)")
    a3.set_title("learning-rate schedule", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    a = parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device(a.device)
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    out = Path(a.runs_dir) / a.run_name
    ckpt_path = out / "checkpoint.pt"
    if (out / "model.pt").exists() and not a.overwrite:
        raise SystemExit(f"{out} already holds a finished run -- use a new --run-name or --overwrite")
    if a.resume and not ckpt_path.exists():
        raise SystemExit(f"--resume: no {ckpt_path}")
    if ckpt_path.exists() and not (a.resume or a.overwrite):
        raise SystemExit(f"{ckpt_path} exists (unfinished run) -- add --resume, or --overwrite to restart")
    out.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(a.cohort, dtype={"pid": str})
    cache = np.load(a.cache, mmap_mode="r")
    spec = INPUTS[a.input]
    if cache.shape[1:] != spec["grid"] and not a.smoke:
        raise SystemExit(f"{a.cache} has volumes {cache.shape[1:]}, --input {a.input} expects {spec['grid']}")
    if Path(a.cache) == spec["cache"]:  # cohort rows were built on the 2p5mm index: same pids?
        index = pd.read_csv(spec["index"], dtype={"pid": str}).set_index("row")
        hit = index.loc[cohort["row"]]
        bad = (hit["pid"].to_numpy() != cohort["pid"].to_numpy()) | (hit["status"].to_numpy() != "ok")
        if bad.any():
            raise SystemExit(f"{bad.sum()} cohort rows do not match an ok row of {spec['index']}")
    shift_vox = tuple(SHIFT_MM / s for s in spec["spacing"])
    tr, va = cohort[cohort.split == "train"], cohort[cohort.split == "val"]
    te = cohort[cohort.split == "test"].sort_values("row")

    t0 = time.time()
    tr, va = tr.sort_values("row"), va.sort_values("row")  # sorted rows = mostly sequential reads
    if a.train_scans:  # every round; x_tr/t_tr/e_tr/z_tr are per scan, tr_pos = the yr0 rows
        trs, x_tr, tr_pos = load_train_scans(a.train_scans, tr, cache, a.rounds_cache)
        print("train scans by round: " + trs["round"].value_counts().sort_index().to_json(), flush=True)
    else:
        trs, tr_pos = tr, np.arange(len(tr))
        x_tr = read_rows(cache, tr["row"].to_numpy(), a.load_threads, "train")
    x_va = read_rows(cache, va["row"].to_numpy(), a.load_threads, "val")
    print(f"loaded train {x_tr.shape} + val {x_va.shape} in {time.time() - t0:.0f}s", flush=True)
    t_tr = trs["time"].to_numpy(np.float32); e_tr = trs["event"].to_numpy(np.float32)
    t_va = va["time"].to_numpy(np.float32); e_va = va["event"].to_numpy(np.float32)
    sub = tr_pos[np.sort(rng.choice(len(tr), size=min(a.n_train_eval, len(tr)), replace=False))]
    L = a.landmark_days
    patient = pd.factorize(trs["pid"])[0]                 # one code per patient (yr0 only: per row)
    use = np.flatnonzero(t_tr > L) if L else np.arange(len(trs))  # scans that may be trained on
    vm = t_va > L if L else np.ones(len(va), bool)        # val patients in loss/C/selection
    if L:
        sub = sub[t_tr[sub] > L]
        print(f"landmark {L} d: train scans {len(use)}/{len(trs)} ({int(e_tr[use].sum())} events), "
              f"patients {len(np.unique(patient[use]))}/{len(tr)}; val {int(vm.sum())}/{len(va)} "
              f"({int(e_va[vm].sum())} events)", flush=True)
    t_vm, e_vm = t_va[vm], e_va[vm]

    clin = bool(a.clinical)
    z_tr = z_va = z_te = None
    model = LungCNN(dropout=a.dropout)
    if clin:
        tr_fit = tr[tr["time"] > L] if L else tr
        (_, z_va, z_te, z_tr), clin_info = clinical_design(tr_fit, [va, te, trs], a.clinical)
        model = ClinicalCox(model, clin_info["beta_start"], train_beta=a.clinical_mode == "joint")
        lp_va = (z_va @ np.asarray(clin_info["beta_start"], np.float32))[vm]
        clin_info.update({"val_c": harrell_c(lp_va, t_vm, e_vm), "val_loss": val_cox(lp_va, t_vm, e_vm)})
        print("clinical-only Cox (train fit): " + json.dumps(clin_info), flush=True)
    model = model.to(device)
    ema_model = copy.deepcopy(model) if a.ema else None  # GroupNorm: parameters only, no buffers
    eval_model = ema_model if a.ema else model           # what is evaluated, selected and saved

    def score(m, x, z, idx=None) -> tuple:
        """(total eta, image eta) of model m; equal without --clinical."""
        e_img = predict(m.image if clin else m, x, device, amp, idx)
        if not clin:
            return e_img, e_img
        e_clin = (z if idx is None else z[idx]) @ m.beta.detach().cpu().numpy()
        return e_img + e_clin, e_img

    n_updates = 0
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p is not getattr(model, "beta", None)]}]
    if clin and a.clinical_mode == "joint":
        groups.append({"params": [model.beta], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)
    n_params = sum(p.numel() for p in params)
    n_pick = len(np.unique(patient[use]))             # scans per epoch (one per patient)
    steps_per_epoch = n_pick // a.batch_size          # batch slots, incl. skipped ones
    total_steps = a.epochs * steps_per_epoch
    warmup_steps = int(round(a.warmup_epochs * steps_per_epoch))
    step = 0
    cfg = {**vars(a), "n_params": n_params,
           "n_train": len(tr), "events_train": int(tr["event"].sum()),
           "n_train_scans": len(trs), "events_train_scans": int(e_tr.sum()),
           "n_train_used": len(use), "events_train_used": int(e_tr[use].sum()), "n_patients_used": n_pick,
           "n_val": len(va), "events_val": int(e_va.sum()),
           "n_val_used": int(vm.sum()), "events_val_used": int(e_vm.sum())}
    print(json.dumps(cfg, indent=2), flush=True)

    hist, best_c, best_state, best_epoch, sel_c, sel_epoch, start = [], -1.0, None, -1, None, None, 1
    if a.resume:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        run_keys = ("resume", "overwrite", "epochs_per_job", "load_threads", "device", "n_params")
        diff = {k: (ck["config"].get(k), v) for k, v in cfg.items()
                if k not in run_keys and ck["config"].get(k) != v}
        if diff:
            raise SystemExit(f"--resume with different settings (checkpoint, now): {diff}")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if a.ema:
            ema_model.load_state_dict(ck["ema"])
        hist, best_c, best_epoch, sel_c, sel_epoch = (ck[k] for k in
                                                     ("hist", "best_c", "best_epoch", "sel_c", "sel_epoch"))
        best_state, step, n_updates, start = ck["best_state"], ck["step"], ck["n_updates"], ck["epoch"] + 1
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        print(f"resumed from {ckpt_path}: epoch {ck['epoch']} done, step {step}", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=2))

    for epoch in range(start, a.epochs + 1):
        if a.epochs_per_job and epoch - start >= a.epochs_per_job:
            print(f"stopping after {a.epochs_per_job} epochs in this job; continue with --resume", flush=True)
            return
        t0 = time.time()
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        losses, skipped = [], 0
        pick = use[one_scan_per_patient(rng, patient[use])] if a.train_scans else use
        batches = [np.sort(pick[b]) for b in epoch_batches(rng, e_tr[pick], a.batch_size, a.events_per_batch)]
        loader = device_batches(x_tr, [b for b in batches if e_tr[b].sum() > 0], device)
        for b in batches:
            lr = lr_at(step, total_steps, warmup_steps, a.lr, a.schedule, a.min_lr)
            step += 1  # skipped batches advance the schedule too, so it ends on time
            if e_tr[b].sum() == 0:
                skipped += 1
                continue
            for g in opt.param_groups:
                g["lr"] = lr
            xb = to_input(next(loader))
            if not a.no_aug:
                xb = augment(xb, max_shift_vox=shift_vox)
            tb = torch.from_numpy(t_tr[b]).to(device)
            eb = torch.from_numpy(e_tr[b]).to(device)
            with amp():
                eta = model(xb, torch.from_numpy(z_tr[b]).to(device)) if clin else model(xb)
            loss = cox_loss(eta.float(), tb, eb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if a.ema:  # bias-corrected start: the decay ramps up to a.ema over the first steps
                n_updates += 1
                d = min(a.ema, (1 + n_updates) / (10 + n_updates))
                with torch.no_grad():
                    for pe, p in zip(ema_model.parameters(), model.parameters()):
                        pe.lerp_(p, 1.0 - d)

        eta_va, img_va = score(eval_model, x_va, z_va)
        eta_all = eta_va
        eta_va, img_va = eta_va[vm], img_va[vm]          # the landmark val patients (all if off)
        eta_sub, _ = score(eval_model, x_tr, z_tr, idx=sub)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            "val_loss": val_cox(eta_va, t_vm, e_vm),
            "val_loss_null": val_cox(np.zeros_like(eta_va), t_vm, e_vm),
            "train_loss_eval": val_cox(eta_sub, t_tr[sub], e_tr[sub]),
            "train_loss_eval_null": val_cox(np.zeros_like(eta_sub), t_tr[sub], e_tr[sub]),
            "train_c": harrell_c(eta_sub, t_tr[sub], e_tr[sub]),
            "val_c": harrell_c(eta_va, t_vm, e_vm),
            "val_eta_sd": float(eta_va.std()),
            "lr": opt.param_groups[0]["lr"],
            "skipped_batches": skipped,
            "gpu_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0,
            "sec": round(time.time() - t0, 1),
        }
        if clin:  # the image part alone, and the clinical-only references (constant if offset)
            row["val_c_img"] = harrell_c(img_va, t_vm, e_vm)
            row["val_c_clin"] = harrell_c(eta_va - img_va, t_vm, e_vm)
            row["val_loss_clin"] = val_cox(eta_va - img_va, t_vm, e_vm)
            row["val_img_sd"] = float(img_va.std())
        if L:
            row["val_c_all"] = harrell_c(eta_all, t_va, e_va)
        if a.ema:
            row["val_c_raw"] = harrell_c(score(model, x_va, z_va)[0][vm], t_vm, e_vm)
        hist.append(row)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        improved = row["val_c"] > best_c  # NaN (no val events, smoke) never improves
        if improved or best_epoch < 0:  # best val C so far (for early stopping and logging)
            best_c, best_epoch = (row["val_c"] if improved else best_c), epoch
        if a.select == "last" or improved or best_state is None:
            sel_c, sel_epoch = row["val_c"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
        ck = {"epoch": epoch, "config": cfg, "model": model.state_dict(), "opt": opt.state_dict(),
              "ema": ema_model.state_dict() if a.ema else None, "hist": hist, "best_c": best_c,
              "best_epoch": best_epoch, "sel_c": sel_c, "sel_epoch": sel_epoch, "best_state": best_state,
              "step": step, "n_updates": n_updates, "rng": rng.bit_generator.state,
              "torch_rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        torch.save(ck, ckpt_path.with_suffix(".tmp"))
        os.replace(ckpt_path.with_suffix(".tmp"), ckpt_path)  # atomic: a kill never leaves half a file
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
              + (" *" if improved else ""), flush=True)
        if a.patience and epoch - best_epoch >= a.patience:
            print(f"early stop: no val C improvement for {a.patience} epochs")
            break

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "epoch": sel_epoch, "val_c": sel_c, "config": cfg},
               out / "model.pt")
    x_te = read_rows(cache, te["row"].to_numpy(), a.load_threads, "test")
    rows = []
    for df, x, z, idx in ((tr, x_tr, z_tr, tr_pos), (va, x_va, z_va, None), (te, x_te, z_te, None)):
        eta, e_img = score(model, x, z, idx)
        d = df[["pid", "split", "time", "event"]].assign(eta=e_img)  # eta = image part (s5)
        rows.append(d.assign(eta_clin=eta - e_img, eta_total=eta) if clin else d)
    pd.concat(rows).sort_values("pid").to_csv(out / "pred.csv", index=False)
    if clin:
        clin_info["beta_selected"] = model.beta.detach().cpu().tolist()
        (out / "clinical.json").write_text(json.dumps(clin_info, indent=2))
    plot_curves(pd.DataFrame(hist), out / "curves.png",
                f"{a.run_name}: selected epoch {sel_epoch} ({a.select}), val C {sel_c:.3f}"
                f" (best {best_c:.3f} at ep {best_epoch})", sel_epoch)
    ckpt_path.unlink(missing_ok=True)
    print(f"done: selected epoch {sel_epoch} ({a.select}), val C {sel_c:.4f};"
          f" best val C {best_c:.4f} at epoch {best_epoch} -> {out}")


if __name__ == "__main__":
    main()
