#!/usr/bin/env python3
"""S8 -- frozen DINOv3 (2D, Meta) features per patient: every axial slice, pooled.

The 2D counterpart of S6 (3DINO). Meta's DINOv3 ViT-L/16 (LVD-1689M,
natural images only, so it never saw NLST) reads each axial slice of the same
S2 lung volume, and the slice outputs are averaged into one vector per
patient. Same cohort, input and output format as S6, so S7 and S5 run
unchanged.

Input, per patient (cache row from data/cohort.csv):
  uint8 lung volume 144x128x128 at 2.5 mm (nlst.py), outside-mask voxels set
  to the uint8 value of air (as in S6). Axial slices (along z) that are at
  least --min-lung-frac lung are used (~100 of 128). Each slice is turned into
  a radiological-view image (rows anterior -> posterior, columns patient right
  -> left), upsampled --scale x (default 2: 128x144 -> 256x288, 1.25 mm
  pixels, 16x18 = 288 patches of 20 mm), grey -> 3 channels, ImageNet
  mean/std normalised (DINOv3's preprocessing).
Pooled features (layer-normed, same keys as S6):
  cls        (N, 1024)  mean over slices of the last-layer [CLS] token
  patch      (N, 1024)  mean of last-layer patch tokens over all lung patches
                        (>= 50% lung) of all used slices
  last4      (N, 4096)  mean over slices of the [CLS] tokens of the last 4
                        layers, concatenated
  n_slices   (N,)       slices used per patient
  slice_cls  (N, Z, 1024) float16 per-slice [CLS], zeros for unused slices,
                        only with --save-slices (~4.3 GB), in a .slices.npy

Weights: huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m (gated,
DINOv3 License), loaded with transformers >= 4.56 (Meta's own repo needs
Python >= 3.10; env/.venv is 3.9). See docs/pipeline.md section 9.

Usage:
    sbatch slurm/submit_s8_embed.sh                       # -> data/embeddings/dinov3_slices.npz
    env/.venv/bin/python -m lungcancer.foundation.s8_embed_dinov3 --limit 2 --device cpu \\
        --out <scratch>/s8_smoke.npz                    # smoke test (CPU, login node)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lungcancer.nlst import CACHE_NPY, COHORT_CSV, DATA, GRID, HU_HI, HU_LO

EMB_DIR = DATA / "embeddings"
PATCH = 16
AIR_U8 = float(1 + round((-1000.0 - HU_LO) / (HU_HI - HU_LO) * 254))  # -1000 HU -> 60, as in S6
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# DINOv3 ViT-L/16 architecture, only for --random-init (smoke tests without the weights)
VITL16 = dict(patch_size=16, hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
              num_attention_heads=16, num_register_tokens=4, layerscale_value=1e-5)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=str(Path(__file__).resolve().parents[2] / "models"
                                                 / "dinov3-vitl16-pretrain-lvd1689m"))
    ap.add_argument("--random-init", action="store_true", help="ViT-L/16 with random weights (smoke test)")
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--cache", default=str(CACHE_NPY))
    ap.add_argument("--out", default=str(EMB_DIR / "dinov3_slices.npz"))
    ap.add_argument("--scale", type=int, default=2, help="in-plane upsampling of each slice")
    ap.add_argument("--min-lung-frac", type=float, default=0.01, help="min lung share of a slice to use it")
    ap.add_argument("--slices-per-batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="first N cohort rows only (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-slices", action="store_true")
    return ap.parse_args()


def load_model(a, device: torch.device):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    if a.random_init:
        torch.manual_seed(0)
        model = DINOv3ViTModel(DINOv3ViTConfig(**VITL16))
    else:
        model, info = DINOv3ViTModel.from_pretrained(a.weights_dir, output_loading_info=True)
        bad = {k: v for k, v in info.items() if v}
        if bad:  # strict: every weight must match the architecture
            raise SystemExit(f"weights do not match the model: {bad}")
    return model.to(device).eval()


def slices_to_images(vol: torch.Tensor, scale: int):
    """(X, Y, Z) uint8 lung volume -> (Z, 3, scale*Y, scale*X) normalised images
    and (Z, scale*Y, scale*X) lung masks. Radiological view: image rows go
    anterior -> posterior (-y), columns patient right -> left (-x, RAS grid)."""
    v = vol.permute(2, 1, 0).flip(1, 2)                       # (Z, Y, X), rows A->P, cols R->L
    lung = (v > 0).float().unsqueeze(1)
    x = torch.where(v == 0, torch.full_like(v, AIR_U8, dtype=torch.float32), v.float()) / 255.0
    x = F.interpolate(x.unsqueeze(1), scale_factor=scale, mode="bilinear", align_corners=False)
    lung = F.interpolate(lung, scale_factor=scale, mode="nearest")
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / std, lung[:, 0]


def forward_layers(model, px: torch.Tensor, n_last: int = 4) -> list:
    """Normed outputs of the last n_last transformer layers, last one last.
    Written out instead of output_hidden_states: in transformers 4.56 that
    records each layer's input, and its last entry is not the final output."""
    px = px.to(model.embeddings.patch_embeddings.weight.dtype)
    h = model.embeddings(px)
    pe = model.rope_embeddings(px)
    outs = []
    for layer in model.layer:
        h = layer(h, position_embeddings=pe)
        outs.append(h)
    return [model.norm(o) for o in outs[-n_last:]]


@torch.no_grad()
def embed_patient(model, vol: torch.Tensor, a, n_reg: int):
    imgs, lung = slices_to_images(vol, a.scale)
    use = lung.flatten(1).mean(1) >= a.min_lung_frac              # (Z,)
    idx = torch.nonzero(use).squeeze(1)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if imgs.is_cuda else torch.autocast("cpu", enabled=False)
    cls, last4, tok_sum, tok_n, all_sum, all_n = [], [], 0.0, 0.0, 0.0, 0
    for i in range(0, len(idx), a.slices_per_batch):
        b = idx[i:i + a.slices_per_batch]
        with amp:
            hs = forward_layers(model, imgs[b])                 # 4 x (S, 1 + n_reg + P, D), normed
        cls.append(hs[-1][:, 0].float())
        last4.append(torch.cat([h[:, 0].float() for h in hs], dim=1))
        tok = hs[-1][:, 1 + n_reg:].float()                     # (S, P, D), row-major patch grid
        pm = (F.avg_pool2d(lung[b].unsqueeze(1), PATCH) >= 0.5).flatten(1).float()  # (S, P)
        tok_sum = tok_sum + (tok * pm.unsqueeze(2)).sum((0, 1))
        tok_n = tok_n + pm.sum()
        all_sum, all_n = all_sum + tok.sum((0, 1)), all_n + tok.shape[0] * tok.shape[1]
    cls, last4 = torch.cat(cls), torch.cat(last4)
    patch = tok_sum / tok_n if float(tok_n) > 0 else all_sum / all_n   # no >=50%-lung patch: all patches
    slice_cls = torch.zeros(vol.shape[2], cls.shape[1], device=cls.device)
    slice_cls[idx] = cls
    return cls.mean(0), patch, last4.mean(0), len(idx), slice_cls


def main() -> None:
    a = parse_args()
    cohort = pd.read_csv(a.cohort, dtype={"pid": str})
    if a.limit:
        cohort = cohort.head(a.limit)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cache = np.load(a.cache, mmap_mode="r")
    assert cache.shape[1:] == GRID, cache.shape
    assert all((g * a.scale) % PATCH == 0 for g in GRID[:2]), "scaled slice must tile into 16-px patches"
    device = torch.device(a.device)
    model = load_model(a, device)
    n_reg = model.config.num_register_tokens
    print(f"DINOv3 {'random-init' if a.random_init else a.weights_dir} on {device}; {len(cohort)} patients, "
          f"slices {GRID[1] * a.scale}x{GRID[0] * a.scale}, {n_reg} register tokens", flush=True)

    n, rows = len(cohort), cohort["row"].to_numpy()
    dim = model.config.hidden_size
    feats = {"cls": np.zeros((n, dim), np.float32), "patch": np.zeros((n, dim), np.float32),
             "last4": np.zeros((n, 4 * dim), np.float32), "n_slices": np.zeros(n, np.int32)}
    slices = None
    if a.save_slices:
        slices = np.lib.format.open_memmap(Path(a.out).with_suffix(".slices.npy"), mode="w+",
                                           dtype=np.float16, shape=(n, GRID[2], dim))
    t0 = time.time()
    for i, r in enumerate(rows):
        vol = torch.from_numpy(np.array(cache[r])).to(device)
        cls, patch, last4, k, slice_cls = embed_patient(model, vol, a, n_reg)
        feats["cls"][i], feats["patch"][i] = cls.cpu().numpy(), patch.cpu().numpy()
        feats["last4"][i], feats["n_slices"][i] = last4.cpu().numpy(), k
        if slices is not None:
            slices[i] = slice_cls.cpu().numpy().astype(np.float16)
        if i % 500 == 0 or i == n - 1:
            print(f"{i + 1}/{n}  {time.time() - t0:.0f} s  ({k} slices)", flush=True)

    for k in ("cls", "patch", "last4"):
        assert np.isfinite(feats[k]).all(), f"non-finite {k}"
    np.savez(a.out, pid=cohort["pid"].to_numpy(), row=rows, **feats)
    if slices is not None:
        slices.flush()
    print(f"wrote {a.out}: " + ", ".join(f"{k} {v.shape}" for k, v in feats.items())
          + f"; slices/patient median {int(np.median(feats['n_slices']))}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
