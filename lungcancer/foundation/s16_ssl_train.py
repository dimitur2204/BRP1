#!/usr/bin/env python3
"""S16b -- short continued self-supervised training (DINO + iBOT + KoLeo) of MedDINOv3 on NLST.

Question: does a few GPU hours of in-domain SSL on ~1,000 NLST full-CT slice sets make
MedDINOv3's frozen features better for lung-cancer risk than the off-the-shelf weights
(S9 CV C 0.701 at 1 mm)? No outcome is used; the adapted teacher is then embedded with
S8-full and probed with S9 exactly like the frozen model (docs/pipeline.md section 15).

Recipe (DINOv2/v3 style, reduced; MedDINOv3 itself was trained with DINO + iBOT + KoLeo):
  data      S16a slices (s16_ssl_slices.py), int16 HU, all held on the GPU; crops are cut
            on the GPU with affine_grid / grid_sample, so there is no loader.
  views     2 global crops (--global-px, side --global-mm mm) and --n-local local crops
            (--local-px, side --local-mm mm); aspect 3/4-4/3; centres uniform in the slice's
            lung bounding box, so most crops show lung. Pixel size stays ~1 mm (global
            0.8-1.25 mm, local 0.7-1.3 mm), the scale S8-full embeds at. Outside the
            slice = -1000 HU.
  augment   on HU: scale x[0.9, 1.1] around -1000 HU and shift +-30 HU (scanner/kernel
            variation), Gaussian blur (global 1: p 1.0, global 2: p 0.1, local p 0.5,
            sigma 0.1-1.5 px), Gaussian noise (p 0.5, sigma 0-25 HU). No flips: left/right
            and front/back are fixed anatomy here. Then MedDINOv3's CT normalisation.
  teacher   EMA of the student, both start from models/meddinov3-vitb16-ct3m; momentum
            cosine --ema -> 1. The release has no DINO/iBOT heads, so new heads
            (3-layer MLP 768-2048-2048-256, weight-normalised --prototypes prototypes;
            separate heads for DINO and iBOT) are first trained for --head-warmup
            iterations with the backbone frozen, so random head gradients never reach it.
  targets   teacher outputs centred with Sinkhorn-Knopp (3 iterations), teacher
            temperature 0.04 -> 0.07 (linear over the first 30 % of iterations), student 0.1.
  losses    DINO: CE of each student view vs the other global teacher view (CLS).
            iBOT: student global crops with 10-50 % of patches masked (p --mask-prob per
            image); CE of masked student patch tokens vs the teacher's unmasked tokens.
            KoLeo (--koleo) on the student's global CLS, per view.
  optimiser AdamW (wd --wd), bf16 autocast, grad clip 3. Backbone LR --lr with layer-wise
            decay --layer-decay (patch embedding lowest), linear warmup over --lr-warmup
            iterations after the head warmup, cosine to 1 % of peak; heads --head-lr.
  monitor   every --log-every iterations: losses, teacher target entropy and prototypes in
            use (collapse), and on 32 fixed full slices (400 x 320 px, as S8-full): mean
            cosine of the teacher's lung tokens to the original model's (drift) and the
            spread of the teacher's patch_lung vectors across slices (collapse).
  output    --out (HF DINOv3ViTModel directory of the EMA teacher, write-once) with
            training.json (args, git, data sidecar, last metrics); --save-at iterations
            also write <out>-it<N>. History in <out>/history.csv.

Usage (GPU; ~1 h for 6,000 iterations at batch 64 on an L40S -- check s/it in the log):
    sbatch slurm/submit_s16_ssl.sh --slices runs/s16_slices_n1000 --out models/meddinov3-nlst-ssl-n1000
    env/.venv/bin/python -m lungcancer.foundation.s16_ssl_train --slices <scratch>/sl --out <scratch>/m --device cpu \\
        --iters 4 --head-warmup 2 --batch 4 --log-every 2      # smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from lungcancer.foundation.convert_meddinov3 import ct_normalise
from lungcancer.store import describe, git_info, this_process

ROOT = Path(__file__).resolve().parents[2]
AIR = -1000.0
N_REG = 4


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", required=True, help="S16a directory (s16_ssl_slices.py)")
    ap.add_argument("--weights-dir", default=str(ROOT / "models" / "meddinov3-vitb16-ct3m"))
    ap.add_argument("--out", required=True, help="new HF model directory for the adapted teacher")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--head-warmup", type=int, default=500, help="iterations with the backbone frozen")
    ap.add_argument("--lr-warmup", type=int, default=500)
    ap.add_argument("--batch", type=int, default=64, help="slices per iteration")
    ap.add_argument("--lr", type=float, default=5e-5, help="backbone peak LR (last block)")
    ap.add_argument("--layer-decay", type=float, default=0.8)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--ema", type=float, default=0.996, help="teacher momentum at the start (-> 1)")
    ap.add_argument("--prototypes", type=int, default=16384)
    ap.add_argument("--n-local", type=int, default=6)
    ap.add_argument("--global-px", type=int, default=224)
    ap.add_argument("--local-px", type=int, default=96)
    ap.add_argument("--global-mm", type=float, nargs=2, default=(180.0, 280.0))
    ap.add_argument("--local-mm", type=float, nargs=2, default=(64.0, 128.0))
    ap.add_argument("--mask-prob", type=float, default=0.5)
    ap.add_argument("--mask-ratio", type=float, nargs=2, default=(0.1, 0.5))
    ap.add_argument("--ibot-weight", type=float, default=1.0)
    ap.add_argument("--koleo", type=float, default=0.1)
    ap.add_argument("--save-at", type=int, nargs="*", default=[3000])
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


# ── heads and losses ─────────────────────────────────────────────────────────

class Head(nn.Module):
    """DINO/iBOT projection head: MLP -> L2-normalised bottleneck -> cosine to prototypes."""

    def __init__(self, dim: int, k: int, hidden: int = 2048, bottleneck: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.proto = nn.Parameter(torch.randn(k, bottleneck) * 0.02)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return F.linear(F.normalize(self.mlp(x), dim=-1), F.normalize(self.proto, dim=-1))


@torch.no_grad()
def sinkhorn(logits: torch.Tensor, temp: float, n_iter: int = 3) -> torch.Tensor:
    """(B, K) teacher logits -> (B, K) targets with equal prototype usage (DINOv2)."""
    q = torch.exp((logits.float() - logits.float().max()) / temp).t()
    b, k = q.shape[1], q.shape[0]
    q /= q.sum()
    for _ in range(n_iter):
        q /= q.sum(1, keepdim=True)
        q /= k
        q /= q.sum(0, keepdim=True)
        q /= b
    return (q * b).t()


def ce(target: torch.Tensor, logits: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    return -(target * F.log_softmax(logits.float() / temp, dim=-1)).sum(-1)


def koleo(x: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x.float(), dim=-1)
    d = torch.cdist(x, x) + torch.diag(torch.full((len(x),), float("inf"), device=x.device))
    return -torch.log(d.min(1).values + 1e-8).mean()


# ── GPU crops and augmentation ───────────────────────────────────────────────

def crops(hu: torch.Tensor, boxes: torch.Tensor, n: int, px: int, side_mm, g: torch.Generator) -> torch.Tensor:
    """hu (B, 1, H, W) HU at 1 mm; boxes (B, 4) lung bbox y0, y1, x0, x1 -> (n*B, 1, px, px)
    crops, the i-th block of B for view i. Centres uniform in the lung box, side in mm."""
    B, _, H, W = hu.shape
    dev = hu.device
    out = []
    for _ in range(n):
        u = torch.rand(B, 4, generator=g, device=dev)
        side = side_mm[0] + u[:, 0] * (side_mm[1] - side_mm[0])
        ar = torch.exp((u[:, 1] - 0.5) * 2 * math.log(4 / 3))
        h, w = side / ar.sqrt(), side * ar.sqrt()
        cy = boxes[:, 0] + u[:, 2] * (boxes[:, 1] - boxes[:, 0])
        cx = boxes[:, 2] + u[:, 3] * (boxes[:, 3] - boxes[:, 2])
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 2] = w / W, 2 * cx / W - 1
        theta[:, 1, 1], theta[:, 1, 2] = h / H, 2 * cy / H - 1
        grid = F.affine_grid(theta, (B, 1, px, px), align_corners=False)
        # sample HU + 1000 so the zero padding outside the slice is air
        out.append(F.grid_sample(hu - AIR, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + AIR)
    return torch.cat(out)


def blur(x: torch.Tensor, p: float, g: torch.Generator) -> torch.Tensor:
    """Gaussian blur, a random sigma (0.1-1.5 px) per image, applied with probability p."""
    B = x.shape[0]
    on = torch.rand(B, generator=g, device=x.device) < p
    if not on.any():
        return x
    sig = 0.1 + 1.4 * torch.rand(B, generator=g, device=x.device)
    r = torch.arange(-4, 5, device=x.device, dtype=x.dtype)
    k = torch.exp(-r[None] ** 2 / (2 * sig[:, None] ** 2))
    k = k / k.sum(1, keepdim=True)                                         # (B, 9)
    xp = F.pad(x - AIR, (4, 4, 4, 4)).transpose(0, 1)                     # (1, B, H+8, W+8), air padding
    y = F.conv2d(xp, k.view(B, 1, 1, 9), groups=B)
    y = F.conv2d(y, k.view(B, 1, 9, 1), groups=B).transpose(0, 1) + AIR
    return torch.where(on.view(B, 1, 1, 1), y, x)


def augment(x: torch.Tensor, blur_p: float, g: torch.Generator) -> torch.Tensor:
    B, dev = x.shape[0], x.device
    u = torch.rand(B, 4, generator=g, device=dev)
    scale = (0.9 + 0.2 * u[:, 0]).view(B, 1, 1, 1)
    shift = (u[:, 1] * 60 - 30).view(B, 1, 1, 1)
    x = (x - AIR) * scale + AIR + shift
    x = blur(x, blur_p, g)
    noise = (u[:, 2] < 0.5).float().view(B, 1, 1, 1) * (25 * u[:, 3]).view(B, 1, 1, 1)
    x = x + noise * torch.randn(x.shape, generator=g, device=dev)
    return ct_normalise(x.squeeze(1))                                       # (B, 3, px, px)


def random_masks(B: int, n_patch: int, a, g: torch.Generator, dev) -> torch.Tensor:
    """Per image, with probability mask_prob, a random 10-50 % of the patches (iBOT)."""
    u = torch.rand(B, 2, generator=g, device=dev)
    k = torch.round((a.mask_ratio[0] + (a.mask_ratio[1] - a.mask_ratio[0]) * u[:, 1]) * n_patch).clamp(min=1)
    k = torch.where(u[:, 0] < a.mask_prob, k, torch.zeros_like(k))
    rank = torch.rand(B, n_patch, generator=g, device=dev).argsort(1).argsort(1)
    return rank < k.unsqueeze(1)


# ── schedules, optimiser ─────────────────────────────────────────────────────

def cosine(it: int, start: int, end: int, v0: float, v1: float) -> float:
    if it <= start:
        return v0
    t = min(1.0, (it - start) / max(1, end - start))
    return v1 + (v0 - v1) * 0.5 * (1 + math.cos(math.pi * t))


def param_groups(model, heads, a):
    """Layer-wise LR decay: block i of L gets lr * decay^(L - i); embeddings decay^(L + 1)."""
    L = model.config.num_hidden_layers
    groups = {}
    for name, p in model.named_parameters():
        if name.startswith("embeddings"):
            depth = 0
        elif name.startswith("layer."):
            depth = int(name.split(".")[1]) + 1
        else:                                                               # final norm
            depth = L + 1
        scale = a.layer_decay ** (L + 1 - depth)
        wd = 0.0 if (p.ndim == 1 or "token" in name) else a.wd
        groups.setdefault((scale, wd), []).append(p)
    out = [dict(params=ps, lr_scale=s, weight_decay=wd, backbone=True) for (s, wd), ps in groups.items()]
    hp = [p for h in heads for p in h.parameters()]
    out.append(dict(params=[p for p in hp if p.ndim > 1], lr_scale=1.0, weight_decay=a.wd, backbone=False))
    out.append(dict(params=[p for p in hp if p.ndim == 1], lr_scale=1.0, weight_decay=0.0, backbone=False))
    return out


# ── monitor ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def monitor(teacher, ref_tokens, fixed, fixed_lung):
    """Teacher lung tokens on fixed full slices vs the original model's (drift), and the
    spread of the per-slice lung-token means (collapse: -> 0)."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=fixed.is_cuda):
        tok = teacher(pixel_values=fixed).last_hidden_state[:, 1 + N_REG:].float()
    lm = fixed_lung.flatten(1)
    cos = F.cosine_similarity(tok, ref_tokens, dim=-1)[lm].mean().item()
    pooled = (tok * lm.unsqueeze(-1)).sum(1) / lm.sum(1, keepdim=True).clamp(min=1)
    pooled = pooled - pooled.mean(0)
    return dict(drift_cos=cos, pooled_spread=pooled.norm(dim=1).mean().item())


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    a = parse_args()
    from transformers import DINOv3ViTModel
    out = Path(a.out)
    targets = [out] + [Path(f"{a.out}-it{n}") for n in a.save_at if n < a.iters]
    for p in targets:
        if p.exists():
            raise SystemExit(f"{p} exists; outputs are write-once -- choose a new --out")
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)

    sd = Path(a.slices)
    index = pd.read_csv(sd / "index.csv", dtype={"pid": str})
    t = time.time()
    hu_all = torch.from_numpy(np.load(sd / "slices.npy")).to(dev)          # (M, H, W) int16
    lung16 = torch.from_numpy(np.load(sd / "lung16.npy")).to(dev)
    boxes = torch.tensor(index[["y0", "y1", "x0", "x1"]].to_numpy(np.float32), device=dev)
    M, H, W = hu_all.shape
    print(f"{M} slices of {index['pid'].nunique()} patients ({hu_all.numel() * 2 / 1e9:.1f} GB) on {dev} "
          f"in {time.time() - t:.0f} s", flush=True)

    student = DINOv3ViTModel.from_pretrained(a.weights_dir).to(dev).train()
    teacher = DINOv3ViTModel.from_pretrained(a.weights_dir).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    dim = student.config.hidden_size
    heads = [Head(dim, a.prototypes).to(dev) for _ in range(2)]            # DINO, iBOT
    t_heads = [Head(dim, a.prototypes).to(dev) for _ in range(2)]
    for h, th in zip(heads, t_heads):
        th.load_state_dict(h.state_dict())
        for p in th.parameters():
            p.requires_grad_(False)

    # fixed monitor slices: 32 spread over the data, full 400 x 320 px, original model tokens
    fi = torch.linspace(0, M - 1, min(32, M)).long().to(dev)
    fixed = ct_normalise(hu_all[fi].float())
    fixed_lung = lung16[fi]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        ref_tokens = teacher(pixel_values=fixed).last_hidden_state[:, 1 + N_REG:].float()

    opt = torch.optim.AdamW(param_groups(student, heads, a), lr=0.0, betas=(0.9, 0.999))
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    n_glob_patch = (a.global_px // 16) ** 2
    s_params = list(student.parameters()) + [p for h in heads for p in h.parameters()]
    t_params = list(teacher.parameters()) + [p for h in t_heads for p in h.parameters()]
    hist, t0 = [], time.time()
    print(f"student/teacher {sum(p.numel() for p in student.parameters()) / 1e6:.1f} M + heads "
          f"{sum(p.numel() for h in heads for p in h.parameters()) / 1e6:.1f} M; {a.iters} iterations "
          f"(backbone frozen for {a.head_warmup}), batch {a.batch}, 2 x {a.global_px} + {a.n_local} x "
          f"{a.local_px} px", flush=True)
    print("start", monitor(teacher, ref_tokens, fixed, fixed_lung), flush=True)

    for it in range(a.iters):
        frozen = it < a.head_warmup
        for p in student.parameters():
            p.requires_grad_(not frozen)
        bb_lr = 0.0 if frozen else (a.lr * min(1.0, (it - a.head_warmup + 1) / max(1, a.lr_warmup))
                                    if it < a.head_warmup + a.lr_warmup
                                    else cosine(it, a.head_warmup + a.lr_warmup, a.iters, a.lr, a.lr * 0.01))
        h_lr = a.head_lr * min(1.0, (it + 1) / 100) if it < 100 else cosine(it, 100, a.iters, a.head_lr, a.head_lr * 0.01)
        for grp in opt.param_groups:
            grp["lr"] = (bb_lr if grp["backbone"] else h_lr) * grp["lr_scale"]
        mom = cosine(it, 0, a.iters, a.ema, 1.0)
        t_temp = 0.04 + (0.07 - 0.04) * min(1.0, it / max(1, 0.3 * a.iters))

        bi = torch.randint(0, M, (a.batch,), generator=g, device=dev)
        hu = hu_all[bi].float().unsqueeze(1)
        bx = boxes[bi]
        B = a.batch
        gl = crops(hu, bx, 2, a.global_px, a.global_mm, g)                  # (2B, 1, px, px)
        gl = torch.cat([augment(gl[:B], 1.0, g), augment(gl[B:], 0.1, g)])
        lo = augment(crops(hu, bx, a.n_local, a.local_px, a.local_mm, g), 0.5, g) if a.n_local else None
        masks = random_masks(2 * B, n_glob_patch, a, g, dev)

        with torch.no_grad(), amp:
            t_out = teacher(pixel_values=gl).last_hidden_state
            t_cls = sinkhorn(t_heads[0](t_out[:, 0]), t_temp)               # (2B, K)
            t_patch = t_out[:, 1 + N_REG:][masks]
            t_ibot = sinkhorn(t_heads[1](t_patch), t_temp) if masks.any() else None
        with amp:
            s_out = student(pixel_values=gl, bool_masked_pos=masks).last_hidden_state
            s_cls = heads[0](s_out[:, 0])
            t1, t2 = t_cls[:B], t_cls[B:]
            l_dino = (ce(t2, s_cls[:B]).mean() + ce(t1, s_cls[B:]).mean())
            n_terms = 2
            if lo is not None:
                l_cls = heads[0](student(pixel_values=lo).last_hidden_state[:, 0]).view(a.n_local, B, -1)
                for v in range(a.n_local):
                    l_dino = l_dino + ce(t1, l_cls[v]).mean() + ce(t2, l_cls[v]).mean()
                n_terms += 2 * a.n_local
            l_dino = l_dino / n_terms
            if t_ibot is not None:
                per_tok = ce(t_ibot, heads[1](s_out[:, 1 + N_REG:][masks]))
                img = masks.nonzero()[:, 0]
                w = 1.0 / masks.sum(1).clamp(min=1).float()[img]            # each image weighs the same
                l_ibot = (per_tok * w).sum() / masks.any(1).sum()
            else:
                l_ibot = torch.zeros((), device=dev)
            l_koleo = 0.5 * (koleo(s_out[:B, 0]) + koleo(s_out[B:, 0]))
            loss = l_dino + a.ibot_weight * l_ibot + a.koleo * l_koleo
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at iteration {it}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for p in s_params if p.grad is not None], 3.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(t_params, mom)
            torch._foreach_add_(t_params, [p.detach() for p in s_params], alpha=1 - mom)

        if (it + 1) % a.log_every == 0 or it == a.iters - 1:
            ent = -(t_cls * torch.log(t_cls + 1e-12)).sum(-1).mean().item()
            row = dict(it=it + 1, loss=loss.item(), dino=l_dino.item(), ibot=l_ibot.item(), koleo=l_koleo.item(),
                       grad_norm=gn.item(), lr=bb_lr, head_lr=h_lr, mom=mom, t_temp=t_temp,
                       target_entropy=ent, protos_used=int(t_cls.argmax(1).unique().numel()),
                       **monitor(teacher, ref_tokens, fixed, fixed_lung),
                       s_per_it=(time.time() - t0) / (it + 1))
            hist.append(row)
            print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
                  flush=True)
        if (it + 1) in a.save_at and it + 1 < a.iters:
            save(teacher, Path(f"{a.out}-it{it + 1}"), a, hist, sd)
    save(teacher, out, a, hist, sd)


def save(teacher, path: Path, a, hist, sd: Path) -> None:
    teacher.save_pretrained(path)
    pd.DataFrame(hist).to_csv(path / "history.csv", index=False)
    (path / "training.json").write_text(json.dumps(dict(
        stage="S16b continued SSL (DINO + iBOT + KoLeo), EMA teacher", args=vars(a),
        iterations_done=hist[-1]["it"] if hist else 0, last=hist[-1] if hist else None,
        init=str(a.weights_dir), data=dict(path=str(sd), shape=describe(sd / "slices.npy"),
        sidecar=json.loads((sd / "slices.npy.json").read_text()) if (sd / "slices.npy.json").exists() else None),
        git=git_info(), process=this_process()),
        indent=1, default=str))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
