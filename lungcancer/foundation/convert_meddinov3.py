#!/usr/bin/env python3
"""Convert the MedDINOv3 ViT-B/16 (CT-3M) checkpoint to a transformers DINOv3ViTModel.

MedDINOv3 (Li et al. 2025, arXiv 2509.02379, Apache-2.0) is Meta's DINOv3 ViT-B/16
further pretrained (DINO + iBOT + KoLeo, Gram anchoring, high-resolution
adaptation) on CT-3M: 3.87 M axial CT slices from 16 public CT segmentation
datasets (abdomen-heavy; TotalSegmentator and MSD Lung are the chest sources; no
NLST, LIDC or LUNA). The release is a Meta-format teacher state dict that only
loads with the authors' copy of Meta's dinov3 code (Python >= 3.10). env/.venv is
3.9, and S8/S10 already run DINOv3 through transformers, so the weights are
renamed into a DINOv3ViTModel once and saved next to the Meta ViT-L
(models/dinov3-vitl16-pretrain-lvd1689m). S8/S10 then take --weights-dir.

Architecture (authors' loader: vit_base(layerscale_init=1e-5, n_storage_tokens=4,
qkv_bias=False, mask_k_bias=True)): 12 layers, width 768, 12 heads, MLP 3072,
4 register tokens, no q/k/v bias, LayerNorm eps 1e-6, RoPE base 100.

Key mapping (Meta -> transformers):
  cls_token, storage_tokens, mask_token -> embeddings.cls_token / register_tokens / mask_token
  patch_embed.proj -> embeddings.patch_embeddings
  blocks.i.attn.qkv (2304 x 768) -> layer.i.attention.{q,k,v}_proj (split in thirds)
  blocks.i.attn.proj -> attention.o_proj;  ls1/ls2.gamma -> layer_scale1/2.lambda1
  blocks.i.mlp.fc1/fc2 -> mlp.up_proj/down_proj;  norm1/norm2/norm unchanged
  rope_embed.periods: dropped after checking it equals 100 ** (i / 16)

The authors run RoPE in bfloat16 (the dinov3 default pos_embed_rope_dtype="bf16");
transformers computes it in float32. --check measures both: against a float32-RoPE
reference the conversion must be exact (float rounding only); the bf16 gap is reported.

Preprocessing the model expects (authors' demo notebook, inference/demo.ipynb):
  HU clamped to [-1000, 1000], then (HU - 65.1084) / 178.0166, grey copied to 3
  channels. Pretraining slices were resampled to 0.45 mm and resized to 256 px;
  later stages used 512-768 px crops (see docs/pipeline.md section 14).

Usage:
    env/.venv/bin/python -m lungcancer.foundation.convert_meddinov3 \\
        --src models/meddinov3-vitb16-ct3m-raw/model.pth --out models/meddinov3-vitb16-ct3m
    env/.venv/bin/python -m lungcancer.foundation.convert_meddinov3 --out models/meddinov3-vitb16-ct3m \\
        --check <clone>/nnUNet/nnunetv2/training/nnUNetTrainer/dinov3/dinov3   # vs the authors' code
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
HF_REPO = "ricklisz123/MedDINOv3-ViTB-16-CT-3M"
HF_REVISION = "20d233b0ce1b1f93c46550787cf4b409a6f4a95e"
CT_MEAN, CT_STD, CT_CLIP = 65.1084213256836, 178.01663208007812, (-1000.0, 1000.0)
CONFIG = dict(patch_size=16, hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
              num_attention_heads=12, num_register_tokens=4, layerscale_value=1e-5,
              query_bias=False, key_bias=False, value_bias=False, proj_bias=True, mlp_bias=True,
              layer_norm_eps=1e-6, rope_theta=100.0, use_gated_mlp=False,
              pos_embed_shift=None, pos_embed_jitter=None, pos_embed_rescale=None)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "models" / "meddinov3-vitb16-ct3m-raw" / "model.pth"))
    ap.add_argument("--out", default=str(ROOT / "models" / "meddinov3-vitb16-ct3m"))
    ap.add_argument("--check", default="", help="path of the authors' dinov3 package: compare outputs")
    return ap.parse_args()


def convert(sd: dict) -> dict:
    sd = {k.replace("backbone.", "", 1): v for k, v in sd.items()
          if "ibot" not in k and "dino_head" not in k}
    periods = sd.pop("rope_embed.periods").float()
    want = CONFIG["rope_theta"] ** (torch.arange(16, dtype=torch.float32) / 16)
    if not torch.allclose(periods, want, rtol=1e-2):     # stored in bf16
        raise SystemExit(f"RoPE periods differ from base 100: {periods}")
    D = CONFIG["hidden_size"]
    out = {"embeddings.cls_token": sd.pop("cls_token"),
           "embeddings.register_tokens": sd.pop("storage_tokens"),
           "embeddings.mask_token": sd.pop("mask_token").view(1, 1, D),
           "embeddings.patch_embeddings.weight": sd.pop("patch_embed.proj.weight"),
           "embeddings.patch_embeddings.bias": sd.pop("patch_embed.proj.bias"),
           "norm.weight": sd.pop("norm.weight"), "norm.bias": sd.pop("norm.bias")}
    simple = {"norm1": "norm1", "norm2": "norm2", "attn.proj": "attention.o_proj",
              "mlp.fc1": "mlp.up_proj", "mlp.fc2": "mlp.down_proj"}
    for i in range(CONFIG["num_hidden_layers"]):
        b, h = f"blocks.{i}.", f"layer.{i}."
        q, k, v = sd.pop(b + "attn.qkv.weight").split(D, dim=0)
        out[h + "attention.q_proj.weight"] = q
        out[h + "attention.k_proj.weight"] = k
        out[h + "attention.v_proj.weight"] = v
        out[h + "layer_scale1.lambda1"] = sd.pop(b + "ls1.gamma")
        out[h + "layer_scale2.lambda1"] = sd.pop(b + "ls2.gamma")
        for src, dst in simple.items():
            for p in ("weight", "bias"):
                out[h + dst + "." + p] = sd.pop(b + src + "." + p)
    if sd:
        raise SystemExit(f"unmapped checkpoint keys: {sorted(sd)}")
    return {k: t.contiguous().float() for k, t in out.items()}


def ct_normalise(hu: torch.Tensor) -> torch.Tensor:
    """(..., H, W) HU -> (..., 3, H, W), MedDINOv3's intensity normalisation."""
    x = (hu.clamp(*CT_CLIP) - CT_MEAN) / (CT_STD + 1e-8)
    return x.unsqueeze(-3).expand(*x.shape[:-2], 3, *x.shape[-2:])


def load_reference(pkg: Path, ckpt: dict, rope_dtype: str):
    """The authors' vit_base, loaded as in their README. Their code is Python >= 3.10
    (PEP 604 annotations); a scratch copy gets `from __future__ import annotations`."""
    tmp = Path(tempfile.mkdtemp(prefix="meddinov3_ref_"))
    shutil.copytree(pkg, tmp / "dinov3")
    for f in (tmp / "dinov3").rglob("*.py"):
        s = f.read_text()
        if "from __future__ import annotations" not in s:
            lines = s.split("\n")
            i = next((j for j, l in enumerate(lines) if l.strip() and not l.startswith("#")), 0)
            f.write_text("\n".join(lines[:i] + ["from __future__ import annotations"] + lines[i:]))
    sys.path.insert(0, str(tmp))
    from dinov3.models.vision_transformer import vit_base
    m = vit_base(drop_path_rate=0.0, layerscale_init=1.0e-05, n_storage_tokens=4, qkv_bias=False,
                 mask_k_bias=True, pos_embed_rope_dtype=rope_dtype)
    sd = {k.replace("backbone.", ""): v for k, v in ckpt.items() if "ibot" not in k and "dino_head" not in k}
    m.load_state_dict(sd, strict=True)
    if rope_dtype == "fp32":     # the buffer is stored in bf16; recompute it exactly
        m.rope_embed._init_weights()
    return m.eval()


@torch.no_grad()
def check(a, ckpt: dict, model) -> dict:
    from lungcancer.nlst import CACHE_NPY  # noqa: F401  (only to fail early if src/ is not on the path)
    import numpy as np
    g = torch.Generator().manual_seed(0)
    hu = torch.rand(2, 256, 256, generator=g) * 1600 - 1000          # random HU images
    imgs = {"random_256": ct_normalise(hu)}
    # one real NLST slice (S2 cache row 0, mid-lung axial slice, 2.5 mm -> 448 px upsampled)
    vol = torch.from_numpy(np.load(CACHE_NPY, mmap_mode="r")[0].copy()).float()   # (X, Y, Z) uint8
    sl = vol[:, :, vol.shape[2] // 2].T.flip(0, 1)                   # rows A->P, cols R->L
    from lungcancer.nlst import HU_HI, HU_LO
    sl_hu = torch.where(sl == 0, torch.full_like(sl, -1000.0), HU_LO + (sl - 1) / 254 * (HU_HI - HU_LO))
    sl_hu = torch.nn.functional.interpolate(sl_hu[None, None], size=(448, 512), mode="bilinear")[0, 0]
    imgs["nlst_slice_448x512"] = ct_normalise(sl_hu)[None]
    res = {}
    for rope in ("fp32", "bf16"):
        ref = load_reference(Path(a.check), ckpt, rope)
        for name, x in imgs.items():
            r = ref.forward_features(x)
            r_tok = torch.cat([r["x_norm_clstoken"][:, None], r["x_storage_tokens"], r["x_norm_patchtokens"]], 1)
            h = model(pixel_values=x).last_hidden_state
            d = (h - r_tok).abs()
            cos = torch.nn.functional.cosine_similarity(h, r_tok, dim=-1)
            res[f"{name}/ref_rope_{rope}"] = dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                                                  ref_abs_mean=float(r_tok.abs().mean()),
                                                  min_token_cos=float(cos.min()), mean_token_cos=float(cos.mean()))
            print(f"{name:20s} vs reference (RoPE {rope}): max |diff| {d.max():.2e}, mean {d.mean():.2e} "
                  f"(|ref| {r_tok.abs().mean():.3f}); token cos min {cos.min():.6f} mean {cos.mean():.6f}",
                  flush=True)
    return res


def main() -> None:
    a = parse_args()
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    src, out = Path(a.src), Path(a.out)
    ckpt = torch.load(src, map_location="cpu", weights_only=True)["teacher"]
    if out.exists() and (out / "model.safetensors").exists():
        model = DINOv3ViTModel.from_pretrained(out).eval()
        print(f"loaded existing {out}")
    else:
        model = DINOv3ViTModel(DINOv3ViTConfig(**CONFIG))
        missing, unexpected = model.load_state_dict(convert(dict(ckpt)), strict=True)
        model.eval()
        out.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(out)
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        (out / "conversion.json").write_text(json.dumps(dict(
            source=f"https://huggingface.co/{HF_REPO}", revision=HF_REVISION, source_file=str(src),
            source_sha256=sha, license="apache-2.0", paper="arXiv:2509.02379",
            converter="lungcancer/foundation/convert_meddinov3.py", config=CONFIG,
            preprocessing=dict(hu_clip=CT_CLIP, mean=CT_MEAN, std=CT_STD, channels="grey x3")), indent=2))
        print(f"wrote {out} ({sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters)")
    if a.check:
        res = check(a, ckpt, model)
        (out / "conversion_check.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
