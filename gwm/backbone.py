"""Frozen V-JEPA 2.1 encoder used as a dense image / video feature extractor.

Follows the V-JEPA 2.1 definition (Mur-Labadia et al., arXiv:2603.14482):

* images go through the 2-D 16x16 patch embedding plus the image modality token, so a single
  image is passed as ``[B,3,1,H,W]``; clips ``[B,3,T,H,W]`` (``T`` even) go through the 16x16x2
  tubelet embedding plus the video modality token;
* the final-layer features after the last LayerNorm are used, with RoPE interpolated to the
  input resolution, so any multiple of 16 can be fed at run time.

The encoder is frozen in every stage of GWM; its weights come from the official release.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

VJEPA_REPO = Path(__file__).resolve().parents[1] / "third_party" / "vjepa2"


@dataclass(frozen=True)
class BackboneSpec:
    architecture: str
    embed_dim: int
    checkpoint_key: str
    checkpoint_filename: str


VJEPA21_SPECS = {
    "vitb": BackboneSpec("vit_base", 768, "ema_encoder", "vjepa2_1_vitb_dist_vitG_384.pt"),
    "vitl": BackboneSpec("vit_large", 1024, "ema_encoder", "vjepa2_1_vitl_dist_vitG_384.pt"),
    "vitg": BackboneSpec("vit_giant_xformers", 1408, "target_encoder", "vjepa2_1_vitg_384.pt"),
}


def _clean_keys(state_dict):
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()}


class VJEPADenseBackbone(nn.Module):
    """``[B,3,H,W]`` image -> ``[B,C,H/16,W/16]``;  ``[B,3,T,H,W]`` clip -> ``[B,T/2,C,H/16,W/16]``."""

    def __init__(self, encoder: nn.Module, patch_size: int = 16, tubelet_size: int = 2,
                 amp_dtype: torch.dtype | None = torch.bfloat16) -> None:
        super().__init__()
        self.encoder = encoder
        self.embed_dim = int(encoder.embed_dim)
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.amp_dtype = amp_dtype
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def get_dimension(self) -> int:
        return self.embed_dim

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:                                   # image -> [B,3,1,H,W]: image tokenizer path
            batch, _, height, width = x.shape
            frames, clip = 1, x.unsqueeze(2)
        elif x.ndim == 5:                                 # clip: video tokenizer path (tubelet 2)
            batch, _, frames_in, height, width = x.shape
            if frames_in != 1 and frames_in % self.tubelet_size:
                raise ValueError(f"clip length {frames_in} must be 1 or a multiple of tubelet {self.tubelet_size}")
            frames, clip = max(1, frames_in // self.tubelet_size), x
        else:
            raise ValueError(f"expected 4-D image or 5-D clip, got shape {tuple(x.shape)}")
        use_amp = self.amp_dtype is not None and clip.is_cuda
        with torch.autocast("cuda", dtype=self.amp_dtype or torch.float32, enabled=use_amp):
            tokens = self.encoder(clip)                   # [B, T'*h*w, C]
        h, w = height // self.patch_size, width // self.patch_size
        if tokens.shape[1] != frames * h * w:
            raise RuntimeError(f"backbone returned {tokens.shape[1]} tokens, expected {frames * h * w} for input {tuple(x.shape)}")
        feat = tokens.float().view(batch, frames, h, w, self.embed_dim).permute(0, 1, 4, 2, 3)  # [B,T',C,h,w]
        return feat[:, 0] if x.ndim == 4 else feat


def build_vjepa21_backbone(name: str, checkpoint: str | Path, image_size: int = 512, amp: str | None = "bf16") -> VJEPADenseBackbone:
    """Build a V-JEPA 2.1 encoder (``vitb`` / ``vitl`` / ``vitg``) and strictly load its official weights."""
    if name not in VJEPA21_SPECS:
        raise ValueError(f"unknown V-JEPA 2.1 encoder {name!r}; choose one of {tuple(VJEPA21_SPECS)}")
    spec = VJEPA21_SPECS[name]
    repo = str(VJEPA_REPO)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from app.vjepa_2_1.models import vision_transformer  # noqa: E402 (vendored)

    encoder = getattr(vision_transformer, spec.architecture)(
        patch_size=16, img_size=(image_size, image_size), num_frames=64, tubelet_size=2, use_sdpa=True,
        use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True,
        img_temporal_dim_size=1,      # enables the 2-D image tokenizer + image modality token
        interpolate_rope=True)
    raw = torch.load(os.fspath(checkpoint), map_location="cpu", weights_only=False)
    if spec.checkpoint_key not in raw:
        raise KeyError(f"{checkpoint} has no {spec.checkpoint_key!r}; is it the V-JEPA 2.1 {name} checkpoint ({spec.checkpoint_filename})?")
    encoder.load_state_dict(_clean_keys(raw[spec.checkpoint_key]), strict=True)
    del raw
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get((amp or "").lower())
    backbone = VJEPADenseBackbone(encoder, amp_dtype=dtype)
    if backbone.embed_dim != spec.embed_dim:
        raise RuntimeError(f"V-JEPA 2.1 {name} feature dimension {backbone.embed_dim} != {spec.embed_dim}")
    return backbone


class DummyDenseBackbone(nn.Module):
    """CPU stand-in with the same interface, for tests without the encoder weights."""

    def __init__(self, embed_dim: int = 1024, patch_size: int = 16) -> None:
        super().__init__()
        self.embed_dim, self.patch_size, self.tubelet_size = embed_dim, patch_size, 2
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.requires_grad_(False)

    def get_dimension(self) -> int:
        return self.embed_dim

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            b, _, t, h, w = x.shape
            flat = F.gelu(self.proj(x.transpose(1, 2).reshape(b * t, 3, h, w)))
            feat = flat.view(b, t, *flat.shape[1:])
            return feat if t == 1 else feat[:, ::2]
        return F.gelu(self.proj(x))
