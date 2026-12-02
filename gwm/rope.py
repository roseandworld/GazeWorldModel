"""RoPE attention blocks: axial 2-D (SIM) and (t, y, x) 3-D (temporal trunk, world predictor).

Compact re-implementation of ``page/rope_self_attention.py`` and
``page/rope_cross_attention.py`` from PaGE (Ye et al., 2026; MIT licence,
https://github.com/OctopusWen/PaGE), kept behaviour-compatible:

* patch tokens carry (y, x) coordinates on the **scene** patch grid;
* ``num_front_tokens`` leading tokens (registers / in-out) are not rotated;
* a *local* stream (the head crop) is placed inside the scene grid through a
  per-sample rectangle ``(y0, x0, y1, x1)`` in scene-grid units, so that
  cross-attention between the two streams is geometry aware -- this is how PaGE
  injects the head position instead of Gazelle's binary head map.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, LayerNorm
from timm.layers.mlp import SwiGLU

GridSize = Tuple[int, int]


# ------------------------------------------------------------------ coordinates
def native_grid_coords(grid: GridSize, batch: int, device, dtype=torch.float32) -> torch.Tensor:
    """``[B, H*W, 2]`` integer (y, x) coordinates of a full grid."""
    gh, gw = grid
    yy, xx = torch.meshgrid(torch.arange(gh, device=device, dtype=dtype),
                            torch.arange(gw, device=device, dtype=dtype), indexing="ij")
    coords = torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=-1)
    return coords[None].expand(batch, -1, -1)


def rect_grid_coords(grid: GridSize, rect: torch.Tensor) -> torch.Tensor:
    """Local ``grid`` laid out inside per-sample ``rect`` ``[B,4]=(y0,x0,y1,x1)`` -> ``[B,H*W,2]``.

    Patch-centre mapping: ``y_i = y0 + (i + 0.5) * (y1 - y0) / H - 0.5`` so that a local grid whose
    size equals the rectangle reproduces integer global coordinates exactly.
    """
    gh, gw = grid
    rect = rect.float()
    y0, x0, y1, x1 = rect.unbind(dim=-1)
    iy = torch.arange(gh, device=rect.device, dtype=rect.dtype) + 0.5
    ix = torch.arange(gw, device=rect.device, dtype=rect.dtype) + 0.5
    ys = y0[:, None] + iy[None] * ((y1 - y0) / gh)[:, None] - 0.5
    xs = x0[:, None] + ix[None] * ((x1 - x0) / gw)[:, None] - 0.5
    b = rect.shape[0]
    yy = ys[:, :, None].expand(b, gh, gw)
    xx = xs[:, None, :].expand(b, gh, gw)
    return torch.stack((yy.reshape(b, -1), xx.reshape(b, -1)), dim=-1)


class Axial2dRoPE(nn.Module):
    """Rotates the first ``dim`` channels of each head: half by y, half by x."""

    def __init__(self, dim: int, base: float = 100.0) -> None:
        super().__init__()
        if dim <= 0 or dim % 4:
            raise ValueError(f"rope dim must be a positive multiple of 4, got {dim}")
        self.dim = dim
        self.axis_dim = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, self.axis_dim, 2, dtype=torch.float32) / self.axis_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x.reshape(*x.shape[:-1], -1, 2)
        even, odd = x.unbind(dim=-1)
        cos, sin = cos[:, None], sin[:, None]                       # [B,1,N,d/2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def apply(self, x: torch.Tensor, coords: torch.Tensor, num_front: int) -> torch.Tensor:
        """x ``[B,heads,N,head_dim]``; coords ``[B,N-num_front,2]``."""
        front, patch = x[:, :, :num_front], x[:, :, num_front:]
        if coords.shape[1] != patch.shape[2]:
            raise ValueError(f"coords {tuple(coords.shape)} do not match {patch.shape[2]} patch tokens")
        freqs_y = coords[..., 0].float()[..., None] * self.inv_freq          # [B,N,d/4]
        freqs_x = coords[..., 1].float()[..., None] * self.inv_freq
        rope, rest = patch[..., : self.dim], patch[..., self.dim:]
        ry, rx = rope.split(self.axis_dim, dim=-1)
        ry = self._rotate(ry, freqs_y.cos().to(x.dtype), freqs_y.sin().to(x.dtype))
        rx = self._rotate(rx, freqs_x.cos().to(x.dtype), freqs_x.sin().to(x.dtype))
        patch = torch.cat((ry, rx, rest), dim=-1)
        return torch.cat((front, patch), dim=2) if num_front else patch


# ----------------------------------------------------------------- attention
class RoPESelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_front_tokens: int, rope_base: float = 100.0,
                 qkv_bias: bool = False, attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_front = num_front_tokens
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.rope = Axial2dRoPE(self.head_dim, rope_base)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.rope.apply(q, coords, self.num_front)
        k = self.rope.apply(k, coords, self.num_front)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class RoPECrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, q_front: int, kv_front: int, rope_base: float = 100.0,
                 qkv_bias: bool = False, attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_front, self.kv_front = q_front, kv_front
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.rope = Axial2dRoPE(self.head_dim, rope_base)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, q_coords: torch.Tensor, kv_coords: torch.Tensor) -> torch.Tensor:
        b, nq, c = x_q.shape
        nk = x_kv.shape[1]
        q = self.q(x_q).reshape(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x_kv).reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x_kv).reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.rope.apply(q, q_coords, self.q_front)
        k = self.rope.apply(k, kv_coords, self.kv_front)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x.transpose(1, 2).reshape(b, nq, c)
        return self.proj_drop(self.proj(x))


# -------------------------------------------------------------------- blocks
class RoPEBlock(nn.Module):
    """Pre-norm ViT block: RoPE self-attention + (Swi)GLU MLP (PaGE default ``geglu`` = SwiGLU+GELU)."""

    def __init__(self, dim: int, num_heads: int, num_front_tokens: int, mlp_ratio: float = 4.0,
                 drop_path: float = 0.0, rope_base: float = 100.0, act_layer=nn.GELU) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = RoPESelfAttention(dim, num_heads, num_front_tokens, rope_base)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = LayerNorm(dim)
        self.mlp = SwiGLU(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x), coords))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class RoPECrossBlock(nn.Module):
    """Cross-attention-only block (no MLP); only the query stream is updated."""

    def __init__(self, dim: int, num_heads: int, q_front: int, kv_front: int,
                 drop_path: float = 0.0, rope_base: float = 100.0) -> None:
        super().__init__()
        self.norm_q = LayerNorm(dim)
        self.norm_kv = LayerNorm(dim)
        self.attn = RoPECrossAttention(dim, num_heads, q_front, kv_front, rope_base)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, q_coords: torch.Tensor, kv_coords: torch.Tensor) -> torch.Tensor:
        return x_q + self.drop_path(self.attn(self.norm_q(x_q), self.norm_kv(x_kv), q_coords, kv_coords))


# ============================================================ 3-D (t, y, x) RoPE
class Axial3dRoPE(nn.Module):
    """Axial RoPE over (t, y, x) for the video trunk: ``dims=(dt, dy, dx)`` channels per axis (each even,
    sum <= head_dim). Every token carries its own coordinates ``[B, L, 3]`` (front tokens use sentinel
    y = x = -1, so they still take part in the relative geometry along time)."""

    def __init__(self, dims: Tuple[int, int, int] = (8, 12, 12), base: float = 100.0) -> None:
        super().__init__()
        if any(d <= 0 or d % 2 for d in dims):
            raise ValueError(f"every axis dim must be a positive even number, got {dims}")
        self.dims = tuple(int(d) for d in dims)
        for i, d in enumerate(self.dims):
            self.register_buffer(f"inv_freq_{i}", 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d)), persistent=False)

    def apply(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """x ``[B,heads,L,head_dim]``, coords ``[B,L,3]`` (t, y, x)."""
        parts, offset = [], 0
        for i, d in enumerate(self.dims):
            inv = getattr(self, f"inv_freq_{i}")
            freqs = coords[..., i].float()[..., None] * inv                        # [B,L,d/2]
            parts.append(Axial2dRoPE._rotate(x[..., offset:offset + d], freqs.cos().to(x.dtype), freqs.sin().to(x.dtype)))
            offset += d
        parts.append(x[..., offset:])
        return torch.cat(parts, dim=-1)


class RoPE3DSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, rope_dims=(8, 12, 12), rope_base: float = 100.0,
                 qkv_bias: bool = False, proj_drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        if sum(rope_dims) > self.head_dim:
            raise ValueError(f"rope dims {rope_dims} exceed head_dim {self.head_dim}")
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.rope = Axial3dRoPE(rope_dims, rope_base)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, coords: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.rope.apply(q, coords), self.rope.apply(k, coords)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(b, n, c)))


class RoPE3DBlock(nn.Module):
    """Pre-norm block with (t, y, x) RoPE self-attention over all tokens of a clip + SwiGLU MLP.

    ``attn_mask`` (bool ``[L, L]`` or ``[B,1,L,L]``, True = may attend) enables block-causal variants."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0,
                 rope_dims=(8, 12, 12), rope_base: float = 100.0, act_layer=nn.GELU) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = RoPE3DSelfAttention(dim, num_heads, rope_dims, rope_base)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = LayerNorm(dim)
        self.mlp = SwiGLU(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, coords: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x), coords, attn_mask))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x
