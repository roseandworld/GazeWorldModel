"""Subject conditioning: the scene-head interaction module (SIM) of PaGE (Ye et al., 2026; MIT).

    scene features [N,C,32,32] --1x1 conv--> 256-d tokens --+
                                                            |-> self-attn per stream -> 5 SIM layers
    head features  [N,C,16,16] --1x1 conv--> 256-d tokens --+

* each stream is prefixed with one in/out token (position 0) and four register tokens;
* the head box places the head-crop tokens in the scene: they get RoPE coordinates inside the box's
  rectangle on the scene patch grid, so cross-attention between the streams is geometry aware;
* a SIM layer is bidirectional scene<->head cross-attention followed by self-attention per stream.

SIM is trained in the image stage and frozen in the video stage.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .rope import RoPEBlock, RoPECrossBlock, native_grid_coords, rect_grid_coords


def head_rects_from_bboxes(bboxes: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    """Normalised xyxy boxes -> integer scene-grid rectangles ``(y0, x0, y1, x1)``, at least one cell wide."""
    boxes = bboxes.float().clamp(0.0, 1.0)
    x0 = torch.round(boxes[:, 0] * grid_w).clamp(0, grid_w - 1)
    y0 = torch.round(boxes[:, 1] * grid_h).clamp(0, grid_h - 1)
    x1 = torch.maximum(torch.round(boxes[:, 2] * grid_w), x0 + 1).clamp(max=grid_w)
    y1 = torch.maximum(torch.round(boxes[:, 3] * grid_h), y0 + 1).clamp(max=grid_h)
    return torch.stack([y0, x0, y1, x1], dim=1)


class SceneHeadInteraction(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_front: int, mlp_ratio: float, drop_path: float, rope_base: float) -> None:
        super().__init__()
        self.cross_scene = RoPECrossBlock(dim, num_heads, num_front, num_front, drop_path, rope_base)
        self.block_scene = RoPEBlock(dim, num_heads, num_front, mlp_ratio, drop_path, rope_base)
        self.cross_head = RoPECrossBlock(dim, num_heads, num_front, num_front, drop_path, rope_base)
        self.block_head = RoPEBlock(dim, num_heads, num_front, mlp_ratio, drop_path, rope_base)

    def forward(self, scene, head, scene_coords, head_coords):
        new_scene = self.cross_scene(scene, head, scene_coords, head_coords)
        new_head = self.cross_head(head, scene, head_coords, scene_coords)
        return self.block_scene(new_scene, scene_coords), self.block_head(new_head, head_coords)


class SubjectConditioning(nn.Module):
    def __init__(self, backbone_dim: int, scene_grid=(32, 32), head_grid=(16, 16), dim: int = 256, num_heads: int = 8,
                 mlp_ratio: float = 4.0, n_self_layers: int = 1, n_interaction_layers: int = 5, n_reg_tokens: int = 4,
                 feature_dropout: float = 0.1, drop_path: float = 0.1, rope_base: float = 100.0) -> None:
        super().__init__()
        self.dim, self.scene_grid, self.head_grid = dim, tuple(scene_grid), tuple(head_grid)
        self.n_front = n_reg_tokens + 1                                   # in/out token + registers
        self.feature_dropout = nn.Dropout2d(feature_dropout)
        self.scene_proj = nn.Conv2d(backbone_dim, dim, 1)
        self.head_proj = nn.Conv2d(backbone_dim, dim, 1)

        def tok(n):
            p = nn.Parameter(torch.zeros(1, n, dim))
            nn.init.trunc_normal_(p, std=0.02, a=-0.06, b=0.06)
            return p

        self.scene_registers, self.head_registers = tok(n_reg_tokens), tok(n_reg_tokens)
        self.scene_inout_token, self.head_inout_token = tok(1), tok(1)
        self.scene_self = nn.ModuleList(RoPEBlock(dim, num_heads, self.n_front, mlp_ratio, drop_path, rope_base)
                                        for _ in range(n_self_layers))
        self.head_self = nn.ModuleList(RoPEBlock(dim, num_heads, self.n_front, mlp_ratio, drop_path, rope_base)
                                       for _ in range(n_self_layers))
        self.interaction = nn.ModuleList(SceneHeadInteraction(dim, num_heads, self.n_front, mlp_ratio, drop_path, rope_base)
                                         for _ in range(n_interaction_layers))

    def _prefix(self, tokens: torch.Tensor, inout_token: torch.Tensor, registers: torch.Tensor) -> torch.Tensor:
        n = tokens.shape[0]
        return torch.cat((inout_token.expand(n, -1, -1), registers.expand(n, -1, -1), tokens), dim=1)

    def forward(self, scene_feat: torch.Tensor, head_feat: torch.Tensor, bboxes: torch.Tensor):
        """Raw encoder maps ``[N,C,h,w]`` and normalised head boxes ``[N,4]`` -> scene / head tokens
        ``[N, n_front + h*w, dim]`` with layout ``[in/out, registers..., patches...]``."""
        scene_map = self.scene_proj(self.feature_dropout(scene_feat))
        head_map = self.head_proj(self.feature_dropout(head_feat))
        if tuple(scene_map.shape[-2:]) != self.scene_grid or tuple(head_map.shape[-2:]) != self.head_grid:
            raise RuntimeError(f"feature grids {tuple(scene_map.shape[-2:])}/{tuple(head_map.shape[-2:])} "
                               f"do not match {self.scene_grid}/{self.head_grid}")
        n = scene_map.shape[0]
        rects = head_rects_from_bboxes(bboxes, *self.scene_grid).to(scene_map.device)
        scene = self._prefix(scene_map.flatten(2).transpose(1, 2), self.scene_inout_token, self.scene_registers)
        head = self._prefix(head_map.flatten(2).transpose(1, 2), self.head_inout_token, self.head_registers)
        scene_coords = native_grid_coords(self.scene_grid, n, scene.device)
        head_coords = rect_grid_coords(self.head_grid, rects)            # head tokens inside the box, in scene units
        for block in self.scene_self:
            scene = block(scene, scene_coords)
        for block in self.head_self:
            head = block(head, head_coords)
        for layer in self.interaction:
            scene, head = layer(scene, head, scene_coords, head_coords)
        return scene, head
