"""Gaze World Model (GWM).

    observed scene clip [B,3,16,512,512] --frozen V-JEPA 2.1--> [B,8,C,32,32] --+
    observed head clip  [B,3,16,256,256] --frozen V-JEPA 2.1--> [B,8,C,16,16] --+-> SIM per tubelet (frozen)
        -> scene tokens [B,8,N,D] (N = 5 prefix + 1024 patches), head tokens [B,8,261,D]

    observed clip: gaze-target estimation and shift detection
        -> temporal trunk (2 x RoPE-3D block) over the 8 observed positions
        -> gaze heatmap / in-out per tubelet; shift detection on 8 summary tokens -> 1 + 3 logits

    next second: gaze and shift forecasting (``forecaster``)
        -> + LN-linear projection of the raw encoder features at the patch positions
        -> 4 future query bundles = copy of the last observed bundle + learned future embedding
        -> temporal trunk (2 x RoPE-3D block, initialised from the observed trunk) over all 12 positions
        -> world predictor (2 x RoPE-3D block) over all 12 positions, same attention mask
        -> gaze heatmap / in-out: observed positions <- trunk, future positions <- world predictor
        -> shift forecasting on 8 observed + 4 future summary tokens -> 2 logits
        -> latent prediction: future world outputs -> future encoder features (training only)

In the forecaster, observed queries attend only to observed positions and future queries attend to every
position. Future frames are never encoded on the prediction path: they are only encoded to form the latent
target when ``future_images`` is given (training).
"""
from __future__ import annotations

import copy
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RoPE3DBlock
from .sim import SubjectConditioning

SHIFT_CLASSES = ("human2human", "human2other", "other2human")
N_WHERE_SCALARS = 7          # soft-argmax x, y, heatmap peak, in/out probability, dx, dy, |step|


class SummaryAggregator(nn.Module):
    """Per-tubelet summary tokens -> window logits: linear projection, learned class token and temporal
    embeddings, one transformer layer, linear classifier on the class token."""

    def __init__(self, dim: int, num_logits: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.1,
                 max_tubelets: int = 64, in_dim: Optional[int] = None) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim or dim, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.time_embed = nn.Parameter(torch.zeros(1, max_tubelets, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        self.layer = nn.TransformerEncoderLayer(dim, num_heads, int(dim * mlp_ratio), dropout=dropout, activation="gelu",
                                                batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, num_logits)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.proj(tokens)
        b, t, _ = x.shape
        x = torch.cat((self.cls.expand(b, -1, -1), x + self.time_embed[:, :t]), dim=1)
        return self.out(self.norm(self.layer(x)[:, 0]))


class ShiftHead(nn.Module):
    """Gaze-shift head on four-part tubelet summaries ``x = W_s [g; q; m; h] + b_s``:

    g  mean of the five scene prefix tokens
    q  scene patches pooled with heatmap-derived attention (what is being looked at)
    m  MLP embedding of the seven ``where`` scalars (where the gaze is and how far it moved)
    h  mean of the head-stream tokens (head pose); a learned placeholder at future positions

    ``detection``: 8 observed tubelets, 1 + 3 logits (no in-scope shift + three transition types).
    ``forecasting``: 8 observed + 4 future tubelets, 2 logits (in-scope shift in the future interval or not).
    """

    def __init__(self, dim: int, num_logits: int, future: bool, num_heads: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.where_mlp = nn.Sequential(nn.Linear(N_WHERE_SCALARS, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
        self.log_temperature = nn.Parameter(torch.zeros(()))            # softmax temperature of the heatmap attention
        self.no_pose = None
        if future:
            self.no_pose = nn.Parameter(torch.zeros(dim))
            nn.init.trunc_normal_(self.no_pose, std=0.02, a=-0.06, b=0.06)
        self.aggregator = SummaryAggregator(dim, num_logits, num_heads, mlp_ratio, dropout=0.1, in_dim=dim * 4)

    @staticmethod
    def where(hm_logits: torch.Tensor, inout_prob: Optional[torch.Tensor], prev_pos: Optional[torch.Tensor], scale: torch.Tensor):
        """``[B,T,H,W]`` heatmap logits -> ``[B,T,7]`` where-scalars and the last soft-argmax position ``[B,2]``."""
        hm = hm_logits.float()
        p = torch.softmax(hm.flatten(2) * scale, dim=-1).view_as(hm)
        hh, ww = hm.shape[-2:]
        xs = torch.linspace(0.5 / ww, 1 - 0.5 / ww, ww, device=hm.device, dtype=hm.dtype)
        ys = torch.linspace(0.5 / hh, 1 - 0.5 / hh, hh, device=hm.device, dtype=hm.dtype)
        x = (p.sum(dim=2) * xs).sum(dim=-1)
        y = (p.sum(dim=3) * ys).sum(dim=-1)
        peak = p.flatten(2).max(dim=-1).values
        io = inout_prob.float() if inout_prob is not None else torch.zeros_like(x)
        pos = torch.stack((x, y), dim=-1)
        prev = torch.cat((pos[:, :1] if prev_pos is None else prev_pos[:, None], pos[:, :-1]), dim=1)
        step = pos - prev
        return torch.stack((x, y, peak, io, step[..., 0], step[..., 1], step.norm(dim=-1)), dim=-1), pos[:, -1]

    @staticmethod
    def content(hm_logits: torch.Tensor, patches: torch.Tensor, grid, scale: torch.Tensor) -> torch.Tensor:
        """Patch tokens ``[B,T,P,D]`` pooled with the heatmap (average-pooled to the token grid) as attention."""
        b, t = hm_logits.shape[:2]
        g = F.adaptive_avg_pool2d(hm_logits.float().flatten(0, 1).unsqueeze(1), grid).view(b, t, -1)
        a = torch.softmax(g * scale, dim=-1).to(patches.dtype)
        return torch.einsum("btp,btpd->btd", a, patches)

    def summaries(self, scene, hm_logits, inout_prob, pose, n_front: int, grid, prev_pos=None):
        scale = torch.exp(self.log_temperature)
        where, last = self.where(hm_logits, inout_prob, prev_pos, scale)
        tokens = torch.cat((scene[:, :, :n_front].mean(dim=2), self.content(hm_logits, scene[:, :, n_front:], grid, scale),
                            self.where_mlp(where.to(scene.dtype)), pose.to(scene.dtype)), dim=-1)
        return tokens, last

    def forward(self, obs: dict, fut: Optional[dict], n_front: int, grid) -> torch.Tensor:
        tokens, last = self.summaries(obs["scene"], obs["heatmap_logits"], obs["inout"], obs["head"].mean(dim=2), n_front, grid)
        if fut is not None:
            b, t_fut = fut["scene"].shape[:2]
            pose = self.no_pose.expand(b, t_fut, -1)
            fut_tokens, _ = self.summaries(fut["scene"], fut["heatmap_logits"], fut["inout"], pose, n_front, grid, prev_pos=last)
            tokens = torch.cat((tokens, fut_tokens), dim=1)
        return self.aggregator(tokens).float()


class GazeHeads(nn.Module):
    """Gaze heatmap (transposed conv + 1x1 conv to 64 x 64 logits) and in/out (MLP on the scene and head in/out tokens)."""

    def __init__(self, dim: int, scene_grid, n_front: int, heatmap_size: int = 64) -> None:
        super().__init__()
        self.dim, self.scene_grid, self.n_front, self.heatmap_size = dim, tuple(scene_grid), n_front, (heatmap_size, heatmap_size)
        self.heatmap_head = nn.Sequential(nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),
                                          nn.Conv2d(dim, 1, kernel_size=1, bias=False))
        self.inout_head = nn.Sequential(nn.Linear(dim * 2, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, scene: torch.Tensor, head_front: torch.Tensor):
        """Scene tokens ``[N, n_tok, D]`` and head in/out tokens ``[N, D]`` -> heatmap logits ``[N,64,64]``, in/out logits ``[N]``."""
        gh, gw = self.scene_grid
        io = self.inout_head(torch.cat((scene[:, 0], head_front), dim=1)).squeeze(-1).float()
        fmap = scene[:, self.n_front:].transpose(1, 2).reshape(scene.shape[0], self.dim, gh, gw)
        logits = self.heatmap_head(fmap).float()
        if tuple(logits.shape[-2:]) != self.heatmap_size:
            logits = F.interpolate(logits, size=self.heatmap_size, mode="bilinear", align_corners=False)
        return logits.squeeze(1), io


def trunk_blocks(depth: int, dim: int, num_heads: int, mlp_ratio: float, drop_path: float, rope_dims, rope_base: float):
    blocks = nn.ModuleList(RoPE3DBlock(dim, num_heads, mlp_ratio, drop_path, rope_dims, rope_base) for _ in range(depth))
    for blk in blocks:                                   # zero residual branches: every block starts as the identity
        nn.init.zeros_(blk.attn.proj.weight); nn.init.zeros_(blk.attn.proj.bias)
        nn.init.zeros_(blk.mlp.fc2.weight); nn.init.zeros_(blk.mlp.fc2.bias)
    return blocks


class Forecaster(nn.Module):
    """Observed positions plus 4 future query positions through a temporal trunk and the world predictor."""

    def __init__(self, observed_trunk: nn.ModuleList, observed_gaze: GazeHeads, backbone_dim: int, dim: int, num_heads: int,
                 mlp_ratio: float, world_depth: int, drop_path: float, rope_dims, rope_base: float) -> None:
        super().__init__()
        self.trunk = copy.deepcopy(observed_trunk)                       # warm start from the observed trunk and heads
        self.gaze = copy.deepcopy(observed_gaze)
        self.enc_proj = nn.Sequential(nn.LayerNorm(backbone_dim), nn.Linear(backbone_dim, dim))
        self.future_embed = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.world = trunk_blocks(world_depth, dim, num_heads, mlp_ratio, drop_path, rope_dims, rope_base)
        self.world_norm = nn.LayerNorm(dim)
        self.latent_head = nn.Linear(dim, backbone_dim)
        self.shift_head = ShiftHead(dim, 2, future=True, num_heads=num_heads, mlp_ratio=mlp_ratio)
        for lin in (self.enc_proj[-1], self.latent_head):               # zero additions: the forecast starts as persistence
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)


class GazeWorldModel(nn.Module):
    def __init__(self, backbone: nn.Module, scene_size: int = 512, head_size: int = 256, dim: int = 256, num_heads: int = 8,
                 mlp_ratio: float = 4.0, n_interaction_layers: int = 5, n_reg_tokens: int = 4, trunk_depth: int = 2,
                 world_depth: int = 2, rope_dims: Sequence[int] = (8, 12, 12), rope_base: float = 100.0,
                 drop_path: float = 0.1, heatmap_size: int = 64, num_obs_frames: int = 16, num_future_frames: int = 8,
                 shift_classes: Sequence[str] = SHIFT_CLASSES) -> None:
        super().__init__()
        self.backbone = backbone
        patch = int(getattr(backbone, "patch_size", 16))
        self.tubelet_size = int(getattr(backbone, "tubelet_size", 2))
        self.scene_grid = (scene_size // patch, scene_size // patch)
        self.head_grid = (head_size // patch, head_size // patch)
        self.dim, self.backbone_dim = dim, int(backbone.get_dimension())
        self.num_obs_frames, self.num_future_frames = int(num_obs_frames), int(num_future_frames)
        self.shift_classes = list(shift_classes)
        self.rope_dims = tuple(int(d) for d in rope_dims)

        # subject conditioning (image stage; frozen in the video stage)
        self.sim = SubjectConditioning(self.backbone_dim, self.scene_grid, self.head_grid, dim, num_heads, mlp_ratio,
                                       1, n_interaction_layers, n_reg_tokens, drop_path=drop_path, rope_base=rope_base)
        self.n_front = self.sim.n_front
        # observed clip: temporal trunk, gaze heads, shift detection
        self.trunk = trunk_blocks(trunk_depth, dim, num_heads, mlp_ratio, drop_path, self.rope_dims, rope_base)
        self.gaze = GazeHeads(dim, self.scene_grid, self.n_front, heatmap_size)
        self.detect_head = ShiftHead(dim, 1 + len(self.shift_classes), future=False, num_heads=num_heads, mlp_ratio=mlp_ratio)
        # next second
        self.forecaster = Forecaster(self.trunk, self.gaze, self.backbone_dim, dim, num_heads, mlp_ratio, world_depth,
                                     drop_path, self.rope_dims, rope_base)
        self._mask_cache: dict = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    # ------------------------------------------------------------------ pieces
    def clip_coords(self, num_tubelets: int, batch: int, device) -> torch.Tensor:
        """``[B, T' * N, 3]`` (t, y, x) coordinates; prefix tokens get y = x = -1."""
        gh, gw = self.scene_grid
        yy, xx = torch.meshgrid(torch.arange(gh, device=device, dtype=torch.float32),
                                torch.arange(gw, device=device, dtype=torch.float32), indexing="ij")
        yx = torch.cat((torch.full((self.n_front, 2), -1.0, device=device),
                        torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=-1)), dim=0)
        t = torch.arange(num_tubelets, device=device, dtype=torch.float32).repeat_interleave(yx.shape[0])
        return torch.cat((t[:, None], yx.repeat(num_tubelets, 1)), dim=1)[None].expand(batch, -1, -1)

    def attention_mask(self, t_obs: int, t_fut: int, n_tok: int, device) -> torch.Tensor:
        """True = may attend: every query attends observed keys, only future queries attend future keys."""
        key = (t_obs, t_fut, n_tok, str(device))
        if key not in self._mask_cache:
            is_fut = torch.arange(t_obs + t_fut, device=device).repeat_interleave(n_tok) >= t_obs
            self._mask_cache = {key: is_fut[:, None] | ~is_fut[None, :]}
        return self._mask_cache[key]

    @torch.no_grad()
    def condition(self, images: torch.Tensor, head_images: torch.Tensor, bboxes: torch.Tensor):
        """Frozen encoder + SIM per tubelet -> raw scene features ``[B,T',C,h,w]``, scene ``[B,T',N,D]``, head tokens."""
        b, _, t_frames = images.shape[:3]
        scene_feat, head_feat = self.backbone(images).float(), self.backbone(head_images).float()
        t_tok = scene_feat.shape[1]
        tub_boxes = bboxes.view(b, t_tok, t_frames // t_tok, 4).mean(dim=2).reshape(b * t_tok, 4)
        scene, head = self.sim(scene_feat.flatten(0, 1), head_feat.flatten(0, 1), tub_boxes)
        return scene_feat, scene.view(b, t_tok, -1, self.dim), head.view(b, t_tok, -1, self.dim)

    def _gaze(self, heads: GazeHeads, g: torch.Tensor, head_front: torch.Tensor):
        b, t, n_tok = g.shape[:3]
        hm, io = heads(g.reshape(b * t, n_tok, self.dim), head_front.reshape(b * t, self.dim))
        return hm.view(b, t, *hm.shape[-2:]), io.view(b, t)

    # ------------------------------------------------------------------ forward
    def observe(self, scene: torch.Tensor, head: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Observed clip: gaze per tubelet and shift detection."""
        b, t_obs, n_tok = scene.shape[:3]
        h = scene.reshape(b, t_obs * n_tok, self.dim)
        coords = self.clip_coords(t_obs, b, h.device)
        for blk in self.trunk:
            h = blk(h, coords, None)
        g = h.view(b, t_obs, n_tok, self.dim)
        hm, io = self._gaze(self.gaze, g, head[:, :, 0])
        obs = {"scene": g, "head": head, "heatmap_logits": hm, "inout": torch.sigmoid(io)}
        return {"heatmap_logits": hm, "inout_logits": io,
                "detect_logits": self.detect_head(obs, None, self.n_front, self.scene_grid)}

    def forecast(self, z: torch.Tensor, scene: torch.Tensor, head: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Next second: future gaze per tubelet, shift forecasting and the latent prediction."""
        f = self.forecaster
        t_fut = self.num_future_frames // self.tubelet_size
        b, t_obs, n_tok = scene.shape[:3]
        add = f.enc_proj(z).to(scene.dtype)                                          # zero at the prefix positions
        x = scene + torch.cat((add.new_zeros(b, t_obs, self.n_front, self.dim), add), dim=2)
        x = torch.cat((x, x[:, -1:].expand(b, t_fut, n_tok, self.dim) + f.future_embed.to(x.dtype)), dim=1)
        t_all = t_obs + t_fut
        coords = self.clip_coords(t_all, b, x.device)
        mask = self.attention_mask(t_obs, t_fut, n_tok, x.device)
        h = x.reshape(b, t_all * n_tok, self.dim)
        for blk in f.trunk:
            h = blk(h, coords, mask)
        w = h
        for blk in f.world:
            w = blk(w, coords, mask)
        h, w = h.view(b, t_all, n_tok, self.dim), w.view(b, t_all, n_tok, self.dim)
        g = torch.cat((h[:, :t_obs], w[:, t_obs:]), dim=1)                          # observed <- trunk, future <- world
        head_front = head[:, :, 0]                                                   # future positions reuse the last one
        head_front = torch.cat((head_front, head_front[:, -1:].expand(b, t_fut, self.dim)), dim=1)
        hm, io = self._gaze(f.gaze, g, head_front)
        obs = {"scene": g[:, :t_obs], "head": head, "heatmap_logits": hm[:, :t_obs], "inout": torch.sigmoid(io[:, :t_obs])}
        fut = {"scene": g[:, t_obs:], "heatmap_logits": hm[:, t_obs:], "inout": torch.sigmoid(io[:, t_obs:])}
        obs_mean = F.layer_norm(z.mean(dim=1, keepdim=True), (z.shape[-1],))
        return {"future_heatmap_logits": hm[:, t_obs:], "future_inout_logits": io[:, t_obs:],
                "forecast_logits": f.shift_head(obs, fut, self.n_front, self.scene_grid),
                "latent_pred": f.latent_head(f.world_norm(w[:, t_obs:, self.n_front:])).float() + obs_mean}

    def forward(self, images: torch.Tensor, head_images: torch.Tensor, bboxes: torch.Tensor,
                future_images: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        images:        ``[B,3,16,S,S]`` observed scene clip, ImageNet-normalised (8 fps)
        head_images:   ``[B,3,16,h,h]`` head crops of the specified person
        bboxes:        ``[B,16,4]``     normalised xyxy head boxes
        future_images: ``[B,3,8,S,S]``  optional, only to form the latent-prediction target (training)

        Returns per-tubelet logits (each tubelet covers two frames): ``heatmap_logits`` / ``inout_logits`` for the
        observed clip ``[B,8,...]``, ``future_heatmap_logits`` / ``future_inout_logits`` ``[B,4,...]``, window-level
        ``detect_logits`` ``[B,1+3]`` and ``forecast_logits`` ``[B,2]``, and ``latent_pred`` ``[B,4,P,C]``.
        """
        if images.shape[2] != self.num_obs_frames:
            raise ValueError(f"expected {self.num_obs_frames} observed frames, got {images.shape[2]}")
        z, scene, head = self.condition(images, head_images, bboxes)
        z = z.flatten(3).transpose(2, 3)                                             # [B,To,P,C] raw encoder features
        out = {**self.observe(scene, head), **self.forecast(z, scene, head)}
        if future_images is not None:
            with torch.no_grad():
                zf = self.backbone(future_images).float().flatten(3).transpose(2, 3)
            out["latent_target"] = F.layer_norm(zf, (zf.shape[-1],)).detach()
            out["latent_persistence"] = F.layer_norm(z[:, -1:], (z.shape[-1],))
        return out

    # ------------------------------------------------------------------ outputs
    @staticmethod
    def postprocess(out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Logits -> probabilities: heatmaps, in-frame probabilities, P(shift) and the most likely transition type."""
        det = torch.softmax(out["detect_logits"], dim=-1)
        return {
            "heatmap": torch.sigmoid(out["heatmap_logits"]), "inout": torch.sigmoid(out["inout_logits"]),
            "future_heatmap": torch.sigmoid(out["future_heatmap_logits"]),
            "future_inout": torch.sigmoid(out["future_inout_logits"]),
            "shift_prob": 1.0 - det[:, 0], "shift_type_probs": det[:, 1:],
            "future_shift_prob": torch.softmax(out["forecast_logits"], dim=-1)[:, 1],
        }

    # ------------------------------------------------------------------ weights
    def state_dict_without_backbone(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")}

    def load_gwm_weights(self, state: dict) -> None:
        """Strictly load every non-encoder tensor (the encoder weights come from the official V-JEPA 2.1 release)."""
        own = self.state_dict_without_backbone()
        missing, unexpected = sorted(set(own) - set(state)), sorted(set(state) - set(own))
        wrong = sorted(k for k in set(own) & set(state) if tuple(own[k].shape) != tuple(state[k].shape))
        if missing or unexpected or wrong:
            raise RuntimeError(f"GWM checkpoint does not match the model: {len(missing)} missing {missing[:3]}, "
                               f"{len(unexpected)} unexpected {unexpected[:3]}, {len(wrong)} wrong shape {wrong[:3]}")
        self.load_state_dict(state, strict=False)
