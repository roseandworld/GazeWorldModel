"""Build GWM from a config and load its weights."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

import torch

from .backbone import DummyDenseBackbone, VJEPA21_SPECS, build_vjepa21_backbone
from .model import GazeWorldModel

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def load_config(config: Union[str, Path, dict]) -> dict:
    """A config dict, a path to a JSON config, or a model name (``gwm_vitb`` / ``gwm_vitl`` / ``gwm_vitg``)."""
    if isinstance(config, dict):
        return config
    path = Path(config)
    if not path.is_file():
        path = CONFIG_DIR / f"{config}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def build_gwm(config: Union[str, Path, dict], vjepa_checkpoint: Optional[Union[str, Path]] = None,
              checkpoint: Optional[Union[str, Path]] = None, device: Union[str, torch.device] = "cpu",
              dummy_backbone: bool = False) -> GazeWorldModel:
    """Build GWM; ``vjepa_checkpoint`` is the official V-JEPA 2.1 encoder file, ``checkpoint`` the GWM weights.
    ``dummy_backbone`` replaces the encoder with a random CPU stand-in (tests only)."""
    cfg = dict(load_config(config)["model"])
    encoder = cfg.pop("encoder")
    if dummy_backbone:
        backbone = DummyDenseBackbone(VJEPA21_SPECS[encoder].embed_dim)
    else:
        if vjepa_checkpoint is None:
            raise ValueError(f"vjepa_checkpoint is required (official file: {VJEPA21_SPECS[encoder].checkpoint_filename})")
        backbone = build_vjepa21_backbone(encoder, vjepa_checkpoint, image_size=cfg.get("scene_size", 512))
    model = GazeWorldModel(backbone, **cfg)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_gwm_weights(state.get("model", state))
    return model.to(device).eval()
