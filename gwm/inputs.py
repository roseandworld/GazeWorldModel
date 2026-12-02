"""Model inputs from frames and head boxes.

A window is 16 observed frames at 8 fps (2 s) of one person. Each frame is resized to 512 x 512, the
person's head is cut from the frame with its box and resized to 256 x 256, and both are normalised with
ImageNet statistics. Boxes are given in pixels (xyxy) and returned normalised to [0, 1].
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_frame(path: str, max_decode_side: int = 960) -> Tuple[Image.Image, float]:
    """-> (RGB image, scale applied to pixel annotations). Large JPEGs are decoded at reduced size (PIL draft)."""
    img = Image.open(path)
    scale = 1.0
    if max_decode_side > 0 and max(img.size) > max_decode_side:
        w0, h0 = img.size
        f = max(img.size) / max_decode_side
        img.draft("RGB", (int(w0 / f), int(h0 / f)))
        scale = img.size[0] / w0
    return img.convert("RGB"), scale


def _tensor(img: Image.Image, size: int) -> torch.Tensor:
    img = img.resize((size, size), resample=Image.Resampling.BILINEAR)
    return TF.normalize(TF.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD)


def prepare_window(frames: Sequence[Union[str, Image.Image]], boxes: Sequence[Sequence[float]], scene_size: int = 512,
                   head_size: int = 256, min_head_px: int = 2, max_decode_side: int = 960):
    """Frames (paths or PIL images) and per-frame pixel head boxes -> ``images [3,T,S,S]``, ``head_images [3,T,h,h]``,
    ``bboxes [T,4]`` (normalised), the scale applied to pixel coordinates and the decoded frame size (W, H)."""
    if len(frames) != len(boxes):
        raise ValueError(f"{len(frames)} frames but {len(boxes)} boxes")
    images: List[torch.Tensor] = []
    heads: List[torch.Tensor] = []
    norm: List[List[float]] = []
    scale, size = 1.0, (0, 0)
    for k, (frame, box) in enumerate(zip(frames, boxes)):
        if isinstance(frame, Image.Image):
            img, s = frame.convert("RGB"), 1.0
        else:
            img, s = load_frame(str(frame), max_decode_side)
        if k == 0:
            scale, size = s, img.size
        w, h = img.size
        b = np.asarray(box, dtype=np.float64) * s
        x0, y0 = int(max(0, min(round(b[0]), w))), int(max(0, min(round(b[1]), h)))
        x1, y1 = int(max(0, min(round(b[2]), w))), int(max(0, min(round(b[3]), h)))
        ok = (x1 - x0) >= min_head_px and (y1 - y0) >= min_head_px
        heads.append(_tensor(img.crop((x0, y0, x1, y1)), head_size) if ok else torch.zeros(3, head_size, head_size))
        images.append(_tensor(img, scene_size))
        norm.append([min(max(v, 0.0), 1.0) for v in (b[0] / w, b[1] / h, b[2] / w, b[3] / h)])
    return (torch.stack(images, dim=1), torch.stack(heads, dim=1), torch.tensor(norm, dtype=torch.float32), scale, size)


def heatmap_to_point(heatmap: torch.Tensor) -> Tuple[float, float]:
    """``[H,W]`` heatmap -> normalised (x, y) of its arg-max (Gaze-LLE convention, index / size)."""
    h, w = heatmap.shape[-2:]
    idx = int(torch.argmax(heatmap))
    return (idx % w) / float(w), (idx // w) / float(h)


def tubelets_to_frames(x: torch.Tensor, num_frames: Optional[int] = None) -> torch.Tensor:
    """``[B,T',...]`` per-tubelet tensor -> ``[B,T,...]`` per frame (each tubelet covers two frames)."""
    num_frames = num_frames or 2 * x.shape[1]
    return x.repeat_interleave(num_frames // x.shape[1], dim=1)
