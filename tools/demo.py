#!/usr/bin/env python3
"""Run GWM on one 2 s window of a person and visualise where they look now and in the next second.

    python tools/demo.py --config gwm_vitl --checkpoint checkpoints/gwm_vitl.pth \
        --vjepa-checkpoint checkpoints/vjepa2_1_vitl_dist_vitG_384.pt \
        --frames path/to/frames --box 412 88 470 150 --out demo_out

``--frames``: a directory with the 16 observed frames sampled at 8 fps (sorted by name), or 16 file paths.
``--box``: the person's head box in pixels (x0 y0 x1 y1) for all frames, or ``--boxes boxes.json`` with one box per frame.
Writes ``prediction.json`` and ``prediction.jpg`` (last observed frame: observed gaze in green, forecast in red).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gwm import SHIFT_CLASSES, build_gwm, heatmap_to_point, load_config, prepare_window  # noqa: E402
from gwm.model import GazeWorldModel  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def list_frames(spec) -> list:
    if len(spec) == 1 and Path(spec[0]).is_dir():
        return sorted(str(p) for p in Path(spec[0]).iterdir() if p.suffix.lower() in IMAGE_EXT)
    return list(spec)


def draw(frame: Image.Image, box, observed, future, path: Path) -> None:
    img = frame.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    r = max(4, w // 160)
    d.rectangle(list(box), outline=(255, 210, 0), width=max(2, w // 400))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for pts, color in ((observed, (40, 200, 80)), (future, (230, 50, 50))):
        if pts:
            x, y = pts[-1][0] * w, pts[-1][1] * h
            d.line([(cx, cy), (x, y)], fill=color, width=max(2, w // 400))
        for x, y in pts:
            d.ellipse([x * w - r, y * h - r, x * w + r, y * h + r], outline=color, width=2)
    img.save(path, quality=92)


def main() -> None:
    p = argparse.ArgumentParser(description="GWM demo on one observed window")
    p.add_argument("--config", default="gwm_vitl")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vjepa-checkpoint", required=True)
    p.add_argument("--frames", nargs="+", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    g.add_argument("--boxes", type=Path, help="JSON list with one [x0, y0, x1, y1] pixel box per frame")
    p.add_argument("--out", type=Path, default=Path("demo_out"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    cfg = load_config(a.config)
    model = build_gwm(cfg, a.vjepa_checkpoint, a.checkpoint, a.device)
    frames = list_frames(a.frames)
    if len(frames) != model.num_obs_frames:
        raise SystemExit(f"need {model.num_obs_frames} observed frames at 8 fps, got {len(frames)}")
    boxes = json.loads(a.boxes.read_text()) if a.boxes else [a.box] * len(frames)
    images, heads, bboxes, scale, _ = prepare_window(frames, boxes, max_decode_side=0)
    with torch.no_grad():
        out = model(images[None].to(a.device), heads[None].to(a.device), bboxes[None].to(a.device))
    prob = GazeWorldModel.postprocess(out)

    observed = [heatmap_to_point(m) for m in prob["heatmap"][0].cpu()]          # one point per tubelet (2 frames)
    future = [heatmap_to_point(m) for m in prob["future_heatmap"][0].cpu()]
    result = {
        "observed_gaze": [{"t": f"{-2.0 + 0.25 * (k + 1):+.2f}s", "x": x, "y": y, "in_frame": float(io)}
                          for k, ((x, y), io) in enumerate(zip(observed, prob["inout"][0].tolist()))],
        "future_gaze": [{"t": f"+{0.25 * (k + 1):.2f}s", "x": x, "y": y, "in_frame": float(io)}
                        for k, ((x, y), io) in enumerate(zip(future, prob["future_inout"][0].tolist()))],
        "shift_detected_prob": float(prob["shift_prob"][0]),
        "shift_type_probs": dict(zip(SHIFT_CLASSES, map(float, prob["shift_type_probs"][0]))),
        "future_shift_prob": float(prob["future_shift_prob"][0]),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "prediction.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    draw(Image.open(frames[-1]), boxes[-1], observed, future, a.out / "prediction.jpg")
    print(json.dumps({k: result[k] for k in ("shift_detected_prob", "shift_type_probs", "future_shift_prob")}, indent=2))
    print(f"wrote {a.out / 'prediction.json'} and {a.out / 'prediction.jpg'}")


if __name__ == "__main__":
    main()
