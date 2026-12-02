#!/usr/bin/env python3
"""Evaluate GWM on a test-window index (VideoAttentionTarget / ChildPlay).

    python tools/eval.py --config gwm_vitl --checkpoint checkpoints/gwm_vitl.pth \
        --vjepa-checkpoint checkpoints/vjepa2_1_vitl_dist_vitG_384.pt \
        --index data/gwm_test_index.json --root videoattentiontarget=/data/vat --root childplay=/data/childplay \
        --out results/gwm_vitl.json

The index lists test windows sampled at 8 fps; see docs/EVALUATION.md for its format. Reported metrics:

* observed gaze (per dataset): AUC, L2, in/out AP, official VideoAttentionTarget / ChildPlay protocol
* future gaze (per dataset): L2 at 0.5 s and 1.0 s and the frame-wise mean over the future second, for GWM
  and for persistence (the last observed estimate repeated)
* gaze-shift detection: binary AP / F1 and four-class macro-AP / macro-F1
* gaze-shift forecasting: binary AP / F1 / recall at threshold 0.5
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gwm import build_gwm, load_config, prepare_window  # noqa: E402
from gwm.inputs import tubelets_to_frames  # noqa: E402
from gwm.metrics import average_precision, binary_scores, multiclass_scores, vat_auc, vat_l2  # noqa: E402

FPS = 8
HORIZONS = {"0.5s": FPS // 2 - 1, "1.0s": FPS - 1}          # future frame index of each horizon


class WindowIndex(Dataset):
    def __init__(self, index: dict, roots: dict, num_obs: int, max_decode_side: int) -> None:
        self.windows, self.roots, self.num_obs, self.max_decode_side = index["windows"], roots, num_obs, max_decode_side

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        w = self.windows[i]
        root = Path(self.roots.get(w["source"], ""))
        frames = [str(root / f) for f in w["frames"][: self.num_obs]]
        images, heads, boxes, scale, (width, height) = prepare_window(frames, w["boxes"][: self.num_obs],
                                                                      max_decode_side=self.max_decode_side)
        n = len(w["frames"])
        gaze = np.full((n, 2), -1.0)
        for k, pt in enumerate(w.get("gaze") or [None] * n):
            if pt is not None:
                gx, gy = pt[0] * scale / width, pt[1] * scale / height
                if 0.0 <= gx <= 1.0 and 0.0 <= gy <= 1.0:
                    gaze[k] = (gx, gy)
        inout = [(-1 if v is None else int(v)) for v in (w.get("inout") or [None] * n)]
        return {"images": images, "head_images": heads, "bboxes": boxes, "gaze": torch.tensor(gaze, dtype=torch.float32),
                "inout": torch.tensor(inout), "source": w["source"], "detect_label": int(w.get("detect_label", -1)),
                "forecast_label": int(w.get("forecast_label", -1)), "has_future": n > self.num_obs}


def collate(items):
    out = {k: [it[k] for it in items] for k in items[0]}
    for k in ("images", "head_images", "bboxes"):
        out[k] = torch.stack(out[k])
    return out


class Accumulator:
    def __init__(self) -> None:
        self.gte = defaultdict(lambda: {"auc": [], "l2": [], "io_label": [], "io_score": []})
        self.future = defaultdict(lambda: defaultdict(list))         # (source, variant) -> horizon -> L2 list
        self.detect, self.forecast = {"label": [], "probs": []}, {"label": [], "prob": []}

    def update(self, batch: dict, out: dict, num_obs: int) -> None:
        hm = torch.sigmoid(tubelets_to_frames(out["heatmap_logits"].float())).cpu().numpy()          # [B,16,64,64]
        io = torch.sigmoid(tubelets_to_frames(out["inout_logits"].float())).cpu().numpy()
        fut = torch.sigmoid(tubelets_to_frames(out["future_heatmap_logits"].float())).cpu().numpy()  # [B,8,64,64]
        det = torch.softmax(out["detect_logits"].float(), dim=-1).cpu().numpy()
        fc = torch.softmax(out["forecast_logits"].float(), dim=-1)[:, 1].cpu().numpy()
        for i, src in enumerate(batch["source"]):
            gaze, inout = batch["gaze"][i].numpy(), batch["inout"][i].numpy()
            g = self.gte[src]
            for t in range(num_obs):
                if inout[t] >= 0:
                    g["io_label"].append(float(inout[t] == 1 and gaze[t, 0] >= 0)); g["io_score"].append(float(io[i, t]))
                if gaze[t, 0] >= 0:
                    g["auc"].append(vat_auc(hm[i, t], *gaze[t])); g["l2"].append(vat_l2(hm[i, t], *gaze[t]))
            if batch["has_future"][i]:
                for variant, maps in (("gwm", fut[i]), ("persistence", np.repeat(hm[i, -1:], fut.shape[1], axis=0))):
                    acc = self.future[(src, variant)]
                    for f in range(maps.shape[0]):
                        if gaze[num_obs + f, 0] >= 0:
                            d = vat_l2(maps[f], *gaze[num_obs + f])
                            acc["avg"].append(d)
                            for name, idx in HORIZONS.items():
                                if f == idx:
                                    acc[name].append(d)
            if batch["detect_label"][i] >= 0:
                self.detect["label"].append(batch["detect_label"][i]); self.detect["probs"].append(det[i])
            if batch["forecast_label"][i] >= 0:
                self.forecast["label"].append(batch["forecast_label"][i]); self.forecast["prob"].append(float(fc[i]))

    def summary(self) -> dict:
        res: dict = {"observed_gaze": {}, "future_gaze": {}}
        for src, g in sorted(self.gte.items()):
            res["observed_gaze"][src] = {"auc": float(np.mean(g["auc"])), "l2": float(np.mean(g["l2"])),
                                         "ap_inout": average_precision(g["io_label"], g["io_score"]), "frames": len(g["l2"])}
        for (src, variant), acc in sorted(self.future.items()):
            res["future_gaze"].setdefault(src, {})[variant] = {k: float(np.mean(v)) for k, v in acc.items()}
        if self.detect["label"]:
            y, p = np.asarray(self.detect["label"]), np.stack(self.detect["probs"])
            res["shift_detection"] = {"binary": binary_scores((y > 0).astype(int), 1.0 - p[:, 0]),
                                      "four_class": multiclass_scores(y, p)}
        if self.forecast["label"]:
            res["shift_forecasting"] = binary_scores(self.forecast["label"], self.forecast["prob"])
        return res


def print_table(res: dict) -> None:
    for src, m in res["observed_gaze"].items():
        print(f"[observed] {src:22s} AUC {m['auc']:.3f}  L2 {m['l2']:.3f}  AP {m['ap_inout']:.3f}  ({m['frames']} frames)")
    for src, variants in res["future_gaze"].items():
        for variant, m in variants.items():
            print(f"[future]   {src:22s} {variant:12s} L2 0.5s {m.get('0.5s', float('nan')):.3f}  "
                  f"1.0s {m.get('1.0s', float('nan')):.3f}  Avg {m['avg']:.3f}")
    if "shift_detection" in res:
        b, f = res["shift_detection"]["binary"], res["shift_detection"]["four_class"]
        print(f"[shift detection]   binary AP {b['ap']:.2f} F1 {b['f1']:.2f} | four-class AP {f['macro_ap']:.2f} "
              f"F1 {f['macro_f1']:.2f}  ({b['n']} windows)")
    if "shift_forecasting" in res:
        s = res["shift_forecasting"]
        print(f"[shift forecasting] AP {s['ap']:.2f} F1 {s['f1']:.2f} Recall {s['recall']:.2f}  "
              f"(positive rate {s['positive_rate']:.2f}%, {s['n']} windows)")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate GWM on a test-window index")
    p.add_argument("--config", default="gwm_vitl", help="config name (configs/<name>.json) or path")
    p.add_argument("--checkpoint", required=True, help="GWM weights")
    p.add_argument("--vjepa-checkpoint", required=True, help="official V-JEPA 2.1 encoder weights")
    p.add_argument("--index", required=True, help="test-window index (JSON)")
    p.add_argument("--root", action="append", default=[], metavar="SOURCE=DIR", help="frame root of a dataset (repeatable)")
    p.add_argument("--out", default=None, help="write the metrics as JSON")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    cfg = load_config(a.config)
    roots = dict(r.split("=", 1) for r in a.root)
    model = build_gwm(cfg, a.vjepa_checkpoint, a.checkpoint, a.device)
    num_obs = model.num_obs_frames
    data = WindowIndex(json.loads(Path(a.index).read_text(encoding="utf-8")), roots, num_obs, cfg["data"]["max_decode_side"])
    loader = DataLoader(data, batch_size=a.batch_size, num_workers=a.num_workers, collate_fn=collate)
    acc = Accumulator()
    with torch.no_grad():
        for k, batch in enumerate(loader):
            out = model(batch["images"].to(a.device), batch["head_images"].to(a.device), batch["bboxes"].to(a.device))
            acc.update(batch, out, num_obs)
            if k % 50 == 0:
                print(f"{min((k + 1) * a.batch_size, len(data))}/{len(data)} windows", flush=True)
    res = acc.summary()
    print_table(res)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
