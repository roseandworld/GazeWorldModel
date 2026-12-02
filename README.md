<div align="center">

# Gaze World Model

**Jiawen Zhang<sup>1,\*</sup>, Houze Yang<sup>1,\*</sup>, Xu Cao<sup>1,&dagger;</sup>, Yifan Shen<sup>1</sup>, Zhongyi Zhou<sup>2</sup>, Steve Wong<sup>1</sup>, Ismini Lourentzou<sup>1</sup>, Inki Kim<sup>1</sup>, James M. Rehg<sup>1,&dagger;</sup>**

<sup>1</sup>University of Illinois Urbana-Champaign &nbsp; <sup>2</sup>Google &nbsp; <sup>\*</sup>Equal contribution &nbsp; <sup>&dagger;</sup>Corresponding authors

Correspondence to: xucao2@illinois.edu, jrehg@illinois.edu

[![arXiv](https://img.shields.io/badge/arXiv-2611.31836-b31b1b.svg)](https://arxiv.org/abs/2611.31836)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8.svg)](https://roseandworld.github.io/GazeWorldModel/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-HuggingFace-yellow.svg)](https://huggingface.co/Cecilia1212/GazeWorldModel)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<p align="center"><img src="assets/wgm_overview.png" width="90%"></p>

Given a video clip and the head box of a person, the Gaze World Model (GWM) estimates where the person looks and
detects gaze shifts in the observed clip, and forecasts their gaze and gaze shifts over the next second from predicted
scene features. GWM co-trains latent scene prediction with person-conditioned gaze supervision on a frozen
V-JEPA 2.1 encoder.

## News

- **2026-12** Inference and evaluation code and the GWM-L weights released.
- **2026-11** Paper released on [arXiv](https://arxiv.org/abs/2611.31836).

## Contents

- [Overview](#overview)
- [Installation](#installation)
- [Model Zoo](#model-zoo)
- [Demo](#demo)
- [Evaluation](#evaluation)
- [Citation](#citation)

## Overview

<p align="center"><img src="assets/wgm_architecture.png" width="95%"></p>

GWM observes 16 frames at 8 fps (2 s) and forecasts the following 8 frames (1 s). The frozen V-JEPA 2.1 encoder
encodes the observed clip in two-frame tubelets, and the scene-head interaction module (SIM) of
[PaGE](https://arxiv.org/abs/2607.04860) conditions the scene features on the head box of the person. A temporal
trunk processes the 8 observed positions and 4 future query positions, which start as copies of the last observed
position, and a world predictor refines the future positions. Task decoders read the observed positions for gaze
estimation and shift detection, and the predicted future positions for forecasting:

| output | positions | form |
|---|---|---|
| gaze heatmap and in/out probability | each observed and future tubelet | 64 x 64 heatmap, scalar |
| gaze-shift detection | 8 observed tubelets | no shift / human-to-human / human-to-other / other-to-human |
| gaze-shift forecasting | 8 observed + 4 future tubelets | whether a shift begins in the next second |

During training, the world predictor also regresses the encoder features of the real future frames (latent
prediction), which improves both shift detection and gaze localization. Future frames are never encoded on the
prediction path.

The model is in [`gwm/model.py`](gwm/model.py); SIM is in [`gwm/sim.py`](gwm/sim.py).

## Installation

```bash
git clone https://github.com/roseandworld/GazeWorldModel.git
cd GazeWorldModel
conda create -n gwm python=3.12 -y && conda activate gwm
# install PyTorch for your CUDA version first, see https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Download the official V-JEPA 2.1 encoder for the model you use from
[facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) and place it in `checkpoints/`:

| GWM model | encoder file |
|---|---|
| GWM-B | `vjepa2_1_vitb_dist_vitG_384.pt` |
| GWM-L | `vjepa2_1_vitl_dist_vitG_384.pt` |
| GWM-g | `vjepa2_1_vitg_384.pt` |

## Model Zoo

Results on the VideoAttentionTarget (VAT) and ChildPlay test sets (Tables 1 and 3 of the paper). Shift scores are in
percent and are computed over the union of the two test sets. Params count all inference parameters, including the
frozen encoder.

**Observed clip: gaze-target estimation and gaze-shift detection**

| model | params | VAT AUC | VAT L2 | VAT AP | ChildPlay AUC | ChildPlay L2 | ChildPlay AP | binary AP / F1 | four-class AP / F1 | weights |
|---|---|---|---|---|---|---|---|---|---|---|
| GWM-B | 105M | 0.966 | 0.063 | 0.942 | 0.964 | 0.077 | 0.994 | 85.34 / 78.50 | 72.45 / 71.80 | coming soon |
| GWM-L | 320M | 0.973 | 0.061 | 0.945 | 0.968 | 0.073 | 0.997 | 88.65 / 82.17 | 76.09 / 75.05 | [gwm_vitl.pth](https://huggingface.co/Cecilia1212/GazeWorldModel/blob/main/gwm_vitl.pth) |
| GWM-g | 1B | 0.974 | 0.060 | 0.945 | 0.972 | 0.069 | 0.999 | 89.72 / 82.96 | 75.91 / 74.87 | coming soon |

**Next second: gaze and gaze-shift forecasting**

| model | VAT L2 0.5 s / 1.0 s / Avg. | ChildPlay L2 0.5 s / 1.0 s / Avg. | shift AP / F1 / Recall |
|---|---|---|---|
| Persistence (GWM-L) | 0.120 / 0.158 / 0.128 | 0.137 / 0.168 / 0.143 | -- |
| GWM-B | 0.117 / 0.145 / 0.120 | 0.125 / 0.146 / 0.128 | 71.30 / 71.20 / 84.20 |
| GWM-L | 0.102 / 0.132 / 0.108 | 0.123 / 0.143 / 0.127 | 74.70 / 72.40 / 86.82 |
| GWM-g | 0.095 / 0.126 / 0.104 | 0.123 / 0.139 / 0.125 | 76.18 / 74.68 / 89.12 |

Persistence repeats the last observed estimate of GWM-L. Each checkpoint is a single file with every weight except
the encoder. Download GWM-L into `checkpoints/`:

```bash
huggingface-cli download Cecilia1212/GazeWorldModel gwm_vitl.pth --local-dir checkpoints
```

## Demo

Run GWM on 16 frames of one person, sampled at 8 fps:

```bash
python tools/demo.py --config gwm_vitl \
    --checkpoint checkpoints/gwm_vitl.pth \
    --vjepa-checkpoint checkpoints/vjepa2_1_vitl_dist_vitG_384.pt \
    --frames path/to/16_frames/ --box 412 88 470 150 --out demo_out
```

`--box` is the head box in pixels (x0 y0 x1 y1) for every frame; use `--boxes boxes.json` for one box per frame.
The demo writes `prediction.json`, with the gaze point and in-frame probability of each tubelet in the observed
2 s and the next 1 s, the probability and type of a gaze shift in the observed clip, and the probability of a shift
in the next second, and `prediction.jpg`, which draws the observed gaze in green and the forecast in red.

From Python:

```python
import torch
from gwm import build_gwm, prepare_window

model = build_gwm("gwm_vitl", "checkpoints/vjepa2_1_vitl_dist_vitG_384.pt", "checkpoints/gwm_vitl.pth", "cuda")
images, heads, boxes, _, _ = prepare_window(frame_paths, head_boxes)          # 16 frames at 8 fps
with torch.no_grad():
    out = model(images[None].cuda(), heads[None].cuda(), boxes[None].cuda())
prob = model.postprocess(out)   # heatmap, inout, future_heatmap, future_inout, shift_prob, shift_type_probs, future_shift_prob
```

## Evaluation

```bash
python tools/eval.py --config gwm_vitl \
    --checkpoint checkpoints/gwm_vitl.pth \
    --vjepa-checkpoint checkpoints/vjepa2_1_vitl_dist_vitG_384.pt \
    --index data/gwm_test_index.json \
    --root videoattentiontarget=/path/to/videoattentiontarget/images \
    --root childplay=/path/to/childplay/frames \
    --out results/gwm_vitl.json
```

The script reports observed gaze (AUC, L2, in/out AP under the official VAT / ChildPlay protocol), future gaze L2
for GWM and for persistence, gaze-shift detection, and gaze-shift forecasting. The test-window index and its format
are described in [docs/EVALUATION.md](docs/EVALUATION.md). Frames come from the original
VideoAttentionTarget (Chong et al., CVPR 2020) and ChildPlay (Tafasca et al., ICCV 2023) releases.

Unit tests of the architecture run on CPU without any weights:

```bash
python -m pytest tests -q
```

## Citation

```bibtex
@article{zhang2026gazeworldmodel,
  title   = {Gaze World Model},
  author  = {Zhang, Jiawen and Yang, Houze and Cao, Xu and Shen, Yifan and Zhou, Zhongyi and Wong, Steve and
             Lourentzou, Ismini and Kim, Inki and Rehg, James M.},
  journal = {arXiv preprint arXiv:2611.31836},
  year    = {2026}
}
```

## Acknowledgements

GWM builds on [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) (the vendored encoder code in
`third_party/vjepa2` keeps its original license) and on the scene-head interaction module of
[PaGE](https://arxiv.org/abs/2607.04860). We thank the authors of
VideoAttentionTarget and ChildPlay for their datasets.

## License

The code is released under the [MIT License](LICENSE). The datasets keep their original licenses.
