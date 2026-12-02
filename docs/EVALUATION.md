# Evaluation

`tools/eval.py` scores GWM on a list of test windows. Each window is one person in one clip, sampled at 8 fps.

## Index format

```json
{
  "windows": [
    {
      "source": "videoattentiontarget",
      "frames": ["CBS This Morning/1084_1203/00001.jpg", "..."],
      "boxes": [[412.0, 88.0, 470.0, 150.0], "..."],
      "gaze": [[640.5, 300.0], null, "..."],
      "inout": [1, 0, "..."],
      "detect_label": 2,
      "forecast_label": 0
    }
  ]
}
```

| field | required | meaning |
|---|---|---|
| `source` | yes | `videoattentiontarget` or `childplay`; selects the frame root given by `--root SOURCE=DIR` |
| `frames` | yes | frame paths relative to the frame root: 16 observed frames, or 24 when the window also scores the next second |
| `boxes` | yes | head box of the person in each frame, pixels `[x0, y0, x1, y1]`; only the 16 observed boxes are used |
| `gaze` | no | annotated gaze point per frame in pixels, `null` when out of frame or not annotated |
| `inout` | no | 1 = gaze target in frame, 0 = out of frame, `null` = not annotated |
| `detect_label` | no | gaze shift in the observed clip: 0 = none, 1 = human-to-human, 2 = human-to-other, 3 = other-to-human, -1 = not scored |
| `forecast_label` | no | 1 = a shift begins in the next second, 0 = no shift, -1 = not scored |

Pixel coordinates refer to the frame files given in `frames`.

## Metrics

| task | metric | windows |
|---|---|---|
| observed gaze | AUC and L2 on in-frame frames, AP of the in/out probability on frames with an `inout` label, per dataset | windows with `gaze` |
| future gaze | L2 at 0.5 s and 1.0 s and the frame-wise mean over the next second, for GWM and for persistence | windows with 24 frames and `gaze` |
| shift detection | binary AP / F1 (threshold 0.5) of P(shift) = 1 - P(no shift); four-class macro one-vs-rest AP and macro-F1 | `detect_label` >= 0 |
| shift forecasting | AP, F1 and recall at threshold 0.5 | `forecast_label` >= 0 |

AUC, L2 and AP follow the official VideoAttentionTarget / ChildPlay protocol (`gwm/metrics.py`): the 64 x 64 heatmap
against a binary window of 3 sigma around the annotated point, the arg-max at `index / 64`, and AP over all frames
with an in/out label. Each tubelet prediction covers its two frames.

The test-window index used in the paper will be released with the model weights.
