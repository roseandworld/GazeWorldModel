"""CPU tests of the GWM architecture with a random stand-in encoder (no weights needed).

    python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gwm import build_gwm  # noqa: E402
from gwm.metrics import average_precision, binary_scores, multiclass_scores, rank_auc  # noqa: E402

B, T, S, H = 2, 16, 512, 256


def _inputs(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(B, 3, T, S, S, generator=g)
    heads = torch.randn(B, 3, T, H, H, generator=g)
    xy = torch.rand(B, T, 2, generator=g) * 0.6
    boxes = torch.cat((xy, xy + 0.2), dim=-1)
    return images, heads, boxes


def _model(seed: int = 0):
    torch.manual_seed(seed)
    return build_gwm("gwm_vitl", dummy_backbone=True).eval()


def test_output_shapes():
    out = _model()(*_inputs())
    assert out["heatmap_logits"].shape == (B, 8, 64, 64)
    assert out["inout_logits"].shape == (B, 8)
    assert out["future_heatmap_logits"].shape == (B, 4, 64, 64)
    assert out["future_inout_logits"].shape == (B, 4)
    assert out["detect_logits"].shape == (B, 4)
    assert out["forecast_logits"].shape == (B, 2)
    assert out["latent_pred"].shape == (B, 4, 32 * 32, 1024)


def test_observed_outputs_ignore_future_queries():
    """Observed gaze and detection do not depend on the future queries; the forecast does."""
    model = _model()
    x = _inputs()
    with torch.no_grad():
        f = model.forecaster
        for blk in list(model.trunk) + list(f.trunk) + list(f.world):       # non-trivial trunk / world blocks
            for p in blk.parameters():
                p.add_(0.05 * torch.randn_like(p))
        ref = model(*x)
        f.future_embed.add_(1.0)
        moved = model(*x)
    assert torch.allclose(ref["heatmap_logits"], moved["heatmap_logits"], atol=1e-5)
    assert torch.allclose(ref["detect_logits"], moved["detect_logits"], atol=1e-5)
    assert not torch.allclose(ref["future_heatmap_logits"], moved["future_heatmap_logits"], atol=1e-5)


def test_forecast_starts_as_persistence():
    """Zero-initialised additions: at initialisation every future position repeats the last observed estimate."""
    with torch.no_grad():
        out = _model()(*_inputs())
    last = out["heatmap_logits"][:, -1:].expand_as(out["future_heatmap_logits"])
    assert torch.allclose(out["future_heatmap_logits"], last, atol=1e-5)


def test_latent_target_only_with_future_frames():
    model = _model()
    images, heads, boxes = _inputs()
    with torch.no_grad():
        assert "latent_target" not in model(images, heads, boxes)
        out = model(images, heads, boxes, future_images=torch.randn(B, 3, 8, S, S))
    assert out["latent_target"].shape == out["latent_pred"].shape


def test_checkpoint_round_trip(tmp_path):
    a, b = _model(0), _model(1)
    path = tmp_path / "gwm.pth"
    torch.save(a.state_dict_without_backbone(), path)
    b.load_gwm_weights(torch.load(path, weights_only=True))
    for k, v in a.state_dict_without_backbone().items():
        assert torch.equal(v, b.state_dict()[k]), k


def test_metrics_match_sklearn_definitions():
    labels, scores = [0, 1, 1, 0, 1], [0.1, 0.8, 0.4, 0.4, 0.9]
    assert abs(rank_auc(labels, scores) - 5.5 / 6) < 1e-9
    assert abs(average_precision(labels, scores) - (1 / 3 + 1 / 3 + 1 / 3 * 0.75)) < 1e-9
    s = binary_scores(labels, scores)
    assert abs(s["recall"] - 200 / 3) < 1e-9 and abs(s["f1"] - 80.0) < 1e-9
    m = multiclass_scores([0, 1, 1], torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]).numpy())
    assert abs(m["macro_f1"] - (2 / 3 + 2 / 3) / 2 * 100) < 1e-9
