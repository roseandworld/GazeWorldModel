"""Evaluation metrics, without sklearn.

Gaze-target estimation, VideoAttentionTarget / ChildPlay (Chong et al. 2020; Gaze-LLE / PaGE ``vat_auc`` / ``vat_l2``):
    * AUC = ROC-AUC of the 64x64 heatmap against the binary 3-sigma window (sigma 3 -> 19x19 cells,
            clipped to the map) around the single ground-truth point
    * L2  = distance between the 64x64 arg-max and the ground-truth point (normalised coordinates)
    * AP  = average precision of the in/out-of-frame score over **all** instances (in and out)
    * AUC and L2 are computed over in-frame instances only

Arg-max convention (Gaze-LLE / PaGE): ``pred = argmax_index / heatmap_size`` (no half-cell offset).
ROC-AUC uses tie-aware ranks and is numerically identical to ``sklearn.metrics.roc_auc_score``;
AP follows ``sklearn.metrics.average_precision_score`` (step-wise, no interpolation).

Gaze shifts (Appendix "Evaluation Metrics" of the paper):
    * binary: AP of P(shift) and F1 at a fixed threshold of 0.5
    * four-class: macro average of one-vs-rest AP over {no shift, three transition types}, and macro-F1 of the arg-max
    * forecasting: AP, F1 and recall of P(future shift) at a fixed threshold of 0.5
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


# ---------------------------------------------------------------- primitives
def rank_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney statistic with average ranks for ties (== sklearn)."""
    labels = np.asarray(labels).reshape(-1).astype(bool)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    # average rank over runs of equal score
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [scores.size]))
    for s, e in zip(starts, ends):
        ranks[order[s:e]] = 0.5 * (s + 1 + e)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels: Sequence[float], scores: Sequence[float]) -> float:
    """sklearn ``average_precision_score``: sum_n (R_n - R_{n-1}) * P_n over descending scores."""
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = labels.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    labels, scores = labels[order], scores[order]
    # collapse ties: evaluate precision/recall only at the last element of each distinct score
    distinct = np.flatnonzero(np.diff(scores)) if scores.size > 1 else np.array([], dtype=int)
    idx = np.concatenate((distinct, [scores.size - 1]))
    tp = np.cumsum(labels)[idx]
    fp = np.cumsum(1 - labels)[idx]
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / n_pos
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def argmax_point(heatmap: np.ndarray) -> np.ndarray:
    """``[H,W]`` -> normalised (x, y) of the peak, Gaze-LLE convention (index / size)."""
    h, w = heatmap.shape
    flat = int(np.argmax(heatmap))
    y, x = divmod(flat, w)
    return np.array([x / float(w), y / float(h)], dtype=np.float64)


# --------------------------------------------------------- VAT / ChildPlay
def vat_auc(heatmap: np.ndarray, gaze_x: float, gaze_y: float, sigma: int = 3) -> float:
    """64x64 (or res x res) heatmap vs the binary 3-sigma window around the GT point (PaGE/Gaze-LLE)."""
    res = heatmap.shape[0]
    if heatmap.shape[0] != heatmap.shape[1]:
        raise ValueError("vat_auc expects a square heatmap")
    if res != 64:
        sigma *= round(res / 64)
    target = np.zeros((res, res), dtype=np.uint8)
    gx, gy = gaze_x * res, gaze_y * res
    ul = [max(0, int(gx - 3 * sigma)), max(0, int(gy - 3 * sigma))]
    br = [min(int(gx + 3 * sigma + 1), res - 1), min(int(gy + 3 * sigma + 1), res - 1)]
    target[ul[1]:br[1], ul[0]:br[0]] = 1
    return rank_auc(target.reshape(-1), heatmap.reshape(-1))


def vat_l2(heatmap: np.ndarray, gaze_x: float, gaze_y: float) -> float:
    pred = argmax_point(heatmap)
    return float(np.sqrt((pred[0] - gaze_x) ** 2 + (pred[1] - gaze_y) ** 2))


# ------------------------------------------------------------------ gaze shifts
def binary_scores(labels: Sequence[int], probs: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    """AP of ``probs`` and precision / recall / F1 at ``threshold``, in percent."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    pred = p >= threshold
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"ap": 100 * average_precision(y, p), "f1": 100 * f1, "precision": 100 * precision, "recall": 100 * recall,
            "positive_rate": 100 * float(y.mean()) if y.size else float("nan"), "n": int(y.size)}


def multiclass_scores(labels: Sequence[int], probs: np.ndarray) -> Dict[str, float]:
    """``labels`` in 0..K-1, ``probs`` ``[N,K]``: macro one-vs-rest AP and macro-F1 of the arg-max, in percent."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64)
    k = p.shape[1]
    pred = p.argmax(axis=1)
    aps, f1s = [], []
    for c in range(k):
        aps.append(average_precision(y == c, p[:, c]))
        tp = int(((pred == c) & (y == c)).sum())
        denom = int((pred == c).sum()) + int((y == c).sum())
        f1s.append(2 * tp / denom if denom else 0.0)
    return {"macro_ap": 100 * float(np.nanmean(aps)), "macro_f1": 100 * float(np.mean(f1s)), "n": int(y.size)}
