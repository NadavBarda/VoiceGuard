"""Tier-1 bag metrics, threshold calibration, Tier-2 needle localization & deletion faithfulness."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from scam_mil.data.preprocessing import FormattedDialogue
from scam_mil.data.windowing import Window


@dataclass
class DialoguePrediction:
    idx: int
    label: int
    type: str
    formatted: FormattedDialogue
    windows: list[Window]
    window_probs: list[float]
    max_prob: float
    pooled_prob: float | None = None
    needle_word_span: tuple[int, int] | None = None
    splice_word_span: tuple[int, int] | None = None
    is_stitched: bool = False


def _safe_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    if len(set(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_pr_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    if len(set(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def calibrate_threshold(
    labels: Sequence[int],
    probs: Sequence[float],
) -> dict[str, float]:
    """Find optimal decision thresholds on validation data for both scan and hysteresis streaming."""
    y = np.asarray(labels, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return {
            "best_f1_threshold": 0.50,
            "youden_threshold": 0.50,
            "high_threshold": 0.70,
            "low_threshold": 0.45,
        }

    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), p]))
    best_f1 = -1.0
    best_f1_thr = 0.50
    best_j = -2.0
    best_j_thr = 0.50

    for thr in candidates:
        preds = (p >= thr).astype(np.int32)
        f1 = f1_score(y, preds, zero_division=0)
        tp = int(((preds == 1) & (y == 1)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        tpr = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        j = tpr - fpr
        if f1 > best_f1 or (math.isclose(f1, best_f1) and abs(thr - 0.5) < abs(best_f1_thr - 0.5)):
            best_f1 = f1
            best_f1_thr = float(thr)
        if j > best_j or (math.isclose(j, best_j) and abs(thr - 0.5) < abs(best_j_thr - 0.5)):
            best_j = j
            best_j_thr = float(thr)

    # Center threshold nicely inside separation gap when classes are perfectly separated.
    neg_max = float(p[y == 0].max())
    pos_min = float(p[y == 1].min())
    if pos_min > neg_max:
        mid = 0.5 * (neg_max + pos_min)
        best_f1_thr = float(np.clip(mid, 0.25, 0.75))
        best_j_thr = best_f1_thr

    high_thr = float(np.clip(max(best_f1_thr, 0.60), 0.30, 0.90))
    low_thr = float(np.clip(min(best_f1_thr * 0.75, high_thr - 0.12), 0.15, high_thr - 0.05))
    return {
        "best_f1_threshold": round(best_f1_thr, 4),
        "youden_threshold": round(best_j_thr, 4),
        "high_threshold": round(high_thr, 4),
        "low_threshold": round(low_thr, 4),
    }


def compute_tier1_bag_metrics(
    predictions: Sequence[DialoguePrediction],
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Tier-1 conversation-level classification metrics and per-type breakdown."""
    y_true = [p.label for p in predictions]
    y_max = [p.max_prob for p in predictions]
    y_pred = [1 if score >= threshold else 0 for score in y_max]

    tn, fp, fn, tp = (0, 0, 0, 0)
    if len(set(y_true)) == 2:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    else:
        for yt, yp in zip(y_true, y_pred):
            if yt == 0 and yp == 0:
                tn += 1
            elif yt == 0 and yp == 1:
                fp += 1
            elif yt == 1 and yp == 0:
                fn += 1
            else:
                tp += 1

    fpr = fp / max(1, fp + tn)
    metrics: dict[str, Any] = {
        "num_dialogues": len(predictions),
        "threshold": float(threshold),
        "roc_auc": _safe_roc_auc(y_true, y_max),
        "pr_auc": _safe_pr_auc(y_true, y_max),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "fpr": float(fpr),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }

    if all(p.pooled_prob is not None for p in predictions) and predictions:
        y_pooled = [float(p.pooled_prob) for p in predictions]
        metrics["pooled_roc_auc"] = _safe_roc_auc(y_true, y_pooled)
        metrics["pooled_pr_auc"] = _safe_pr_auc(y_true, y_pooled)

    by_type: dict[str, list[DialoguePrediction]] = defaultdict(list)
    for pred in predictions:
        by_type[pred.type].append(pred)

    per_type: dict[str, dict[str, Any]] = {}
    for scenario_type, items in sorted(by_type.items()):
        t_true = [x.label for x in items]
        t_scores = [x.max_prob for x in items]
        t_preds = [1 if s >= threshold else 0 for s in t_scores]
        acc = float(accuracy_score(t_true, t_preds))
        per_type[scenario_type] = {
            "count": len(items),
            "label": items[0].label,
            "accuracy": acc,
            "mean_max_prob": float(np.mean(t_scores)),
            "median_max_prob": float(np.median(t_scores)),
        }
    metrics["per_type"] = per_type
    return metrics


def window_overlap_fraction(window: Window, span: tuple[int, int]) -> float:
    """Fraction of `window` words that fall inside `span`."""
    inter = max(0, min(window.word_end, span[1]) - max(window.word_start, span[0]))
    return inter / max(1, window.num_words)


def window_iou(window: Window, span: tuple[int, int]) -> float:
    """Intersection-over-Union between a window word span and a ground-truth span."""
    inter = max(0, min(window.word_end, span[1]) - max(window.word_start, span[0]))
    union = max(window.word_end, span[1]) - min(window.word_start, span[0])
    return inter / max(1, union)


def compute_tier2_needle_metrics(
    stitched_predictions: Sequence[DialoguePrediction],
    threshold: float = 0.50,
    pos_overlap_thresh: float = 0.45,
) -> dict[str, Any]:
    """Tier-2a quantitative localization benchmark on stitched needle-in-a-haystack calls."""
    win_labels: list[int] = []
    win_scores: list[float] = []

    bag_labels: list[int] = []
    bag_scores: list[float] = []

    top1_hits = 0
    top1_strong_hits = 0
    top1_overlaps: list[float] = []
    top1_ious: list[float] = []
    pos_count = 0

    benign_context_scores: list[float] = []
    benign_control_scores: list[float] = []
    needle_window_scores: list[float] = []

    for pred in stitched_predictions:
        bag_labels.append(pred.label)
        bag_scores.append(pred.max_prob)

        if pred.label == 1 and pred.needle_word_span is not None and pred.windows:
            pos_count += 1
            best_idx = int(np.argmax(pred.window_probs))
            best_win = pred.windows[best_idx]
            best_ov = window_overlap_fraction(best_win, pred.needle_word_span)
            best_iou = window_iou(best_win, pred.needle_word_span)
            top1_overlaps.append(best_ov)
            top1_ious.append(best_iou)
            if best_ov > 0.0:
                top1_hits += 1
            if best_ov >= 0.35:
                top1_strong_hits += 1

            for win, prob in zip(pred.windows, pred.window_probs):
                ov = window_overlap_fraction(win, pred.needle_word_span)
                if ov >= pos_overlap_thresh:
                    win_labels.append(1)
                    win_scores.append(prob)
                    needle_window_scores.append(prob)
                elif ov == 0.0:
                    win_labels.append(0)
                    win_scores.append(prob)
                    benign_context_scores.append(prob)
        elif pred.label == 0:
            for prob in pred.window_probs:
                win_labels.append(0)
                win_scores.append(prob)
                benign_control_scores.append(prob)

    win_preds = [1 if s >= threshold else 0 for s in win_scores]
    benign_context_fpr = (
        float(np.mean([s >= threshold for s in benign_context_scores]))
        if benign_context_scores
        else 0.0
    )
    benign_control_fpr = (
        float(np.mean([s >= threshold for s in benign_control_scores]))
        if benign_control_scores
        else 0.0
    )

    return {
        "num_stitched_pos": pos_count,
        "num_stitched_neg": sum(1 for p in stitched_predictions if p.label == 0),
        "num_eval_windows": len(win_labels),
        "window_roc_auc": _safe_roc_auc(win_labels, win_scores),
        "window_pr_auc": _safe_pr_auc(win_labels, win_scores),
        "window_f1": float(f1_score(win_labels, win_preds, zero_division=0)) if win_labels else 0.0,
        "top1_hit_rate": top1_hits / max(1, pos_count),
        "top1_strong_hit_rate": top1_strong_hits / max(1, pos_count),
        "mean_top1_overlap": float(np.mean(top1_overlaps)) if top1_overlaps else 0.0,
        "mean_top1_iou": float(np.mean(top1_ious)) if top1_ious else 0.0,
        "mean_needle_window_prob": float(np.mean(needle_window_scores)) if needle_window_scores else 0.0,
        "mean_benign_context_prob": float(np.mean(benign_context_scores)) if benign_context_scores else 0.0,
        "mean_benign_control_prob": float(np.mean(benign_control_scores)) if benign_control_scores else 0.0,
        "benign_context_fpr": benign_context_fpr,
        "benign_control_fpr": benign_control_fpr,
        "stitched_bag_roc_auc": _safe_roc_auc(bag_labels, bag_scores),
        "stitched_bag_pr_auc": _safe_pr_auc(bag_labels, bag_scores),
    }


def compute_tier2_deletion_faithfulness(
    predictions: Sequence[DialoguePrediction],
    max_k: int = 5,
    num_random_trials: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Tier-2b window-score concentration analysis (top-k vs. random window removal).

    Operates on positive dialogues (`label == 1`) with >= 2 windows. Note: because
    `WindowScamClassifier` scores windows independently, dropping precomputed window
    probabilities measures *localized score concentration / sparsity* across the call
    rather than causal text re-inference. Use `compute_true_text_deletion_faithfulness`
    to excise top-k word spans from the transcript and re-score with the model.
    """
    rng = random.Random(seed)
    positives = [p for p in predictions if p.label == 1 and len(p.window_probs) >= 2]
    if not positives:
        return {
            "num_dialogues": 0,
            "k_values": list(range(max_k + 1)),
            "topk_remaining_max": [],
            "random_remaining_max": [],
            "deletion_auc_gap": 0.0,
        }

    k_values = list(range(max_k + 1))
    topk_curve: list[float] = []
    rand_curve: list[float] = []

    for k in k_values:
        topk_vals: list[float] = []
        rand_vals: list[float] = []
        for pred in positives:
            probs = list(pred.window_probs)
            n = len(probs)
            eff_k = min(k, n - 1)
            sorted_desc = sorted(probs, reverse=True)
            # Removing top `eff_k` windows leaves max = sorted_desc[eff_k]
            topk_vals.append(sorted_desc[eff_k])

            if eff_k == 0:
                rand_vals.append(sorted_desc[0])
            else:
                trial_maxes = []
                for _ in range(num_random_trials):
                    drop = set(rng.sample(range(n), eff_k))
                    rem = [probs[i] for i in range(n) if i not in drop]
                    trial_maxes.append(max(rem))
                rand_vals.append(float(np.mean(trial_maxes)))

        topk_curve.append(float(np.mean(topk_vals)))
        rand_curve.append(float(np.mean(rand_vals)))

    # Gap over k >= 1 (at k=0 both curves equal initial mean max_prob)
    gaps = [r - t for r, t in zip(rand_curve[1:], topk_curve[1:])]
    return {
        "num_dialogues": len(positives),
        "k_values": k_values,
        "topk_remaining_max": topk_curve,
        "random_remaining_max": rand_curve,
        "deletion_auc_gap": float(np.mean(gaps)) if gaps else 0.0,
        "top1_drop": float(topk_curve[0] - topk_curve[1]) if len(topk_curve) > 1 else 0.0,
        "top2_drop": float(topk_curve[0] - topk_curve[2]) if len(topk_curve) > 2 else 0.0,
    }


def compute_true_text_deletion_faithfulness(
    predictions: Sequence[DialoguePrediction],
    score_text_fn: Any,
    window_size: int = 50,
    stride: int = 20,
    min_window_words: int = 10,
    max_k: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """True causal text-deletion faithfulness: excise top-k window word spans and re-score.

    Unlike `compute_tier2_deletion_faithfulness` (which drops precomputed probabilities),
    this removes the actual spoken words belonging to the top-k highest-scoring windows
    from the transcript, re-slices overlapping windows, and calls `score_text_fn(texts)`
    to verify that removing the flagged text causally collapses model predictions.
    """
    from scam_mil.data.preprocessing import format_dialogue
    from scam_mil.data.windowing import slice_windows

    rng = random.Random(seed)
    positives = [p for p in predictions if p.label == 1 and len(p.windows) >= 2]
    if not positives:
        return {"num_dialogues": 0, "k_values": list(range(max_k + 1)), "topk_rescore_max": [], "random_rescore_max": [], "causal_deletion_gap": 0.0}

    def _rescore_without_spans(pred: DialoguePrediction, drop_indices: set[int]) -> float:
        drop_word_pos: set[int] = set()
        for wi in drop_indices:
            w = pred.windows[wi]
            drop_word_pos.update(range(w.word_start, w.word_end))
        kept_words = [
            sw.word for i, sw in enumerate(pred.formatted.words) if i not in drop_word_pos
        ]
        if not kept_words:
            return 0.0
        rebuilt = " ".join(kept_words)
        fmt = format_dialogue(rebuilt, speaker_mode="strip", drop_tags=True)
        wins = slice_windows(fmt, window_size=window_size, stride=stride, right_align_tail=True, min_window_words=min_window_words)
        if not wins:
            return 0.0
        probs = score_text_fn([w.text for w in wins])
        return float(max(probs)) if len(probs) else 0.0

    k_values = list(range(max_k + 1))
    topk_curve: list[float] = []
    rand_curve: list[float] = []

    for k in k_values:
        tk_vals: list[float] = []
        rd_vals: list[float] = []
        for pred in positives:
            if k == 0:
                tk_vals.append(float(pred.max_prob))
                rd_vals.append(float(pred.max_prob))
                continue
            n = len(pred.windows)
            eff_k = min(k, n - 1)
            order = sorted(range(n), key=lambda i: pred.window_probs[i], reverse=True)
            tk_vals.append(_rescore_without_spans(pred, set(order[:eff_k])))
            rd_idx = set(rng.sample(range(n), eff_k))
            rd_vals.append(_rescore_without_spans(pred, rd_idx))
        topk_curve.append(float(np.mean(tk_vals)))
        rand_curve.append(float(np.mean(rd_vals)))

    gaps = [r - t for r, t in zip(rand_curve[1:], topk_curve[1:])]
    return {
        "num_dialogues": len(positives),
        "k_values": k_values,
        "topk_rescore_max": topk_curve,
        "random_rescore_max": rand_curve,
        "causal_deletion_gap": float(np.mean(gaps)) if gaps else 0.0,
    }
