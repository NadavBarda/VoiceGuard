"""Base-rate (prevalence) calibration and Stage 1 / Stage 2 cascade ablation.

Balanced benchmarks (~50% scam) badly overstate deployed precision. Given a fixed
operating point (TPR, FPR), Bayes' rule gives the precision at real prevalence ``pi``::

    precision(pi) = pi * TPR / (pi * TPR + (1 - pi) * FPR)

TPR and FPR are prevalence-independent, so they are measured on the labelled eval set
and re-weighted analytically; 95% CIs come from a class-stratified bootstrap.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PREVALENCES: tuple[float, ...] = (0.01, 0.02, 0.05, 0.50)


def bayes_precision(tpr: float, fpr: float, prevalence: float) -> float:
    num = prevalence * tpr
    den = num + (1.0 - prevalence) * fpr
    return float(num / den) if den > 0 else 0.0


def _f1(precision: float, recall: float) -> float:
    s = precision + recall
    return float(2.0 * precision * recall / s) if s > 0 else 0.0


def _alerts_per_1000(tpr: float, fpr: float, prevalence: float) -> float:
    return float(1000.0 * (prevalence * tpr + (1.0 - prevalence) * fpr))


def _rates(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    pos = y == 1
    neg = ~pos
    tpr = float(pred[pos].mean()) if pos.any() else 0.0
    fpr = float(pred[neg].mean()) if neg.any() else 0.0
    return tpr, fpr


def _prev_key(pi: float) -> str:
    return f"{pi:g}"


def compute_prevalence_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    threshold: float,
    prevalences: Sequence[float] = DEFAULT_PREVALENCES,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact Bayes-adjusted precision / F1 / alert volume at each prevalence with 95% CIs."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if y.shape != s.shape:
        raise ValueError("y_true and y_score must have the same length")
    pred = s >= threshold
    tpr, fpr = _rates(y, pred)

    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y != 1)
    rng = np.random.default_rng(seed)
    boot_tpr = np.empty(n_bootstrap)
    boot_fpr = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        # Stratified resampling keeps both classes present in every replicate.
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True) if len(pos_idx) else pos_idx
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True) if len(neg_idx) else neg_idx
        boot_tpr[b] = pred[bp].mean() if len(bp) else 0.0
        boot_fpr[b] = pred[bn].mean() if len(bn) else 0.0

    def ci(values: np.ndarray) -> list[float]:
        if values.size == 0:
            return [float("nan"), float("nan")]
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    per_prev: dict[str, Any] = {}
    for pi in prevalences:
        pi = float(pi)
        if not 0.0 < pi < 1.0:
            raise ValueError(f"prevalence must lie in (0, 1), got {pi}")
        precision = bayes_precision(tpr, fpr, pi)
        b_prec = np.array([bayes_precision(t, f, pi) for t, f in zip(boot_tpr, boot_fpr)])
        b_f1 = np.array([_f1(p, t) for p, t in zip(b_prec, boot_tpr)])
        b_alerts = np.array([_alerts_per_1000(t, f, pi) for t, f in zip(boot_tpr, boot_fpr)])
        per_prev[_prev_key(pi)] = {
            "prevalence": pi,
            "precision": precision,
            "precision_ci95": ci(b_prec),
            "recall": tpr,
            "f1": _f1(precision, tpr),
            "f1_ci95": ci(b_f1),
            "alerts_per_1000_calls": _alerts_per_1000(tpr, fpr, pi),
            "alerts_per_1000_calls_ci95": ci(b_alerts),
            "false_alerts_per_1000_calls": float(1000.0 * (1.0 - pi) * fpr),
        }

    return {
        "threshold": float(threshold),
        "n_pos": len(pos_idx),
        "n_neg": len(neg_idx),
        "tpr": tpr,
        "tpr_ci95": ci(boot_tpr),
        "fpr": fpr,
        "fpr_ci95": ci(boot_fpr),
        "n_bootstrap": int(n_bootstrap),
        "prevalences": per_prev,
    }


def calibrate_two_tier_thresholds(
    val_labels: Sequence[int] | np.ndarray,
    val_scores: Sequence[float] | np.ndarray,
    target_prevalence: float = 0.01,
    min_danger_precision: float = 0.80,
    min_caution_recall: float = 0.95,
    *,
    split_name: str = "val",
) -> dict[str, float]:
    """Pick CAUTION / DANGER thresholds on the ``val`` split only.

    * CAUTION: the highest threshold still keeping recall ``>= min_caution_recall``.
    * DANGER: the lowest threshold (max recall) whose Bayes precision at
      ``target_prevalence`` is ``>= min_danger_precision``; if unattainable, the threshold
      with the best attainable precision (``danger_target_met = 0``).
    """
    if split_name != "val":
        raise ValueError(f"Thresholds must be calibrated on 'val' only, got '{split_name}'")
    y = np.asarray(val_labels, dtype=np.int64).reshape(-1)
    s = np.asarray(val_scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape or y.size == 0:
        raise ValueError("val_labels and val_scores must be non-empty and equally long")
    if not (y == 1).any() or not (y != 1).any():
        raise ValueError("Calibration needs both positive and negative val examples")

    candidates = np.unique(s)  # ascending
    rates = [_rates(y, s >= t) for t in candidates]

    caution_idx = 0
    for i, (tpr, _) in enumerate(rates):
        if tpr >= min_caution_recall:
            caution_idx = i
    caution_t = float(candidates[caution_idx])

    precisions = [bayes_precision(t, f, target_prevalence) for t, f in rates]
    met = [i for i, p in enumerate(precisions) if p >= min_danger_precision and rates[i][0] > 0]
    if met:
        danger_idx = met[0]
        target_met = 1.0
    else:
        best = max(precisions)
        danger_idx = max(
            (i for i, p in enumerate(precisions) if p == best), key=lambda i: rates[i][0]
        )
        target_met = 0.0
    if candidates[danger_idx] < caution_t:
        danger_idx = caution_idx
    danger_t = float(candidates[danger_idx])
    d_tpr, d_fpr = rates[danger_idx]
    c_tpr, c_fpr = rates[caution_idx]
    return {
        "caution_threshold": caution_t,
        "danger_threshold": danger_t,
        "caution_tpr": c_tpr,
        "caution_fpr": c_fpr,
        "danger_tpr": d_tpr,
        "danger_fpr": d_fpr,
        "danger_precision_at_target": bayes_precision(d_tpr, d_fpr, target_prevalence),
        "target_prevalence": float(target_prevalence),
        "danger_target_met": target_met,
    }


def _resolve_threshold(threshold_map: Mapping[str, float], mode: str, fallback: float) -> float:
    if mode in threshold_map:
        return float(threshold_map[mode])
    if "default" in threshold_map:
        return float(threshold_map["default"])
    return float(fallback)


def run_cascade_ablation(
    verifier: Any,
    test_records: Sequence[Any],
    threshold_map: Mapping[str, float],
    prevalences: Sequence[float] = DEFAULT_PREVALENCES,
    output_dir: str | Path | None = None,
    *,
    modes: Sequence[str] = ("stage1_only", "stage1_plus_x80", "stage1_plus_rag", "full"),
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare cascade modes at call level (score = max window ``p_final``).

    ``threshold_map`` maps a mode (or ``"default"``) to a call-score threshold that was
    calibrated on ``val``; missing entries fall back to ``config.danger_threshold``.
    """
    labels = np.asarray([int(r.label) for r in test_records], dtype=np.int64)
    fallback = float(verifier.config.danger_threshold)
    report: dict[str, Any] = {
        "n_calls": len(test_records),
        "n_scam_calls": int(labels.sum()),
        "prevalences": [float(p) for p in prevalences],
        "modes": {},
    }

    for mode in modes:
        scores: list[float] = []
        danger_flags: list[int] = []
        latencies: list[float] = []
        n_windows = n_escalated = 0
        for rec in test_records:
            res = verifier.scan_conversation(rec.dialogue, mode=mode)
            scores.append(res.call_score)
            danger_flags.append(int(res.call_tier == "DANGER"))
            latencies.extend(res.window_latencies_ms)
            n_windows += res.n_windows
            n_escalated += res.n_escalated

        thr = _resolve_threshold(threshold_map, mode, fallback)
        prev = compute_prevalence_metrics(
            labels, scores, thr, prevalences=prevalences, n_bootstrap=n_bootstrap, seed=seed
        )
        d_tpr, d_fpr = _rates(labels, np.asarray(danger_flags, dtype=bool))
        lat = np.asarray(latencies, dtype=np.float64)
        report["modes"][mode] = {
            "threshold": thr,
            "n_windows": n_windows,
            "n_escalated": n_escalated,
            "escalation_rate": n_escalated / n_windows if n_windows else 0.0,
            "recall": prev["tpr"],
            "fpr": prev["fpr"],
            "precision_at": {
                k: v["precision"] for k, v in prev["prevalences"].items()
            },
            "hysteresis_danger": {
                "recall": d_tpr,
                "fpr": d_fpr,
                "precision_at": {
                    _prev_key(float(p)): bayes_precision(d_tpr, d_fpr, float(p))
                    for p in prevalences
                },
            },
            "latency_ms_p50": float(np.percentile(lat, 50)) if lat.size else 0.0,
            "latency_ms_p95": float(np.percentile(lat, 95)) if lat.size else 0.0,
            "latency_ms_mean": float(lat.mean()) if lat.size else 0.0,
            "prevalence_metrics": prev,
        }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "cascade_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "cascade_ablation.md").write_text(render_ablation_markdown(report), encoding="utf-8")
        report["output_files"] = [
            str(out / "cascade_ablation.json"),
            str(out / "cascade_ablation.md"),
        ]
    return report


def render_ablation_markdown(report: Mapping[str, Any]) -> str:
    prevs = [_prev_key(float(p)) for p in report["prevalences"]]
    head = (
        "| Mode | Thr | Escalation | Recall | FPR | "
        + " | ".join(f"Prec@{float(p) * 100:g}%" for p in report["prevalences"])
        + " | p50 ms | p95 ms |"
    )
    sep = "|" + "---|" * (7 + len(prevs))
    lines = [
        "# Stage 2 Cascade Ablation (call level, base-rate adjusted)",
        "",
        (f"Calls: {report['n_calls']} (scam: {report['n_scam_calls']}). "
        "Precision at prevalence pi uses Bayes' rule on measured TPR/FPR."),
        "",
        head,
        sep,
    ]
    for mode, m in report["modes"].items():
        prec = " | ".join(f"{m['precision_at'][k]:.3f}" for k in prevs)
        lines.append(
            f"| {mode} | {m['threshold']:.3f} | {m['escalation_rate']:.1%} | "
            f"{m['recall']:.3f} | {m['fpr']:.4f} | {prec} | "
            f"{m['latency_ms_p50']:.1f} | {m['latency_ms_p95']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)
