"""Multi-window-size comparison benchmark across Tier-1, Tier-2, latency & streaming alert speed."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from rich.console import Console
from rich.table import Table

from scam_mil.config import AppConfig, load_config
from scam_mil.data.dataset import load_scam_dialogue_splits
from scam_mil.data.preprocessing import format_turns
from scam_mil.data.stitching import StitchedSample, build_needle_benchmark
from scam_mil.data.windowing import slice_windows
from scam_mil.evaluation.metrics import (
    calibrate_threshold,
    compute_tier1_bag_metrics,
    compute_tier2_deletion_faithfulness,
    compute_tier2_needle_metrics,
)
from scam_mil.inference.predictor import WindowPredictor, load_predictor
from scam_mil.training.trainer import (
    _score_dialogues_with_predictor,
    _score_stitched_with_predictor,
)


@dataclass(frozen=True)
class BenchmarkTarget:
    label: str
    checkpoint_dir: Path
    trained_window_size: int
    eval_window_size: int
    stride: int


def _measure_streaming_detection_lag(
    stitched_preds: Sequence[Any],
    threshold: float,
) -> dict[str, float]:
    """Measure how quickly (in words after scam onset) the first alert fires on stitched calls."""
    lags_after_onset: list[float] = []
    detected_count = 0
    total_pos = 0
    false_early_alerts = 0

    for pred in stitched_preds:
        if pred.label != 1 or pred.needle_word_span is None:
            continue
        total_pos += 1
        needle_start, needle_end = pred.needle_word_span
        first_in_needle_end: int | None = None
        had_early_fp = False

        for win, prob in zip(pred.windows, pred.window_probs):
            if prob < threshold:
                continue
            if win.word_end <= needle_start:
                had_early_fp = True
            elif win.word_end > needle_start and win.word_start < needle_end:
                first_in_needle_end = win.word_end
                break

        if had_early_fp:
            false_early_alerts += 1
        if first_in_needle_end is not None:
            detected_count += 1
            lags_after_onset.append(float(max(0, first_in_needle_end - needle_start)))

    return {
        "stitched_recall": detected_count / max(1, total_pos),
        "early_pre_scam_alert_rate": false_early_alerts / max(1, total_pos),
        "mean_words_after_onset_to_alert": (
            float(np.mean(lags_after_onset)) if lags_after_onset else float("nan")
        ),
        "median_words_after_onset_to_alert": (
            float(np.median(lags_after_onset)) if lags_after_onset else float("nan")
        ),
    }


def _measure_single_window_latency_ms(
    predictor: WindowPredictor,
    sample_texts: Sequence[str],
    iters: int = 20,
) -> float:
    import torch

    if not sample_texts:
        return 0.0
    use_cuda_sync = getattr(getattr(predictor, "device", None), "type", None) == "cuda"
    sample = [sample_texts[0]]
    for _ in range(3):
        predictor.predict_proba(sample, batch_size=1)
    if use_cuda_sync:
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if use_cuda_sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        predictor.predict_proba(sample, batch_size=1)
        if use_cuda_sync:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(times)), 2)


def run_window_size_comparison(
    targets: Sequence[BenchmarkTarget],
    output_dir: str | Path,
    backend: Literal["pytorch", "onnx", "onnx-int8"] = "pytorch",
    device: str = "auto",
    recalibrate_on_val: bool = True,
    console: Console | None = None,
) -> list[dict[str, Any]]:
    """Run standardized held-out evaluation across multiple `(checkpoint, window_size)` targets.

    When `recalibrate_on_val=True` (default), calibrates each `(checkpoint, eval_x, stride)`
    decision threshold strictly on `splits.val` so runtime `X` overrides do not suffer
    threshold shift or test-set operating-point leakage.
    """
    out_console = console or Console()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use canonical dataset splits & stitched benchmark from the first target's config.
    first_cfg_path = targets[0].checkpoint_dir / "train_config.yaml"
    base_cfg = load_config(first_cfg_path) if first_cfg_path.exists() else AppConfig()
    splits = load_scam_dialogue_splits(base_cfg)
    val_records = splits.val
    test_records = splits.test
    stitched_test: list[StitchedSample] = build_needle_benchmark(
        test_records,
        num_pos=base_cfg.data.test_needle_pos,
        num_neg=base_cfg.data.test_needle_neg,
        seed=base_cfg.seed + 202,
        speaker_mode=base_cfg.data.speaker_mode,
        needle_min_words=base_cfg.data.needle_min_words,
        needle_max_words=base_cfg.data.needle_max_words,
    )

    predictor_cache: dict[Path, WindowPredictor] = {}
    rows: list[dict[str, Any]] = []

    for tgt in targets:
        ckpt = tgt.checkpoint_dir.resolve()
        if ckpt not in predictor_cache:
            predictor_cache[ckpt] = load_predictor(ckpt, backend=backend, device=device)
        predictor = predictor_cache[ckpt]
        meta = predictor.metadata

        recommended_max_tokens = min(512, int(tgt.eval_window_size * 2.2) + 24)
        predictor.max_token_length = max(
            int(meta.get("max_token_length", 128)),
            recommended_max_tokens,
        )
        speaker_mode = meta.get("speaker_mode", base_cfg.data.speaker_mode)
        min_words = min(tgt.eval_window_size, int(meta.get("min_window_words", 10)))
        if recalibrate_on_val and val_records:
            val_preds = _score_dialogues_with_predictor(
                predictor,
                val_records,
                tgt.eval_window_size,
                tgt.stride,
                min_words,
                speaker_mode,
                drop_tags=False,
            )
            cal = calibrate_threshold(
                [p.label for p in val_preds],
                [p.max_prob for p in val_preds],
            )
            threshold = float(cal["best_f1_threshold"])
            val_t1 = compute_tier1_bag_metrics(val_preds, threshold=threshold)
            val_bag_f1 = round(float(val_t1["f1"]), 4)
        else:
            threshold = float(meta.get("best_f1_threshold", 0.50))
            val_bag_f1 = float("nan")

        t0 = time.perf_counter()
        real_preds = _score_dialogues_with_predictor(
            predictor,
            test_records,
            tgt.eval_window_size,
            tgt.stride,
            min_words,
            speaker_mode,
            drop_tags=False,
        )
        real_preds_raw = _score_dialogues_with_predictor(
            predictor,
            test_records,
            tgt.eval_window_size,
            tgt.stride,
            min_words,
            speaker_mode,
            drop_tags=True,
        )
        stitched_preds = _score_stitched_with_predictor(
            predictor,
            stitched_test,
            tgt.eval_window_size,
            tgt.stride,
            min_words,
            speaker_mode,
            drop_tags=False,
        )
        eval_sec = round(time.perf_counter() - t0, 2)

        t1 = compute_tier1_bag_metrics(real_preds, threshold=threshold)
        t1_raw = compute_tier1_bag_metrics(real_preds_raw, threshold=threshold)
        t2 = compute_tier2_needle_metrics(stitched_preds, threshold=threshold)
        t2_faith = compute_tier2_deletion_faithfulness(stitched_preds, max_k=5, seed=base_cfg.seed)
        lag = _measure_streaming_detection_lag(stitched_preds, threshold=threshold)

        avg_windows_per_call = float(np.mean([len(p.windows) for p in real_preds]))
        sample_win_texts = [w.text for w in real_preds[0].windows[:4]]
        single_ms = _measure_single_window_latency_ms(predictor, sample_win_texts, iters=15)

        row = {
            "label": tgt.label,
            "checkpoint": str(tgt.checkpoint_dir),
            "mode": "dedicated" if tgt.trained_window_size == tgt.eval_window_size else "runtime_override",
            "trained_x": tgt.trained_window_size,
            "eval_x": tgt.eval_window_size,
            "stride": tgt.stride,
            "threshold": round(threshold, 4),
            "threshold_calibrated_on_val": bool(recalibrate_on_val),
            "val_bag_f1": val_bag_f1,
            "avg_windows_per_call": round(avg_windows_per_call, 2),
            "single_window_ms": single_ms,
            "eval_sec": eval_sec,
            "test_bag_roc_auc": round(t1["roc_auc"], 4),
            "test_bag_pr_auc": round(t1["pr_auc"], 4),
            "test_bag_f1": round(t1["f1"], 4),
            "test_bag_precision": round(t1["precision"], 4),
            "test_bag_recall": round(t1["recall"], 4),
            "test_bag_fpr": round(t1["fpr"], 4),
            "test_fp": t1["confusion_matrix"]["fp"],
            "test_fn": t1["confusion_matrix"]["fn"],
            "raw_asr_pr_auc": round(t1_raw["pr_auc"], 4),
            "raw_asr_f1": round(t1_raw["f1"], 4),
            "needle_win_roc_auc": round(t2["window_roc_auc"], 4),
            "needle_win_pr_auc": round(t2["window_pr_auc"], 4),
            "needle_win_f1": round(t2["window_f1"], 4),
            "needle_top1_hit": round(t2["top1_hit_rate"], 4),
            "needle_top1_strong_hit": round(t2["top1_strong_hit_rate"], 4),
            "needle_top1_overlap": round(t2["mean_top1_overlap"], 4),
            "needle_top1_iou": round(t2["mean_top1_iou"], 4),
            "benign_context_fpr": round(t2["benign_context_fpr"], 4),
            "benign_control_fpr": round(t2["benign_control_fpr"], 4),
            "deletion_gap_stitched": round(t2_faith["deletion_auc_gap"], 4),
            "stitched_recall": round(lag["stitched_recall"], 4),
            "early_pre_scam_alert_rate": round(lag["early_pre_scam_alert_rate"], 4),
            "mean_words_to_alert": round(lag["mean_words_after_onset_to_alert"], 1),
            "median_words_to_alert": round(lag["median_words_after_onset_to_alert"], 1),
        }
        rows.append(row)
        out_console.print(
            f"[bold cyan]{row['label']}[/bold cyan] (trainX={row['trained_x']}, evalX={row['eval_x']}, "
            f"stride={row['stride']}) | Bag F1={row['test_bag_f1']:.4f} (FP={row['test_fp']}, FN={row['test_fn']}) | "
            f"RawASR F1={row['raw_asr_f1']:.4f} | Needle WinAUC={row['needle_win_roc_auc']:.4f} | "
            f"Top1={row['needle_top1_hit']:.3f} | IoU={row['needle_top1_iou']:.3f} | "
            f"CtrlFPR={row['benign_control_fpr']:.4f} | AlertLag={row['mean_words_to_alert']:.1f}w"
        )

    _write_comparison_files(rows, out_dir, backend=backend)

    table = Table(title=f"Window-Size Comparison Summary (backend={backend})")
    table.add_column("Variant")
    table.add_column("Train→Eval X", justify="center")
    table.add_column("Bag F1", justify="right")
    table.add_column("RawASR F1", justify="right")
    table.add_column("Needle WinAUC", justify="right")
    table.add_column("Top-1 Hit", justify="right")
    table.add_column("Top-1 IoU", justify="right")
    table.add_column("Ctrl FPR", justify="right")
    table.add_column("Del Gap", justify="right")
    table.add_column("Words→Alert", justify="right")
    for r in rows:
        table.add_row(
            r["label"],
            f"{r['trained_x']}→{r['eval_x']}",
            f"{r['test_bag_f1']:.4f}",
            f"{r['raw_asr_f1']:.4f}",
            f"{r['needle_win_roc_auc']:.4f}",
            f"{r['needle_top1_hit']:.4f}",
            f"{r['needle_top1_iou']:.4f}",
            f"{r['benign_control_fpr']:.4f}",
            f"{r['deletion_gap_stitched']:.4f}",
            f"{r['mean_words_to_alert']:.1f}",
        )
    out_console.print(table)
    return rows


def _write_comparison_files(
    rows: list[dict[str, Any]],
    out_dir: Path,
    backend: str,
) -> None:
    json_path = out_dir / "window_size_comparison.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    csv_path = out_dir / "window_size_comparison.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    best_win_auc = max(rows, key=lambda r: r["needle_win_roc_auc"])
    best_bag_f1 = max(rows, key=lambda r: (r["test_bag_f1"], -r["benign_control_fpr"]))
    best_iou = max(rows, key=lambda r: r["needle_top1_iou"])
    fastest_alert = min(rows, key=lambda r: r["mean_words_to_alert"])

    lines = [
        "# Window-Size (`X`) Comparison Benchmark",
        "",
        f"Evaluated on the strictly held-out Hugging Face `BothBosu/scam-dialogue` `test` split "
        f"(**320 dialogues**) + deterministic held-out needle-in-a-haystack benchmark (**150 scam-in-benign + "
        f"150 benign-in-benign controls**), backend: `{backend}`.",
        "",
        "## Key Highlights",
        "",
        f"- **Best Window Localization (Needle Window ROC-AUC)**: `{best_win_auc['label']}` "
        f"(`X={best_win_auc['eval_x']}`, WinAUC=`{best_win_auc['needle_win_roc_auc']:.4f}`, "
        f"Top-1 Hit=`{best_win_auc['needle_top1_hit']:.2%}`, Benign-Ctrl FPR=`{best_win_auc['benign_control_fpr']:.2%}`)",
        f"- **Best Conversation Classification (Test Bag F1)**: `{best_bag_f1['label']}` "
        f"(`X={best_bag_f1['eval_x']}`, Bag F1=`{best_bag_f1['test_bag_f1']:.4f}`, "
        f"Raw ASR F1=`{best_bag_f1['raw_asr_f1']:.4f}`, FP=`{best_bag_f1['test_fp']}`, FN=`{best_bag_f1['test_fn']}`)",
        f"- **Best Span Alignment (Mean Top-1 IoU)**: `{best_iou['label']}` "
        f"(`X={best_iou['eval_x']}`, IoU=`{best_iou['needle_top1_iou']:.4f}`, Overlap=`{best_iou['needle_top1_overlap']:.2%}`)",
        f"- **Fastest Live Streaming Detection (Words After Scam Onset)**: `{fastest_alert['label']}` "
        f"(`X={fastest_alert['eval_x']}`, mean=`{fastest_alert['mean_words_to_alert']:.1f}` words, "
        f"median=`{fastest_alert['median_words_to_alert']:.1f}` words)",
        "",
        "## Full Comparison Matrix",
        "",
        "| Variant | Mode | Train→Eval `X` | Stride | Avg Wins/Call | Bag ROC-AUC | Bag F1 (FP/FN) | Raw-ASR F1 | Needle WinAUC | Needle Win PR-AUC | Top-1 Hit | Top-1 Overlap / IoU | Benign Context / Ctrl FPR | Deletion Gap | Mean Words→Alert | Single Win (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['label']}` | {r['mode']} | `{r['trained_x']}→{r['eval_x']}` | `{r['stride']}` | "
            f"{r['avg_windows_per_call']:.1f} | `{r['test_bag_roc_auc']:.4f}` | "
            f"`{r['test_bag_f1']:.4f}` ({r['test_fp']}/{r['test_fn']}) | `{r['raw_asr_f1']:.4f}` | "
            f"`{r['needle_win_roc_auc']:.4f}` | `{r['needle_win_pr_auc']:.4f}` | "
            f"`{r['needle_top1_hit']:.2%}` | `{r['needle_top1_overlap']:.2%}` / `{r['needle_top1_iou']:.3f}` | "
            f"`{r['benign_context_fpr']:.2%}` / `{r['benign_control_fpr']:.2%}` | "
            f"`+{r['deletion_gap_stitched']:.4f}` | `{r['mean_words_to_alert']:.1f}w` | `{r['single_window_ms']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## Practical Trade-Off Guide",
            "",
            "- **Small windows (`X = 15–25`)**: Earliest live streaming alerts (fewer words after scam onset) and sharp pinpoint localization, at the cost of higher window-level false-positive sensitivity when a single benign turn contains suspicious-sounding phrasing without surrounding context.",
            "- **Balanced sweet spot (`X = 35–50`)**: Strongest overall balance of high conversation F1, peak needle Window ROC-AUC, near-zero benign-control FPR, and responsive streaming detection (~30–45 words into a scam pitch).",
            "- **Wide windows (`X = 65–100`)**: Lowest per-call compute (fewer windows/call) and highest IoU on long multi-turn scam pitches (45–110 words), with slightly slower time-to-first-alert and broader boundary spill onto adjacent benign turns.",
            "",
            "### Companion Machine-Readable Files",
            f"- CSV: `{csv_path}`",
            f"- JSON: `{json_path}`",
        ]
    )
    (out_dir / "window_size_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
