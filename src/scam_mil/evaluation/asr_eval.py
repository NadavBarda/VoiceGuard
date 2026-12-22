"""ASR robustness stress tests: synthetic WER sweeps and real robocall Whisper end-to-end evaluation."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, Field

from scam_mil.audio.robocall_loader import RobocallSample
from scam_mil.audio.whisper_pipeline import (
    TranscriberProtocol,
    TranscriptionResult,
    summarize_latencies_ms,
)
from scam_mil.data.asr_noise import apply_asr_noise, compute_wer
from scam_mil.data.preprocessing import format_dialogue
from scam_mil.data.windowing import slice_windows
from scam_mil.evaluation.metrics import DialoguePrediction, compute_tier1_bag_metrics

if TYPE_CHECKING:
    from scam_mil.data.dataset import DialogueRecord
    from scam_mil.inference.predictor import WindowPredictor

logger = logging.getLogger(__name__)

ALERT_TARGET_SEC = 20.0
DEFAULT_WORDS_PER_SEC = 2.5  # ~150 wpm conversational / robocall speech rate fallback
_SWEEP_METRICS: tuple[str, ...] = (
    "recall",
    "fpr",
    "roc_auc",
    "pr_auc",
    "f1",
    "precision",
)


class ASRBenchConfig(BaseModel):
    wer_levels: tuple[float, ...] = (0.0, 0.10, 0.20)
    whisper_model: str = "base.en"
    robocall_max_samples: int = Field(default=150, ge=1)
    chunk_sec: float = Field(default=3.0, gt=0.0)
    seed: int = 42


# ---------------------------------------------------------------------------
# Shared scoring
# ---------------------------------------------------------------------------


def _score_texts(
    predictor: WindowPredictor,
    texts: Sequence[str],
    labels: Sequence[int],
    types: Sequence[str],
    window_size: int,
    stride: int,
    speaker_mode: str = "keep",
    batch_size: int = 32,
) -> list[DialoguePrediction]:
    formatted_all = []
    windows_all = []
    flat: list[str] = []
    for text in texts:
        formatted = format_dialogue(text, speaker_mode=speaker_mode)  # type: ignore[arg-type]
        windows = slice_windows(
            formatted, window_size=window_size, stride=stride, right_align_tail=True
        )
        formatted_all.append(formatted)
        windows_all.append(windows)
        flat.extend(w.text for w in windows)

    flat_probs = (
        [
            float(p)
            for p in np.asarray(
                predictor.predict_proba(flat, batch_size=batch_size)
            ).reshape(-1)
        ]
        if flat
        else []
    )
    preds: list[DialoguePrediction] = []
    cursor = 0
    for i, (formatted, windows) in enumerate(zip(formatted_all, windows_all)):
        probs = flat_probs[cursor : cursor + len(windows)]
        cursor += len(windows)
        preds.append(
            DialoguePrediction(
                idx=i,
                label=int(labels[i]),
                type=str(types[i]),
                formatted=formatted,
                windows=windows,
                window_probs=probs,
                max_prob=max(probs) if probs else 0.0,
            )
        )
    return preds


def _clean_float(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _sanitize(obj: Any) -> Any:
    """Recursively convert NaN/inf to None and numpy / Path types to JSON-native values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.generic):
        return _clean_float(obj.item())
    if isinstance(obj, Path):
        return obj.as_posix()
    return _clean_float(obj)


def _level_key(wer: float) -> str:
    return f"wer_{wer:.2f}"


def _delta(a: float, b: float) -> float:
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return round(float(a) - float(b), 6)


# ---------------------------------------------------------------------------
# Synthetic WER sweep
# ---------------------------------------------------------------------------


def run_synthetic_wer_sweep(
    predictor: WindowPredictor,
    records_by_corpus: Mapping[str, Sequence[DialogueRecord]],
    threshold: float,
    wer_levels: Sequence[float] = (0.0, 0.10, 0.20),
    window_size: int = 50,
    stride: int = 20,
    seed: int = 42,
    preserve_speaker_tags: bool = False,
    speaker_mode: str = "keep",
) -> dict[str, Any]:
    """Score every corpus at every synthetic WER level and report degradation vs. clean text.

    WER 0.0 is the untouched transcript (the detector's training distribution). Each noisy
    level applies `apply_asr_noise` (lower-casing, punctuation stripping, speaker tags
    dropped unless `preserve_speaker_tags`, and word-level deletions / confusions / fillers)
    with a per-record seed, so a sweep is exactly reproducible. Both scam Recall and benign
    FPR are reported because ASR noise can push either direction: it can erase scam cues or
    inject confusable tokens into benign calls.
    """
    levels = sorted({float(w) for w in wer_levels})
    if not levels:
        raise ValueError("wer_levels must not be empty")
    ref_level = levels[0]

    corpora: dict[str, Any] = {}
    for corpus_name, records in records_by_corpus.items():
        records = list(records)
        labels = [int(r.label) for r in records]
        types = [str(getattr(r, "type", "unknown")) for r in records]
        level_metrics: dict[str, dict[str, Any]] = {}

        for level_idx, wer in enumerate(levels):
            if wer <= 0.0:
                texts = [r.dialogue for r in records]
                empirical = [0.0] * len(records)
            else:
                texts = []
                empirical = []
                for i, rec in enumerate(records):
                    rng = random.Random(
                        seed * 1_000_003
                        + level_idx * 7_919
                        + int(getattr(rec, "idx", i)) * 31
                        + i
                    )
                    noisy = apply_asr_noise(
                        rec.dialogue,
                        wer=wer,
                        preserve_speaker_tags=preserve_speaker_tags,
                        rng=rng,
                    )
                    texts.append(noisy)
                    empirical.append(compute_wer(rec.dialogue, noisy))

            preds = _score_texts(
                predictor,
                texts,
                labels,
                types,
                window_size,
                stride,
                speaker_mode=speaker_mode,
            )
            tier1 = (
                compute_tier1_bag_metrics(preds, threshold=threshold) if preds else {}
            )
            level_metrics[_level_key(wer)] = {
                "wer_level": wer,
                "empirical_wer_mean": round(float(np.mean(empirical)), 5)
                if empirical
                else float("nan"),
                "num_dialogues": len(preds),
                "num_scam": int(sum(labels)),
                "num_benign": int(len(labels) - sum(labels)),
                **{m: tier1.get(m, float("nan")) for m in _SWEEP_METRICS},
                "confusion_matrix": tier1.get("confusion_matrix", {}),
                "mean_scam_max_prob": _mean(
                    [p.max_prob for p in preds if p.label == 1]
                ),
                "mean_benign_max_prob": _mean(
                    [p.max_prob for p in preds if p.label == 0]
                ),
            }

        ref = level_metrics[_level_key(ref_level)]
        degradation = {
            key: {f"delta_{m}": _delta(vals[m], ref[m]) for m in _SWEEP_METRICS}
            for key, vals in level_metrics.items()
            if key != _level_key(ref_level)
        }
        corpora[corpus_name] = {
            "levels": level_metrics,
            "degradation_vs_clean": degradation,
        }

    summary: dict[str, Any] = {}
    if corpora and len(levels) > 1:
        worst = _level_key(levels[-1])
        recall_drops = {
            c: v["degradation_vs_clean"][worst]["delta_recall"]
            for c, v in corpora.items()
        }
        fpr_rises = {
            c: v["degradation_vs_clean"][worst]["delta_fpr"] for c, v in corpora.items()
        }
        summary = {
            "worst_level": worst,
            "delta_recall_at_worst": recall_drops,
            "delta_fpr_at_worst": fpr_rises,
        }

    return {
        "config": {
            "wer_levels": levels,
            "reference_level": ref_level,
            "threshold": float(threshold),
            "window_size": window_size,
            "stride": stride,
            "seed": seed,
            "preserve_speaker_tags": preserve_speaker_tags,
        },
        "corpora": corpora,
        "summary": summary,
    }


def _mean(values: Sequence[float]) -> float:
    return round(float(np.mean(values)), 5) if len(values) else float("nan")


# ---------------------------------------------------------------------------
# Real robocall audio -> Whisper -> detector
# ---------------------------------------------------------------------------


def _measure_detector_window_ms(
    predictor: WindowPredictor, sample_text: str, iters: int = 10
) -> float:
    for _ in range(2):
        predictor.predict_proba([sample_text], batch_size=1)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        predictor.predict_proba([sample_text], batch_size=1)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(times)), 3)


def _score_distribution(scores: Sequence[float]) -> dict[str, Any]:
    if not scores:
        return {"count": 0}
    arr = np.asarray(scores, dtype=np.float64)
    hist, edges = np.histogram(arr, bins=10, range=(0.0, 1.0))
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std()), 5),
        "min": round(float(arr.min()), 5),
        "p10": round(float(np.percentile(arr, 10)), 5),
        "p25": round(float(np.percentile(arr, 25)), 5),
        "median": round(float(np.median(arr)), 5),
        "p75": round(float(np.percentile(arr, 75)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
        "max": round(float(arr.max()), 5),
        "histogram": {
            "bin_edges": [round(float(e), 2) for e in edges],
            "counts": [int(c) for c in hist],
        },
    }


def run_robocall_whisper_eval(
    predictor: WindowPredictor,
    samples: Sequence[RobocallSample],
    transcriber: TranscriberProtocol | None,
    threshold: float,
    window_size: int = 50,
    stride: int = 20,
    onnx_window_ms: float | None = None,
    transcripts: Mapping[str, TranscriptionResult | str] | None = None,
    chunk_sec: float = 3.0,
    streaming_benchmark: Mapping[str, Any] | None = None,
    alert_target_sec: float = ALERT_TARGET_SEC,
    speaker_mode: str = "keep",
) -> dict[str, Any]:
    """Out-of-distribution robocall evaluation: audio -> Whisper -> sliding-window detector.

    Transcript source per sample, in priority order: `transcripts[sample_id]` (pre-computed /
    cached), then `transcriber.transcribe_file(...)` when audio exists, then the dataset's
    reference transcript (text-only mode; no empirical WER can be measured then).

    Latency budget (one streaming step = one new audio chunk):
      - `whisper_chunk_mean_ms` / `whisper_chunk_p95_ms` from `streaming_benchmark`
        (`FasterWhisperTranscriber.benchmark_chunked_streaming`), else per-result
        `chunk_latencies_ms`, else estimated as `mean_rtf * chunk_sec`.
      - `detector_window_ms` = `onnx_window_ms` when given, else measured on `predictor`.
      - `total_step_ms` = p95 Whisper chunk latency + detector window latency.
      - `estimated_words_to_alert_sec` (median over alerted calls) = time until the first
        alerting window's last word is spoken (from each call's measured speech rate),
        rounded up to the chunk boundary, plus `total_step_ms`. Compared to `alert_target_sec`.
        This is conservative: it assumes the detector only scores completed windows (calls
        shorter than `window_size` therefore alert only once fully spoken), whereas a
        streaming deployment scoring growing partial windows can alert earlier.
    """
    transcripts = transcripts or {}
    per_sample: list[dict[str, Any]] = []
    texts: list[str] = []
    kept: list[RobocallSample] = []
    results: list[TranscriptionResult] = []
    skipped = 0

    for sample in samples:
        text: str | None = None
        source = "none"
        result: TranscriptionResult | None = None
        pre = transcripts.get(sample.sample_id)
        if isinstance(pre, TranscriptionResult):
            result, text, source = pre, pre.text, "cached_whisper"
        elif isinstance(pre, str):
            text, source = pre, "provided_text"
        elif (
            transcriber is not None
            and sample.audio_path is not None
            and Path(sample.audio_path).is_file()
        ):
            try:
                result = transcriber.transcribe_file(
                    Path(sample.audio_path), sample.sample_id
                )
                text, source = result.text, "whisper"
            except Exception as exc:  # noqa: BLE001 - corrupt audio must not abort the evaluation
                logger.warning("Whisper failed on %s: %s", sample.sample_id, exc)
        if text is None and sample.reference_transcript:
            text, source = sample.reference_transcript, "reference"
        if not text or not text.strip():
            skipped += 1
            continue

        if result is not None:
            results.append(result)
        wer = (
            compute_wer(sample.reference_transcript, text)
            if sample.reference_transcript and source != "reference"
            else None
        )
        kept.append(sample)
        texts.append(text)
        per_sample.append(
            {
                "sample_id": sample.sample_id,
                "campaign": sample.campaign,
                "label": int(sample.label),
                "transcript_source": source,
                "num_words": len(text.split()),
                "audio_duration_sec": result.audio_duration_sec
                if result is not None
                else None,
                "rtf": result.rtf if result is not None else None,
                "wer_vs_reference": round(wer, 5) if wer is not None else None,
            }
        )

    if skipped:
        logger.warning(
            "Robocall eval: skipped %d samples with no usable transcript.", skipped
        )

    preds = _score_texts(
        predictor,
        texts,
        [s.label for s in kept],
        [s.campaign for s in kept],
        window_size,
        stride,
        speaker_mode=speaker_mode,
    )

    # --- latency budget -------------------------------------------------------
    if streaming_benchmark and streaming_benchmark.get("num_chunks"):
        chunk_mean = float(streaming_benchmark["mean_ms"])
        chunk_p95 = float(streaming_benchmark["p95_ms"])
        chunk_sec = float(streaming_benchmark.get("chunk_sec", chunk_sec))
        whisper_source = "chunked_streaming_benchmark"
    else:
        chunk_lat = [x for r in results for x in r.chunk_latencies_ms]
        if chunk_lat:
            summ = summarize_latencies_ms(chunk_lat)
            chunk_mean, chunk_p95 = float(summ["mean_ms"]), float(summ["p95_ms"])
            whisper_source = "transcription_chunk_latencies"
        else:
            rtfs = [
                r.rtf for r in results if r.rtf is not None and math.isfinite(r.rtf)
            ]
            if rtfs:
                chunk_mean = float(np.mean(rtfs)) * chunk_sec * 1000.0
                chunk_p95 = float(np.percentile(rtfs, 95)) * chunk_sec * 1000.0
                whisper_source = "estimated_from_full_file_rtf"
            else:
                chunk_mean = chunk_p95 = float("nan")
                whisper_source = "unavailable"

    if onnx_window_ms is not None:
        detector_ms = float(onnx_window_ms)
        detector_source = "onnx_benchmark"
    elif texts:
        sample_window = next((p.windows[0].text for p in preds if p.windows), texts[0])
        detector_ms = _measure_detector_window_ms(predictor, sample_window)
        detector_source = "measured_predictor"
    else:
        detector_ms = float("nan")
        detector_source = "unavailable"

    whisper_step = chunk_p95 if math.isfinite(chunk_p95) else 0.0
    total_step_ms = whisper_step + (detector_ms if math.isfinite(detector_ms) else 0.0)
    step_overhead_sec = total_step_ms / 1000.0

    alert_secs: list[float] = []
    alert_words: list[int] = []
    for row, pred, _sample in zip(per_sample, preds, kept):
        row["max_prob"] = round(float(pred.max_prob), 5)
        row["alerted"] = bool(pred.max_prob >= threshold)
        first = next(
            (w for w, p in zip(pred.windows, pred.window_probs) if p >= threshold), None
        )
        row["words_to_alert"] = first.word_end if first is not None else None
        row["alert_sec"] = None
        if first is None:
            continue
        dur = row.get("audio_duration_sec")
        n_words = max(1, pred.formatted.num_words)
        words_per_sec = n_words / dur if dur else DEFAULT_WORDS_PER_SEC
        spoken_sec = first.word_end / max(words_per_sec, 1e-6)
        buffered_sec = math.ceil(spoken_sec / chunk_sec) * chunk_sec
        alert_sec = buffered_sec + step_overhead_sec
        row["alert_sec"] = round(alert_sec, 3)
        alert_secs.append(alert_sec)
        alert_words.append(first.word_end)

    n = len(preds)
    detected = sum(1 for p in preds if p.max_prob >= threshold)
    positives = [p for p in preds if p.label == 1]
    recall = (
        sum(1 for p in positives if p.max_prob >= threshold) / len(positives)
        if positives
        else float("nan")
    )

    by_campaign: dict[str, dict[str, Any]] = {}
    for row in per_sample:
        bucket = by_campaign.setdefault(row["campaign"], {"count": 0, "alerted": 0})
        bucket["count"] += 1
        bucket["alerted"] += int(row.get("alerted", False))
    for bucket in by_campaign.values():
        bucket["recall"] = round(bucket["alerted"] / bucket["count"], 4)

    wers = [
        r["wer_vs_reference"] for r in per_sample if r["wer_vs_reference"] is not None
    ]
    rtfs_all = [
        r["rtf"] for r in per_sample if r["rtf"] is not None and math.isfinite(r["rtf"])
    ]
    est_alert = float(np.median(alert_secs)) if alert_secs else float("nan")

    latency_budget = {
        "chunk_sec": float(chunk_sec),
        "whisper_latency_source": whisper_source,
        "whisper_chunk_mean_ms": round(chunk_mean, 3)
        if math.isfinite(chunk_mean)
        else float("nan"),
        "whisper_chunk_p95_ms": round(chunk_p95, 3)
        if math.isfinite(chunk_p95)
        else float("nan"),
        "detector_latency_source": detector_source,
        "detector_window_ms": round(detector_ms, 3)
        if math.isfinite(detector_ms)
        else float("nan"),
        "total_step_ms": round(total_step_ms, 3),
        "real_time_feasible": bool(total_step_ms < chunk_sec * 1000.0)
        if math.isfinite(chunk_p95)
        else None,
        "estimated_words_to_alert_sec": round(est_alert, 3)
        if alert_secs
        else float("nan"),
        "alert_sec_mean": round(float(np.mean(alert_secs)), 3)
        if alert_secs
        else float("nan"),
        "alert_sec_p90": round(float(np.percentile(alert_secs, 90)), 3)
        if alert_secs
        else float("nan"),
        "words_to_alert_median": float(np.median(alert_words))
        if alert_words
        else float("nan"),
        "alert_target_sec": float(alert_target_sec),
        "meets_alert_target": bool(est_alert <= alert_target_sec)
        if alert_secs
        else None,
    }

    return {
        "config": {
            "threshold": float(threshold),
            "window_size": window_size,
            "stride": stride,
            "chunk_sec": float(chunk_sec),
            "transcriber": (
                {
                    "model_size": getattr(transcriber, "model_size", None),
                    "device": getattr(transcriber, "device", None),
                    "compute_type": getattr(transcriber, "compute_type", None),
                }
                if transcriber is not None
                else None
            ),
        },
        "num_samples": n,
        "num_skipped": skipped,
        "num_campaigns": len(by_campaign),
        "recall": round(recall, 5) if math.isfinite(recall) else recall,
        "num_alerted": detected,
        "transcript_sources": {
            s: sum(1 for r in per_sample if r["transcript_source"] == s)
            for s in sorted({r["transcript_source"] for r in per_sample})
        },
        "empirical_wer": {
            "count": len(wers),
            "mean": _mean(wers),
            "median": round(float(np.median(wers)), 5) if wers else float("nan"),
            "note": "WER vs the dataset's Whisper-medium transcript (silver reference, not human labels).",
        },
        "full_file_rtf": {
            "count": len(rtfs_all),
            "mean": _mean(rtfs_all),
            "p95": round(float(np.percentile(rtfs_all, 95)), 5)
            if rtfs_all
            else float("nan"),
        },
        "score_distribution": _score_distribution([p.max_prob for p in preds]),
        "per_campaign": dict(sorted(by_campaign.items())),
        "latency_budget": latency_budget,
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return (
            "n/a" if not math.isfinite(float(value)) else f"{float(value):.{digits}f}"
        )
    return str(value)


def _render_sweep_md(sweep: Mapping[str, Any]) -> list[str]:
    lines = ["## Synthetic WER sweep", ""]
    cfg = sweep.get("config", {})
    lines.append(
        f"Threshold {_fmt(cfg.get('threshold'))}, window {cfg.get('window_size')} words / stride {cfg.get('stride')}, "
        f"seed {cfg.get('seed')}."
    )
    lines.append("")
    for corpus, data in sweep.get("corpora", {}).items():
        lines += [f"### {corpus}", ""]
        lines.append(
            "| WER level | Empirical WER | Recall | FPR | ROC-AUC | PR-AUC | F1 | Precision | ΔRecall | ΔFPR |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        deg = data.get("degradation_vs_clean", {})
        for key, m in data.get("levels", {}).items():
            d = deg.get(key, {})
            lines.append(
                f"| {_fmt(m.get('wer_level'), 2)} | {_fmt(m.get('empirical_wer_mean'))} | {_fmt(m.get('recall'))} | "
                f"{_fmt(m.get('fpr'))} | {_fmt(m.get('roc_auc'))} | {_fmt(m.get('pr_auc'))} | {_fmt(m.get('f1'))} | "
                f"{_fmt(m.get('precision'))} | {_fmt(d.get('delta_recall', 0.0) if d else 0.0)} | "
                f"{_fmt(d.get('delta_fpr', 0.0) if d else 0.0)} |"
            )
        lines.append("")
    return lines


def _render_robocall_md(rob: Mapping[str, Any]) -> list[str]:
    lb = rob.get("latency_budget", {})
    wer = rob.get("empirical_wer", {})
    lines = [
        "## Real robocall audio (Whisper → detector)",
        "",
        (
            f"- Samples: {rob.get('num_samples')} across {rob.get('num_campaigns')} campaigns "
            f"(skipped {rob.get('num_skipped')}); transcript sources: {rob.get('transcript_sources')}"
        ),
        f"- OOD robocall recall: **{_fmt(rob.get('recall'))}** ({rob.get('num_alerted')} alerted)",
        (
            f"- Empirical WER vs reference: mean {_fmt(wer.get('mean'))}, median {_fmt(wer.get('median'))} "
            f"(n={wer.get('count')}). {wer.get('note', '')}"
        ),
        (
            f"- Full-file RTF: mean {_fmt(rob.get('full_file_rtf', {}).get('mean'))}, "
            f"p95 {_fmt(rob.get('full_file_rtf', {}).get('p95'))}"
        ),
        "",
        "### End-to-end latency budget",
        "",
        "| Component | Value |",
        "|---|---|",
        f"| Whisper chunk ({_fmt(lb.get('chunk_sec'), 1)} s) mean | {_fmt(lb.get('whisper_chunk_mean_ms'), 1)} ms |",
        f"| Whisper chunk p95 | {_fmt(lb.get('whisper_chunk_p95_ms'), 1)} ms |",
        f"| Detector window | {_fmt(lb.get('detector_window_ms'), 1)} ms ({lb.get('detector_latency_source')}) |",
        f"| Total per step (p95) | {_fmt(lb.get('total_step_ms'), 1)} ms |",
        f"| Real-time feasible | {_fmt(lb.get('real_time_feasible'))} |",
        f"| Estimated time to alert (median) | {_fmt(lb.get('estimated_words_to_alert_sec'), 1)} s |",
        f"| Target | ≤ {_fmt(lb.get('alert_target_sec'), 1)} s → {_fmt(lb.get('meets_alert_target'))} |",
        "",
    ]
    dist = rob.get("score_distribution", {})
    if dist.get("count"):
        lines.append(
            f"Max-window score distribution: mean {_fmt(dist.get('mean'))}, p10 {_fmt(dist.get('p10'))}, "
            f"median {_fmt(dist.get('median'))}, p90 {_fmt(dist.get('p90'))}."
        )
        lines.append("")
    campaigns = rob.get("per_campaign", {})
    if campaigns:
        lines += [
            "### Recall by campaign",
            "",
            "| Campaign | Calls | Recall |",
            "|---|---|---|",
        ]
        for name, c in sorted(
            campaigns.items(), key=lambda kv: (-kv[1]["count"], kv[0])
        ):
            lines.append(f"| {name} | {c['count']} | {_fmt(c['recall'])} |")
        lines.append("")
    return lines


def render_asr_benchmark_markdown(
    report: Mapping[str, Any], title: str = "ASR robustness benchmark"
) -> str:
    """Markdown summary of a report holding `synthetic_wer_sweep` and/or `robocall_whisper` sections.

    A bare sweep or robocall result (as returned by the run_* functions) is also accepted.
    """
    sections: dict[str, Any] = dict(report)
    if "corpora" in report:
        sections = {"synthetic_wer_sweep": report}
    elif "latency_budget" in report:
        sections = {"robocall_whisper": report}
    lines = [f"# {title}", ""]
    if "synthetic_wer_sweep" in sections:
        lines += _render_sweep_md(sections["synthetic_wer_sweep"])
    if "robocall_whisper" in sections:
        lines += _render_robocall_md(sections["robocall_whisper"])
    return "\n".join(lines).rstrip() + "\n"


def save_asr_benchmark_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
    stem: str = "asr_benchmark",
    title: str = "ASR robustness benchmark",
) -> dict[str, Path]:
    """Write `<stem>.json` (NaN -> null) and `<stem>.md`; returns their paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(
        json.dumps(_sanitize(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path.write_text(
        render_asr_benchmark_markdown(report, title=title), encoding="utf-8"
    )
    return {"json": json_path, "markdown": md_path}
