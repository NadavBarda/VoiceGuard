"""Zero-shot / fine-tuned out-of-domain (OOD) evaluation across corpora + TF-IDF OOD baseline.

Every corpus test split is scored with standalone window inference (max window prob as
the call score) at two operating points:

* ``source_threshold`` – the threshold calibrated on the *source* validation set
  (true zero-shot deployment setting), and
* ``target_val_threshold`` – best-F1 threshold calibrated on the target corpus ``val``
  split (diagnostic upper bound: how much is a calibration shift vs. ranking failure).
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scam_mil.data.corpora import (
    SOURCE_BOTHBOSU,
    SOURCE_FRAUD_CALL,
    SOURCE_MENAATTIA,
    CorpusRecord,
)
from scam_mil.data.multi_corpus import MultiCorpusSplits, as_caller_turns
from scam_mil.data.preprocessing import format_dialogue, format_turns, parse_turns
from scam_mil.data.stitching import (
    StitchedSample,
    create_stitched_benign_control,
    create_stitched_scam_dialogue,
)
from scam_mil.data.windowing import slice_windows
from scam_mil.evaluation.metrics import (
    DialoguePrediction,
    calibrate_threshold,
    compute_tier2_needle_metrics,
)

SpeakerMode = Literal["keep", "strip", "caller_only"]

FRAUD_RAW = "fraud_call_raw"
FRAUD_STITCHED = "fraud_call_stitched"
_EXCERPT_CHARS = 280


# --------------------------------------------------------------------------------------
# Metric helpers
# --------------------------------------------------------------------------------------


def binary_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= threshold).astype(np.int32)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    two_class = len(set(y.tolist())) == 2
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n": len(y),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, s)) if two_class else float("nan"),
        "pr_auc": float(average_precision_score(y, s)) if two_class else float("nan"),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _top_window_text(pred: DialoguePrediction) -> tuple[str, int]:
    if not pred.windows or not pred.window_probs:
        return pred.formatted.rendered_text, -1
    best = int(np.argmax(pred.window_probs))
    return pred.windows[best].text, best


def error_excerpts(
    preds: Sequence[DialoguePrediction],
    threshold: float,
    k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Top-k most confident false positives and false negatives with top-window excerpts."""
    fps = sorted((p for p in preds if p.label == 0 and p.max_prob >= threshold), key=lambda p: -p.max_prob)
    fns = sorted((p for p in preds if p.label == 1 and p.max_prob < threshold), key=lambda p: p.max_prob)

    def _fmt(p: DialoguePrediction) -> dict[str, Any]:
        text, win_idx = _top_window_text(p)
        return {
            "idx": p.idx,
            "type": p.type,
            "score": round(float(p.max_prob), 4),
            "top_window_idx": win_idx,
            "num_windows": len(p.windows),
            "excerpt": text[:_EXCERPT_CHARS] + ("..." if len(text) > _EXCERPT_CHARS else ""),
        }

    return {"top_fp": [_fmt(p) for p in fps[:k]], "top_fn": [_fmt(p) for p in fns[:k]]}


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.generic):
        return _sanitize(obj.item())
    return obj


def _fmt_num(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


# --------------------------------------------------------------------------------------
# Short-call stitching benchmark
# --------------------------------------------------------------------------------------


def build_short_call_stitched_benchmark(
    short_records: Sequence[CorpusRecord],
    host_records: Sequence[CorpusRecord],
    seed: int = 42,
    speaker_mode: SpeakerMode = "keep",
    needle_min_words: int = 45,
    needle_max_words: int = 110,
    max_per_class: int | None = None,
) -> list[StitchedSample]:
    """Splice short scams (label 1) and short benign calls (matched controls, label 0) into
    multi-turn benign hosts. All inputs must come from the same split (no leakage)."""
    rng = random.Random(seed)
    hosts = [
        (parse_turns(r.dialogue), r.type)
        for r in host_records
        if r.label == 0
    ]
    hosts = [h for h in hosts if len(h[0]) >= 2] or hosts
    if not hosts:
        return []
    scams = sorted((r for r in short_records if r.label == 1), key=lambda r: r.idx)
    benign = sorted((r for r in short_records if r.label == 0), key=lambda r: r.idx)
    if max_per_class is not None:
        scams = rng.sample(scams, min(max_per_class, len(scams)))
        benign = rng.sample(benign, min(max_per_class, len(benign)))

    samples: list[StitchedSample] = []
    for r in scams:
        host_turns, host_type = rng.choice(hosts)
        samples.append(
            create_stitched_scam_dialogue(
                benign_turns=host_turns,
                scam_turns=as_caller_turns(parse_turns(r.dialogue)),
                rng=rng,
                benign_type=host_type,
                scam_type=r.type,
                needle_min_words=needle_min_words,
                needle_max_words=needle_max_words,
                speaker_mode=speaker_mode,
            )
        )
    for r in benign:
        host_turns, host_type = rng.choice(hosts)
        samples.append(
            create_stitched_benign_control(
                benign_a_turns=host_turns,
                benign_b_turns=as_caller_turns(parse_turns(r.dialogue)),
                rng=rng,
                type_a=host_type,
                type_b=r.type,
                needle_min_words=needle_min_words,
                needle_max_words=needle_max_words,
                speaker_mode=speaker_mode,
            )
        )
    return samples


# --------------------------------------------------------------------------------------
# OOD suite
# --------------------------------------------------------------------------------------


def _corpus_label(source: str) -> str:
    return FRAUD_RAW if source == SOURCE_FRAUD_CALL else source


def _evaluate_block(
    name: str,
    test_preds: Sequence[DialoguePrediction],
    val_preds: Sequence[DialoguePrediction] | None,
    source_threshold: float,
) -> dict[str, Any]:
    labels = [p.label for p in test_preds]
    scores = [p.max_prob for p in test_preds]
    if val_preds and len({p.label for p in val_preds}) == 2:
        target_thr = float(
            calibrate_threshold([p.label for p in val_preds], [p.max_prob for p in val_preds])["best_f1_threshold"]
        )
        target_src = "target_val"
    else:
        target_thr = float(source_threshold)
        target_src = "fallback_source (target val unavailable or single-class)"
    return {
        "corpus": name,
        "zero_shot": binary_metrics(labels, scores, source_threshold),
        "target_val_calibrated": binary_metrics(labels, scores, target_thr),
        "target_val_threshold": target_thr,
        "target_threshold_source": target_src,
        "errors_at_source_threshold": error_excerpts(test_preds, source_threshold, k=5),
        "errors_at_target_threshold": error_excerpts(test_preds, target_thr, k=5),
    }


def evaluate_ood_suite(
    predictor: Any,
    splits: MultiCorpusSplits,
    output_dir: str | Path,
    source_threshold: float,
    window_size: int = 50,
    stride: int = 20,
    include_stitched_fraud: bool = True,
    console: Any | None = None,
    min_window_words: int = 10,
    speaker_mode: SpeakerMode = "keep",
    seed: int = 42,
    host_sources: Sequence[str] = (SOURCE_BOTHBOSU, SOURCE_MENAATTIA),
    max_stitched_per_class: int | None = None,
    needle_min_words: int = 45,
    needle_max_words: int = 110,
) -> dict[str, Any]:
    """Evaluate a window predictor on every corpus test split (+ stitched short-call fraud)."""
    from scam_mil.training.trainer import (
        _score_dialogues_with_predictor,
        _score_stitched_with_predictor,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    test_by = splits.by_source("test")
    val_by = splits.by_source("val")

    def _score(records: Sequence[CorpusRecord]) -> list[DialoguePrediction]:
        if not records:
            return []
        return _score_dialogues_with_predictor(
            predictor,
            [r.to_dialogue_record() for r in records],
            window_size,
            stride,
            min_window_words,
            speaker_mode,
            drop_tags=False,
        )

    def _score_st(samples: Sequence[StitchedSample]) -> list[DialoguePrediction]:
        if not samples:
            return []
        return _score_stitched_with_predictor(
            predictor, samples, window_size, stride, min_window_words, speaker_mode, drop_tags=False
        )

    corpora: dict[str, dict[str, Any]] = {}
    for source in sorted(test_by):
        test_preds = _score(test_by[source])
        val_preds = _score(val_by.get(source, []))
        corpora[_corpus_label(source)] = _evaluate_block(
            _corpus_label(source), test_preds, val_preds, source_threshold
        )

    if include_stitched_fraud and SOURCE_FRAUD_CALL in test_by:

        def _bench(split_by: Mapping[str, list[CorpusRecord]], bench_seed: int) -> list[StitchedSample]:
            hosts = [r for s in host_sources for r in split_by.get(s, [])]
            return build_short_call_stitched_benchmark(
                split_by.get(SOURCE_FRAUD_CALL, []),
                hosts,
                seed=bench_seed,
                speaker_mode=speaker_mode,
                needle_min_words=needle_min_words,
                needle_max_words=needle_max_words,
                max_per_class=max_stitched_per_class,
            )

        test_st = _score_st(_bench(test_by, seed + 303))
        if test_st:
            val_st = _score_st(_bench(val_by, seed + 304))
            block = _evaluate_block(FRAUD_STITCHED, test_st, val_st, source_threshold)
            block["needle_localization_at_source_threshold"] = compute_tier2_needle_metrics(
                test_st, threshold=source_threshold
            )
            corpora[FRAUD_STITCHED] = block

    def _macro(key: str, metric: str) -> float:
        vals = [c[key][metric] for c in corpora.values() if not math.isnan(c[key][metric])]
        return float(np.mean(vals)) if vals else float("nan")

    summary: dict[str, Any] = {
        "source_threshold": float(source_threshold),
        "window_size": window_size,
        "stride": stride,
        "speaker_mode": speaker_mode,
        "split_fingerprint": splits.data_audit.get("fingerprint"),
        "corpora": corpora,
        "macro": {
            regime: {m: _macro(regime, m) for m in ("roc_auc", "pr_auc", "f1", "fpr")}
            for regime in ("zero_shot", "target_val_calibrated")
        },
    }
    clean = _sanitize(summary)
    (out / "ood_eval_summary.json").write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "ood_eval_report.md").write_text(render_ood_report(summary), encoding="utf-8")
    clean["summary_path"] = str(out / "ood_eval_summary.json")
    clean["report_path"] = str(out / "ood_eval_report.md")

    if console is not None:
        from rich.table import Table

        table = Table(title=f"OOD evaluation (source thr={source_threshold:.3f}, X={window_size})")
        for col in ("Corpus", "ROC-AUC", "PR-AUC", "F1@src", "FPR@src", "F1@tgt", "tgt thr"):
            table.add_column(col)
        for name, c in corpora.items():
            zs, tv = c["zero_shot"], c["target_val_calibrated"]
            table.add_row(
                name, _fmt_num(zs["roc_auc"]), _fmt_num(zs["pr_auc"]), _fmt_num(zs["f1"]),
                _fmt_num(zs["fpr"]), _fmt_num(tv["f1"]), _fmt_num(c["target_val_threshold"]),
            )
        console.print(table)
    return clean


def render_ood_report(summary: Mapping[str, Any]) -> str:
    lines = [
        "# OOD Evaluation Report",
        "",
        f"- Source (zero-shot) threshold: **{summary['source_threshold']:.4f}**",
        f"- Window size / stride: {summary['window_size']} / {summary['stride']}",
        f"- Split fingerprint: `{summary.get('split_fingerprint')}`",
        "",
        (
            "Zero-shot uses the source-calibrated threshold; target-val calibration is a diagnostic "
            "upper bound that separates threshold shift from ranking failure."
        ),
        "",
        "| Corpus | Regime | Thr | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR | FP | FN | n (pos) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in summary["corpora"].items():
        for regime, label in (("zero_shot", "zero-shot"), ("target_val_calibrated", "target-val")):
            m = c[regime]
            lines.append(
                f"| {name} | {label} | {_fmt_num(m['threshold'])} | {_fmt_num(m['roc_auc'])} | "
                f"{_fmt_num(m['pr_auc'])} | {_fmt_num(m['f1'])} | {_fmt_num(m['precision'])} | "
                f"{_fmt_num(m['recall'])} | {_fmt_num(m['fpr'])} | {m['fp']} | {m['fn']} | {m['n']} ({m['n_pos']}) |"
            )
    lines += ["", "## Macro averages", ""]
    for regime, vals in summary["macro"].items():
        lines.append(f"- **{regime}**: " + ", ".join(f"{k}={_fmt_num(v)}" for k, v in vals.items()))
    for name, c in summary["corpora"].items():
        lines += ["", f"## {name}", ""]
        if "needle_localization_at_source_threshold" in c:
            nl = c["needle_localization_at_source_threshold"]
            lines.append(
                f"Needle localization: window ROC-AUC={_fmt_num(nl['window_roc_auc'])}, "
                f"top-1 hit={_fmt_num(nl['top1_hit_rate'])}, control FPR={_fmt_num(nl['benign_control_fpr'])}"
            )
            lines.append("")
        errs = c["errors_at_source_threshold"]
        for kind, title in (("top_fp", "Top false positives"), ("top_fn", "Top false negatives")):
            lines.append(f"**{title} (zero-shot threshold)**")
            lines.append("")
            if not errs[kind]:
                lines.append("_none_")
            for e in errs[kind]:
                excerpt = e["excerpt"].replace("|", "\\|").replace("\n", " ")
                lines.append(f"- `{e['type']}` score={e['score']:.3f}: {excerpt}")
            lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# TF-IDF OOD baseline
# --------------------------------------------------------------------------------------


def _item_windows(item: Any, window_size: int, stride: int, min_window_words: int, speaker_mode: SpeakerMode) -> list[str]:
    if hasattr(item, "turns"):
        formatted = format_turns(list(item.turns), speaker_mode=speaker_mode, drop_tags=False)
    else:
        formatted = format_dialogue(item.dialogue, speaker_mode=speaker_mode, drop_tags=False)
    wins = slice_windows(
        formatted, window_size=window_size, stride=stride, right_align_tail=True, min_window_words=min_window_words
    )
    return [w.text for w in wins] or [formatted.rendered_text or " "]


def evaluate_tfidf_ood_baseline(
    train_records: Sequence[Any],
    val_records: Sequence[Any],
    test_by_corpus: Mapping[str, Sequence[Any]],
    window_size: int = 50,
    stride: int = 20,
    min_window_words: int = 10,
    speaker_mode: SpeakerMode = "keep",
) -> dict[str, Any]:
    """Naive weak-label window TF-IDF + LogisticRegression OOD baseline.

    Every training window inherits its call label. Trained on source (BothBosu) train,
    threshold calibrated on source val (max window prob), then applied zero-shot to each
    test split. Items may be records (``.dialogue``) or stitched samples (``.turns``).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    win_texts: list[str] = []
    win_labels: list[int] = []
    for r in train_records:
        for t in _item_windows(r, window_size, stride, min_window_words, speaker_mode):
            win_texts.append(t)
            win_labels.append(int(r.label))
    if len(set(win_labels)) < 2:
        raise ValueError("TF-IDF baseline needs both scam and benign training windows")

    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3 if len(win_texts) >= 500 else 1, max_features=20000, sublinear_tf=True
    )
    clf = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    clf.fit(vec.fit_transform(win_texts), np.asarray(win_labels))

    def _score_items(items: Sequence[Any]) -> list[float]:
        per_item = [_item_windows(it, window_size, stride, min_window_words, speaker_mode) for it in items]
        flat = [t for ws in per_item for t in ws]
        if not flat:
            return []
        probs = clf.predict_proba(vec.transform(flat))[:, 1]
        scores, cursor = [], 0
        for ws in per_item:
            scores.append(float(probs[cursor : cursor + len(ws)].max()))
            cursor += len(ws)
        return scores

    val_scores = _score_items(val_records)
    val_labels = [int(r.label) for r in val_records]
    cal = calibrate_threshold(val_labels, val_scores)
    thr = float(cal["best_f1_threshold"])

    per_corpus: dict[str, Any] = {}
    for name, items in test_by_corpus.items():
        if not items:
            continue
        per_corpus[name] = binary_metrics([int(i.label) for i in items], _score_items(items), thr)

    return _sanitize(
        {
            "model": "TF-IDF + LogReg (naive weak-label windows)",
            "window_size": window_size,
            "stride": stride,
            "num_train_windows": len(win_texts),
            "threshold": thr,
            "calibration": cal,
            "val": binary_metrics(val_labels, val_scores, thr) if val_records else {},
            "per_corpus": per_corpus,
        }
    )
