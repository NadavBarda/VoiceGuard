"""Tests for Tier-1/Tier-2 evaluation metrics, faithfulness, and HTML heatmap generation."""

from pathlib import Path

from scam_mil.data.preprocessing import format_dialogue
from scam_mil.data.windowing import slice_windows
from scam_mil.evaluation.heatmap import generate_html_report, project_window_scores_to_words
from scam_mil.evaluation.metrics import (
    DialoguePrediction,
    calibrate_threshold,
    compute_tier1_bag_metrics,
    compute_tier2_deletion_faithfulness,
    compute_tier2_needle_metrics,
)


def _make_pred(
    idx: int,
    label: int,
    sc_type: str,
    window_probs: list[float],
    needle_span: tuple[int, int] | None = None,
) -> DialoguePrediction:
    text = " ".join(f"word{i}" for i in range(60))
    formatted = format_dialogue(text, speaker_mode="strip")
    windows = slice_windows(formatted, window_size=20, stride=10, right_align_tail=True)
    probs = (window_probs + [0.05] * len(windows))[: len(windows)]
    return DialoguePrediction(
        idx=idx,
        label=label,
        type=sc_type,
        formatted=formatted,
        windows=windows,
        window_probs=probs,
        max_prob=max(probs),
        needle_word_span=needle_span,
        is_stitched=needle_span is not None,
    )


def test_threshold_calibration_and_tier1_metrics():
    cal = calibrate_threshold([0, 0, 0, 1, 1, 1], [0.05, 0.10, 0.15, 0.85, 0.90, 0.95])
    assert cal["low_threshold"] < cal["high_threshold"]
    assert 0.15 < cal["best_f1_threshold"] < 0.85

    preds = [
        _make_pred(0, 1, "ssn", [0.05, 0.92, 0.88, 0.10, 0.05]),
        _make_pred(1, 0, "delivery", [0.04, 0.08, 0.05, 0.06, 0.03]),
    ]
    t1 = compute_tier1_bag_metrics(preds, threshold=0.5)
    assert t1["roc_auc"] == 1.0
    assert t1["pr_auc"] == 1.0
    assert t1["f1"] == 1.0
    assert set(t1["per_type"].keys()) == {"ssn", "delivery"}


def test_tier2_needle_localization_and_deletion_faithfulness(tmp_path: Path):
    # Window indices: [0:20], [10:30], [20:40], [30:50], [40:60]
    # Put true needle at [20, 40] -> window 2 is exact match (overlap=1.0).
    stitched = [
        _make_pred(0, 1, "delivery+ssn", [0.04, 0.25, 0.95, 0.20, 0.03], needle_span=(20, 40)),
        _make_pred(1, 0, "delivery+wrong", [0.05, 0.08, 0.06, 0.04, 0.07], needle_span=None),
    ]
    t2 = compute_tier2_needle_metrics(stitched, threshold=0.5)
    assert t2["window_roc_auc"] == 1.0
    assert t2["top1_hit_rate"] == 1.0
    assert t2["benign_control_fpr"] == 0.0
    assert t2["benign_context_fpr"] == 0.0

    faith = compute_tier2_deletion_faithfulness(stitched, max_k=3, seed=42)
    assert faith["deletion_auc_gap"] > 0.2

    word_scores = project_window_scores_to_words(stitched[0].formatted, stitched[0].windows, stitched[0].window_probs)
    assert len(word_scores) == 60
    assert max(word_scores[20:40]) == 0.95
    assert max(word_scores[0:10]) == 0.04

    report_path = generate_html_report(
        summary={
            "tier1_bag": compute_tier1_bag_metrics(stitched, threshold=0.5),
            "tier2_needle": t2,
            "tier2_faithfulness_real": faith,
            "tier2_faithfulness_stitched": faith,
        },
        real_predictions=stitched,
        stitched_predictions=stitched,
        output_path=tmp_path / "report.html",
        threshold=0.5,
    )
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "MIL Scam-Window Detector" in content
    assert report_path.with_suffix(".json").exists()
