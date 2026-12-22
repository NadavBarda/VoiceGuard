"""3-tier evaluation suite: conversation metrics, needle localization, faithfulness, and heatmaps."""

from scam_mil.evaluation.heatmap import (
    generate_html_report,
    project_window_scores_to_words,
    render_cli_heatmap,
)
from scam_mil.evaluation.metrics import (
    DialoguePrediction,
    calibrate_threshold,
    compute_tier1_bag_metrics,
    compute_tier2_deletion_faithfulness,
    compute_tier2_needle_metrics,
    window_iou,
    window_overlap_fraction,
)

__all__ = [
    "DialoguePrediction",
    "calibrate_threshold",
    "compute_tier1_bag_metrics",
    "compute_tier2_deletion_faithfulness",
    "compute_tier2_needle_metrics",
    "generate_html_report",
    "project_window_scores_to_words",
    "render_cli_heatmap",
    "window_iou",
    "window_overlap_fraction",
]
