"""Data preprocessing, windowing, stitching, and PyTorch dataset utilities."""

from scam_mil.data.dataset import (
    DatasetSplits,
    DialogueRecord,
    MILBagCollator,
    MILBagDataset,
    load_scam_dialogue_splits,
)
from scam_mil.data.preprocessing import (
    FormattedDialogue,
    SpokenWord,
    Turn,
    format_turns,
    parse_turns,
    render_window_text,
)
from scam_mil.data.stitching import (
    StitchedSample,
    build_needle_benchmark,
    create_stitched_benign_control,
    create_stitched_scam_dialogue,
)
from scam_mil.data.windowing import Window, slice_windows

__all__ = [
    "DatasetSplits",
    "DialogueRecord",
    "FormattedDialogue",
    "MILBagCollator",
    "MILBagDataset",
    "SpokenWord",
    "StitchedSample",
    "Turn",
    "Window",
    "build_needle_benchmark",
    "create_stitched_benign_control",
    "create_stitched_scam_dialogue",
    "format_turns",
    "load_scam_dialogue_splits",
    "parse_turns",
    "render_window_text",
    "slice_windows",
]
