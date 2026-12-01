"""Tests for parameterized X-word sliding windows, tail alignment, and jitter."""

import random

import pytest

from scam_mil.data.preprocessing import format_dialogue
from scam_mil.data.windowing import slice_windows


def _make_dialogue(n_words: int) -> str:
    parts = []
    for i in range(n_words):
        if i % 10 == 0:
            parts.append("caller:" if (i // 10) % 2 == 0 else "receiver:")
        parts.append(f"w{i}")
    return " ".join(parts)


@pytest.mark.parametrize("window_size,stride", [(10, 4), (25, 10), (50, 20)])
def test_parameterized_window_size_and_right_aligned_tail(window_size: int, stride: int):
    formatted = format_dialogue(_make_dialogue(115), speaker_mode="keep")
    assert formatted.num_words == 115

    windows = slice_windows(
        formatted,
        window_size=window_size,
        stride=stride,
        right_align_tail=True,
    )
    assert len(windows) >= 2
    assert windows[0].word_start == 0
    assert windows[-1].word_end == 115
    assert all(w.num_words == window_size for w in windows)
    # Every window should carry speaker tags when speaker_mode == keep.
    assert all(("caller:" in w.text or "receiver:" in w.text) for w in windows)


def test_short_dialogue_single_window():
    formatted = format_dialogue(_make_dialogue(18), speaker_mode="keep")
    windows = slice_windows(formatted, window_size=50, stride=20)
    assert len(windows) == 1
    assert windows[0].word_start == 0
    assert windows[0].word_end == 18
    assert windows[0].num_words == 18


def test_training_jitter_bounds():
    formatted = format_dialogue(_make_dialogue(200), speaker_mode="strip")
    rng = random.Random(123)
    seen_sizes = set()
    for _ in range(30):
        wins = slice_windows(
            formatted,
            window_size=50,
            stride=20,
            jitter_ratio=0.20,
            rng=rng,
        )
        size = wins[0].num_words
        assert 40 <= size <= 60
        seen_sizes.add(size)
    assert len(seen_sizes) > 3
