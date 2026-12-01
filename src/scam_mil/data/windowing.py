"""Parameterized X-word sliding window generator with right-aligned tails and jitter."""

from __future__ import annotations

import random
from dataclasses import dataclass

from scam_mil.data.preprocessing import FormattedDialogue, render_window_text


@dataclass(frozen=True)
class Window:
    window_idx: int
    text: str
    word_start: int
    word_end: int
    char_start: int
    char_end: int

    @property
    def num_words(self) -> int:
        return self.word_end - self.word_start


def slice_windows(
    formatted: FormattedDialogue,
    window_size: int = 50,
    stride: int = 20,
    right_align_tail: bool = True,
    min_window_words: int = 10,
    jitter_ratio: float = 0.0,
    rng: random.Random | None = None,
) -> list[Window]:
    """Slice a FormattedDialogue into overlapping X-word windows.

    - Counts spoken words (`formatted.words`), invariant to inline speaker tags.
    - Conversations shorter than `window_size` emit a single full window `[0, N)`.
    - With `right_align_tail=True`, appends a final full-length window `[N - X, N)`
      whenever the regular stride stops before the end of the dialogue.
    - Optional training jitter uniformly perturbs `X` by `±jitter_ratio`.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    n_words = formatted.num_words
    if n_words == 0:
        return []

    eff_window_size = window_size
    if jitter_ratio > 0.0 and rng is not None:
        scale = rng.uniform(1.0 - jitter_ratio, 1.0 + jitter_ratio)
        eff_window_size = max(5, int(round(window_size * scale)))

    eff_stride = max(1, min(stride, eff_window_size))

    spans: list[tuple[int, int]] = []
    if n_words <= eff_window_size:
        spans.append((0, n_words))
    else:
        for start in range(0, n_words - eff_window_size + 1, eff_stride):
            spans.append((start, start + eff_window_size))

        last_end = spans[-1][1]
        if last_end < n_words:
            if right_align_tail:
                tail_span = (n_words - eff_window_size, n_words)
                if tail_span != spans[-1]:
                    spans.append(tail_span)
            else:
                next_start = spans[-1][0] + eff_stride
                if n_words - next_start >= min_window_words:
                    spans.append((next_start, n_words))

    windows: list[Window] = []
    for idx, (w_start, w_end) in enumerate(spans):
        window_text, _ = render_window_text(
            formatted.words[w_start:w_end],
            include_tags=formatted.include_tags,
        )
        c_start = formatted.word_char_spans[w_start][0]
        c_end = formatted.word_char_spans[w_end - 1][1]
        windows.append(
            Window(
                window_idx=idx,
                text=window_text,
                word_start=w_start,
                word_end=w_end,
                char_start=c_start,
                char_end=c_end,
            )
        )

    return windows
