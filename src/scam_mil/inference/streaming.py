"""Real-time X-word rolling-buffer streaming detector and full-transcript scanner."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

from scam_mil.data.preprocessing import (
    FormattedDialogue,
    SpeakerMode,
    SpokenWord,
    format_dialogue,
    render_window_text,
)
from scam_mil.data.windowing import Window, slice_windows
from scam_mil.evaluation.heatmap import project_window_scores_to_words
from scam_mil.inference.predictor import WindowPredictor

_SPEAKER_TOKEN_RE = re.compile(r"(?i)^(caller|receiver):$")


@dataclass(frozen=True)
class StreamEvent:
    window_idx: int
    word_start: int
    word_end: int
    window_text: str
    prob: float
    alert: bool
    alert_reason: str | None
    consecutive_hits: int
    total_words_seen: int


@dataclass(frozen=True)
class ScanResult:
    formatted: FormattedDialogue
    windows: list[Window]
    window_probs: list[float]
    word_scores: list[float]
    max_prob: float
    peak_window: Window | None
    is_scam: bool
    threshold: float


class StreamingScamDetector:
    """Rolling X-word streaming scam detector backed by standalone WindowPredictor.

    Features:
    - Maintains a fixed-capacity rolling buffer of the latest `window_size` (X) spoken words.
    - Scores the current window every `stride` arriving spoken words (starting once at
      least `min_window_words` words have arrived).
    - Hysteresis alerting: triggers immediately on `prob >= high_threshold`, or on
      `consecutive_windows` consecutive chunks `>= low_threshold`, with optional cooldown.
    """

    def __init__(
        self,
        predictor: WindowPredictor,
        window_size: int | None = None,
        stride: int | None = None,
        min_window_words: int | None = None,
        speaker_mode: SpeakerMode | None = None,
        high_threshold: float | None = None,
        low_threshold: float | None = None,
        consecutive_windows: int = 2,
        cooldown_windows: int = 2,
    ) -> None:
        meta = predictor.metadata or {}
        self.predictor = predictor
        self.window_size = int(window_size if window_size is not None else meta.get("window_size", 50))
        recommended_max_tokens = min(512, int(self.window_size * 2.2) + 24)
        if self.predictor.max_token_length < recommended_max_tokens:
            self.predictor.max_token_length = recommended_max_tokens
        default_stride = meta.get("stride", max(1, int(round(self.window_size * 0.4))))
        self.stride = max(1, int(stride if stride is not None else default_stride))
        self.min_window_words = min(
            self.window_size,
            int(min_window_words if min_window_words is not None else meta.get("min_window_words", 10)),
        )
        self.speaker_mode: SpeakerMode = speaker_mode or meta.get("speaker_mode", "keep")
        self.high_threshold = float(
            high_threshold if high_threshold is not None else meta.get("high_threshold", 0.70)
        )
        self.low_threshold = float(
            low_threshold if low_threshold is not None else meta.get("low_threshold", 0.45)
        )
        self.consecutive_windows = max(1, int(consecutive_windows))
        self.cooldown_windows = max(0, int(cooldown_windows))

        self.reset()

    def reset(self) -> None:
        self._buffer: deque[SpokenWord] = deque(maxlen=self.window_size)
        self._total_words = 0
        self._words_since_eval = 0
        self._window_idx = 0
        self._has_evaluated_once = False
        self._consecutive_hits = 0
        self._cooldown_remaining = 0
        self._current_speaker: str | None = None
        self._current_turn_idx = 0

    def _evaluate_buffer(self) -> StreamEvent:
        words_tuple = tuple(self._buffer)
        include_tags = self.speaker_mode == "keep"
        window_text, _ = render_window_text(words_tuple, include_tags=include_tags)
        prob = float(self.predictor.predict_proba([window_text], batch_size=1)[0])

        if prob >= self.low_threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0

        alert = False
        reason: str | None = None
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
        else:
            if prob >= self.high_threshold:
                alert = True
                reason = f"high_spike ({prob:.3f} >= {self.high_threshold:.2f})"
                self._cooldown_remaining = self.cooldown_windows
            elif self._consecutive_hits >= self.consecutive_windows:
                alert = True
                reason = (
                    f"sustained ({self._consecutive_hits} windows >= {self.low_threshold:.2f})"
                )
                self._cooldown_remaining = self.cooldown_windows

        word_end = self._total_words
        word_start = max(0, word_end - len(words_tuple))
        event = StreamEvent(
            window_idx=self._window_idx,
            word_start=word_start,
            word_end=word_end,
            window_text=window_text,
            prob=prob,
            alert=alert,
            alert_reason=reason,
            consecutive_hits=self._consecutive_hits,
            total_words_seen=self._total_words,
        )
        self._window_idx += 1
        self._words_since_eval = 0
        self._has_evaluated_once = True
        return event

    def feed(self, text_chunk: str) -> list[StreamEvent]:
        """Feed an incoming word/phrase chunk and emit any triggered window evaluations."""
        events: list[StreamEvent] = []
        raw_tokens = text_chunk.strip().split()
        for raw_tok in raw_tokens:
            match = _SPEAKER_TOKEN_RE.match(raw_tok)
            if match:
                new_spk = match.group(1).lower()
                if new_spk != self._current_speaker:
                    self._current_turn_idx += 1
                    self._current_speaker = new_spk
                continue

            # Also handle glued `caller:Hello` tokens gracefully.
            lower_tok = raw_tok.lower()
            for spk in ("caller:", "receiver:"):
                if lower_tok.startswith(spk) and len(raw_tok) > len(spk):
                    new_spk = spk[:-1]
                    if new_spk != self._current_speaker:
                        self._current_turn_idx += 1
                        self._current_speaker = new_spk
                    raw_tok = raw_tok[len(spk) :]
                    break

            if self.speaker_mode == "caller_only" and self._current_speaker == "receiver":
                continue

            self._buffer.append(
                SpokenWord(
                    word=raw_tok,
                    speaker=self._current_speaker,
                    turn_idx=self._current_turn_idx,
                )
            )
            self._total_words += 1
            self._words_since_eval += 1

            should_eval = False
            if not self._has_evaluated_once:
                if len(self._buffer) >= self.window_size:
                    should_eval = True
            elif self._words_since_eval >= self.stride:
                should_eval = True

            if should_eval:
                events.append(self._evaluate_buffer())

        return events

    def flush(self) -> StreamEvent | None:
        """Evaluate any trailing buffered words at the end of a call."""
        if not self._buffer:
            return None
        if not self._has_evaluated_once and len(self._buffer) >= self.min_window_words:
            return self._evaluate_buffer()
        if self._has_evaluated_once and self._words_since_eval > 0:
            return self._evaluate_buffer()
        return None

    def scan_conversation(
        self,
        dialogue: str,
        threshold: float | None = None,
        batch_size: int = 32,
    ) -> ScanResult:
        """Scan a complete conversation using overlapping X-word windows."""
        thr = float(
            threshold
            if threshold is not None
            else self.predictor.metadata.get("best_f1_threshold", self.high_threshold)
        )
        formatted = format_dialogue(dialogue, speaker_mode=self.speaker_mode, drop_tags=False)
        windows = slice_windows(
            formatted,
            window_size=self.window_size,
            stride=self.stride,
            right_align_tail=True,
            min_window_words=self.min_window_words,
        )
        if not windows:
            return ScanResult(
                formatted=formatted,
                windows=[],
                window_probs=[],
                word_scores=[],
                max_prob=0.0,
                peak_window=None,
                is_scam=False,
                threshold=thr,
            )

        probs = [
            float(p)
            for p in self.predictor.predict_proba(
                [w.text for w in windows], batch_size=batch_size
            )
        ]
        word_scores = project_window_scores_to_words(formatted, windows, probs, agg="max")
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        max_prob = probs[best_idx]
        return ScanResult(
            formatted=formatted,
            windows=windows,
            window_probs=probs,
            word_scores=word_scores,
            max_prob=max_prob,
            peak_window=windows[best_idx],
            is_scam=max_prob >= thr,
            threshold=thr,
        )
