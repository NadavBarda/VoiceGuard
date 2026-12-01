"""Turn parsing and speaker-tag formatting with invariant spoken-word indexing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SpeakerMode = Literal["keep", "strip", "caller_only"]

_SPEAKER_TAG_RE = re.compile(r"(?i)\b(caller|receiver)\s*:\s*")


@dataclass(frozen=True)
class Turn:
    speaker: str | None
    text: str
    words: tuple[str, ...]


@dataclass(frozen=True)
class SpokenWord:
    word: str
    speaker: str | None
    turn_idx: int


@dataclass(frozen=True)
class FormattedDialogue:
    words: tuple[SpokenWord, ...]
    speaker_mode: SpeakerMode
    include_tags: bool
    rendered_text: str
    word_char_spans: tuple[tuple[int, int], ...]

    @property
    def num_words(self) -> int:
        return len(self.words)


def parse_turns(dialogue: str) -> list[Turn]:
    """Parse inline `caller:` / `receiver:` dialogue into structured Turn objects.

    Gracefully handles raw un-diarized transcripts without speaker tags by returning
    a single Turn with `speaker=None`.
    """
    cleaned = " ".join(dialogue.strip().split())
    if not cleaned:
        return []

    matches = list(_SPEAKER_TAG_RE.finditer(cleaned))
    if not matches:
        words = tuple(cleaned.split())
        return [Turn(speaker=None, text=cleaned, words=words)] if words else []

    turns: list[Turn] = []
    # Preserve any leading untagged text if present.
    if matches[0].start() > 0:
        prefix = cleaned[: matches[0].start()].strip()
        if prefix:
            turns.append(Turn(speaker=None, text=prefix, words=tuple(prefix.split())))

    for idx, match in enumerate(matches):
        speaker = match.group(1).lower()
        text_start = match.end()
        text_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        utterance = cleaned[text_start:text_end].strip()
        if utterance:
            turns.append(Turn(speaker=speaker, text=utterance, words=tuple(utterance.split())))

    return turns


def render_window_text(
    words_slice: tuple[SpokenWord, ...] | list[SpokenWord],
    include_tags: bool,
) -> tuple[str, list[tuple[int, int]]]:
    """Render a slice of SpokenWord items into text and exact per-word character spans."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    prev_turn_idx: int | None = None

    for idx, item in enumerate(words_slice):
        if idx > 0:
            parts.append(" ")
            cursor += 1

        if include_tags and item.speaker is not None and (idx == 0 or item.turn_idx != prev_turn_idx):
            tag = f"{item.speaker}: "
            parts.append(tag)
            cursor += len(tag)

        word_start = cursor
        parts.append(item.word)
        cursor += len(item.word)
        spans.append((word_start, cursor))
        prev_turn_idx = item.turn_idx

    return "".join(parts), spans


def format_turns(
    turns: list[Turn],
    speaker_mode: SpeakerMode = "keep",
    drop_tags: bool = False,
) -> FormattedDialogue:
    """Apply speaker mode (`keep`, `strip`, `caller_only`) and optional tag dropout.

    Spoken-word count and indexing remain identical whether `drop_tags` is True or False.
    """
    selected_turns = turns
    if speaker_mode == "caller_only":
        caller_turns = [t for t in turns if t.speaker == "caller"]
        # Fall back to all turns if input is raw un-diarized text with no caller tags.
        if caller_turns:
            selected_turns = caller_turns

    spoken: list[SpokenWord] = []
    for turn_idx, turn in enumerate(selected_turns):
        for word in turn.words:
            spoken.append(SpokenWord(word=word, speaker=turn.speaker, turn_idx=turn_idx))

    include_tags = speaker_mode == "keep" and not drop_tags
    rendered_text, spans = render_window_text(spoken, include_tags=include_tags)
    return FormattedDialogue(
        words=tuple(spoken),
        speaker_mode=speaker_mode,
        include_tags=include_tags,
        rendered_text=rendered_text,
        word_char_spans=tuple(spans),
    )


def format_dialogue(
    dialogue: str,
    speaker_mode: SpeakerMode = "keep",
    drop_tags: bool = False,
) -> FormattedDialogue:
    """Convenience wrapper: parse raw dialogue string and format it."""
    return format_turns(parse_turns(dialogue), speaker_mode=speaker_mode, drop_tags=drop_tags)
