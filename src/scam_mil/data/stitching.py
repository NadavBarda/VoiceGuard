"""Turn-boundary conversation stitching for MIL training augmentation and localization eval.

To prevent shortcut learning on topic-shift seams, every scam-in-benign splice is
paired with matched benign-in-benign spliced negative controls (`label=0`).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from scam_mil.data.preprocessing import SpeakerMode, Turn, format_turns, parse_turns


@dataclass(frozen=True)
class StitchedSample:
    turns: tuple[Turn, ...]
    label: int
    source_type: str
    needle_type: str | None
    needle_word_span: tuple[int, int] | None
    splice_word_span: tuple[int, int]
    is_stitched: bool = True


def _count_mode_words(turns: Sequence[Turn], speaker_mode: SpeakerMode) -> int:
    return format_turns(list(turns), speaker_mode=speaker_mode, drop_tags=True).num_words


def select_needle_turns(
    turns: Sequence[Turn],
    rng: random.Random,
    min_words: int = 45,
    max_words: int = 110,
    skip_opening_turns: bool = True,
    speaker_mode: SpeakerMode = "keep",
) -> list[Turn]:
    """Extract a contiguous turn block of spoken words within `[min_words, max_words]`.

    Skips the first 1-2 generic greeting turns when sufficient body turns remain so
    scam needles contain the actual scam signal rather than benign greetings.
    """
    if not turns:
        return []

    total_words = _count_mode_words(turns, speaker_mode)
    if total_words <= min_words:
        return list(turns)

    start_floor = 0
    if skip_opening_turns and len(turns) > 3:
        tail_words = _count_mode_words(turns[2:], speaker_mode)
        if tail_words >= min_words:
            start_floor = 2
        elif _count_mode_words(turns[1:], speaker_mode) >= min_words:
            start_floor = 1

    candidates: list[list[Turn]] = []
    for i in range(start_floor, len(turns)):
        acc: list[Turn] = []
        acc_words = 0
        for j in range(i, len(turns)):
            acc.append(turns[j])
            acc_words = _count_mode_words(acc, speaker_mode)
            if min_words <= acc_words <= max_words:
                candidates.append(list(acc))
            if acc_words > max_words:
                if not candidates and len(acc) == 1:
                    candidates.append(list(acc))
                break

    if candidates:
        return rng.choice(candidates)

    # Fallback: take contiguous slice from start_floor until >= min_words.
    fallback: list[Turn] = []
    for turn in turns[start_floor:]:
        fallback.append(turn)
        if _count_mode_words(fallback, speaker_mode) >= min_words:
            break
    return fallback if fallback else list(turns)


def _splice_at_turn_boundary(
    host_turns: Sequence[Turn],
    needle_turns: Sequence[Turn],
    rng: random.Random,
    label: int,
    source_type: str,
    needle_type: str | None,
    speaker_mode: SpeakerMode = "keep",
) -> StitchedSample:
    if len(host_turns) >= 2:
        insert_idx = rng.randint(1, len(host_turns) - 1)
    else:
        insert_idx = len(host_turns)

    prefix = list(host_turns[:insert_idx])
    suffix = list(host_turns[insert_idx:])
    combined = tuple(prefix + list(needle_turns) + suffix)

    prefix_words = _count_mode_words(prefix, speaker_mode)
    needle_words = _count_mode_words(needle_turns, speaker_mode)
    splice_span = (prefix_words, prefix_words + needle_words)
    needle_span = splice_span if label == 1 else None

    return StitchedSample(
        turns=combined,
        label=label,
        source_type=source_type,
        needle_type=needle_type,
        needle_word_span=needle_span,
        splice_word_span=splice_span,
        is_stitched=True,
    )


def create_stitched_scam_dialogue(
    benign_turns: Sequence[Turn],
    scam_turns: Sequence[Turn],
    rng: random.Random,
    benign_type: str = "benign",
    scam_type: str = "scam",
    needle_min_words: int = 45,
    needle_max_words: int = 110,
    speaker_mode: SpeakerMode = "keep",
) -> StitchedSample:
    """Splice a contiguous scam turn block into a benign conversation (`label=1`)."""
    needle = select_needle_turns(
        scam_turns,
        rng=rng,
        min_words=needle_min_words,
        max_words=needle_max_words,
        skip_opening_turns=True,
        speaker_mode=speaker_mode,
    )
    return _splice_at_turn_boundary(
        host_turns=benign_turns,
        needle_turns=needle,
        rng=rng,
        label=1,
        source_type=f"{benign_type}+{scam_type}",
        needle_type=scam_type,
        speaker_mode=speaker_mode,
    )


def create_stitched_benign_control(
    benign_a_turns: Sequence[Turn],
    benign_b_turns: Sequence[Turn],
    rng: random.Random,
    type_a: str = "benign_a",
    type_b: str = "benign_b",
    needle_min_words: int = 45,
    needle_max_words: int = 110,
    speaker_mode: SpeakerMode = "keep",
) -> StitchedSample:
    """Splice a benign turn block into another benign conversation (`label=0`)."""
    needle = select_needle_turns(
        benign_b_turns,
        rng=rng,
        min_words=needle_min_words,
        max_words=needle_max_words,
        skip_opening_turns=True,
        speaker_mode=speaker_mode,
    )
    return _splice_at_turn_boundary(
        host_turns=benign_a_turns,
        needle_turns=needle,
        rng=rng,
        label=0,
        source_type=f"{type_a}+{type_b}",
        needle_type=None,
        speaker_mode=speaker_mode,
    )


def _sample_indices(pool_size: int, count: int, rng: random.Random, without_replacement: bool) -> list[int]:
    if not without_replacement or pool_size <= 1:
        return [rng.randrange(pool_size) for _ in range(count)]
    indices: list[int] = []
    while len(indices) < count:
        perm = list(range(pool_size))
        rng.shuffle(perm)
        indices.extend(perm)
    return indices[:count]


def build_needle_benchmark(
    records: Sequence[object],
    num_pos: int = 150,
    num_neg: int = 150,
    seed: int = 42,
    speaker_mode: SpeakerMode = "keep",
    needle_min_words: int = 45,
    needle_max_words: int = 110,
    without_replacement: bool = True,
) -> list[StitchedSample]:
    """Deterministically build a held-out needle-in-a-haystack localization benchmark.

    Each element of `records` must expose `.dialogue`, `.label`, and `.type`.
    Strictly operates inside the supplied split to prevent data leakage.
    When `without_replacement=True`, maximizes sample independence across dialogues
    before cycling (avoiding redundant duplicate draws when `num_pos <= len(pool)`).
    """
    rng = random.Random(seed)
    benign = [(parse_turns(r.dialogue), str(r.type)) for r in records if int(r.label) == 0]
    scam = [(parse_turns(r.dialogue), str(r.type)) for r in records if int(r.label) == 1]

    if not benign or not scam:
        return []

    samples: list[StitchedSample] = []

    if without_replacement:
        pos_host_ids = _sample_indices(len(benign), num_pos, rng, True)
        pos_scam_ids = _sample_indices(len(scam), num_pos, rng, True)
        for host_i, scam_i in zip(pos_host_ids, pos_scam_ids):
            host_turns, host_type = benign[host_i]
            scam_turns, scam_type = scam[scam_i]
            samples.append(
                create_stitched_scam_dialogue(
                    benign_turns=host_turns,
                    scam_turns=scam_turns,
                    rng=rng,
                    benign_type=host_type,
                    scam_type=scam_type,
                    needle_min_words=needle_min_words,
                    needle_max_words=needle_max_words,
                    speaker_mode=speaker_mode,
                )
            )

        neg_host_ids = _sample_indices(len(benign), num_neg, rng, True)
        for idx_a in neg_host_ids:
            host_turns, type_a = benign[idx_a]
            diff_type_pool = [item for item in benign if item[1] != type_a]
            donor_turns, type_b = rng.choice(diff_type_pool if diff_type_pool else benign)
            samples.append(
                create_stitched_benign_control(
                    benign_a_turns=host_turns,
                    benign_b_turns=donor_turns,
                    rng=rng,
                    type_a=type_a,
                    type_b=type_b,
                    needle_min_words=needle_min_words,
                    needle_max_words=needle_max_words,
                    speaker_mode=speaker_mode,
                )
            )
    else:
        for _ in range(num_pos):
            host_turns, host_type = rng.choice(benign)
            scam_turns, scam_type = rng.choice(scam)
            samples.append(
                create_stitched_scam_dialogue(
                    benign_turns=host_turns,
                    scam_turns=scam_turns,
                    rng=rng,
                    benign_type=host_type,
                    scam_type=scam_type,
                    needle_min_words=needle_min_words,
                    needle_max_words=needle_max_words,
                    speaker_mode=speaker_mode,
                )
            )

        for _ in range(num_neg):
            idx_a = rng.randrange(len(benign))
            host_turns, type_a = benign[idx_a]
            diff_type_pool = [item for item in benign if item[1] != type_a]
            donor_turns, type_b = rng.choice(diff_type_pool if diff_type_pool else benign)
            samples.append(
                create_stitched_benign_control(
                    benign_a_turns=host_turns,
                    benign_b_turns=donor_turns,
                    rng=rng,
                    type_a=type_a,
                    type_b=type_b,
                    needle_min_words=needle_min_words,
                    needle_max_words=needle_max_words,
                    speaker_mode=speaker_mode,
                )
            )

    return samples
