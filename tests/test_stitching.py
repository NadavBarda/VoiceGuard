"""Tests for turn-boundary conversation stitching and benign-in-benign controls."""

import random
from dataclasses import dataclass

from scam_mil.data.preprocessing import format_turns, parse_turns
from scam_mil.data.stitching import (
    build_needle_benchmark,
    create_stitched_benign_control,
    create_stitched_scam_dialogue,
)


@dataclass
class _MockRec:
    dialogue: str
    label: int
    type: str


BENIGN_A = (
    "caller: Hi this is XYZ Delivery confirming your package delivery window today. "
    "receiver: Great, what time should I expect the courier to arrive? "
    "caller: Between two and four PM at your front porch address on Maple Street. "
    "receiver: Sounds good, thank you for calling ahead to confirm."
)

BENIGN_B = (
    "caller: Hello I am calling from Acme Insurance regarding your annual policy renewal notice. "
    "receiver: Thanks for the reminder, did my monthly premium rate stay the same this year? "
    "caller: Yes your coverage and monthly rate remain completely unchanged unless you add a driver. "
    "receiver: Wonderful, please email the summary PDF whenever it is ready."
)

SCAM_CALL = (
    "caller: Hello, is this John? "
    "receiver: Yes, speaking. "
    "caller: This is Officer Johnson from Social Security Administration and your social security number was suspended due to fraudulent bank accounts in Texas. "
    "receiver: Oh no, what should I do? "
    "caller: Confirm your nine digit social security number immediately and buy Apple gift cards to clear the arrest warrant."
)


def test_stitched_scam_exact_needle_span():
    rng = random.Random(7)
    sample = create_stitched_scam_dialogue(
        benign_turns=parse_turns(BENIGN_A),
        scam_turns=parse_turns(SCAM_CALL),
        rng=rng,
        benign_type="delivery",
        scam_type="ssn",
        needle_min_words=15,
        needle_max_words=45,
    )
    assert sample.label == 1
    assert sample.needle_word_span is not None
    start, end = sample.needle_word_span
    formatted = format_turns(list(sample.turns), speaker_mode="keep")
    needle_words = " ".join(w.word for w in formatted.words[start:end])
    # Needle should contain scam content and skip the generic opening greeting.
    assert "Officer" in needle_words or "arrest" in needle_words or "security" in needle_words
    assert start > 0 and end < formatted.num_words


def test_stitched_benign_control_is_negative():
    rng = random.Random(11)
    sample = create_stitched_benign_control(
        benign_a_turns=parse_turns(BENIGN_A),
        benign_b_turns=parse_turns(BENIGN_B),
        rng=rng,
        type_a="delivery",
        type_b="insurance",
        needle_min_words=12,
        needle_max_words=35,
    )
    assert sample.label == 0
    assert sample.needle_word_span is None
    assert sample.splice_word_span[1] > sample.splice_word_span[0]


def test_build_needle_benchmark_deterministic():
    records = [
        _MockRec(BENIGN_A, 0, "delivery"),
        _MockRec(BENIGN_B, 0, "insurance"),
        _MockRec(SCAM_CALL, 1, "ssn"),
    ]
    b1 = build_needle_benchmark(records, num_pos=5, num_neg=5, seed=99, needle_min_words=15, needle_max_words=45)
    b2 = build_needle_benchmark(records, num_pos=5, num_neg=5, seed=99, needle_min_words=15, needle_max_words=45)
    assert len(b1) == 10
    assert sum(x.label == 1 for x in b1) == 5
    assert sum(x.label == 0 for x in b1) == 5
    assert [x.needle_word_span for x in b1] == [x.needle_word_span for x in b2]
