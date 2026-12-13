"""Unit tests for midterm audit fixes: ASR noise, length-matched ONNX windows, stitching & causal deletion."""

from __future__ import annotations

import random
from dataclasses import dataclass

from scam_mil.data.asr_noise import apply_asr_noise
from scam_mil.data.preprocessing import format_dialogue
from scam_mil.data.stitching import build_needle_benchmark
from scam_mil.data.windowing import slice_windows
from scam_mil.evaluation.metrics import DialoguePrediction, compute_true_text_deletion_faithfulness
from scam_mil.inference.export_onnx import build_length_matched_benchmark_windows


@dataclass
class _Rec:
    dialogue: str
    label: int
    type: str


def test_asr_noise_perturbation_and_determinism() -> None:
    sample = "caller: Hello, your Social Security number has been suspended! Please verify immediately."
    r1 = apply_asr_noise(sample, lowercase=True, strip_punctuation=True, wer=0.15, rng=random.Random(7))
    r2 = apply_asr_noise(sample, lowercase=True, strip_punctuation=True, wer=0.15, rng=random.Random(7))
    assert r1 == r2
    assert r1 == r1.lower()
    assert "caller:" not in r1
    assert "!" not in r1 and "," not in r1
    assert len(r1.split()) >= 5


def test_length_matched_benchmark_windows_exact_word_count() -> None:
    wins_50 = build_length_matched_benchmark_windows(window_size=50, n_windows=8)
    assert len(wins_50) == 8
    assert all(len(w.split()) == 50 for w in wins_50)
    wins_25 = build_length_matched_benchmark_windows(window_size=25, n_windows=4)
    assert all(len(w.split()) == 25 for w in wins_25)


def test_build_needle_benchmark_without_replacement_maximizes_uniqueness() -> None:
    benign_base = (
        "caller: Hi I am calling about your scheduled package delivery today between two and four PM. "
        "receiver: Great thanks for letting me know I will be home then. "
        "caller: Would you like the driver to leave it by the front door or ring the bell? "
        "receiver: Please ring the bell and leave it on the porch thank you very much. "
    )
    scam_base = (
        "caller: Hello this is Officer Johnson from the Social Security Administration calling urgently. "
        "receiver: What is going on? "
        "caller: Your social security number was suspended due to suspicious criminal activity and you must buy gift cards right now to avoid an arrest warrant. "
        "receiver: Oh no what should I do? "
        "caller: Go to the nearest store and read me the gift card numbers over the phone immediately. "
    )
    records = [
        _Rec(dialogue=f"{benign_base} caller: Ref {i}.", label=0, type="delivery" if i % 2 == 0 else "insurance")
        for i in range(10)
    ] + [
        _Rec(dialogue=f"{scam_base} caller: Case {i}.", label=1, type="ssn" if i % 2 == 0 else "refund")
        for i in range(10)
    ]
    samples = build_needle_benchmark(records, num_pos=8, num_neg=8, seed=42, without_replacement=True)
    assert len(samples) == 16
    pos_texts = [" ".join(t.text for t in s.turns) for s in samples if s.label == 1]
    assert len(set(pos_texts)) == 8


def test_true_text_deletion_faithfulness_drops_when_scam_removed() -> None:
    text = (
        "caller: Hello good morning how are you doing today everything is fine at home and the weather is lovely outside. "
        "receiver: Yes doing very well thank you for checking in on me this morning I appreciate your call. "
        "caller: Your social security number is suspended buy gift cards immediately or face arrest warrant right now. "
        "receiver: Wait let me check on my calendar and call my daughter back later this afternoon thanks bye."
    )
    fmt = format_dialogue(text, speaker_mode="keep", drop_tags=False)
    wins = slice_windows(fmt, window_size=15, stride=10, right_align_tail=True, min_window_words=5)

    def _scorer(texts: list[str]) -> list[float]:
        return [0.95 if ("gift" in t.lower() or "warrant" in t.lower() or "suspended" in t.lower()) else 0.05 for t in texts]

    probs = _scorer([w.text for w in wins])
    pred = DialoguePrediction(
        idx=0,
        label=1,
        type="ssn",
        formatted=fmt,
        windows=wins,
        window_probs=probs,
        max_prob=max(probs),
    )
    res = compute_true_text_deletion_faithfulness([pred], _scorer, window_size=15, stride=10, min_window_words=5, max_k=2, seed=42)
    assert res["topk_rescore_max"][0] > 0.9
    assert res["topk_rescore_max"][-1] < 0.2
    assert res["causal_deletion_gap"] > 0.0
