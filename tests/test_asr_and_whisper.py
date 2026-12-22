"""Offline CPU tests for ASR noise augmentation, robocall loading, Whisper pipeline & ASR evaluation.

No network, GPU, or real Whisper weights are needed: `faster-whisper` is replaced by a fake
model, audio fixtures are tiny synthetic WAV files, and the detector is a keyword scorer.
"""

from __future__ import annotations

import json
import math
import random
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from scam_mil.audio import (
    FasterWhisperTranscriber,
    RobocallSample,
    TranscriberProtocol,
    TranscriptionResult,
    load_robocall_from_directory,
    load_robocall_manifest,
    load_transcript_cache,
    robocall_loader,
    save_robocall_manifest,
    select_stratified_subset,
    transcribe_samples,
)
from scam_mil.audio.robocall_loader import is_valid_audio_file, load_robocall_dataset
from scam_mil.audio.whisper_pipeline import (
    get_audio_duration_sec,
    resolve_device_and_compute_type,
    summarize_latencies_ms,
)
from scam_mil.data import asr_noise
from scam_mil.data.asr_noise import (
    apply_asr_noise,
    apply_asr_noise_variable_wer,
    compute_wer,
    verbalize_numbers_and_currency,
)
from scam_mil.evaluation.asr_eval import (
    ASRBenchConfig,
    render_asr_benchmark_markdown,
    run_robocall_whisper_eval,
    run_synthetic_wer_sweep,
    save_asr_benchmark_report,
)

# ---------------------------------------------------------------------------
# Fixtures & fakes
# ---------------------------------------------------------------------------

SCAM_TEXT = (
    "caller: Hello this is officer Johnson from the Social Security Administration. "
    "receiver: What is going on? "
    "caller: Your social security number was suspended, you must buy gift cards right now "
    "to avoid an arrest warrant. Read me the gift card numbers immediately."
)
BENIGN_TEXT = (
    "caller: Hi I am calling about your package delivery today between two and four. "
    "receiver: Great, thanks for letting me know, I will be home then. "
    "caller: Would you like the driver to ring the bell or leave it at the door?"
)
_SCAM_CUES = (
    "gift",
    "warrant",
    "suspended",
    "arrest",
    "social",
    "security",
    "authorize",
    "order",
)


class KeywordPredictor:
    """Deterministic detector: probability rises with the number of scam cue words in a window."""

    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {}
        self.calls = 0

    max_token_length = 128

    def predict_proba(
        self, window_texts: list[str], batch_size: int = 32
    ) -> np.ndarray:
        self.calls += 1
        out = []
        for text in window_texts:
            lowered = text.lower()
            hits = sum(lowered.count(cue) for cue in _SCAM_CUES)
            out.append(min(0.98, 0.05 + 0.2 * hits))
        return np.asarray(out, dtype=np.float32)


@dataclass
class _Rec:
    idx: int
    dialogue: str
    label: int
    type: str


def _write_wav(path: Path, seconds: float = 1.0, rate: int = 16_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(1000 * math.sin(i / 10))) for i in range(n)
        )
        wf.writeframes(frames)
    return path


class _FakeSegment:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeWhisperModel:
    """Mimics `faster_whisper.WhisperModel.transcribe` (lazy segment generator + info)."""

    def __init__(
        self, text: str = " Hello there. ", duration: float | None = 2.0
    ) -> None:
        self.text = text
        self.duration = duration
        self.calls: list[Any] = []

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, Any]:
        self.calls.append((audio, kwargs))
        if isinstance(audio, np.ndarray):
            duration = len(audio) / 16_000
        else:
            duration = self.duration

        def _gen():
            yield _FakeSegment(self.text)
            yield _FakeSegment("  ")

        return _gen(), SimpleNamespace(duration=duration)


class StubTranscriber:
    """Implements `TranscriberProtocol` with fixed text and controllable timing."""

    model_size = "stub"
    device = "cpu"
    compute_type = "int8"

    def __init__(
        self,
        texts: dict[str, str],
        rtf: float = 0.1,
        chunk_ms: list[float] | None = None,
    ) -> None:
        self.texts = texts
        self.rtf = rtf
        self.chunk_ms = chunk_ms or []
        self.calls: list[str] = []

    def transcribe_file(self, audio_path: Path, sample_id: str) -> TranscriptionResult:
        self.calls.append(sample_id)
        duration = 10.0
        return TranscriptionResult(
            sample_id=sample_id,
            text=self.texts[sample_id],
            audio_duration_sec=duration,
            transcribe_sec=self.rtf * duration,
            rtf=self.rtf,
            model_size=self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            chunk_latencies_ms=list(self.chunk_ms),
        )


# ---------------------------------------------------------------------------
# asr_noise: backward compatibility
# ---------------------------------------------------------------------------


def test_apply_asr_noise_backward_compatible_defaults_and_determinism() -> None:
    sample = "caller: Hello, your Social Security number has been suspended! Please verify immediately."
    # Default rng is Random(42): calls without rng must stay deterministic.
    assert apply_asr_noise(sample) == apply_asr_noise(sample)
    assert apply_asr_noise(sample) == apply_asr_noise(sample, rng=random.Random(42))
    # wer=0 is pure normalization.
    clean = apply_asr_noise(sample, wer=0.0)
    assert (
        clean
        == "hello your social security number has been suspended please verify immediately"
    )
    assert apply_asr_noise(sample, wer=0.0, preserve_speaker_tags=True).startswith(
        "caller: hello"
    )
    assert apply_asr_noise("   ") == "   "


def test_apply_asr_noise_unchanged_reference_output() -> None:
    # Pinned output of the pre-existing implementation (guards against accidental changes).
    text = "caller: Your account was suspended, verify your card number now or face arrest."
    expected = apply_asr_noise(text, wer=0.3, rng=random.Random(3))
    gen = random.Random(3)
    tokens = []
    for tok in text.split():
        if tok == "caller:":
            continue
        clean = asr_noise._PUNCT_RE.sub("", tok.lower())
        if gen.random() < 0.3:
            op = gen.random()
            if op < 0.45:
                continue
            if op < 0.85:
                if clean in asr_noise._HOMOPHONE_SUBS:
                    tokens.append(gen.choice(asr_noise._HOMOPHONE_SUBS[clean]))
                elif len(clean) > 4:
                    tokens.append(clean[:-1])
                else:
                    tokens.append(gen.choice(("the", "a", "uh", "that", "it")))
            else:
                tokens.append(gen.choice(asr_noise._ASR_FILLERS))
                tokens.append(clean)
        else:
            tokens.append(clean)
    assert expected == " ".join(tokens)


# ---------------------------------------------------------------------------
# asr_noise: number verbalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("$500", "five hundred dollars"),
        ("$1", "one dollar"),
        ("1234", "one two three four"),
        ("2025", "twenty twenty five"),
        ("1999", "nineteen ninety nine"),
        ("2005", "two thousand five"),
        ("42", "forty two"),
        ("0123", "zero one two three"),
        ("$1,500", "one thousand five hundred dollars"),
        ("$19.99", "nineteen dollars and ninety nine cents"),
        ("3.5", "three point five"),
        ("$5k", "five thousand dollars"),
        ("€20", "twenty euros"),
    ],
)
def test_verbalize_numbers_and_currency_forms(raw: str, spoken: str) -> None:
    assert verbalize_numbers_and_currency(raw, prob=1.0) == spoken


def test_verbalize_preserves_punctuation_words_and_prob_zero() -> None:
    text = "Send ($500), today by 2025! Call 1234."
    assert verbalize_numbers_and_currency(text, prob=0.0) == text
    out = verbalize_numbers_and_currency(text, prob=1.0)
    assert (
        out
        == "Send (five hundred dollars), today by twenty twenty five! Call one two three four."
    )
    # Deterministic given an rng; partial probability only touches numeric tokens.
    a = verbalize_numbers_and_currency(text, prob=0.5, rng=random.Random(1))
    b = verbalize_numbers_and_currency(text, prob=0.5, rng=random.Random(1))
    assert a == b
    assert a.split()[0] == "Send" and "today" in a


# ---------------------------------------------------------------------------
# asr_noise: variable WER
# ---------------------------------------------------------------------------


def test_variable_wer_determinism_and_bounds() -> None:
    text = SCAM_TEXT + " Pay $500 by 2025."
    r1 = apply_asr_noise_variable_wer(text, rng=random.Random(11))
    r2 = apply_asr_noise_variable_wer(text, rng=random.Random(11))
    assert r1 == r2
    for seed in range(40):
        noisy, wer = apply_asr_noise_variable_wer(
            text, wer_min=0.05, wer_max=0.20, rng=random.Random(seed)
        )
        assert 0.05 <= wer <= 0.20
        assert noisy == noisy.lower()
        assert "caller:" not in noisy and "$" not in noisy and "," not in noisy
        assert noisy.strip()


def test_variable_wer_fixed_level_and_digit_normalization() -> None:
    noisy, wer = apply_asr_noise_variable_wer(
        "Pay $500 now",
        wer_min=0.0,
        wer_max=0.0,
        normalize_digits_prob=1.0,
        rng=random.Random(0),
    )
    assert wer == 0.0
    assert noisy == "pay five hundred dollars now"
    noisy_tags, _ = apply_asr_noise_variable_wer(
        "caller: hi receiver: hello",
        wer_min=0.0,
        wer_max=0.0,
        preserve_speaker_tags=True,
    )
    assert noisy_tags == "caller: hi receiver: hello"
    assert apply_asr_noise_variable_wer("  ", rng=random.Random(0))[0] == "  "


def test_variable_wer_mean_tracks_sampled_level() -> None:
    long_text = " ".join(["alpha bravo charlie delta echo"] * 60)
    empirical = []
    for seed in range(20):
        noisy, _wer = apply_asr_noise_variable_wer(
            long_text,
            wer_min=0.2,
            wer_max=0.2,
            normalize_digits_prob=0.0,
            rng=random.Random(seed),
        )
        empirical.append(compute_wer(long_text, noisy))
    assert 0.12 < float(np.mean(empirical)) < 0.28


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"wer_min": 0.3, "wer_max": 0.1}, ValueError),
        ({"wer_min": -0.1, "wer_max": 0.1}, ValueError),
        ({"wer_min": 0.1, "wer_max": 1.5}, ValueError),
    ],
)
def test_variable_wer_rejects_bad_bounds(
    kwargs: dict[str, float], exc: type[Exception]
) -> None:
    with pytest.raises(exc):
        apply_asr_noise_variable_wer("hello world", **kwargs)


# ---------------------------------------------------------------------------
# compute_wer
# ---------------------------------------------------------------------------


def test_compute_wer_normalization_and_values() -> None:
    assert compute_wer("Hello, World!", "hello world") == 0.0
    assert compute_wer("caller: Hello world", "hello world") == 0.0
    assert compute_wer("the caller said hi", "the caller said hi") == 0.0
    assert compute_wer("a b c d", "a x c d") == pytest.approx(0.25)
    assert compute_wer("a b c d", "a c d") == pytest.approx(0.25)
    assert compute_wer("a b", "a b c d") == pytest.approx(1.0)
    assert compute_wer("", "") == 0.0
    assert compute_wer("", "x") == 1.0
    assert compute_wer("a b", "") == 1.0


def test_compute_wer_python_fallback_matches_jiwer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    pairs = [
        (
            "your social security number is suspended",
            "you're social securities number suspended now",
        ),
        ("buy gift cards right now", "by gift card right now"),
    ]
    with_lib = [compute_wer(r, h) for r, h in pairs]

    real_import = builtins.__import__

    def _no_jiwer(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "jiwer":
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_jiwer)
    fallback = [compute_wer(r, h) for r, h in pairs]
    assert fallback == pytest.approx(with_lib)
    assert asr_noise._levenshtein_words(["a", "b", "c"], ["a", "c"]) == 1


# ---------------------------------------------------------------------------
# Robocall loader
# ---------------------------------------------------------------------------


def _write_metadata(path: Path, rows: list[dict[str, str]]) -> Path:
    import csv

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "file_name",
                "language",
                "transcript",
                "case_details",
                "case_pdf",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({"case_pdf": "", **row})
    return path


def test_is_valid_audio_file(tmp_path: Path) -> None:
    good = _write_wav(tmp_path / "good.wav", 0.1)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav at all, just junk bytes" * 3)
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    assert is_valid_audio_file(good)
    assert not is_valid_audio_file(bad)
    assert not is_valid_audio_file(empty)
    assert not is_valid_audio_file(tmp_path / "missing.wav")
    assert not is_valid_audio_file(None)


def test_load_robocall_from_directory_with_metadata(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    audio_dir = tmp_path / "audio-wav-16khz"
    _write_wav(audio_dir / "111_normalized.wav", 0.2)
    _write_wav(audio_dir / "222_normalized.wav", 0.2)
    (audio_dir / "333_normalized.wav").write_bytes(b"corrupt")
    _write_wav(audio_dir / "444_right.wav", 0.2)
    meta = _write_metadata(
        tmp_path / "metadata.csv",
        [
            {
                "file_name": "audio-wav-16khz/111_normalized.wav",
                "language": "en",
                "transcript": "Press one now.",
                "case_details": "camp-a",
            },
            {
                "file_name": "audio-wav-16khz/222_normalized.wav",
                "language": "en",
                "transcript": "Your order.",
                "case_details": "camp-b",
            },
            {
                "file_name": "audio-wav-16khz/333_normalized.wav",
                "language": "en",
                "transcript": "Corrupt.",
                "case_details": "camp-b",
            },
            {
                "file_name": "audio-wav-16khz/555_normalized.wav",
                "language": "en",
                "transcript": "Missing.",
                "case_details": "camp-c",
            },
            {
                "file_name": "audio-wav-16khz/222_normalized.wav",
                "language": "zh",
                "transcript": "x",
                "case_details": "camp-z",
            },
        ],
    )
    with caplog.at_level("WARNING"):
        samples = load_robocall_from_directory(audio_dir, metadata_csv=meta)
    assert [s.sample_id for s in samples] == ["111", "222"]
    assert samples[0].reference_transcript == "Press one now."
    assert samples[0].campaign == "camp-a"
    assert all(s.label == 1 and s.audio_path is not None for s in samples)
    assert "skipped 2/4" in caplog.text


def test_load_robocall_from_directory_without_metadata(tmp_path: Path) -> None:
    audio_dir = tmp_path / "calls"
    _write_wav(audio_dir / "irs" / "a.wav", 0.1)
    (audio_dir / "irs" / "a.txt").write_text("IRS lawsuit call", encoding="utf-8")
    _write_wav(audio_dir / "b.wav", 0.1)
    _write_wav(audio_dir / "b_right.wav", 0.1)
    samples = load_robocall_from_directory(audio_dir)
    by_id = {s.sample_id: s for s in samples}
    assert set(by_id) == {"a", "b"}
    assert (
        by_id["a"].campaign == "irs"
        and by_id["a"].reference_transcript == "IRS lawsuit call"
    )
    assert by_id["b"].campaign == "unknown" and by_id["b"].reference_transcript is None
    with pytest.raises(FileNotFoundError):
        load_robocall_from_directory(tmp_path / "nope")


def test_manifest_round_trip_relative_paths(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "cache"
    wav_a = _write_wav(root / "audio" / "a.wav", 0.1)
    wav_b = _write_wav(root / "audio" / "b.wav", 0.1)
    samples = [
        RobocallSample("a", wav_a, "hello", 1, "c1"),
        RobocallSample("b", wav_b, None, 1, "c2"),
        RobocallSample("t", None, "text only", 1, "c3"),
    ]
    manifest = save_robocall_manifest(
        samples, root / "manifest.json", extra={"seed": 1}
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["samples"][0]["audio_path"] == "audio/a.wav"
    assert payload["num_samples"] == 3 and payload["seed"] == 1

    loaded = load_robocall_manifest(manifest)
    assert [s.sample_id for s in loaded] == ["a", "b", "t"]
    assert (
        loaded[0].audio_path is not None
        and loaded[0].audio_path.resolve() == wav_a.resolve()
    )
    assert loaded[2].audio_path is None

    wav_b.write_bytes(b"broken")
    with caplog.at_level("WARNING"):
        kept = load_robocall_manifest(manifest)
        strict = load_robocall_manifest(manifest, require_audio=True)
    assert kept[1].audio_path is None
    assert [s.sample_id for s in strict] == ["a"]
    assert "missing or corrupt audio" in caplog.text


def test_select_stratified_subset_is_deterministic_and_balanced() -> None:
    rows = [{"file_name": f"f{i:03d}.wav", "case_details": "big"} for i in range(50)]
    rows += [
        {"file_name": f"s{i}.wav", "case_details": f"small{i % 3}"} for i in range(6)
    ]
    a = select_stratified_subset(rows, 8, seed=7)
    b = select_stratified_subset(list(reversed(rows)), 8, seed=7)
    assert [r["file_name"] for r in a] == [r["file_name"] for r in b]
    campaigns = [r["case_details"] for r in a]
    assert len(a) == 8
    assert {"big", "small0", "small1", "small2"} <= set(campaigns)
    assert campaigns.count("big") == 2
    assert len(select_stratified_subset(rows, 1000)) == len(rows)
    assert select_stratified_subset(rows, 0) == []


def test_load_robocall_dataset_downloads_once_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "remote"
    src.mkdir()
    _write_metadata(
        src / "metadata.csv",
        [
            {
                "file_name": f"audio-wav-16khz/{i}_normalized.wav",
                "language": "en",
                "transcript": f"call {i}",
                "case_details": f"c{i % 3}",
            }
            for i in range(9)
        ],
    )
    for i in range(9):
        if i == 4:
            continue  # simulates a 404 / missing recording
        _write_wav(src / "audio-wav-16khz" / f"{i}_normalized.wav", 0.1)

    downloads: list[str] = []

    def _fake_download(url: str, dest: Path, timeout: float = 60.0) -> None:
        rel = url.removeprefix("mem://")
        downloads.append(rel)
        source = src / rel
        if not source.is_file():
            raise OSError(f"404 {rel}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())

    monkeypatch.setattr(robocall_loader, "_download", _fake_download)
    cache = tmp_path / "cache"
    samples = load_robocall_dataset(cache, max_samples=6, seed=3, raw_base_url="mem://")
    assert len(samples) == 6
    assert "4" not in {s.sample_id for s in samples}
    assert len({s.campaign for s in samples}) == 3
    assert all(s.audio_path is not None and s.audio_path.is_file() for s in samples)
    assert (cache / "manifest.json").is_file()

    n_downloads = len(downloads)
    again = load_robocall_dataset(cache, max_samples=6, seed=3, raw_base_url="mem://")
    assert [s.sample_id for s in again] == [s.sample_id for s in samples]
    assert len(downloads) == n_downloads  # served from cache, no network

    text_only = load_robocall_dataset(
        cache, max_samples=6, seed=3, download_audio=False, raw_base_url="mem://"
    )
    assert all(s.audio_path is None for s in text_only)


# ---------------------------------------------------------------------------
# Whisper pipeline
# ---------------------------------------------------------------------------


def test_resolve_device_and_compute_type_explicit() -> None:
    assert resolve_device_and_compute_type("cpu", "auto") == ("cpu", "int8")
    assert resolve_device_and_compute_type("cuda", "auto") == ("cuda", "int8_float16")
    assert resolve_device_and_compute_type("cpu", "float32") == ("cpu", "float32")
    dev, ct = resolve_device_and_compute_type("auto", "auto")
    assert (dev, ct) in {("cpu", "int8"), ("cuda", "int8_float16")}


def test_transcriber_lazy_and_transcribe_file(tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "x.wav", 2.0)
    fake = FakeWhisperModel(text=" Your order has been placed. ", duration=2.0)
    tr = FasterWhisperTranscriber(device="cpu", model=fake)
    assert isinstance(tr, TranscriberProtocol)
    assert (tr.model_size, tr.device, tr.compute_type) == ("base.en", "cpu", "int8")
    res = tr.transcribe_file(wav, "x")
    assert res.text == "Your order has been placed."
    assert res.audio_duration_sec == pytest.approx(2.0)
    assert res.rtf == pytest.approx(res.transcribe_sec / 2.0, rel=1e-2, abs=1e-4)
    assert fake.calls[0][1]["language"] == "en"

    # No model injected: construction must not import / load faster-whisper weights.
    lazy = FasterWhisperTranscriber(device="cpu")
    assert lazy._model is None


def test_audio_duration_from_wav_header(tmp_path: Path) -> None:
    assert get_audio_duration_sec(_write_wav(tmp_path / "d.wav", 1.5)) == pytest.approx(
        1.5
    )


def test_benchmark_chunked_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeWhisperModel()
    tr = FasterWhisperTranscriber(device="cpu", model=fake)
    audio = {
        "a.wav": np.zeros(
            int(16_000 * 7.0), dtype=np.float32
        ),  # 3 + 3 + 1 s -> last fragment dropped
        "b.wav": np.zeros(int(16_000 * 3.0), dtype=np.float32),
    }

    def _decode(path: Path) -> np.ndarray:
        if path.name == "bad.wav":
            raise RuntimeError("corrupt")
        return audio[path.name]

    monkeypatch.setattr(tr, "_decode", _decode)
    out = tr.benchmark_chunked_streaming(
        [Path("a.wav"), Path("bad.wav"), Path("b.wav")], chunk_sec=3.0
    )
    assert out["num_files"] == 2
    assert out["num_chunks"] == 3
    assert len(out["chunk_latencies_ms"]) == 3
    assert out["p50_ms"] <= out["p95_ms"] <= out["max_ms"]
    assert 0.0 <= out["real_time_fraction"] <= 1.0
    # 1 warm-up + 3 timed chunk calls, all 3-second arrays.
    assert len(fake.calls) == 4
    assert all(len(c[0]) == 48_000 for c in fake.calls)
    assert all(
        c[1]["temperature"] == 0.0 and c[1]["beam_size"] == 1 for c in fake.calls
    )
    assert out["beam_size"] == 1
    with pytest.raises(ValueError):
        tr.benchmark_chunked_streaming([Path("a.wav")], chunk_sec=0)


def test_summarize_latencies() -> None:
    s = summarize_latencies_ms([10.0, 20.0, 30.0, 40.0])
    assert (
        s["count"] == 4
        and s["mean_ms"] == 25.0
        and s["p50_ms"] == 25.0
        and s["max_ms"] == 40.0
    )
    assert math.isnan(summarize_latencies_ms([])["mean_ms"])


def test_transcribe_samples_uses_jsonl_cache(tmp_path: Path) -> None:
    wav_a = _write_wav(tmp_path / "a.wav", 0.1)
    wav_b = _write_wav(tmp_path / "b.wav", 0.1)
    samples = [
        RobocallSample("a", wav_a, None, 1, "c"),
        RobocallSample("b", wav_b, None, 1, "c"),
        RobocallSample("missing", tmp_path / "nope.wav", None, 1, "c"),
        RobocallSample("noaudio", None, "ref", 1, "c"),
    ]
    cache = tmp_path / "cache" / "transcripts.jsonl"
    stub = StubTranscriber({"a": "alpha", "b": "bravo"})
    first = transcribe_samples(stub, samples, cache_path=cache)
    assert [r.sample_id for r in first] == ["a", "b"]
    assert stub.calls == ["a", "b"]

    with cache.open("a", encoding="utf-8") as fh:
        fh.write("{not json\n")
    loaded = load_transcript_cache(cache)
    assert set(loaded) == {"stub::a", "stub::b"}

    stub2 = StubTranscriber({"a": "CHANGED", "b": "CHANGED"})
    second = transcribe_samples(stub2, samples, cache_path=cache)
    assert stub2.calls == []
    assert [r.text for r in second] == ["alpha", "bravo"]

    # Method form on the real wrapper also goes through the cache.
    tr = FasterWhisperTranscriber(
        model_size="stub", device="cpu", model=FakeWhisperModel()
    )
    assert [r.text for r in tr.transcribe_samples(samples, cache_path=cache)] == [
        "alpha",
        "bravo",
    ]


def test_transcription_result_round_trip() -> None:
    res = TranscriptionResult(
        "s", "hi", 3.0, 0.3, 0.1, "base.en", "cpu", "int8", [1.0, 2.0]
    )
    assert TranscriptionResult.from_dict(json.loads(json.dumps(res.to_dict()))) == res


# ---------------------------------------------------------------------------
# ASR evaluation
# ---------------------------------------------------------------------------


def test_asr_bench_config_defaults() -> None:
    cfg = ASRBenchConfig()
    assert cfg.wer_levels == (0.0, 0.10, 0.20)
    assert cfg.whisper_model == "base.en"
    assert cfg.robocall_max_samples == 150 and cfg.chunk_sec == 3.0 and cfg.seed == 42
    with pytest.raises(ValueError):
        ASRBenchConfig(chunk_sec=0.0)


def _corpus(n: int = 6) -> list[_Rec]:
    recs = []
    for i in range(n):
        recs.append(
            _Rec(
                idx=2 * i,
                dialogue=f"{SCAM_TEXT} caller: case {i}.",
                label=1,
                type="ssn",
            )
        )
        recs.append(
            _Rec(
                idx=2 * i + 1,
                dialogue=f"{BENIGN_TEXT} caller: ref {i}.",
                label=0,
                type="delivery",
            )
        )
    return recs


def test_run_synthetic_wer_sweep_structure_and_determinism() -> None:
    predictor = KeywordPredictor()
    corpora = {
        "in_domain": _corpus(),
        "scam_only": [r for r in _corpus() if r.label == 1],
    }
    out = run_synthetic_wer_sweep(
        predictor,
        corpora,
        threshold=0.5,
        wer_levels=(0.2, 0.0, 0.1),
        window_size=20,
        stride=10,
    )
    assert out["config"]["wer_levels"] == [0.0, 0.1, 0.2]
    lv = out["corpora"]["in_domain"]["levels"]
    assert list(lv) == ["wer_0.00", "wer_0.10", "wer_0.20"]
    for m in lv.values():
        for key in (
            "recall",
            "fpr",
            "roc_auc",
            "pr_auc",
            "f1",
            "precision",
            "empirical_wer_mean",
        ):
            assert key in m
    clean = lv["wer_0.00"]
    assert (
        clean["recall"] == 1.0
        and clean["fpr"] == 0.0
        and clean["empirical_wer_mean"] == 0.0
    )
    assert 0.0 < lv["wer_0.20"]["empirical_wer_mean"] < 0.6
    deg = out["corpora"]["in_domain"]["degradation_vs_clean"]
    assert set(deg) == {"wer_0.10", "wer_0.20"}
    assert deg["wer_0.20"]["delta_recall"] == pytest.approx(
        lv["wer_0.20"]["recall"] - clean["recall"]
    )
    assert deg["wer_0.20"]["delta_fpr"] == pytest.approx(
        lv["wer_0.20"]["fpr"] - clean["fpr"]
    )
    # Scam-only corpus: AUCs undefined (single class) but recall is reported.
    so = out["corpora"]["scam_only"]["levels"]["wer_0.10"]
    assert math.isnan(so["roc_auc"]) and so["num_benign"] == 0
    assert out["summary"]["worst_level"] == "wer_0.20"

    again = run_synthetic_wer_sweep(
        predictor,
        corpora,
        threshold=0.5,
        wer_levels=(0.0, 0.1, 0.2),
        window_size=20,
        stride=10,
    )
    assert json.dumps(again["corpora"], sort_keys=True) == json.dumps(
        out["corpora"], sort_keys=True
    )


def test_run_robocall_whisper_eval_latency_budget_math(tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "r1.wav", 0.1)
    scam_words = "your social security number is suspended and an arrest warrant is issued buy gift cards"
    filler = " ".join(["please"] * 30)
    samples = [
        RobocallSample("r1", wav, f"{filler} {scam_words}", 1, "ssa"),
        RobocallSample(
            "r2",
            None,
            "hello this is a reminder about your appointment tomorrow",
            1,
            "benign_like",
        ),
        RobocallSample("r3", None, None, 1, "empty"),
    ]
    stub = StubTranscriber(
        {"r1": f"{filler} {scam_words}"}, rtf=0.1, chunk_ms=[100.0, 200.0, 300.0]
    )
    out = run_robocall_whisper_eval(
        KeywordPredictor(),
        samples,
        stub,
        threshold=0.5,
        window_size=10,
        stride=5,
        onnx_window_ms=12.0,
    )
    assert out["num_samples"] == 2 and out["num_skipped"] == 1
    assert out["transcript_sources"] == {"reference": 1, "whisper": 1}
    assert out["recall"] == pytest.approx(0.5)
    assert out["per_campaign"]["ssa"]["recall"] == 1.0
    assert out["empirical_wer"]["count"] == 1 and out["empirical_wer"]["mean"] == 0.0
    assert out["score_distribution"]["count"] == 2

    lb = out["latency_budget"]
    assert lb["whisper_latency_source"] == "transcription_chunk_latencies"
    assert lb["whisper_chunk_mean_ms"] == pytest.approx(200.0)
    assert lb["whisper_chunk_p95_ms"] == pytest.approx(290.0)
    assert lb["detector_window_ms"] == 12.0
    assert lb["total_step_ms"] == pytest.approx(302.0)
    assert lb["real_time_feasible"] is True

    # r1: 46 words in 10 s -> 4.6 w/s; first alerting window must end after the scam cues start (> word 30).
    row = next(r for r in out["per_sample"] if r["sample_id"] == "r1")
    words_to_alert = row["words_to_alert"]
    assert 30 < words_to_alert <= 46
    spoken = words_to_alert / (46 / 10.0)
    expected = math.ceil(spoken / 3.0) * 3.0 + 0.302
    assert row["alert_sec"] == pytest.approx(expected, abs=1e-3)
    assert lb["estimated_words_to_alert_sec"] == pytest.approx(expected, abs=1e-3)
    assert lb["meets_alert_target"] is True


def test_run_robocall_eval_streaming_benchmark_and_cached_transcripts() -> None:
    samples = [RobocallSample("a", None, "buy gift cards now arrest warrant", 1, "x")]
    cached = TranscriptionResult(
        "a",
        "buy gift card now a rest warrant",
        20.0,
        4.0,
        0.2,
        "base.en",
        "cpu",
        "int8",
        [],
    )
    bench = {"num_chunks": 10, "mean_ms": 900.0, "p95_ms": 2500.0, "chunk_sec": 3.0}
    out = run_robocall_whisper_eval(
        KeywordPredictor(),
        samples,
        transcriber=None,
        threshold=0.5,
        transcripts={"a": cached},
        streaming_benchmark=bench,
        onnx_window_ms=600.0,
    )
    lb = out["latency_budget"]
    assert out["transcript_sources"] == {"cached_whisper": 1}
    assert out["empirical_wer"]["mean"] == pytest.approx(
        compute_wer(samples[0].reference_transcript, cached.text)
    )
    assert lb["whisper_latency_source"] == "chunked_streaming_benchmark"
    assert lb["total_step_ms"] == pytest.approx(3100.0)
    assert lb["real_time_feasible"] is False


def test_run_robocall_eval_rtf_fallback_and_measured_detector() -> None:
    samples = [
        RobocallSample(
            "a",
            Path("does-not-exist.wav"),
            "order placed on your account press one",
            1,
            "x",
        )
    ]
    out = run_robocall_whisper_eval(
        KeywordPredictor(),
        samples,
        transcriber=None,
        threshold=0.5,
        transcripts={"a": "order placed press one"},
    )
    lb = out["latency_budget"]
    assert out["transcript_sources"] == {"provided_text": 1}
    assert lb["whisper_latency_source"] == "unavailable"
    assert lb["detector_latency_source"] == "measured_predictor"
    assert lb["detector_window_ms"] >= 0.0

    rtf_result = TranscriptionResult(
        "a", "order placed press one", 10.0, 1.0, 0.1, "base.en", "cpu", "int8", []
    )
    out2 = run_robocall_whisper_eval(
        KeywordPredictor(),
        samples,
        None,
        threshold=0.5,
        transcripts={"a": rtf_result},
        chunk_sec=3.0,
    )
    assert (
        out2["latency_budget"]["whisper_latency_source"]
        == "estimated_from_full_file_rtf"
    )
    assert out2["latency_budget"]["whisper_chunk_mean_ms"] == pytest.approx(300.0)


def test_save_asr_benchmark_report(tmp_path: Path) -> None:
    predictor = KeywordPredictor()
    sweep = run_synthetic_wer_sweep(
        predictor, {"c": _corpus(3)}, threshold=0.5, window_size=20, stride=10
    )
    rob = run_robocall_whisper_eval(
        predictor,
        [RobocallSample("a", None, "gift card arrest warrant", 1, "x")],
        None,
        threshold=0.5,
        onnx_window_ms=5.0,
    )
    paths = save_asr_benchmark_report(
        {"synthetic_wer_sweep": sweep, "robocall_whisper": rob}, tmp_path / "out"
    )
    data = json.loads(
        paths["json"].read_text(encoding="utf-8")
    )  # strict JSON: NaN must be null
    assert "NaN" not in paths["json"].read_text(encoding="utf-8")
    assert data["robocall_whisper"]["latency_budget"]["whisper_chunk_mean_ms"] is None
    md = paths["markdown"].read_text(encoding="utf-8")
    assert "## Synthetic WER sweep" in md and "End-to-end latency budget" in md
    assert "| 0.20 |" in md
    assert render_asr_benchmark_markdown(sweep).startswith("# ASR robustness benchmark")
    assert "Real robocall audio" in render_asr_benchmark_markdown(rob)


def test_decode_audio_stdlib_wav_mono_mix_and_resample(tmp_path: Path) -> None:
    from scam_mil.audio.whisper_pipeline import decode_audio

    path = tmp_path / "stereo8k.wav"
    n = 8_000  # 1 s at 8 kHz
    left = np.full(n, 16_384, dtype="<i2")
    right = np.zeros(n, dtype="<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(8_000)
        wf.writeframes(np.stack([left, right], axis=1).tobytes())
    audio = decode_audio(path)
    assert audio.dtype == np.float32
    assert audio.shape == (16_000,)
    assert float(audio.mean()) == pytest.approx(0.25, abs=1e-3)
