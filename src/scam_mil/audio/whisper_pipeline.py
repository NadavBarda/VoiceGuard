"""Local `faster-whisper` speech-to-text with RTF timing, chunked-streaming latency & JSONL caching."""

from __future__ import annotations

import json
import logging
import time
import wave
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

WHISPER_SAMPLE_RATE = 16_000


@dataclass
class TranscriptionResult:
    sample_id: str
    text: str
    audio_duration_sec: float
    transcribe_sec: float
    rtf: float
    model_size: str
    device: str
    compute_type: str
    chunk_latencies_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptionResult:
        return cls(
            sample_id=str(data["sample_id"]),
            text=str(data.get("text", "")),
            audio_duration_sec=float(data.get("audio_duration_sec", 0.0)),
            transcribe_sec=float(data.get("transcribe_sec", 0.0)),
            rtf=float(data.get("rtf", 0.0)),
            model_size=str(data.get("model_size", "unknown")),
            device=str(data.get("device", "unknown")),
            compute_type=str(data.get("compute_type", "unknown")),
            chunk_latencies_ms=[float(x) for x in data.get("chunk_latencies_ms", [])],
        )


@runtime_checkable
class TranscriberProtocol(Protocol):
    """Anything that turns an audio file into a `TranscriptionResult` (real Whisper or a test mock)."""

    def transcribe_file(
        self, audio_path: Path, sample_id: str
    ) -> TranscriptionResult: ...


def summarize_latencies_ms(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Mean / p50 / p95 / max summary (NaN when empty)."""
    if len(latencies_ms) == 0:
        nan = float("nan")
        return {"count": 0, "mean_ms": nan, "p50_ms": nan, "p95_ms": nan, "max_ms": nan}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def get_audio_duration_sec(audio_path: Path) -> float:
    """Audio duration from the WAV header, falling back to full decoding for other formats."""
    path = Path(audio_path)
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                return wf.getnframes() / float(rate) if rate else 0.0
        except (wave.Error, EOFError, OSError):
            pass
    audio = decode_audio(path)
    return float(len(audio)) / WHISPER_SAMPLE_RATE


def _read_pcm_wav(path: Path) -> np.ndarray:
    """Decode PCM WAV with the stdlib (mono mix + linear resample to 16 kHz), no PyAV needed."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise wave.Error(f"Unsupported WAV sample width: {sampwidth} bytes")
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    if rate != WHISPER_SAMPLE_RATE and audio.size:
        n_out = round(audio.size * WHISPER_SAMPLE_RATE / rate)
        x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        audio = np.interp(x_new, x_old, audio)
    return np.ascontiguousarray(audio, dtype=np.float32)


def decode_audio(audio_path: Path) -> np.ndarray:
    """Decode audio to 16 kHz mono float32.

    PCM WAV (the robocall dataset's format) is read with the stdlib; other formats, or WAV
    variants the stdlib rejects, go through faster-whisper's PyAV decoder.
    """
    path = Path(audio_path)
    if path.suffix.lower() == ".wav":
        try:
            return _read_pcm_wav(path)
        except (wave.Error, EOFError):
            pass
    from faster_whisper.audio import decode_audio as _fw_decode

    return np.asarray(
        _fw_decode(str(path), sampling_rate=WHISPER_SAMPLE_RATE), dtype=np.float32
    )


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception as exc:  # noqa: BLE001 - any import/driver failure means "no usable CUDA"
        logger.debug("ctranslate2 CUDA probe failed: %s", exc)
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def resolve_device_and_compute_type(
    device: str = "auto", compute_type: str = "auto"
) -> tuple[str, str]:
    """`auto` -> (`cuda`, `int8_float16`) when CUDA is usable, else (`cpu`, `int8`)."""
    resolved_device = device
    if device == "auto":
        resolved_device = "cuda" if _cuda_available() else "cpu"
    resolved_compute = compute_type
    if compute_type == "auto":
        resolved_compute = "int8_float16" if resolved_device == "cuda" else "int8"
    return resolved_device, resolved_compute


class FasterWhisperTranscriber:
    """Lazy-loading `faster_whisper.WhisperModel` wrapper with honest wall-clock timing.

    `model` may be injected (e.g. a mock in unit tests); otherwise the model is created on
    first use so constructing the transcriber never downloads weights.
    """

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 5,
        streaming_beam_size: int = 1,
        language: str | None = "en",
        vad_filter: bool = False,
        cpu_threads: int = 0,
        download_root: str | Path | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_size = model_size
        self.device, self.compute_type = resolve_device_and_compute_type(
            device, compute_type
        )
        self.beam_size = beam_size
        self.streaming_beam_size = streaming_beam_size
        self.language = language
        self.vad_filter = vad_filter
        self.cpu_threads = cpu_threads
        self.download_root = str(download_root) if download_root is not None else None
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            t0 = time.perf_counter()
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=self.download_root,
            )
            logger.info(
                "Loaded faster-whisper %s on %s/%s in %.1fs",
                self.model_size,
                self.device,
                self.compute_type,
                time.perf_counter() - t0,
            )
        return self._model

    def _run(
        self, audio: str | np.ndarray, streaming: bool = False
    ) -> tuple[str, float | None]:
        kwargs: dict[str, Any] = {
            "beam_size": self.streaming_beam_size if streaming else self.beam_size,
            "language": self.language,
            "vad_filter": self.vad_filter,
            "condition_on_previous_text": False,
        }
        if streaming:
            # Low-latency streaming decode: no temperature-fallback re-decoding (which can
            # multiply a short chunk's latency several-fold) and no timestamp tokens.
            kwargs["temperature"] = 0.0
            kwargs["without_timestamps"] = True
        segments, info = self.model.transcribe(audio, **kwargs)
        # `segments` is a lazy generator: decoding only happens while iterating it.
        text = " ".join(
            seg.text.strip() for seg in segments if seg.text and seg.text.strip()
        )
        duration = getattr(info, "duration", None)
        return text.strip(), float(duration) if duration else None

    def transcribe_file(self, audio_path: Path, sample_id: str) -> TranscriptionResult:
        """Full-file transcription; `rtf = transcribe_sec / audio_duration_sec` (< 1 is faster than real time)."""
        _ = self.model  # load weights outside the timed region
        # Decoding is file I/O, not model compute: keep it outside the timed region too.
        audio = self._decode(Path(audio_path))
        t0 = time.perf_counter()
        text, info_duration = self._run(audio)
        elapsed = time.perf_counter() - t0
        duration = (
            float(audio.size) / WHISPER_SAMPLE_RATE
            if audio.size
            else (info_duration or 0.0)
        )
        return TranscriptionResult(
            sample_id=sample_id,
            text=text,
            audio_duration_sec=round(float(duration), 4),
            transcribe_sec=round(elapsed, 4),
            rtf=round(elapsed / duration, 5) if duration > 0 else float("nan"),
            model_size=self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            chunk_latencies_ms=[],
        )

    def benchmark_chunked_streaming(
        self,
        audio_paths: Sequence[Path],
        chunk_sec: float = 3.0,
        max_chunks_per_file: int | None = None,
        warmup_chunks: int = 1,
    ) -> dict[str, Any]:
        """Per-chunk Whisper latency when audio arrives in fixed `chunk_sec` slices.

        Each chunk is transcribed independently (the worst-case, no-context streaming
        regime), timing only the model call. A chunk is real-time-feasible when its latency
        is below `chunk_sec`; the p95 is what matters for an alert-latency budget.
        """
        if chunk_sec <= 0:
            raise ValueError(f"chunk_sec must be > 0, got {chunk_sec}")
        _ = self.model
        chunk_len = round(chunk_sec * WHISPER_SAMPLE_RATE)
        latencies: list[float] = []
        per_file: list[dict[str, Any]] = []
        warmed = 0

        for path in audio_paths:
            try:
                audio = self._decode(Path(path))
            except Exception as exc:  # noqa: BLE001 - corrupt audio must not abort the benchmark
                logger.warning(
                    "Skipping undecodable audio %s in chunk benchmark: %s", path, exc
                )
                continue
            chunks = [audio[i : i + chunk_len] for i in range(0, len(audio), chunk_len)]
            # Drop a trailing fragment shorter than half a chunk: not representative of steady state.
            if len(chunks) > 1 and len(chunks[-1]) < chunk_len // 2:
                chunks = chunks[:-1]
            if max_chunks_per_file is not None:
                chunks = chunks[:max_chunks_per_file]

            while warmed < warmup_chunks and chunks:
                self._run(chunks[0], streaming=True)
                warmed += 1

            file_lat: list[float] = []
            for chunk in chunks:
                t0 = time.perf_counter()
                self._run(chunk, streaming=True)
                file_lat.append((time.perf_counter() - t0) * 1000.0)
            latencies.extend(file_lat)
            per_file.append(
                {
                    "audio_path": str(path),
                    "num_chunks": len(file_lat),
                    **summarize_latencies_ms(file_lat),
                }
            )

        summary = summarize_latencies_ms(latencies)
        chunk_ms = chunk_sec * 1000.0
        return {
            "model_size": self.model_size,
            "device": self.device,
            "beam_size": self.streaming_beam_size,
            "compute_type": self.compute_type,
            "chunk_sec": float(chunk_sec),
            "num_files": len(per_file),
            "num_chunks": summary["count"],
            "mean_ms": summary["mean_ms"],
            "p50_ms": summary["p50_ms"],
            "p95_ms": summary["p95_ms"],
            "max_ms": summary["max_ms"],
            "chunk_rtf_mean": round(summary["mean_ms"] / chunk_ms, 5)
            if latencies
            else float("nan"),
            "real_time_fraction": (
                round(sum(1 for x in latencies if x < chunk_ms) / len(latencies), 4)
                if latencies
                else float("nan")
            ),
            "chunk_latencies_ms": [round(x, 3) for x in latencies],
            "per_file": per_file,
        }

    def _decode(self, path: Path) -> np.ndarray:
        return decode_audio(path)

    def transcribe_samples(
        self,
        samples: Sequence[Any],
        cache_path: Path | None = None,
    ) -> list[TranscriptionResult]:
        return transcribe_samples(self, samples, cache_path=cache_path)


# ---------------------------------------------------------------------------
# JSONL transcript cache
# ---------------------------------------------------------------------------


def _cache_key(sample_id: str, model_size: str) -> str:
    return f"{model_size}::{sample_id}"


def load_transcript_cache(cache_path: Path) -> dict[str, TranscriptionResult]:
    """Read a JSONL transcript cache keyed by `model_size::sample_id` (corrupt lines skipped)."""
    cache: dict[str, TranscriptionResult] = {}
    path = Path(cache_path)
    if not path.is_file():
        return cache
    bad = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                result = TranscriptionResult.from_dict(json.loads(line))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                bad += 1
                continue
            cache[_cache_key(result.sample_id, result.model_size)] = result
    if bad:
        logger.warning("Transcript cache %s: ignored %d corrupt lines.", path, bad)
    return cache


def append_transcript_cache(
    cache_path: Path, results: Iterable[TranscriptionResult]
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for result in results:
            fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")


def transcribe_samples(
    transcriber: TranscriberProtocol,
    samples: Sequence[Any],
    cache_path: Path | None = None,
) -> list[TranscriptionResult]:
    """Transcribe samples (anything with `sample_id` and `audio_path`), reusing a JSONL cache.

    Cached results for the same `(model_size, sample_id)` are returned without re-running
    Whisper; each new transcript is appended immediately so an interrupted run resumes.
    Samples with missing audio or failing transcription are skipped and counted in the log.
    Output order follows the input order.
    """
    model_size = str(getattr(transcriber, "model_size", "unknown"))
    cache = load_transcript_cache(cache_path) if cache_path is not None else {}
    results: list[TranscriptionResult] = []
    n_cached = n_new = n_skipped = 0

    for sample in samples:
        sample_id = str(sample.sample_id)
        cached = cache.get(_cache_key(sample_id, model_size))
        if cached is not None:
            results.append(cached)
            n_cached += 1
            continue
        audio_path = getattr(sample, "audio_path", None)
        if audio_path is None or not Path(audio_path).is_file():
            n_skipped += 1
            continue
        try:
            result = transcriber.transcribe_file(Path(audio_path), sample_id)
        except Exception as exc:  # noqa: BLE001 - one corrupt file must not abort a long run
            logger.warning(
                "Transcription failed for %s (%s): %s", sample_id, audio_path, exc
            )
            n_skipped += 1
            continue
        results.append(result)
        n_new += 1
        if cache_path is not None:
            append_transcript_cache(cache_path, [result])
            cache[_cache_key(sample_id, result.model_size)] = result

    if n_skipped:
        logger.warning(
            "Whisper transcription skipped %d samples (missing audio or decode failure).",
            n_skipped,
        )
    logger.info(
        "Transcripts: %d cached, %d new, %d skipped.", n_cached, n_new, n_skipped
    )
    return results
