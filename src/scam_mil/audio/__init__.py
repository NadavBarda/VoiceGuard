"""Real telephony audio: robocall dataset loading and local faster-whisper speech-to-text."""

from scam_mil.audio.robocall_loader import (
    RobocallSample,
    is_valid_audio_file,
    load_robocall_dataset,
    load_robocall_from_directory,
    load_robocall_manifest,
    save_robocall_manifest,
    select_stratified_subset,
)
from scam_mil.audio.whisper_pipeline import (
    FasterWhisperTranscriber,
    TranscriberProtocol,
    TranscriptionResult,
    load_transcript_cache,
    summarize_latencies_ms,
    transcribe_samples,
)

__all__ = [
    "FasterWhisperTranscriber",
    "RobocallSample",
    "TranscriberProtocol",
    "TranscriptionResult",
    "is_valid_audio_file",
    "load_robocall_dataset",
    "load_robocall_from_directory",
    "load_robocall_manifest",
    "load_transcript_cache",
    "save_robocall_manifest",
    "select_stratified_subset",
    "summarize_latencies_ms",
    "transcribe_samples",
]
